"""Ring-buffered runtime log behind the Studio console window.

Why a module of its own
-----------------------
The workspace used to report everything through one transient status line
(``_status_hint``) plus ad-hoc ``print(..., file=sys.stderr)`` calls.  Both are
invisible in the packaged app -- there is no console attached to a GUI process
-- so a user-visible fault ("the canvas went black", "the highlight is wrong")
arrived with no evidence at all.  This keeps the last N messages in memory and
mirrors everything that still goes to stderr, so the console window can show
what the process already knows.

Design notes
------------
* **Bounded on purpose.**  A deque with ``capacity`` entries: the GUI paints the
  tail, a long drag must not grow memory without limit.
* **Sequence numbers, not timestamps, drive the display.**  The console window
  only needs "what is new since I last painted"; ``revision`` makes that a
  single integer comparison per frame instead of a text diff.
* **Never fatal.**  Logging is diagnostics: every public method swallows its own
  errors.  A log call that raises would take down the very render loop it is
  trying to explain.
* **stderr stays stderr.**  :class:`StderrTee` forwards to the original stream
  first and mirrors second, so ``python -m inspect_studio`` in a terminal keeps
  behaving exactly as before.

No third-party imports: this is exercised by tests without DPG or Open3D.
"""

from __future__ import annotations

import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Sequence, TextIO

__all__ = [
    "LEVELS",
    "LOG",
    "LogBuffer",
    "LogEntry",
    "StderrTee",
    "install_stderr_tee",
    "level_index",
    "remove_stderr_tee",
]

#: Severity names, cheapest first.  Order is the filter order.
LEVELS = ("DEBUG", "INFO", "WARN", "ERROR")
_INDEX = {name: index for index, name in enumerate(LEVELS)}

#: Longest single message kept.  A traceback line can be thousands of
#: characters; the console is 720 px wide and nobody scrolls sideways.
_MAX_MESSAGE = 2000


def level_index(level: str) -> int:
    """Rank of ``level``, unknown names rank as ``INFO``."""
    return _INDEX.get(str(level).upper(), _INDEX["INFO"])


@dataclass(frozen=True)
class LogEntry:
    """One console line: when, how bad, where from, what."""

    seq: int
    stamp: float
    level: str
    source: str
    message: str

    def line(self) -> str:
        """``HH:MM:SS.mmm LEVEL source: message`` -- the console row."""
        seconds = time.localtime(self.stamp)
        millis = int((self.stamp % 1.0) * 1000.0)
        clock = time.strftime("%H:%M:%S", seconds)
        prefix = f"{self.source}: " if self.source else ""
        return f"{clock}.{millis:03d} {self.level:<5} {prefix}{self.message}"


class LogBuffer:
    """Bounded, thread-safe log store with a monotonic revision counter."""

    def __init__(self, capacity: int = 800) -> None:
        self._entries: Deque[LogEntry] = deque(maxlen=max(1, int(capacity)))
        self._seq = 0
        self._revision = 0
        self._lock = threading.Lock()

    # -- writing -------------------------------------------------------
    def append(self, level: str, message: str, source: str = "") -> LogEntry:
        """Records one message.  Never raises."""
        name = str(level).upper()
        if name not in _INDEX:
            name = "INFO"
        text = str(message).strip()
        if len(text) > _MAX_MESSAGE:
            text = text[:_MAX_MESSAGE] + " …"
        with self._lock:
            self._seq += 1
            entry = LogEntry(
                seq=self._seq,
                stamp=time.time(),
                level=name,
                source=str(source or ""),
                message=text,
            )
            self._entries.append(entry)
            self._revision += 1
        return entry

    def debug(self, message: str, source: str = "") -> LogEntry:
        return self.append("DEBUG", message, source)

    def info(self, message: str, source: str = "") -> LogEntry:
        return self.append("INFO", message, source)

    def warn(self, message: str, source: str = "") -> LogEntry:
        return self.append("WARN", message, source)

    def error(self, message: str, source: str = "") -> LogEntry:
        return self.append("ERROR", message, source)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._revision += 1

    # -- reading -------------------------------------------------------
    @property
    def revision(self) -> int:
        """Bumped by every append and by :meth:`clear`; cheap change detector."""
        return self._revision

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def entries(
        self,
        min_level: str = "DEBUG",
        since: int = 0,
        limit: int = 0,
    ) -> List[LogEntry]:
        """Entries at or above ``min_level`` with ``seq > since``, oldest first."""
        floor = level_index(min_level)
        with self._lock:
            snapshot = list(self._entries)
        selected = [
            entry
            for entry in snapshot
            if entry.seq > since and level_index(entry.level) >= floor
        ]
        if limit and len(selected) > int(limit):
            selected = selected[-int(limit):]
        return selected

    def lines(self, min_level: str = "DEBUG", limit: int = 0) -> List[str]:
        return [entry.line() for entry in self.entries(min_level, limit=limit)]

    def text(self, min_level: str = "DEBUG", limit: int = 0) -> str:
        return "\n".join(self.lines(min_level, limit=limit))

    def counts(self) -> dict:
        """``{level: n}`` over everything still buffered, for the HUD chip."""
        with self._lock:
            snapshot = list(self._entries)
        result = {name: 0 for name in LEVELS}
        for entry in snapshot:
            result[entry.level] = result.get(entry.level, 0) + 1
        return result


#: Process-wide buffer.  One Studio window per process, so one buffer is the
#: honest model; a per-workspace buffer would split the stderr mirror from the
#: messages the workspace logs itself.
LOG = LogBuffer()


class StderrTee:
    """``sys.stderr`` replacement that mirrors complete lines into a buffer.

    ``fileno()`` and ``isatty()`` are delegated: Open3D's Filament logs through
    file descriptors and several libraries probe those calls, so this must look
    like a real stream to anything that asks.
    """

    def __init__(
        self,
        stream: TextIO,
        buffer: LogBuffer = LOG,
        level: str = "INFO",
        source: str = "stderr",
    ) -> None:
        self._stream = stream
        self._buffer = buffer
        self._level = level
        self._source = source
        self._partial = ""
        self._lock = threading.Lock()

    # -- stream protocol ----------------------------------------------
    def write(self, text: str) -> int:
        if not isinstance(text, str):
            text = str(text)
        try:
            self._stream.write(text)
        except Exception:  # pragma: no cover - closed stream during teardown
            pass
        self._ingest(text)
        return len(text)

    def writelines(self, lines: Sequence[str]) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        try:
            self._stream.flush()
        except Exception:  # pragma: no cover - closed stream during teardown
            pass

    def close(self) -> None:  # pragma: no cover - teardown only
        self.flush()

    @property
    def closed(self) -> bool:
        return bool(getattr(self._stream, "closed", False))

    def fileno(self) -> int:
        return self._stream.fileno()

    def isatty(self) -> bool:
        try:
            return bool(self._stream.isatty())
        except Exception:  # pragma: no cover - exotic streams
            return False

    @property
    def encoding(self) -> str:
        return getattr(self._stream, "encoding", "utf-8")

    def readable(self) -> bool:  # pragma: no cover - protocol completeness
        return False

    def writable(self) -> bool:
        return True

    def seekable(self) -> bool:  # pragma: no cover - protocol completeness
        return False

    # -- mirroring -----------------------------------------------------
    def _ingest(self, text: str) -> None:
        if not text:
            return
        with self._lock:
            self._partial += text
            if "\n" not in self._partial:
                # Keep a runaway single line bounded; a progress bar that only
                # writes \\r would otherwise sit in memory forever.
                if len(self._partial) > _MAX_MESSAGE:
                    self._emit(self._partial)
                    self._partial = ""
                return
            head, _, tail = self._partial.rpartition("\n")
            self._partial = tail
        for line in head.split("\n"):
            self._emit(line)

    def _emit(self, line: str) -> None:
        text = line.replace("\r", "").strip()
        if not text:
            return
        # Filament's banner and Open3D's warnings are valuable context, but the
        # console must not turn into a wall of ASCII art.
        level = self._level
        lowered = text.lower()
        if "error" in lowered or "abort" in lowered:
            level = "ERROR"
        elif "warning" in lowered or "warn" in lowered:
            level = "WARN"
        try:
            self._buffer.append(level, text, source=self._source)
        except Exception:  # pragma: no cover - diagnostics never fail
            pass

    def flush_partial(self) -> None:
        """Pushes an unterminated trailing line into the buffer."""
        with self._lock:
            pending, self._partial = self._partial, ""
        if pending.strip():
            self._emit(pending)


#: The tee currently installed, so teardown can restore what was there.
_installed: Optional[StderrTee] = None
_previous: Optional[TextIO] = None


def install_stderr_tee(stream: Optional[TextIO] = None) -> Optional[StderrTee]:
    """Starts mirroring ``sys.stderr`` into :data:`LOG`; returns the tee.

    Idempotent: calling twice returns the tee already installed instead of
    stacking a second one (a stacked tee doubles every line).
    """
    global _installed, _previous
    if _installed is not None:
        return _installed
    target = stream if stream is not None else sys.stderr
    if isinstance(target, StderrTee):
        return target
    try:
        tee = StderrTee(target)
        _previous = target
        _installed = tee
        sys.stderr = tee
    except Exception:  # pragma: no cover - exotic stream replacement
        _installed = None
        _previous = None
        return None
    return tee


def remove_stderr_tee() -> None:
    """Restores the original stderr (best effort)."""
    global _installed, _previous
    tee, _installed = _installed, None
    previous, _previous = _previous, None
    if tee is not None:
        try:
            tee.flush_partial()
        except Exception:  # pragma: no cover - teardown
            pass
    if previous is not None and sys.stderr is tee:
        sys.stderr = previous
