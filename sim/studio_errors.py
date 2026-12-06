# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Structured, recoverable operator-facing errors (audit UI-008).

The Studio used to tell the operator ``取图失败：RuntimeError`` and push the
rest into a console that is closed by default.  That is unactionable: the
same caption covers a missing file, a driver crash, a GPU read-back fault and
a data-contract violation, and the message is overwritten by the next status
hint anyway.

This module holds the *decision* part of the fix with no GUI, numpy or
Open3D import: an error carries a stable ``code``, a headline, a detail, a
suggested operator action and a short ``trace_id`` that ties a one-line chip
back to the full traceback in the log.  ``studio_gui`` only renders it.
"""

from __future__ import annotations

import errno as _errno
import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple

__all__ = [
    "ACTION_LABELS",
    "ACTION_ORDER",
    "UiError",
    "classify_exception",
    "error_from_exception",
    "error_from_reason",
    "trace_id_for",
]

#: Recovery verbs an error may offer.  ``action`` holds the key, the GUI maps
#: it to a callback; every failing flow must offer at least one of them.
ACTION_LABELS: Mapping[str, str] = {
    "retry": "重试",
    "reselect_source": "重选来源",
    "reselect_file": "重新选择文件",
    "rollback": "回退上一帧",
    "diagnostics": "打开诊断",
    "open_log": "打开日志",
    "export_report": "导出错误报告",
}
ACTION_ORDER: Tuple[str, ...] = tuple(ACTION_LABELS)


@dataclass(frozen=True)
class UiError:
    """One operator-facing failure, stable enough to quote in a ticket.

    ``expected`` splits a *user or environment* failure (a moved file, a
    denied write, an out-of-range value) from a *program* failure. The audit
    asks for that split explicitly: expected failures are logged at WARN and
    need no traceback id, program failures are logged at ERROR and always
    carry one so the operator can quote it.
    """

    code: str
    title: str
    detail: str
    recovery: str
    action: str = "retry"
    context: Mapping[str, Any] = field(default_factory=dict)
    trace_id: str = ""
    at: float = 0.0
    expected: bool = False

    @property
    def glyph(self) -> str:
        return "▲" if self.expected else "×"

    @property
    def action_label(self) -> str:
        return ACTION_LABELS.get(self.action, "")

    def chip_text(self) -> str:
        """One line for the persistent error chip: headline plus record id."""
        parts = [self.title, self.code]
        if self.trace_id:
            parts.append(f"#{self.trace_id}")
        return " · ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        """JSON-safe projection; ``context`` values must already be printable."""
        return {
            "code": self.code,
            "title": self.title,
            "detail": self.detail,
            "recovery": self.recovery,
            "action": self.action,
            "action_label": self.action_label,
            "context": dict(self.context),
            "trace_id": self.trace_id,
            "at": self.at,
            "expected": self.expected,
        }


def trace_id_for(*seeds: Any, traceback_text: str = "") -> str:
    """Short stable id so a chip can be matched to its traceback.

    Deterministic on purpose: the same failure in the same build produces the
    same id, which makes a recurrence obvious to the operator instead of
    looking like a new defect.
    """
    digest = hashlib.sha1()
    for seed in seeds:
        digest.update(repr(seed).encode("utf-8", "replace"))
    digest.update((traceback_text or "").encode("utf-8", "replace"))
    return digest.hexdigest()[:8]


def _errno_of(exc: BaseException) -> Optional[int]:
    value = getattr(exc, "errno", None)
    return int(value) if isinstance(value, int) else None


#: Causes an operator can fix without a code change. Everything else is a
#: program failure and gets a trace id.
_EXPECTED_CAUSES = frozenset(
    {
        "MISSING_FILE",
        "ACCESS_DENIED",
        "NOT_A_FILE",
        "DISK_FULL",
        "ENCODING",
        "INVALID_VALUE",
        "MISSING_FIELD",
    }
)


def classify_exception(
    exc: BaseException,
) -> Tuple[str, str, str, str]:
    """Maps an exception to ``(code suffix, title, recovery, action)``.

    Ordering matters: ``FileNotFoundError`` is an ``OSError`` and
    ``ModuleNotFoundError`` is an ``ImportError``, so the specific types are
    tested first.  The unknown bucket deliberately asks the operator to send
    the trace id rather than guess at a cause.
    """
    if isinstance(exc, ModuleNotFoundError):
        return (
            "DEPENDENCY",
            "缺少运行依赖",
            "安装缺失的依赖后重试；点「打开日志」可看到具体的导入栈。",
            "open_log",
        )
    if isinstance(exc, ImportError):
        return (
            "IMPORT",
            "模块导入失败",
            "确认安装包与内核版本匹配，然后重试；必要时重建本地环境。",
            "open_log",
        )
    if isinstance(exc, FileNotFoundError):
        return (
            "MISSING_FILE",
            "文件不存在或已被移动",
            "确认路径有效后点「重新选择文件」；文件在网络盘上时先确认已连接。",
            "reselect_file",
        )
    if isinstance(exc, PermissionError):
        return (
            "ACCESS_DENIED",
            "没有访问权限",
            "关闭占用该文件的程序，或以相同权限重试。",
            "retry",
        )
    if isinstance(exc, IsADirectoryError):
        return (
            "NOT_A_FILE",
            "选中的是文件夹而不是文件",
            "点「重新选择文件」并选中具体的文件。",
            "reselect_file",
        )
    if isinstance(exc, MemoryError):
        return (
            "OUT_OF_MEMORY",
            "内存不足",
            "降低保真度或减小点云分辨率后重试；关闭其他占用内存的程序。",
            "retry",
        )
    code = _errno_of(exc)
    if code in (_errno.ENOSPC, getattr(_errno, "EDQUOT", None)):
        return (
            "DISK_FULL",
            "磁盘空间不足",
            "清理目标磁盘后重试；导出路径可改到容量更大的分区。",
            "reselect_file",
        )
    if isinstance(exc, (UnicodeDecodeError, UnicodeError)):
        return (
            "ENCODING",
            "文件编码无法解析",
            "用 UTF-8 重新保存该文件后重试。",
            "reselect_file",
        )
    if isinstance(exc, ValueError):
        return (
            "INVALID_VALUE",
            "输入值不满足约束",
            "按提示修正输入后重试；点「打开诊断」可看到触发校验的字段。",
            "diagnostics",
        )
    if isinstance(exc, KeyError):
        return (
            "MISSING_FIELD",
            "数据载荷缺少必要字段",
            "重新生成或重新导入数据后重试；这是载荷契约问题而不是操作问题。",
            "diagnostics",
        )
    if isinstance(exc, RuntimeError):
        return (
            "RUNTIME",
            "运行时状态不允许该操作",
            "先回到 3D 场景或重新规划后重试；仍失败请打开日志。",
            "retry",
        )
    if isinstance(exc, OSError):
        return (
            "IO",
            "文件读写失败",
            "确认文件未被占用、路径可写，然后重试。",
            "retry",
        )
    return (
        "UNKNOWN",
        "未预期的内部错误",
        "重试一次；若再次出现，点「打开日志」并复制错误编号一起反馈。",
        "open_log",
    )


def error_from_exception(
    exc: BaseException,
    *,
    code: str,
    context: Optional[Mapping[str, Any]] = None,
    title: Optional[str] = None,
    recovery: Optional[str] = None,
    action: Optional[str] = None,
    detail: Optional[str] = None,
    traceback_text: str = "",
) -> UiError:
    """Builds a :class:`UiError` from a caught exception.

    ``code`` is the caller's stable prefix (``CAPTURE``, ``URDF``, ``EXPORT``);
    the classifier adds the cause suffix so ``CAPTURE-MISSING_FILE`` and
    ``URDF-MISSING_FILE`` stay distinguishable in a bug report.
    """
    suffix, default_title, default_recovery, default_action = classify_exception(exc)
    message = str(exc).strip()
    resolved_title = title or default_title
    resolved_detail = detail or (
        f"{type(exc).__name__}: {message}" if message else type(exc).__name__
    )
    unknown = suffix == "UNKNOWN"
    return UiError(
        code=f"{code}-{suffix}",
        title=resolved_title,
        detail=resolved_detail,
        recovery=recovery or default_recovery,
        action=action or default_action,
        context=dict(context or {}),
        trace_id=(
            trace_id_for(code, type(exc).__name__, message, traceback_text=traceback_text)
            if (unknown or traceback_text)
            else ""
        ),
        at=time.time(),
        expected=suffix in _EXPECTED_CAUSES,
    )


def error_from_reason(
    *,
    code: str,
    title: str,
    detail: str,
    recovery: str,
    action: str = "retry",
    context: Optional[Mapping[str, Any]] = None,
    expected: bool = True,
) -> UiError:
    """Builds a :class:`UiError` for a failure that is not an exception.

    "No measurement station in the payload" and "the frame came back empty"
    are contract states, not crashes, and they deserve the same structured
    treatment so the operator sees one consistent failure card.
    """
    return UiError(
        code=str(code),
        title=str(title),
        detail=str(detail),
        recovery=str(recovery),
        action=str(action),
        context=dict(context or {}),
        trace_id="",
        at=time.time(),
        expected=bool(expected),
    )
