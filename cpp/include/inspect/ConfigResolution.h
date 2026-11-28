// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// One pass over the configuration, two outlets.
//
// Every configuration field the kernel reads lands exactly once in
// `ConfigResolutionLog::fields_`, together with the value that was used and
// where it came from. `Warnings()` (human text) and `ValueSourcesJson()`
// (structured) are BOTH rendered from that single vector -- that is the point
// of this header.
//
// Why it exists: the previous code built the human text inside each resolver
// lambda ("[" + module + "] WARN ...") while the structured view did not exist
// at all, so the two descriptions of the same resolution were free to drift.
// They did. Two concrete symptoms drove this rewrite:
//
//   * a double bracket -- the helper wrapped a module name that every caller
//     had already wrapped (`[[SensorModel]]`, 39 of 41 lines);
//   * two different devices' identically named fields rendered the same text
//     (`max_incidence_deg` for the area sensor and for the multi-line sensor
//     both read `[SensorModel] field 'max_incidence_deg'`), so a reader could
//     not tell which device the fallback applied to.
//
// Both are renderer problems, so the fix is a single renderer fed by a single
// record set, keyed by a namespaced field key.

#ifndef INSPECT_CONFIG_RESOLUTION_H_
#define INSPECT_CONFIG_RESOLUTION_H_

#include "inspect/Types.h"

#include <cstddef>
#include <iostream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace inspect_studio {

/// Where the value a field actually used came from.
enum class ValueSource {
  kConfig,                ///< present in the field's own config file
  kSimulationAssumption,  ///< taken from the labelled simulation_assumptions block
  kBuiltinDefault,        ///< neither found; a documented constant was used
};

/// Stable external spelling used by the JSON outlet and by tests.
inline const char* ValueSourceName(ValueSource source) noexcept {
  switch (source) {
    case ValueSource::kConfig:
      return "config";
    case ValueSource::kSimulationAssumption:
      return "simulation_assumption";
    case ValueSource::kBuiltinDefault:
      return "builtin_default";
  }
  return "builtin_default";
}

/// Producer tag for every row this header emits.
///
/// There are two producers of configuration provenance: this log (the kernel's
/// field resolution) and `python/inspect_studio/scenario.py` (its two scene
/// assumptions). They are counted separately -- adding them together would
/// compare two different things -- so each row says which one produced it, and
/// the literal is written here once. A per-row literal in the resolvers would be
/// wrong the first time someone forgot one, and the resulting set mismatch would
/// point at an unrelated scenario.
inline constexpr const char* kConfigOriginCpp = "cpp";

/// Device namespaces a key may be prefixed with.
///
/// The namespace is a closed set rather than "everything before the first dot"
/// because `sensor.area` is itself two segments: a first-dot split would read
/// `sensor.area.max_incidence_deg` as namespace `sensor` + path
/// `area.max_incidence_deg`, and the warning would name the wrong device --
/// exactly the class of ambiguity this header exists to remove.
inline constexpr const char* kConfigScopes[] = {"sensor.area", "sensor.multiline",
                                                "tracker", "kinematics"};

/// One resolved configuration field.
struct ResolvedValue {
  /// Namespaced identity, e.g. "sensor.area.max_incidence_deg". Unique within a
  /// log: the namespace is part of the key, so the area sensor's and the
  /// multi-line sensor's `max_incidence_deg` are two distinct records.
  std::string key;
  ValueSource source = ValueSource::kBuiltinDefault;
  bool isInteger = false;
  bool isRawJson = false;  ///< string/array/enum value; not a numeric scalar
  double number = 0.0;     ///< valid when !isInteger && !isRawJson
  int integer = 0;         ///< valid when isInteger
  /// Warning body for a field that is not a scalar (an orientation is a
  /// quaternion, not a number). Empty means "render the standard sentence".
  /// The record still exists either way, so the text outlet and the JSON outlet
  /// always describe the same set of fields.
  std::string message;
  /// Non-numeric value (enum string, period array, ...). Kept as JSON so the
  /// structured outlet never coerces it into a number.
  nlohmann::json rawValue = nullptr;

  /// The value as JSON. Numeric fields stay numbers; string/array fields stay
  /// exactly as recorded. This matters for `imaging.mode` and
  /// `imaging.fringe_periods_px`: coercing either would make the provenance
  /// claim disagree with the value the kernel actually used.
  nlohmann::json ValueJson() const {
    if (isRawJson) return rawValue;
    return isInteger ? nlohmann::json(integer) : nlohmann::json(number);
  }
};

namespace detail {

/// Splits a key into its device namespace. Falls back to the first segment for
/// a key that carries no known namespace, so an unreachable key still renders.
inline std::string ScopeOfKey(const std::string& key) {
  for (const char* scope : kConfigScopes) {
    const std::string prefix(scope);
    if (key.size() > prefix.size() + 1 && key.compare(0, prefix.size(), prefix) == 0 &&
        key[prefix.size()] == '.') {
      return prefix;
    }
  }
  const std::size_t dot = key.find('.');
  return dot == std::string::npos ? key : key.substr(0, dot);
}

inline std::string PathOfKey(const std::string& key) {
  const std::string scope = ScopeOfKey(key);
  if (key.size() <= scope.size() + 1) return key;
  return key.substr(scope.size() + 1);
}

inline std::string ValueText(const ResolvedValue& field) {
  if (field.isRawJson) {
    if (field.rawValue.is_string()) return field.rawValue.get<std::string>();
    if (field.rawValue.is_array()) {
      // Brackets would be mistaken for a second scope marker by the warning
      // renderer's "exactly one ]" contract. The structured outlet keeps the
      // real array; the human sentence only needs the values.
      std::string text;
      for (const auto& item : field.rawValue) {
        if (!text.empty()) text += ", ";
        text += item.is_number() ? std::to_string(item.get<double>())
                                 : item.dump();
      }
      return text;
    }
    return field.rawValue.dump();
  }
  return field.isInteger ? std::to_string(field.integer)
                         : std::to_string(field.number);
}

}  // namespace detail

/// Joins a namespace and a field path into a record key.
inline std::string MakeConfigKey(const std::string& keyPrefix,
                                 const std::string& path) {
  return keyPrefix.empty() ? path : keyPrefix + "." + path;
}

/// Shared sink for warning text.
///
/// Kept as one inline definition: it used to be duplicated verbatim in
/// SensorModel.cpp and TrackerVisibilityChecker.cpp, which is exactly how two
/// descriptions of one behaviour start to drift. Everything that writes a
/// warning goes through here, including ConfigResolutionLog::EmitTo below.
inline void EmitWarnings(const StringVec& warnings,
                         std::ostream& os = std::cerr) {
  for (const std::string& warning : warnings) os << warning << std::endl;
}

/// Accumulates resolved fields for one pass over the configuration.
///
/// A key is recorded at most once. The second call for the same key returns the
/// first record and appends nothing, so a caller that legitimately asks for the
/// same field twice (for instance a profile that is derived and then reused)
/// cannot produce a duplicated warning or a duplicated sources row.
class ConfigResolutionLog {
 public:
  /// Records a floating-point field. Returns the record now holding `key`.
  ResolvedValue& Record(const std::string& key, ValueSource source, double value) {
    ResolvedValue field;
    field.key = key;
    field.source = source;
    field.isInteger = false;
    field.number = value;
    return Upsert(std::move(field));
  }

  /// Records an integer field.
  ResolvedValue& RecordInt(const std::string& key, ValueSource source, int value) {
    ResolvedValue field;
    field.key = key;
    field.source = source;
    field.isInteger = true;
    field.integer = value;
    return Upsert(std::move(field));
  }

  /// Records a non-scalar field (an orientation) that still needs exactly one
  /// row in the sources table. `message` carries the human sentence because a
  /// quaternion cannot be printed by the standard numeric renderer.
  ResolvedValue& RecordWithMessage(const std::string& key, ValueSource source,
                                   double value, std::string message) {
    ResolvedValue field;
    field.key = key;
    field.source = source;
    field.isInteger = false;
    field.number = value;
    field.message = std::move(message);
    return Upsert(std::move(field));
  }

  /// Records a JSON value that is not a scalar: an enum string (`imaging.mode`)
  /// or an array (`imaging.fringe_periods_px`). It goes through the same single
  /// record set, so the two outlets still describe the same field identity.
  ResolvedValue& RecordJson(const std::string& key, ValueSource source,
                            nlohmann::json value) {
    ResolvedValue field;
    field.key = key;
    field.source = source;
    field.isRawJson = true;
    field.rawValue = std::move(value);
    return Upsert(std::move(field));
  }

  /// Human-readable warnings: one line per field that fell back to a built-in
  /// default, in the order the fields were resolved.
  StringVec Warnings() const {
    StringVec out;
    for (const ResolvedValue& field : fields_) {
      if (field.source != ValueSource::kBuiltinDefault) continue;
      out.push_back(Render(field));
    }
    return out;
  }

  /// Structured counterpart of Warnings(), rendered from the same records.
  ///
  /// Every row carries its producer (`origin`) so a caller can compare like with
  /// like: the warnings describe exactly the `origin == "cpp"` rows, never the
  /// Python-side scene assumptions that share the same dictionary.
  nlohmann::json ValueSourcesJson() const {
    nlohmann::json out = nlohmann::json::object();
    for (const ResolvedValue& field : fields_) {
      out[field.key] = {{"source", ValueSourceName(field.source)},
                        {"origin", kConfigOriginCpp},
                        {"value", field.ValueJson()}};
    }
    return out;
  }

  std::size_t size() const noexcept { return fields_.size(); }

  /// Writes every warning to `os`. The stderr sink stays available so the
  /// existing entry points keep the visibility they had before this refactor.
  void EmitTo(std::ostream& os) const { EmitWarnings(Warnings(), os); }

  /// Renders one record. Both outlets go through this function, so the scope
  /// bracket is written in exactly one place and can never double up.
  static std::string Render(const ResolvedValue& field) {
    const std::string scope = detail::ScopeOfKey(field.key);
    if (!field.message.empty()) return "[" + scope + "] " + field.message;
    return "[" + scope + "] field '" + detail::PathOfKey(field.key) +
           "' missing; using documented simulation default " +
           detail::ValueText(field);
  }

 private:
  ResolvedValue& Upsert(ResolvedValue field) {
    const auto found = index_.find(field.key);
    if (found != index_.end()) return fields_[found->second];
    index_.emplace(field.key, fields_.size());
    fields_.push_back(std::move(field));
    return fields_.back();
  }

  std::vector<ResolvedValue> fields_;
  std::unordered_map<std::string, std::size_t> index_;
};

}  // namespace inspect_studio

#endif  // INSPECT_CONFIG_RESOLUTION_H_
