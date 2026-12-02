// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Minimal SHA-256 (FIPS 180-4) for content digests. Written from the
// specification; no third-party code. Every digest in the kernel ("sha256:<hex>")
// goes through Sha256Hex so C++ and Python hashlib agree byte for byte.

#ifndef INSPECT_SHA256_H_
#define INSPECT_SHA256_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace inspect_studio {

/// Raw 32-byte digest.
using Sha256Digest = std::array<std::uint8_t, 32>;

class Sha256 {
 public:
  Sha256();
  void Update(const void* data, std::size_t length);
  void Update(const std::string& text);
  Sha256Digest Final();

  /// One-shot helper over an arbitrary byte range.
  static Sha256Digest Digest(const void* data, std::size_t length);
  static Sha256Digest Digest(const std::string& text);

 private:
  void Compress(const std::uint8_t block[64]);

  std::array<std::uint32_t, 8> state_;
  std::array<std::uint8_t, 64> buffer_{};
  std::size_t bufferLength_ = 0;
  std::uint64_t totalLength_ = 0;  // bytes
};

/// Lower-case hex of a digest.
std::string ToHex(const Sha256Digest& digest);

/// "sha256:" + lower-case hex of the text's UTF-8 bytes.
std::string Sha256Hex(const std::string& text);

}  // namespace inspect_studio

#endif  // INSPECT_SHA256_H_
