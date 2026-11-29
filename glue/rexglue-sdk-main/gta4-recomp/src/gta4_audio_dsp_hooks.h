#pragma once

#include <bit>
#include <cstdint>
#include <cstring>

namespace gta4::audio {

// Guest linear address range check: stays inside the 4 GB guest address space
// and does not straddle the 0xE0000000 physical/virtual alias boundary (+0x1000 offset).
inline bool IsContiguousGuestRange(uint32_t address, uint64_t size) noexcept {
  const uint64_t end = uint64_t(address) + size;
  return end <= 0x100000000ull && !(address < 0xE0000000u && end > 0xE0000000ull);
}

inline uint16_t LoadBeU16(const uint8_t* p) noexcept {
  uint16_t v;
  std::memcpy(&v, p, sizeof(v));
  return __builtin_bswap16(v);
}

inline int16_t LoadBeS16(const uint8_t* p) noexcept {
  return static_cast<int16_t>(LoadBeU16(p));
}

inline uint32_t LoadBeU32(const uint8_t* p) noexcept {
  uint32_t v;
  std::memcpy(&v, p, sizeof(v));
  return __builtin_bswap32(v);
}

inline uint64_t LoadBeU64(const uint8_t* p) noexcept {
  uint64_t v;
  std::memcpy(&v, p, sizeof(v));
  return __builtin_bswap64(v);
}

inline float LoadBeF32(const uint8_t* p) noexcept {
  return std::bit_cast<float>(LoadBeU32(p));
}

inline double LoadBeF64(const uint8_t* p) noexcept {
  return std::bit_cast<double>(LoadBeU64(p));
}

inline void StoreBeU32(uint8_t* p, uint32_t v) noexcept {
  v = __builtin_bswap32(v);
  std::memcpy(p, &v, sizeof(v));
}

inline void StoreBeF32(uint8_t* p, float v) noexcept {
  StoreBeU32(p, std::bit_cast<uint32_t>(v));
}

}  // namespace gta4::audio
