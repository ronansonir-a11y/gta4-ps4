#pragma once

#include <string_view>

#include <rex/graphics/xenos.h>

namespace rex::graphics::gta4_native {

struct MaterialTextureFilterState {
  xenos::TextureFilter min_filter = xenos::TextureFilter::kPoint;
  xenos::TextureFilter mag_filter = xenos::TextureFilter::kPoint;
  xenos::TextureFilter mip_filter = xenos::TextureFilter::kPoint;

  bool operator==(const MaterialTextureFilterState&) const = default;
};

enum class MaterialTextureFilterMode : uint8_t {
  kTitleAuthored,
  kBilinear,
  kTrilinear,
};

constexpr MaterialTextureFilterMode ParseMaterialTextureFilteringMode(
    std::string_view override_value) {
  if (override_value == "bilinear") {
    return MaterialTextureFilterMode::kBilinear;
  }
  if (override_value == "trilinear") {
    return MaterialTextureFilterMode::kTrilinear;
  }
  return MaterialTextureFilterMode::kTitleAuthored;
}

constexpr MaterialTextureFilterState ApplyMaterialTextureFiltering(
    MaterialTextureFilterState title_state, MaterialTextureFilterMode mode,
    bool material_filter_eligible) {
  if (!material_filter_eligible) {
    return title_state;
  }
  if (mode == MaterialTextureFilterMode::kBilinear) {
    title_state.min_filter = xenos::TextureFilter::kLinear;
    title_state.mag_filter = xenos::TextureFilter::kLinear;
    title_state.mip_filter = xenos::TextureFilter::kPoint;
  } else if (mode == MaterialTextureFilterMode::kTrilinear) {
    title_state.min_filter = xenos::TextureFilter::kLinear;
    title_state.mag_filter = xenos::TextureFilter::kLinear;
    title_state.mip_filter = xenos::TextureFilter::kLinear;
  }
  return title_state;
}

// Bilinear and trilinear filtering differ only in how mip levels are selected:
// both interpolate texels within a mip, while trilinear additionally
// interpolates between the two adjacent mip levels. Keep unsupported values
// and ineligible resources title-authored.
constexpr MaterialTextureFilterState ApplyMaterialTextureFiltering(
    MaterialTextureFilterState title_state, std::string_view override_value,
    bool material_filter_eligible) {
  return ApplyMaterialTextureFiltering(
      title_state, ParseMaterialTextureFilteringMode(override_value), material_filter_eligible);
}

}  // namespace rex::graphics::gta4_native
