#pragma once

#include <cstring>
#include <span>

#include <rex/graphics/gta4_native/title_commands.h>

namespace rex::graphics::gta4_native {

// Validate the entire packed stream before making any producer state changes.
// No typed pointers into the byte stream: callers may provide unaligned data.
inline bool ValidateNativeStateBatch(std::span<const uint8_t> bytes) {
  if (bytes.size() < sizeof(CommandBatchHeader)) return false;
  CommandBatchHeader batch{};
  std::memcpy(&batch, bytes.data(), sizeof(batch));
  if (batch.header.type != CommandType::kCommandBatch || batch.header.size != bytes.size())
    return false;
  size_t offset = sizeof(batch);
  for (uint32_t i = 0; i < batch.count; ++i) {
    if (bytes.size() - offset < sizeof(CommandHeader)) return false;
    CommandHeader header{};
    std::memcpy(&header, bytes.data() + offset, sizeof(header));
    size_t expected = 0;
    switch (header.type) {
      case CommandType::kSetPixelShader:
      case CommandType::kSetVertexShader: expected = sizeof(SetShaderCommand); break;
      case CommandType::kSetVertexDeclaration: expected = sizeof(SetVertexDeclarationCommand); break;
      case CommandType::kSetTexture: expected = sizeof(SetTextureCommand); break;
      case CommandType::kSetDepthStencil: expected = sizeof(SetDepthStencilCommand); break;
      case CommandType::kSetRenderTarget: expected = sizeof(SetRenderTargetCommand); break;
      case CommandType::kSetVertexStream: expected = sizeof(SetVertexStreamCommand); break;
      case CommandType::kSetIndexBuffer: expected = sizeof(SetIndexBufferCommand); break;
      default: return false;
    }
    if (header.size != expected || bytes.size() - offset < expected) return false;
    uint32_t device = 0;
    std::memcpy(&device, bytes.data() + offset + sizeof(CommandHeader), sizeof(device));
    if (!device) return false;
    if (header.type == CommandType::kSetTexture) {
      SetTextureCommand command{};
      std::memcpy(&command, bytes.data() + offset, sizeof(command));
      if (command.stage >= kTextureStageCount || command.vector_font_id > 3) return false;
    } else if (header.type == CommandType::kSetRenderTarget) {
      SetRenderTargetCommand command{};
      std::memcpy(&command, bytes.data() + offset, sizeof(command));
      if (command.index >= kRenderTargetCount) return false;
    } else if (header.type == CommandType::kSetVertexStream) {
      SetVertexStreamCommand command{};
      std::memcpy(&command, bytes.data() + offset, sizeof(command));
      if (command.stream >= kVertexStreamCount) return false;
    }
    offset += expected;
  }
  return offset == bytes.size();
}

}  // namespace rex::graphics::gta4_native
