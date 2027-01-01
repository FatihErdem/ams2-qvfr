// Cubemap reflection calibration (CPhase3Render / CFinishDynEnvMapRender).
// Patches AMS2's hardcoded 1.6x cubemap boost at CreatePixelShader time (ExecuteCommandList-safe).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace qvfr::lighting::reflections {

// Returns true and writes patched DXBC to `out` when `code` is a cubemap reflection shader with the 1.6x boost.
bool FilterPixelShader(const void* code, size_t len, float reflectionScale, std::vector<uint8_t>& out);

unsigned PatchedCount();
void ResetStats();

}  // namespace qvfr::lighting::reflections
