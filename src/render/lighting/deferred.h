// Deferred lighting stage (CPhase2Render): shader classification and cockpit headlight-bleed fix.
#pragma once

#include <d3d11.h>

#include <cstddef>

namespace qvfr::lighting::deferred {

enum class ShaderRole {
    None,
    MainLight,
    ShadowedLocal,
    UnshadowedLocal,
};

// Classifies newly created CPhase2Render pixel shaders and caches bytecode for patchable local lights.
void OnPixelShaderMade(ID3D11PixelShader* ps, const void* code, size_t len);

// Returns the classified role of `ps` (used by the lighting probe).
ShaderRole Classify(ID3D11PixelShader* ps);

// Swaps in the cockpit-bleed-fix DXBC twin PS for unshadowed local lights when `cockpitFix` is enabled.
// Returns true if a twin was bound (caller must invoke AfterDraw after the draw call).
bool BeforeDraw(ID3D11DeviceContext* c, ID3D11PixelShader* ps, bool cockpitFix);

// Restores the original pixel shader saved by BeforeDraw.
void AfterDraw(ID3D11DeviceContext* c);

void Shutdown();

}  // namespace qvfr::lighting::deferred
