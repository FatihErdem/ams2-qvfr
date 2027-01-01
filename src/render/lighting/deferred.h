// Deferred lighting stage (CPhase2Render):
// - Classifies MainLight, AmbientIbl, ShadowedLocal, UnshadowedLocal via RDEF reflection (zero hardcoded hashes).
// - Cockpit headlight bleed fix (1.5..2.1 m fade on unshadowed local lights, overhead lamps preserved).
// - Live CB8 specular soft-knee roll-off on shadowed & unshadowed local lights (tames Blinn-Phong spikes).
// - Live CB8 ambient dielectric F0 (0.06 -> configurable 0.04) & ambient scale.
// - Optional peripheral light cap (max_outer_lights) for night VR performance.
#pragma once

#include <d3d11.h>

#include <cstddef>

#include "config.h"

namespace qvfr::lighting::deferred {

enum class ShaderRole {
    None,
    MainLight,
    ShadowedLocal,
    UnshadowedLocal,
    AmbientIbl,
};

enum class DrawAction {
    Pass,        // Nothing changed
    Swapped,     // Twin PS (+ CB8) bound; call AfterDraw after draw
    SkipDraw,    // Draw culled (e.g. max_outer_lights)
};

void OnPixelShaderMade(ID3D11PixelShader* ps, const void* code, size_t len);
ShaderRole Classify(ID3D11PixelShader* ps);

void OnFrameStart();
DrawAction BeforeDraw(ID3D11DeviceContext* c, ID3D11PixelShader* ps, ID3D11Buffer* cb8, int group, const Settings& s);
void AfterDraw(ID3D11DeviceContext* c);

void Shutdown();

}  // namespace qvfr::lighting::deferred
