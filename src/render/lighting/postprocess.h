// Post-process lighting stage (CHDRProcessing):
// - RDEF-driven classification of Tonemapper, Temporal Adaptation, and Game Bloom shaders (zero hardcoded hashes).
// - Replaces tonemapper with AgX / GT7 / PBR Neutral + bloom taming + LUT scaling + optional live HLSL hot-reload.
// - Replaces temporal adaptation with bounded, smoothed log-luminance clamping.
// - Settings-agnostic bloom: tames AMS2 bloom when ON, runs lightweight quarter-res Karis bloom when OFF (auto mode).
#pragma once

#include <d3d11.h>

#include <cstddef>

#include "config.h"

namespace qvfr::lighting::postprocess {

enum class ShaderRole {
    None,
    Tonemap,
    Adapt,
    GameBloom,
};

void OnPixelShaderMade(ID3D11PixelShader* ps, const void* code, size_t len);
ShaderRole Classify(ID3D11PixelShader* ps);

// Called at the start of each frame to reset per-frame game-bloom detection and poll live HLSL overrides.
void OnFrameStart(ID3D11DeviceContext* imm, const Settings& s);

// Applies replacement PS + CB8 (+ optional built-in Karis bloom on t0).
// Returns true if state was modified (caller must invoke AfterDraw).
bool BeforeDraw(ID3D11DeviceContext* c, ID3D11PixelShader* ps, ID3D11Buffer* cb8, const Settings& s);
void AfterDraw(ID3D11DeviceContext* c);

bool GameBloomSeenLastFrame();

void Shutdown();

}  // namespace qvfr::lighting::postprocess
