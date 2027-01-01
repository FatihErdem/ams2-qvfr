// Unified facade for the modular AMS2 lighting engine (src/render/lighting/).
// Zero overhead outside CPhase2Render during normal driving: Active() is a single relaxed atomic load.
#pragma once

#include <d3d11.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "common.h"

namespace qvfr::lighting {

// True only on the render thread inside CPhase2Render (when cockpit_light_fix is on) or during a 1-frame probe.
extern std::atomic<bool> g_active;

inline bool Active() { return g_active.load(std::memory_order_relaxed); }

// True if any live lighting feature is enabled (gates task lookup in quad.cpp).
bool Enabled();

// True while a 1-frame pipeline probe capture is active.
bool Probing();

// Called from D_CreatePixelShader for every shader created by the game.
void OnPixelShaderMade(ID3D11PixelShader* ps, const void* code, size_t len);

// Called once per frame on the render thread.
void OnFrameStart(ID3D11DeviceContext* imm);

// Programmatic probe trigger + deterministic resolve (used by D3D11 smoke tests).
bool RequestProbe(ID3D11DeviceContext* imm, const fs::path& outDir = {});
bool FlushProbeForTest(ID3D11DeviceContext* imm);

// Eye group scope (0..3 = OuterL, OuterR, FocusL, FocusR).
void BeginGroup(int group);
void EndGroup();

// Render-thread task scope; returns an opaque token passed back to EndTask.
int BeginTask(const char* name, int group, bool isPhase2);
void EndTask(int token);

// Draw hooks invoked only when Active() is true.
void BeforeDraw(ID3D11DeviceContext* c, bool isIndexed, uint32_t count);
void AfterDraw(ID3D11DeviceContext* c);

void Shutdown();

}  // namespace qvfr::lighting
