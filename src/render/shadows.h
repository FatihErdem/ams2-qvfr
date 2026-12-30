// Shadow & night-headlight probe + feature-flagged experiments ([debug] shadow_probe, shadow_filter,
// shadow_far_every, headlight_max_lights, headlight_cockpit_fix; live toggle Right Ctrl + F8).
// Zero overhead when off: draw hooks check a single inline relaxed atomic.
#pragma once

#include <d3d11.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace qvfr::shadows {

extern std::atomic<bool> g_active;
__forceinline bool Active() noexcept { return g_active.load(std::memory_order_relaxed); }

// VR_Init: hooks ID3D11Device::CreateTexture2D early so shadow_res_scale=2 catches the shadow atlas at creation.
void Install();

// Any thread, from sun_fx's CreatePixelShader detour: notes mainLight.fx and deferred spotlight shaders.
void OnPixelShaderMade(ID3D11PixelShader* ps, const void* code, size_t len);

// Render thread, frame start: checks hotkeys (Right Ctrl + F7 probe, Right Ctrl + F8 live A/B toggle).
void OnFrameStart(ID3D11DeviceContext* imm);

// Render thread, around CShadowRenderFinishTask and CPhase2Render (all 4 views, including EarlyFocus/EarlyRight).
bool Probing();
bool Enabled();
void BeginShadowFinish(ID3D11DeviceContext* imm);
void EndShadowFinish(ID3D11DeviceContext* imm);
void BeginPhase2(int group);
void EndPhase2();

// Render thread, before/after a draw while Active() is true.
// BeforeDraw returns true if the draw should be skipped (shadow_far_every or headlight_max_lights).
// Scales 2048x2048 cascade viewports to 4096x4096 during CShadowRenderFinishTask when shadow_res_scale=2 upscaled the atlas.
bool MapViewports(ID3D11DeviceContext* c, UINT n, D3D11_VIEWPORT* vps);

bool BeforeDraw(ID3D11DeviceContext* c);
void AfterDraw(ID3D11DeviceContext* c);

// Render thread, from drawprobe::OnDraw while drawprobe::ShadowProbe is armed.
void OnDraw(ID3D11DeviceContext* c, const char* draw, UINT count, UINT start);

void Shutdown();

}  // namespace qvfr::shadows
