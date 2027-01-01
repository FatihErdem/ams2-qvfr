#include "lighting.h"

#include <wrl/client.h>

#include <vector>

#include "config.h"
#include "deferred.h"
#include "probe.h"

namespace qvfr::lighting {

std::atomic<bool> g_active{false};

namespace {

using Microsoft::WRL::ComPtr;

std::atomic<bool> g_enabled{false};
std::atomic<DWORD> g_activeTid{0};
int g_phase2Depth = 0;
std::vector<bool> g_taskPhase2Stack;
bool g_restoreDeferred = false;

Settings CurrentSettings() {
    Settings s;
    s.cockpitLightFix = Cfg().cockpitLightFix;
    return s;
}

void UpdateActive() {
    const Settings s = CurrentSettings();
    const bool anyFeature = s.cockpitLightFix;
    const bool probing = probe::Recording();
    g_enabled.store(anyFeature, std::memory_order_relaxed);
    const bool needDrawHook = probing || (anyFeature && g_phase2Depth > 0);
    g_active.store(needDrawHook, std::memory_order_relaxed);
}

}  // namespace

bool Enabled() { return g_enabled.load(std::memory_order_relaxed); }
bool Probing() { return probe::Recording(); }

void OnPixelShaderMade(ID3D11PixelShader* ps, const void* code, size_t len) {
    deferred::OnPixelShaderMade(ps, code, len);
    probe::OnPixelShaderMade(ps, code, len);
}

void OnFrameStart(ID3D11DeviceContext* imm) {
    probe::OnFrameStart(imm);
    if (probe::Recording()) g_activeTid.store(GetCurrentThreadId(), std::memory_order_relaxed);
    UpdateActive();
}

bool RequestProbe(ID3D11DeviceContext* imm, const fs::path& outDir) {
    g_activeTid.store(GetCurrentThreadId(), std::memory_order_relaxed);
    const bool ok = probe::Request(imm, outDir);
    UpdateActive();
    return ok;
}

bool FlushProbeForTest(ID3D11DeviceContext* imm) {
    const bool ok = probe::FlushForTest(imm);
    UpdateActive();
    return ok;
}

void BeginGroup(int group) {
    probe::BeginGroup(group);
}

void EndGroup() {
    probe::EndGroup();
}

int BeginTask(const char* name, int group, bool isPhase2) {
    g_activeTid.store(GetCurrentThreadId(), std::memory_order_relaxed);
    if (isPhase2) ++g_phase2Depth;
    g_taskPhase2Stack.push_back(isPhase2);
    const int probeTok = probe::Recording() ? probe::BeginTask(name, group, isPhase2) : -1;
    UpdateActive();
    // Encode index+1 so 0 means "no probe token" while still carrying phase2 pop state cleanly.
    return (probeTok >= 0 ? probeTok + 1 : 0) | (isPhase2 ? (1 << 20) : 0);
}

void EndTask(int token) {
    const bool wasPhase2 = (token & (1 << 20)) != 0;
    const int probeTok = (token & ((1 << 20) - 1)) - 1;
    if (probeTok >= 0) probe::EndTask(probeTok);
    if (wasPhase2 && g_phase2Depth > 0) --g_phase2Depth;
    if (!g_taskPhase2Stack.empty()) g_taskPhase2Stack.pop_back();
    if (g_phase2Depth == 0 && !probe::Recording()) g_activeTid.store(0, std::memory_order_relaxed);
    UpdateActive();
}

void BeforeDraw(ID3D11DeviceContext* c, bool isIndexed, uint32_t count) {
    if (!c) return;
    const DWORD tid = g_activeTid.load(std::memory_order_relaxed);
    if (tid != 0 && GetCurrentThreadId() != tid) return;

    const bool probing = probe::Recording();
    const bool wantDeferred = g_phase2Depth > 0 && Cfg().cockpitLightFix;
    if (!probing && !wantDeferred) return;

    ComPtr<ID3D11PixelShader> ps;
    c->PSGetShader(&ps, nullptr, nullptr);

    if (probing) probe::BeforeDraw(c, ps.Get(), isIndexed, count);
    if (wantDeferred && ps) g_restoreDeferred = deferred::BeforeDraw(c, ps.Get(), true);
}

void AfterDraw(ID3D11DeviceContext* c) {
    const DWORD tid = g_activeTid.load(std::memory_order_relaxed);
    if (tid != 0 && GetCurrentThreadId() != tid) return;
    if (probe::Recording()) probe::AfterDraw(c);
    if (g_restoreDeferred) {
        g_restoreDeferred = false;
        deferred::AfterDraw(c);
    }
}

void Shutdown() {
    g_enabled.store(false, std::memory_order_relaxed);
    g_active.store(false, std::memory_order_relaxed);
    g_activeTid.store(0, std::memory_order_relaxed);
    g_phase2Depth = 0;
    g_taskPhase2Stack.clear();
    g_restoreDeferred = false;
    probe::Shutdown();
    deferred::Shutdown();
}

}  // namespace qvfr::lighting
