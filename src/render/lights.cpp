#include "lights.h"

#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "common.h"
#include "constant_reads.h"
#include "dxbc.h"
#include "tokens.h"

namespace qvfr::lights {

std::atomic<bool> g_active{false};

namespace {

using Microsoft::WRL::ComPtr;

struct LightPs {
    bool mainLight = false;
    bool shadowed = false;
    char sum[40] = "";
    std::vector<uint8_t> bytes;
    uint32_t lightPosSlot = 0;
    uint32_t lightPosReg = 0;
    bool hasLightPosReg = false;
    ComPtr<ID3D11PixelShader> twin[8];  // bits: cockpit, specular, diffuse probe
    bool twinFailed[8] = {};
};

std::mutex g_m;
std::unordered_map<ID3D11PixelShader*, std::shared_ptr<LightPs>> g_ps;

std::atomic<bool> g_enabled{false};
std::atomic<DWORD> g_phase2Tid{0};
bool g_inPhase2 = false;
bool g_specOn = true;  // live Right Ctrl + F8 A/B toggle for headlight specular soft-knee
bool g_f8WasDown = false;
bool g_diffuseProbe = false, g_f9WasDown = false, g_loggedDiffuse = false;

bool g_restorePs = false;
ComPtr<ID3D11PixelShader> g_origPs;
bool g_loggedCockpit = false;
bool g_loggedSpec = false;

enum class ProbeKind { Task, MainLight, Shadowed, Unshadowed, Other };
struct ProbeSpan {
    uint32_t start = UINT32_MAX, end = UINT32_MAX;
    int group = -1;
    ProbeKind kind = ProbeKind::Task;
    char name[48] = "";
};
struct Probe {
    ID3D11DeviceContext* ctx = nullptr;
    ComPtr<ID3D11Query> disjoint;
    std::vector<ComPtr<ID3D11Query>> timestamps;
    std::vector<ProbeSpan> spans;
    uint32_t used = 0;
    bool pending = false, incomplete = false;
    bool cockpit = false, spec = false, diffuseBypassed = false;
};
Probe g_probe;
std::atomic<bool> g_recording{false};
bool g_f7WasDown = false;
int g_probeGroup = -1, g_drawSpan = -1;

uint32_t Stamp() {
    constexpr uint32_t kMaxTimestamps = 4096;
    if (g_probe.used == kMaxTimestamps) {
        g_probe.incomplete = true;
        return UINT32_MAX;
    }
    if (g_probe.used == g_probe.timestamps.size()) {
        ComPtr<ID3D11Device> dev;
        g_probe.ctx->GetDevice(&dev);
        const D3D11_QUERY_DESC desc{D3D11_QUERY_TIMESTAMP, 0};
        ComPtr<ID3D11Query> query;
        if (FAILED(dev->CreateQuery(&desc, &query))) {
            g_probe.incomplete = true;
            return UINT32_MAX;
        }
        g_probe.timestamps.push_back(std::move(query));
    }
    const uint32_t i = g_probe.used++;
    g_probe.ctx->End(g_probe.timestamps[i].Get());
    return i;
}

int BeginSpan(ProbeKind kind, int group, const char* name = nullptr) {
    const uint32_t start = Stamp();
    if (start == UINT32_MAX) return -1;
    auto& s = g_probe.spans.emplace_back();
    s.start = start;
    s.group = group;
    s.kind = kind;
    if (name) snprintf(s.name, sizeof(s.name), "%s", name);
    return static_cast<int>(g_probe.spans.size() - 1);
}

void ResolveProbe() {
    constexpr UINT kNoFlush = D3D11_ASYNC_GETDATA_DONOTFLUSH;
    D3D11_QUERY_DATA_TIMESTAMP_DISJOINT data{};
    const HRESULT hr = g_probe.ctx->GetData(g_probe.disjoint.Get(), &data, sizeof(data), kNoFlush);
    if (hr == S_FALSE) return;
    if (hr != S_OK || data.Disjoint || !data.Frequency) {
        Log("Lights probe: GPU timestamps unavailable (hr=0x%08x, disjoint=%d)", (unsigned)hr, (int)data.Disjoint);
        g_probe.pending = false;
        return;
    }
    std::vector<uint64_t> ts(g_probe.used);
    for (uint32_t i = 0; i < g_probe.used; ++i) {
        const HRESULT r = g_probe.ctx->GetData(g_probe.timestamps[i].Get(), &ts[i], sizeof(ts[i]), kNoFlush);
        if (r == S_FALSE) return;
        if (r != S_OK) {
            Log("Lights probe: GPU timestamp read failed (hr=0x%08x)", (unsigned)r);
            g_probe.pending = false;
            return;
        }
    }
    struct Total {
        unsigned count = 0;
        double ms = 0;
    };
    Total eyes[4][6] = {};
    std::map<std::pair<int, std::string>, Total> tasks;
    const double toMs = 1000.0 / static_cast<double>(data.Frequency);
    for (const auto& s : g_probe.spans) {
        if (s.end >= ts.size() || ts[s.end] < ts[s.start]) continue;
        const double ms = (ts[s.end] - ts[s.start]) * toMs;
        int bucket = static_cast<int>(s.kind) + 1;
        if (s.kind == ProbeKind::Task) {
            auto& t = tasks[{s.group, s.name}];
            ++t.count;
            t.ms += ms;
            bucket = !strcmp(s.name, "CSSAORender") ? 0 : !strcmp(s.name, "CPhase2Render") ? 1 : -1;
        }
        if (bucket >= 0 && s.group >= 0 && s.group < 4) {
            auto& t = eyes[s.group][bucket];
            ++t.count;
            t.ms += ms;
        }
    }
    Log("Lights probe (1 frame, cockpit_light_fix=%d, spec=%s, diffuse=%s, ts=%u%s):", (int)g_probe.cockpit,
        g_probe.spec ? "ON" : "OFF", g_probe.diffuseBypassed ? "BYPASSED" : "NORMAL", g_probe.used,
        g_probe.incomplete ? ", incomplete" : "");
    constexpr const char* kEyes[] = {"OuterL", "OuterR", "FocusL", "FocusR"};
    for (int i = 0; i < 4; ++i) {
        const auto& e = eyes[i];
        Log("  %s: SSAO %.3f ms | Phase2 %.3f ms -> main %u (%.3f ms), shadowed %u (%.3f ms), "
            "unshadowed %u (%.3f ms), other %u (%.3f ms)",
            kEyes[i], e[0].ms, e[1].ms, e[2].count, e[2].ms, e[3].count, e[3].ms, e[4].count, e[4].ms, e[5].count, e[5].ms);
    }
    std::vector<decltype(tasks)::const_iterator> sorted;
    for (auto it = tasks.cbegin(); it != tasks.cend(); ++it)
        if (it->second.ms >= 0.03) sorted.push_back(it);
    std::stable_sort(sorted.begin(), sorted.end(), [](auto a, auto b) { return a->second.ms > b->second.ms; });
    Log("Lights probe tasks (GPU time >= 0.03 ms):");
    for (auto it : sorted)
        Log("  [g%d] %-38s x%u  %.3f ms", it->first.first, it->first.second.c_str(), it->second.count, it->second.ms);
    g_probe.pending = false;
}

void UpdateActive() {
    const bool on = Cfg().cockpitLightFix || g_specOn || g_diffuseProbe;
    g_enabled.store(on, std::memory_order_relaxed);
    g_active.store((on || Probing()) && g_inPhase2, std::memory_order_relaxed);
}

// Builds a DXBC-patched twin PS:
// - withCockpit: fades o0.xyz & o1.xyz inside cockpit (1.5..2.1 m), preserving overhead lamps (worldDeltaY >= 2.5 m).
// - withSpec: applies soft-knee compression to o1.xyz (specular) only: o1' = (o1 * 0.40) / (1.0 + o1 * 0.60),
//   taming harsh blinding headlight reflections on cars ahead and asphalt while keeping diffuse (o0.xyz) at 100%.
ID3D11PixelShader* BuildTwin(ID3D11Device* dev, LightPs& info, int idx) {
    bool withCockpit = (idx & 1) != 0;
    const bool withSpec = (idx & 2) != 0;
    const bool withDiffuseProbe = (idx & 4) != 0;
    if (withCockpit && (!info.hasLightPosReg || info.shadowed)) withCockpit = false;
    ComPtr<ID3D11PixelShader>& slot = info.twin[idx];
    bool& failed = info.twinFailed[idx];
    if (slot) return slot.Get();
    if (failed || info.bytes.empty()) return nullptr;

    std::vector<dxbc::Chunk> chunks;
    if (!dxbc::Parse(info.bytes.data(), info.bytes.size(), chunks, nullptr)) {
        failed = true;
        return nullptr;
    }
    dxbc::Chunk* shex = dxbc::Find(chunks, dxbc::FourCC('S', 'H', 'E', 'X'));
    if (!shex) shex = dxbc::Find(chunks, dxbc::FourCC('S', 'H', 'D', 'R'));
    if (!shex || shex->data.size() < 8 || (shex->data.size() & 3)) {
        failed = true;
        return nullptr;
    }
    using namespace dxbc::tokens;
    const size_t nTok = shex->data.size() / 4;
    std::vector<uint32_t> in(nTok);
    memcpy(in.data(), shex->data.data(), shex->data.size());

    uint32_t tempCount = 0;
    size_t dclTempsAt = 0;
    bool hasCb12 = false, hasDiffuse = false;
    for (size_t i = 2; i < nTok;) {
        const uint32_t len = InstrLength(in.data() + i, nTok - i);
        if (!len || i + len > nTok) {
            failed = true;
            return nullptr;
        }
        const uint32_t op = Opcode(in[i]);
        if (op == kOpDclTemps && len >= 2) {
            tempCount = in[i + 1];
            dclTempsAt = i;
        } else if (op == kOpDclConstantBuffer && len >= 4 && in[i + 2] == 12u && in[i + 3] >= 7u) {
            hasCb12 = true;
        } else if (op == kOpDclOutput && len == 3 && in[i + 2] == 0 &&
                   (in[i + 1] & ~0x80u) == Dst(2u, 7u)) {
            hasDiffuse = true;
        } else if (!IsDeclaration(op)) {
            break;
        }
        i += len;
    }
    if (withCockpit && !hasCb12) withCockpit = false;
    if ((!withCockpit && !withSpec && !withDiffuseProbe) || (withDiffuseProbe && !hasDiffuse)) {
        failed = true;
        return nullptr;
    }
    const uint32_t extraTemps = withSpec ? 2u : withCockpit ? 1u : 0u;
    if (extraTemps && (!dclTempsAt || tempCount + extraTemps > 32u)) {
        failed = true;
        return nullptr;
    }
    const uint32_t rT = tempCount;
    const uint32_t rK = tempCount + 1u;
    const auto fbits = [](float f) {
        uint32_t u = 0;
        memcpy(&u, &f, 4);
        return u;
    };
    constexpr uint32_t kSat = 1u << 13;
    constexpr uint32_t kOpMax = 0x34u;
    constexpr uint32_t kOpRet = 0x3Eu, kOpRetC = 0x3Fu, kOpLabel = 0x2Cu;

    auto emitSpecRollOff = [&](std::vector<uint32_t>& out, uint32_t origOp, uint32_t dTok, uint32_t dIdx) {
        // rK.xyz holds the raw (or cockpit-faded) specular output.
        // max rK.xyz, rK.xyz, l(0, 0, 0, 0)
        out.push_back(kOpMax | (10u << 24));
        out.push_back(Dst(kOperandTemp, 0x7u));
        out.push_back(rK);
        out.push_back(Src(kOperandTemp, Swz(0, 1, 2, 3)));
        out.push_back(rK);
        out.push_back(kSrcImm4);
        out.push_back(0u);
        out.push_back(0u);
        out.push_back(0u);
        out.push_back(0u);

        // mul rK.xyz, rK.xyz, l(0.40, 0.40, 0.40, 0)
        out.push_back(kOpMul | (10u << 24));
        out.push_back(Dst(kOperandTemp, 0x7u));
        out.push_back(rK);
        out.push_back(Src(kOperandTemp, Swz(0, 1, 2, 3)));
        out.push_back(rK);
        out.push_back(kSrcImm4);
        out.push_back(fbits(0.40f));
        out.push_back(fbits(0.40f));
        out.push_back(fbits(0.40f));
        out.push_back(0u);

        // mad rT.yzw, rK.xyz, l(0, 1.50, 1.50, 1.50), l(0, 1.0, 1.0, 1.0)
        // Note: rT.x holds cockpit fade; rT.yzw is free! Write to rT.yzw using rK.xxyz swizzle.
        out.push_back(kOpMad | (15u << 24));
        out.push_back(Dst(kOperandTemp, 0xEu));  // yzw
        out.push_back(rT);
        out.push_back(Src(kOperandTemp, Swz(0, 0, 1, 2)));
        out.push_back(rK);
        out.push_back(kSrcImm4);
        out.push_back(0u);
        out.push_back(fbits(1.50f));
        out.push_back(fbits(1.50f));
        out.push_back(fbits(1.50f));
        out.push_back(kSrcImm4);
        out.push_back(0u);
        out.push_back(kFloatOne);
        out.push_back(kFloatOne);
        out.push_back(kFloatOne);

        // div[_sat] o1.xyz, rK.xyz, rT.yzwx
        out.push_back(kOpDiv | (origOp & kSat) | (7u << 24));
        out.push_back(dTok);
        out.push_back(dIdx);
        out.push_back(Src(kOperandTemp, Swz(0, 1, 2, 3)));
        out.push_back(rK);
        out.push_back(Src(kOperandTemp, Swz(1, 2, 3, 0)));
        out.push_back(rT);
    };

    std::vector<uint32_t> out;
    out.reserve(nTok + 128);
    out.push_back(in[0]);
    out.push_back(0);
    bool initEmitted = false;
    bool depthCaptured = false;
    int outputsScaled = 0;
    int specPatched = 0;
    int diffusePatched = 0;

    for (size_t i = 2; i < nTok;) {
        const uint32_t len = InstrLength(in.data() + i, nTok - i);
        if (!len || i + len > nTok) {
            failed = true;
            return nullptr;
        }
        const uint32_t op = Opcode(in[i]);
        if (i == dclTempsAt) {
            out.push_back(in[i]);
            out.push_back(tempCount + extraTemps);
            i += len;
            continue;
        }
        if (withCockpit && !initEmitted && !IsDeclaration(op)) {
            initEmitted = true;
            out.push_back(kOpMov | (5u << 24));
            out.push_back(Dst(kOperandTemp, 1u));
            out.push_back(rT);
            out.push_back(kSrcImm1);
            out.push_back(kFloatOne);
        }
        if (withDiffuseProbe) {
            if (op == kOpRetC || op == kOpLabel || op == kOpInterfaceCall) {
                failed = true;
                return nullptr;
            }
            if (op == kOpRet) {
                // MRT0 RGB only; a clear before returning preserves MRT0 alpha and all other targets.
                out.insert(out.end(), {kOpMov | (5u << 24), Dst(2u, 7u), 0u, kSrcImm1, 0u});
                ++diffusePatched;
            }
        }

        // Intercept writes to o0.xyz (diffuse) and o1.xyz (specular).
        if (!IsDeclaration(op) && len >= 3) {
            const uint32_t dTok = in[i + 1], dIdx = in[i + 2];
            const uint32_t dType = (dTok >> 12) & 0xFF;
            const uint32_t dMask = (dTok >> 4) & 0xF;
            const bool isO0 = (dType == 2u && dIdx == 0u && dMask == 0x7u);
            const bool isO1 = (dType == 2u && dIdx == 1u && dMask == 0x7u);

            if (op == kOpMov && len == 5 && (isO0 || isO1)) {
                const uint32_t sTok = in[i + 3], sIdx = in[i + 4];
                const uint32_t sType = (sTok >> 12) & 0xFF;
                if (sType == kOperandTemp && !(sTok & 0x80000000u)) {
                    if (isO0 && withCockpit) {
                        out.push_back(kOpMul | (in[i] & kSat) | (7u << 24));
                        out.push_back(dTok);
                        out.push_back(dIdx);
                        out.push_back(sTok);
                        out.push_back(sIdx);
                        out.push_back(Src(kOperandTemp, Swz(0, 0, 0, 0)));
                        out.push_back(rT);
                        ++outputsScaled;
                        i += len;
                        continue;
                    }
                    if (isO1) {
                        if (withSpec) {
                            if (withCockpit) {
                                out.push_back(kOpMul | (7u << 24));
                                out.push_back(Dst(kOperandTemp, 0x7u));
                                out.push_back(rK);
                                out.push_back(sTok);
                                out.push_back(sIdx);
                                out.push_back(Src(kOperandTemp, Swz(0, 0, 0, 0)));
                                out.push_back(rT);
                                ++outputsScaled;
                            } else {
                                out.push_back(kOpMov | (5u << 24));
                                out.push_back(Dst(kOperandTemp, 0x7u));
                                out.push_back(rK);
                                out.push_back(sTok);
                                out.push_back(sIdx);
                            }
                            emitSpecRollOff(out, in[i], dTok, dIdx);
                            ++specPatched;
                            i += len;
                            continue;
                        } else if (withCockpit) {
                            out.push_back(kOpMul | (in[i] & kSat) | (7u << 24));
                            out.push_back(dTok);
                            out.push_back(dIdx);
                            out.push_back(sTok);
                            out.push_back(sIdx);
                            out.push_back(Src(kOperandTemp, Swz(0, 0, 0, 0)));
                            out.push_back(rT);
                            ++outputsScaled;
                            i += len;
                            continue;
                        }
                    }
                }
            } else if (isO1 && withSpec && !(dTok & 0x80000000u)) {
                // Any other instruction writing directly to o1.xyz (e.g. mul/mad/add): redirect to rK.xyz then roll off.
                out.push_back(in[i] & ~kSat);
                out.push_back(Dst(kOperandTemp, 0x7u));
                out.push_back(rK);
                out.insert(out.end(), in.begin() + (ptrdiff_t)(i + 3), in.begin() + (ptrdiff_t)(i + len));
                if (withCockpit) {
                    out.push_back(kOpMul | (7u << 24));
                    out.push_back(Dst(kOperandTemp, 0x7u));
                    out.push_back(rK);
                    out.push_back(Src(kOperandTemp, Swz(0, 1, 2, 3)));
                    out.push_back(rK);
                    out.push_back(Src(kOperandTemp, Swz(0, 0, 0, 0)));
                    out.push_back(rT);
                    ++outputsScaled;
                }
                emitSpecRollOff(out, in[i], dTok, dIdx);
                ++specPatched;
                i += len;
                continue;
            }
        }

        out.insert(out.end(), in.begin() + (ptrdiff_t)i, in.begin() + (ptrdiff_t)(i + len));

        if (withCockpit && !depthCaptured && op == kOpDiv && len == 7) {
            const uint32_t dTok = in[i + 1], dIdx = in[i + 2];
            const uint32_t s1Tok = in[i + 5], s1Idx = in[i + 6];
            const uint32_t dType = (dTok >> 12) & 0xFF;
            const uint32_t dMask = (dTok >> 4) & 0xF;
            const uint32_t s1Type = (s1Tok >> 12) & 0xFF;
            const uint32_t s1Comp = (s1Tok >> 4) & 0x3;
            if (dType == kOperandTemp && s1Type == kOperandInput && s1Idx == 2u && s1Comp == 3u &&
                (dMask == 1u || dMask == 2u || dMask == 4u || dMask == 8u)) {
                const uint32_t comp = dMask == 1u ? 0u : dMask == 2u ? 1u : dMask == 4u ? 2u : 3u;
                out.push_back(kOpMul | (7u << 24));
                out.push_back(Dst(kOperandTemp, 1u));
                out.push_back(rT);
                out.push_back(Select1(kOperandTemp, comp));
                out.push_back(dIdx);
                out.push_back(Select1(kOperandInput, 2u));
                out.push_back(2u);

                constexpr uint32_t kSrcCbY = 2u | (2u << 2) | (1u << 4) | (8u << 12) | (2u << 20);
                constexpr uint32_t kSrcCbZ = 2u | (2u << 2) | (2u << 4) | (8u << 12) | (2u << 20);
                out.push_back(kOpMad | kSat | (10u << 24));
                out.push_back(Dst(kOperandTemp, 1u));
                out.push_back(rT);
                out.push_back(Select1(kOperandTemp, 0u) | 0x80000000u);
                out.push_back(0x81u);
                out.push_back(rT);
                out.push_back(kSrcImm1);
                out.push_back(fbits(1.0f / 0.6f));
                out.push_back(kSrcImm1);
                out.push_back(fbits(-1.5f / 0.6f));

                out.push_back(kOpMul | (9u << 24));
                out.push_back(Dst(kOperandTemp, 2u));
                out.push_back(rT);
                out.push_back(kSrcCbX);
                out.push_back(info.lightPosSlot);
                out.push_back(info.lightPosReg);
                out.push_back(kSrcCbY);
                out.push_back(12u);
                out.push_back(4u);

                out.push_back(kOpMad | (11u << 24));
                out.push_back(Dst(kOperandTemp, 2u));
                out.push_back(rT);
                out.push_back(kSrcCbY);
                out.push_back(info.lightPosSlot);
                out.push_back(info.lightPosReg);
                out.push_back(kSrcCbY);
                out.push_back(12u);
                out.push_back(5u);
                out.push_back(Select1(kOperandTemp, 1u));
                out.push_back(rT);

                out.push_back(kOpMad | (11u << 24));
                out.push_back(Dst(kOperandTemp, 2u));
                out.push_back(rT);
                out.push_back(kSrcCbZ);
                out.push_back(info.lightPosSlot);
                out.push_back(info.lightPosReg);
                out.push_back(kSrcCbY);
                out.push_back(12u);
                out.push_back(6u);
                out.push_back(Select1(kOperandTemp, 1u));
                out.push_back(rT);

                out.push_back(kOpMad | kSat | (9u << 24));
                out.push_back(Dst(kOperandTemp, 2u));
                out.push_back(rT);
                out.push_back(Select1(kOperandTemp, 1u));
                out.push_back(rT);
                out.push_back(kSrcImm1);
                out.push_back(kFloatOne);
                out.push_back(kSrcImm1);
                out.push_back(fbits(-1.5f));

                out.push_back(kOpMax | (7u << 24));
                out.push_back(Dst(kOperandTemp, 1u));
                out.push_back(rT);
                out.push_back(Select1(kOperandTemp, 0u));
                out.push_back(rT);
                out.push_back(Select1(kOperandTemp, 1u));
                out.push_back(rT);
                depthCaptured = true;
            }
        }
        i += len;
    }

    if ((withDiffuseProbe && !diffusePatched) ||
        (withCockpit && (!depthCaptured || outputsScaled == 0) && (!withSpec || !specPatched) && !diffusePatched)) {
        failed = true;
        return nullptr;
    }
    if (!outputsScaled && !specPatched && !diffusePatched) {
        failed = true;
        return nullptr;
    }
    out[1] = (uint32_t)out.size();
    shex->data.resize(out.size() * 4);
    memcpy(shex->data.data(), out.data(), shex->data.size());

    std::vector<uint8_t> patched = dxbc::Build(chunks);
    if (FAILED(dev->CreatePixelShader(patched.data(), patched.size(), nullptr, &slot))) {
        Log("Lights: WARNING: CreatePixelShader failed for %s (shadowed=%d, cockpit=%d, spec=%d)",
            info.sum, (int)info.shadowed, (int)withCockpit, (int)withSpec);
        failed = true;
        return nullptr;
    }
    Log("Lights: created twin PS %s (shadowed=%d, cockpit=%d, spec=%d, o1Patched=%d, diffuseProbe=%d)",
        info.sum, (int)info.shadowed, (int)withCockpit, (int)withSpec, specPatched, diffusePatched);
    return slot.Get();
}

}  // namespace

void OnPixelShaderMade(ID3D11PixelShader* ps, const void* code, size_t len) {
    if (!ps || !code || len < 32) return;
    {
        std::lock_guard lock(g_m);
        g_ps.erase(ps);
    }
    const auto* p = static_cast<const char*>(code);
    bool maybeLight = false;
    for (size_t i = 0; i + 12 <= len; ++i) {
        if (memcmp(p + i, "lightViewPos", 12) == 0 || memcmp(p + i, "cShadowMatri", 12) == 0 ||
            memcmp(p + i, "cShadowTrans", 12) == 0) {
            maybeLight = true;
            break;
        }
    }
    if (!maybeLight) return;

    std::vector<dxbc::ConstantRead> reads;
    if (!dxbc::ReadConstants(code, len, reads)) return;

    bool hasLightViewPos = false;
    bool hasLightColour = false;
    bool readsShadowMat = false;
    bool hasMainShadow = false;
    uint32_t lightPosSlot = 0;
    uint32_t lightPosAt = 0;
    for (const dxbc::ConstantRead& r : reads) {
        if (r.name == "lightViewPos" && !hasLightViewPos) {
            hasLightViewPos = true;
            lightPosSlot = r.slot;
            lightPosAt = r.at;
        }
        if (r.name == "lightColour") hasLightColour = true;
        if (r.name == "cShadowMatrix" || r.name == "cShadowMatrices") readsShadowMat = true;
        if (r.name == "cShadowMatrices" || r.name == "cShadowTransitions") hasMainShadow = true;
    }
    const bool local = hasLightViewPos && hasLightColour;
    if (!local && !hasMainShadow) return;

    uint32_t s[4];
    memcpy(s, static_cast<const uint8_t*>(code) + 4, sizeof(s));

    auto info = std::make_shared<LightPs>();
    info->mainLight = !local;
    info->shadowed = readsShadowMat;
    snprintf(info->sum, sizeof(info->sum), "%08x-%08x-%08x-%08x", s[0], s[1], s[2], s[3]);
    if (local) info->bytes.assign(static_cast<const uint8_t*>(code), static_cast<const uint8_t*>(code) + len);
    if (local && (lightPosAt & 15u) == 0) {
        info->lightPosSlot = lightPosSlot;
        info->lightPosReg = lightPosAt / 16u;
        info->hasLightPosReg = true;
    }
    std::lock_guard lock(g_m);
    g_ps[ps] = std::move(info);
}

void SetSpecular(bool on) {
    g_specOn = on;
    UpdateActive();
}

void SetDiffuseProbe(bool on) {
    if (on == g_diffuseProbe) return;
    g_diffuseProbe = on;
    g_loggedDiffuse = false;
    UpdateActive();
    Log("Glare probe: local deferred diffuse %s", on ? "BYPASSED" : "NORMAL");
}

bool Probing() { return g_recording.load(std::memory_order_relaxed); }

void RequestProbe(ID3D11DeviceContext* imm) {
    if (!imm || imm->GetType() != D3D11_DEVICE_CONTEXT_IMMEDIATE || Probing() || g_probe.pending) return;
    if (imm != g_probe.ctx) g_probe = Probe{};
    g_probe.ctx = imm;
    if (!g_probe.disjoint) {
        ComPtr<ID3D11Device> dev;
        imm->GetDevice(&dev);
        const D3D11_QUERY_DESC desc{D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
        if (FAILED(dev->CreateQuery(&desc, &g_probe.disjoint))) {
            Log("Lights probe: could not create GPU timestamp queries");
            return;
        }
    }
    g_probe.used = 0;
    g_probe.spans.clear();
    g_probe.incomplete = false;
    g_probe.cockpit = Cfg().cockpitLightFix;
    g_probe.spec = g_specOn;
    g_probe.diffuseBypassed = g_diffuseProbe;
    imm->Begin(g_probe.disjoint.Get());
    g_recording.store(true, std::memory_order_relaxed);
}

int BeginTask(const char* name, int group) {
    return Probing() ? BeginSpan(ProbeKind::Task, group, name) : -1;
}

void EndTask(int span) {
    if (span >= 0 && Probing()) g_probe.spans[span].end = Stamp();
}

void OnFrameStart(ID3D11DeviceContext* imm) {
    if (g_probe.ctx && imm != g_probe.ctx) {
        g_recording.store(false, std::memory_order_relaxed);
        g_probe = Probe{};
    }
    if (Probing()) {
        g_recording.store(false, std::memory_order_relaxed);
        imm->End(g_probe.disjoint.Get());
        g_probe.pending = true;
    }
    if (g_probe.pending) ResolveProbe();

    const bool f8 = (GetAsyncKeyState(VK_F8) & 0x8000) && (GetAsyncKeyState(VK_RCONTROL) & 0x8000);
    if (f8 && !g_f8WasDown) {
        SetSpecular(!g_specOn);
        const bool on = g_specOn;
        std::thread([on] {
            if (on) {
                Beep(1000, 80);
            } else {
                Beep(650, 70);
                Sleep(60);
                Beep(650, 70);
            }
        }).detach();
        Log("Lights: headlight specular soft-knee -> %s", on ? "ON" : "OFF");
    }
    g_f8WasDown = f8;
    const bool f9 = (GetAsyncKeyState(VK_F9) & 0x8000) && (GetAsyncKeyState(VK_RCONTROL) & 0x8000);
    if (f9 && !g_f9WasDown) SetDiffuseProbe(!g_diffuseProbe);
    g_f9WasDown = f9;
    const bool f7 = (GetAsyncKeyState(VK_F7) & 0x8000) && (GetAsyncKeyState(VK_RCONTROL) & 0x8000);
    if (f7 && !g_f7WasDown && !(GetAsyncKeyState(VK_SHIFT) & 0x8000)) {
        RequestProbe(imm);
        if (Probing()) std::thread([] { Beep(1400, 60); }).detach();
    }
    g_f7WasDown = f7;
    UpdateActive();
}

bool Enabled() { return g_enabled.load(std::memory_order_relaxed); }

void BeginPhase2(int group) {
    g_phase2Tid.store(GetCurrentThreadId(), std::memory_order_relaxed);
    g_probeGroup = group;
    g_inPhase2 = true;
    UpdateActive();
}

void EndPhase2() {
    g_inPhase2 = false;
    g_probeGroup = -1;
    g_drawSpan = -1;
    g_phase2Tid.store(0, std::memory_order_relaxed);
    UpdateActive();
}

void BeforeDraw(ID3D11DeviceContext* c) {
    if (GetCurrentThreadId() != g_phase2Tid.load(std::memory_order_relaxed) || !g_inPhase2) return;
    const bool wantCockpit = Cfg().cockpitLightFix;
    const bool wantSpec = g_specOn;
    const bool probing = Probing() && c == g_probe.ctx && g_probeGroup >= 0;
    if (!probing && !wantCockpit && !wantSpec && !g_diffuseProbe) return;

    ComPtr<ID3D11PixelShader> ps;
    c->PSGetShader(&ps, nullptr, nullptr);

    std::shared_ptr<LightPs> info;
    if (ps) {
        std::lock_guard lock(g_m);
        auto it = g_ps.find(ps.Get());
        if (it != g_ps.end()) info = it->second;
    }
    if (probing) {
        const ProbeKind kind = !info       ? ProbeKind::Other
                               : info->mainLight ? ProbeKind::MainLight
                               : info->shadowed  ? ProbeKind::Shadowed
                                                  : ProbeKind::Unshadowed;
        g_drawSpan = BeginSpan(kind, g_probeGroup);
    }
    if (!info || info->mainLight) return;
    const bool effCockpit = wantCockpit && !info->shadowed && info->hasLightPosReg;
    const int normal = (wantSpec ? 2 : 0) | (effCockpit ? 1 : 0);
    const auto findTwin = [&](int idx) -> ID3D11PixelShader* {
        if (!idx || info->twinFailed[idx]) return nullptr;
        if (info->twin[idx]) return info->twin[idx].Get();
        ComPtr<ID3D11Device> dev;
        c->GetDevice(&dev);
        return dev ? BuildTwin(dev.Get(), *info, idx) : nullptr;
    };
    ID3D11PixelShader* twin = g_diffuseProbe ? findTwin(normal | 4) : nullptr;
    if (twin && !g_loggedDiffuse) {
        g_loggedDiffuse = true;
        Log("Glare probe: zeroed local deferred diffuse RGB on PS %s (shadowed=%d)", info->sum, (int)info->shadowed);
    }
    if (!twin) twin = findTwin(normal);
    if (twin) {
        if (wantSpec && !g_loggedSpec) {
            g_loggedSpec = true;
            Log("Lights: headlight specular soft-knee active on %s (shadowed=%d)", info->sum, (int)info->shadowed);
        } else if (effCockpit && !wantSpec && !g_loggedCockpit) {
            g_loggedCockpit = true;
            Log("Lights: cockpit_light_fix active on %s", info->sum);
        }
        g_origPs = ps;
        c->PSSetShader(twin, nullptr, 0);
        g_restorePs = true;
    }
}

void AfterDraw(ID3D11DeviceContext* c) {
    if (GetCurrentThreadId() != g_phase2Tid.load(std::memory_order_relaxed)) return;
    if (g_drawSpan >= 0 && c == g_probe.ctx) {
        EndTask(g_drawSpan);
        g_drawSpan = -1;
    }
    if (g_restorePs) {
        g_restorePs = false;
        c->PSSetShader(g_origPs.Get(), nullptr, 0);
        g_origPs.Reset();
    }
}

void Shutdown() {
    g_enabled.store(false, std::memory_order_relaxed);
    g_active.store(false, std::memory_order_relaxed);
    g_phase2Tid.store(0, std::memory_order_relaxed);
    g_inPhase2 = false;
    g_specOn = true;
    g_diffuseProbe = g_f9WasDown = g_loggedDiffuse = false;
    g_f8WasDown = false;
    g_f7WasDown = false;
    g_recording.store(false, std::memory_order_relaxed);
    g_probe = Probe{};
    g_probeGroup = g_drawSpan = -1;
    g_restorePs = false;
    g_origPs.Reset();
    g_loggedCockpit = false;
    g_loggedSpec = false;
    std::lock_guard lock(g_m);
    g_ps.clear();
}

}  // namespace qvfr::lights
