#include "probe.h"

#include <d3d11shader.h>
#include <d3dcompiler.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "deferred.h"

namespace qvfr::lighting::probe {

namespace {

using Microsoft::WRL::ComPtr;

constexpr size_t kMaxShaderCacheBytes = 64u * 1024u * 1024u;
constexpr uint32_t kMaxTimestamps = 4096;
constexpr size_t kMaxPostDraws = 512;
constexpr size_t kMaxCubeShaders = 16;
constexpr UINT kMaxSrvs = 12;
constexpr UINT kMaxRtvs = 4;

struct ShaderEntry {
    char sum[40] = "";
    std::vector<uint8_t> bytes;
};

std::mutex g_shaderMutex;
std::unordered_map<ID3D11PixelShader*, std::shared_ptr<const ShaderEntry>> g_shaders;
size_t g_shaderBytes = 0;

struct TaskSpan {
    uint32_t start = UINT32_MAX;
    uint32_t end = UINT32_MAX;
    int group = -1;
    char name[48] = "";
    bool isPhase2 = false;
    bool isSsao = false;
    bool isEnvOrP3 = false;
    bool isPost = false;
    uint32_t draws = 0;
};

struct Phase2Draw {
    uint32_t start = UINT32_MAX;
    uint32_t end = UINT32_MAX;
    int group = -1;
    deferred::ShaderRole role = deferred::ShaderRole::None;
    ID3D11PixelShader* ps = nullptr;
};

struct RtvInfo {
    bool bound = false;
    DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
    UINT w = 0, h = 0, slices = 0;
};

struct SrvInfo {
    bool bound = false;
    D3D11_SRV_DIMENSION dim = D3D11_SRV_DIMENSION_UNKNOWN;
    DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
    UINT w = 0, h = 0, arraySize = 0;
};

struct PostDraw {
    uint32_t start = UINT32_MAX;
    uint32_t end = UINT32_MAX;
    int group = -1;
    char task[48] = "";
    bool isSsao = false;
    bool isIndexed = false;
    uint32_t count = 0;
    ID3D11PixelShader* ps = nullptr;
    RtvInfo rtv[kMaxRtvs];
    BOOL blendEnable = FALSE;
    D3D11_BLEND srcBlend = D3D11_BLEND_ONE;
    D3D11_BLEND dstBlend = D3D11_BLEND_ZERO;
    SrvInfo srv[kMaxSrvs];
};

struct Capture {
    ID3D11DeviceContext* ctx = nullptr;
    ComPtr<ID3D11Query> disjoint;
    std::vector<ComPtr<ID3D11Query>> timestamps;
    uint32_t used = 0;
    bool incomplete = false;
    bool pending = false;
    fs::path outDir;

    int activeGroup = -1;
    bool afterPhase3[4] = {};
    std::vector<int> taskStack;

    std::vector<TaskSpan> tasks;
    std::vector<Phase2Draw> phase2Draws;
    std::vector<PostDraw> postDraws;
    std::unordered_map<ID3D11PixelShader*, std::shared_ptr<const ShaderEntry>> hitPhase2Ps;
    std::unordered_map<ID3D11PixelShader*, std::shared_ptr<const ShaderEntry>> hitSsaoPs;
    std::unordered_map<ID3D11PixelShader*, std::shared_ptr<const ShaderEntry>> hitPostPs;
    std::unordered_set<ID3D11PixelShader*> sampledEnvPs;
    std::unordered_set<ID3D11PixelShader*> sampledP3Ps;

    int openPhase2Idx = -1;
    int openPostIdx = -1;
};

Capture g_cap;
std::atomic<bool> g_recording{false};
std::atomic<bool> g_pending{false};

const char* GroupName(int g) {
    switch (g) {
        case 0: return "OuterL";
        case 1: return "OuterR";
        case 2: return "FocusL";
        case 3: return "FocusR";
        default: return "Shared";
    }
}

const char* RoleName(deferred::ShaderRole r) {
    switch (r) {
        case deferred::ShaderRole::MainLight: return "MainLight";
        case deferred::ShaderRole::ShadowedLocal: return "ShadowedLocal";
        case deferred::ShaderRole::UnshadowedLocal: return "UnshadowedLocal";
        default: return "AmbientOrOther";
    }
}

const char* DimName(D3D11_SRV_DIMENSION d) {
    switch (d) {
        case D3D11_SRV_DIMENSION_TEXTURE1D: return "1D";
        case D3D11_SRV_DIMENSION_TEXTURE2D: return "2D";
        case D3D11_SRV_DIMENSION_TEXTURE2DARRAY: return "2DArray";
        case D3D11_SRV_DIMENSION_TEXTURE2DMS: return "2DMS";
        case D3D11_SRV_DIMENSION_TEXTURE2DMSARRAY: return "2DMSArray";
        case D3D11_SRV_DIMENSION_TEXTURE3D: return "3D";
        case D3D11_SRV_DIMENSION_TEXTURECUBE: return "Cube";
        case D3D11_SRV_DIMENSION_TEXTURECUBEARRAY: return "CubeArray";
        case D3D11_SRV_DIMENSION_BUFFER: return "Buf";
        default: return "?";
    }
}

bool StartsWith(const char* s, const char* prefix) {
    return s && strncmp(s, prefix, strlen(prefix)) == 0;
}

bool IsPostProcessTask(const char* name) {
    return strcmp(name, "CHDRProcessing") == 0 || strcmp(name, "CPostForwardBlurRender") == 0 ||
           strcmp(name, "CCaptureBonnetReflection") == 0 || strcmp(name, "CAAProcessing") == 0 ||
           strcmp(name, "CRenderDistortions") == 0 || strcmp(name, "CRenderDOF") == 0 ||
           strcmp(name, "CRenderFullScreenBlur") == 0 || strcmp(name, "CPostProcessingFilter") == 0 ||
           strcmp(name, "CEndEye") == 0 || StartsWith(name, "CToneMap") || StartsWith(name, "CBloom");
}

std::shared_ptr<const ShaderEntry> LookupShader(ID3D11PixelShader* ps) {
    if (!ps) return nullptr;
    std::lock_guard lock(g_shaderMutex);
    const auto it = g_shaders.find(ps);
    return it == g_shaders.end() ? nullptr : it->second;
}

uint32_t Stamp() {
    if (g_cap.used >= kMaxTimestamps || !g_cap.ctx) {
        g_cap.incomplete = true;
        return UINT32_MAX;
    }
    if (g_cap.used == g_cap.timestamps.size()) {
        ComPtr<ID3D11Device> dev;
        g_cap.ctx->GetDevice(&dev);
        const D3D11_QUERY_DESC desc{D3D11_QUERY_TIMESTAMP, 0};
        ComPtr<ID3D11Query> q;
        if (!dev || FAILED(dev->CreateQuery(&desc, &q))) {
            g_cap.incomplete = true;
            return UINT32_MAX;
        }
        g_cap.timestamps.push_back(std::move(q));
    }
    const uint32_t i = g_cap.used++;
    g_cap.ctx->End(g_cap.timestamps[i].Get());
    return i;
}

void FillRtvInfo(ID3D11RenderTargetView* rtv, RtvInfo& out) {
    if (!rtv) return;
    D3D11_RENDER_TARGET_VIEW_DESC rd{};
    rtv->GetDesc(&rd);
    out.bound = true;
    out.fmt = rd.Format;
    ComPtr<ID3D11Resource> res;
    rtv->GetResource(&res);
    ComPtr<ID3D11Texture2D> tex;
    if (res && SUCCEEDED(res.As(&tex))) {
        D3D11_TEXTURE2D_DESC td{};
        tex->GetDesc(&td);
        out.w = td.Width;
        out.h = td.Height;
        out.slices = td.ArraySize;
    }
}

void FillSrvInfo(ID3D11ShaderResourceView* srv, SrvInfo& out) {
    if (!srv) return;
    D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
    srv->GetDesc(&sd);
    out.bound = true;
    out.dim = sd.ViewDimension;
    out.fmt = sd.Format;
    ComPtr<ID3D11Resource> res;
    srv->GetResource(&res);
    ComPtr<ID3D11Texture2D> tex;
    if (res && SUCCEEDED(res.As(&tex))) {
        D3D11_TEXTURE2D_DESC td{};
        tex->GetDesc(&td);
        out.w = td.Width;
        out.h = td.Height;
        out.arraySize = td.ArraySize;
    }
}

struct ReflectSummary {
    std::map<UINT, std::string> texNames;
    std::vector<std::string> cbSummaries;
    std::vector<std::pair<UINT, std::string>> cubeSlots;
};

ReflectSummary ReflectShader(const ShaderEntry& se) {
    ReflectSummary out;
    if (se.bytes.size() < 20) return out;
    ComPtr<ID3D11ShaderReflection> ref;
    if (FAILED(D3DReflect(se.bytes.data(), se.bytes.size(), IID_PPV_ARGS(ref.GetAddressOf())))) return out;
    D3D11_SHADER_DESC sd{};
    if (FAILED(ref->GetDesc(&sd))) return out;
    for (UINT i = 0; i < sd.BoundResources; ++i) {
        D3D11_SHADER_INPUT_BIND_DESC b{};
        if (FAILED(ref->GetResourceBindingDesc(i, &b)) || !b.Name) continue;
        if (b.Type == D3D_SIT_TEXTURE) {
            for (UINT j = 0; j < b.BindCount; ++j) out.texNames[b.BindPoint + j] = b.Name;
            if (b.Dimension == D3D_SRV_DIMENSION_TEXTURECUBE || b.Dimension == D3D_SRV_DIMENSION_TEXTURECUBEARRAY) {
                for (UINT j = 0; j < b.BindCount; ++j) out.cubeSlots.emplace_back(b.BindPoint + j, b.Name);
            }
        }
    }
    for (UINT i = 0; i < sd.ConstantBuffers; ++i) {
        ID3D11ShaderReflectionConstantBuffer* cb = ref->GetConstantBufferByIndex(i);
        D3D11_SHADER_BUFFER_DESC bd{};
        if (!cb || FAILED(cb->GetDesc(&bd))) continue;
        std::string line = std::string(bd.Name ? bd.Name : "cb") + " (" + std::to_string(bd.Size) + "B): ";
        const UINT maxVars = (std::min)(bd.Variables, 16u);
        for (UINT v = 0; v < maxVars; ++v) {
            ID3D11ShaderReflectionVariable* var = cb->GetVariableByIndex(v);
            D3D11_SHADER_VARIABLE_DESC vd{};
            if (var && SUCCEEDED(var->GetDesc(&vd)) && vd.Name) {
                if (v > 0) line += ", ";
                line += vd.Name;
            }
        }
        if (bd.Variables > maxVars) line += ", ...";
        out.cbSummaries.push_back(std::move(line));
    }
    return out;
}

bool DumpShaderFiles(const fs::path& dir, const char* category, const ShaderEntry& se) {
    const std::string base = std::string(category) + "_" + se.sum;
    const fs::path dxbcPath = dir / (base + ".dxbc");
    const fs::path asmPath = dir / (base + ".asm");
    bool ok = false;
    if (FILE* f = _wfopen(dxbcPath.c_str(), L"wb")) {
        ok = fwrite(se.bytes.data(), 1, se.bytes.size(), f) == se.bytes.size();
        fclose(f);
    }
    ComPtr<ID3DBlob> asmBlob;
    if (SUCCEEDED(D3DDisassemble(se.bytes.data(), se.bytes.size(), D3D_DISASM_ENABLE_DEFAULT_VALUE_PRINTS, nullptr,
                                 asmBlob.GetAddressOf())) &&
        asmBlob) {
        if (FILE* f = _wfopen(asmPath.c_str(), L"wb")) {
            const char* text = static_cast<const char*>(asmBlob->GetBufferPointer());
            size_t len = asmBlob->GetBufferSize();
            while (len > 0 && text[len - 1] == '\0') --len;
            fwrite(text, 1, len, f);
            fclose(f);
        }
    }
    return ok;
}

std::string FormatMs(bool haveTiming, const std::vector<uint64_t>& ts, double toMs, uint32_t s, uint32_t e) {
    if (!haveTiming || s >= ts.size() || e >= ts.size() || ts[e] < ts[s]) return "N/A";
    char buf[32];
    snprintf(buf, sizeof(buf), "%.3f ms", static_cast<double>(ts[e] - ts[s]) * toMs);
    return buf;
}

void WriteReportAndDumps(bool haveTiming, const std::vector<uint64_t>& ts, double toMs) {
    const fs::path outDir = g_cap.outDir.empty() ? LogDir() / Widen("lighting_probe_" + LocalTimeStamp()) : g_cap.outDir;
    const fs::path shaderDir = outDir / L"shaders";
    std::error_code ec;
    fs::create_directories(shaderDir, ec);

    const fs::path reportPath = outDir / L"report.txt";
    FILE* f = _wfopen(reportPath.c_str(), L"wb");
    if (!f) {
        Log("Lighting probe: WARNING: failed to open %s", Narrow(reportPath.wstring()).c_str());
        return;
    }

    fprintf(f, "ams2-qvfr Lighting & Post-Process Pipeline Probe\n");
    fprintf(f, "GPU timestamps: %s (used=%u%s)\n", haveTiming ? "valid" : "N/A (disjoint or unavailable)",
            g_cap.used, g_cap.incomplete ? ", incomplete" : "");
    fprintf(f, "Tasks recorded: %zu | Phase 2 draws: %zu | Post/SSAO draws: %zu | Env/P3 PS sampled: %zu/%zu\n\n",
            g_cap.tasks.size(), g_cap.phase2Draws.size(), g_cap.postDraws.size(), g_cap.sampledEnvPs.size(),
            g_cap.sampledP3Ps.size());

    // 1. Frame task timeline
    fprintf(f, "=== 1. FRAME TASK TIMELINE ===\n");
    for (size_t i = 0; i < g_cap.tasks.size(); ++i) {
        const TaskSpan& t = g_cap.tasks[i];
        const char* tag = t.isPhase2 ? " [PHASE2]" : t.isSsao ? " [SSAO]" : t.isPost ? " [POST]"
                        : t.isEnvOrP3 ? " [ENV/P3]" : "";
        fprintf(f, "%3zu. [%-6s] %-38s draws=%-4u gpu=%s%s\n", i, GroupName(t.group), t.name, t.draws,
                FormatMs(haveTiming, ts, toMs, t.start, t.end).c_str(), tag);
    }

    // 2. CPhase2Render per-eye breakdown + unique shaders
    fprintf(f, "\n=== 2. CPhase2Render BREAKDOWN ===\n");
    struct RoleTot {
        uint32_t count = 0;
        double ms = 0.0;
    };
    RoleTot perEye[4][4] = {};
    for (const Phase2Draw& d : g_cap.phase2Draws) {
        if (d.group < 0 || d.group >= 4) continue;
        RoleTot& rt = perEye[d.group][static_cast<int>(d.role)];
        ++rt.count;
        if (haveTiming && d.start < ts.size() && d.end < ts.size() && ts[d.end] >= ts[d.start])
            rt.ms += static_cast<double>(ts[d.end] - ts[d.start]) * toMs;
    }
    for (int g = 0; g < 4; ++g) {
        fprintf(f, "  %-6s: Main %u (%.3f ms) | Shadowed %u (%.3f ms) | Unshadowed %u (%.3f ms) | Ambient/Other %u (%.3f ms)\n",
                GroupName(g), perEye[g][1].count, perEye[g][1].ms, perEye[g][2].count, perEye[g][2].ms,
                perEye[g][3].count, perEye[g][3].ms, perEye[g][0].count, perEye[g][0].ms);
    }

    std::set<std::string> dumped;
    size_t dumpedCount = 0;
    fprintf(f, "\nUnique CPhase2Render pixel shaders (%zu):\n", g_cap.hitPhase2Ps.size());
    for (const auto& [ps, se] : g_cap.hitPhase2Ps) {
        const ReflectSummary ref = ReflectShader(*se);
        fprintf(f, "  PS %s  role=%-15s bytes=%zu\n", se->sum, RoleName(deferred::Classify(ps)), se->bytes.size());
        for (const auto& cb : ref.cbSummaries) fprintf(f, "    CB: %s\n", cb.c_str());
        if (!ref.texNames.empty()) {
            fprintf(f, "    Tex:");
            for (const auto& [slot, name] : ref.texNames) fprintf(f, " t%u=%s", slot, name.c_str());
            fprintf(f, "\n");
        }
        if (dumped.insert(std::string("phase2_") + se->sum).second) {
            DumpShaderFiles(shaderDir, "phase2", *se);
            ++dumpedCount;
        }
    }

    // 3. Post-Process / Post-TAA & SSAO draws
    fprintf(f, "\n=== 3. POST-PROCESS / POST-TAA & SSAO DRAWS (%zu) ===\n", g_cap.postDraws.size());
    for (size_t i = 0; i < g_cap.postDraws.size(); ++i) {
        const PostDraw& d = g_cap.postDraws[i];
        const auto se = LookupShader(d.ps);
        const char* sum = se ? se->sum : "unknown";
        fprintf(f, "  #%03zu [%-6s] %-32s %s(%u) gpu=%s PS=%s blend=%d(%d->%d)\n", i, GroupName(d.group), d.task,
                d.isIndexed ? "DrawIdx" : "Draw", d.count, FormatMs(haveTiming, ts, toMs, d.start, d.end).c_str(), sum,
                (int)d.blendEnable, (int)d.srcBlend, (int)d.dstBlend);
        for (UINT r = 0; r < kMaxRtvs; ++r) {
            if (!d.rtv[r].bound) continue;
            fprintf(f, "        RTV%u: %ux%u fmt=%d slices=%u\n", r, d.rtv[r].w, d.rtv[r].h, (int)d.rtv[r].fmt,
                    d.rtv[r].slices);
        }
        ReflectSummary ref;
        if (se) ref = ReflectShader(*se);
        for (UINT s = 0; s < kMaxSrvs; ++s) {
            if (!d.srv[s].bound) continue;
            const auto it = ref.texNames.find(s);
            const char* name = it == ref.texNames.end() ? "?" : it->second.c_str();
            fprintf(f, "        SRV t%-2u %-28s %s %ux%u fmt=%d arr=%u\n", s, name, DimName(d.srv[s].dim), d.srv[s].w,
                    d.srv[s].h, (int)d.srv[s].fmt, d.srv[s].arraySize);
        }
        for (const auto& cb : ref.cbSummaries) fprintf(f, "        CB: %s\n", cb.c_str());
    }

    for (const auto& [ps, se] : g_cap.hitSsaoPs) {
        (void)ps;
        if (dumped.insert(std::string("ssao_") + se->sum).second) {
            DumpShaderFiles(shaderDir, "ssao", *se);
            ++dumpedCount;
        }
    }
    for (const auto& [ps, se] : g_cap.hitPostPs) {
        (void)ps;
        if (dumped.insert(std::string("post_") + se->sum).second) {
            DumpShaderFiles(shaderDir, "post", *se);
            ++dumpedCount;
        }
    }

    // 4. Cubemap / reflection shaders in CFinishDynEnvMapRender & CPhase3Render
    fprintf(f, "\n=== 4. ENVMAP & CPhase3Render CUBEMAP SHADERS ===\n");
    auto inspectPool = [&](const std::unordered_set<ID3D11PixelShader*>& pool, const char* cat) {
        size_t cubeDumped = 0;
        for (ID3D11PixelShader* ps : pool) {
            if (cubeDumped >= kMaxCubeShaders) break;
            const auto se = LookupShader(ps);
            if (!se) continue;
            const ReflectSummary ref = ReflectShader(*se);
            if (ref.cubeSlots.empty()) continue;
            fprintf(f, "  [%s] PS %s  bytes=%zu  cubes:", cat, se->sum, se->bytes.size());
            for (const auto& [slot, name] : ref.cubeSlots) fprintf(f, " t%u=%s", slot, name.c_str());
            fprintf(f, "\n");
            for (const auto& cb : ref.cbSummaries) fprintf(f, "    CB: %s\n", cb.c_str());
            if (dumped.insert(std::string(cat) + "_" + se->sum).second) {
                DumpShaderFiles(shaderDir, cat, *se);
                ++dumpedCount;
                ++cubeDumped;
            }
        }
    };
    inspectPool(g_cap.sampledEnvPs, "env");
    inspectPool(g_cap.sampledP3Ps, "p3cube");

    fclose(f);
    Log("Lighting probe: saved report and %zu shader(s) to %s", dumpedCount, Narrow(outDir.wstring()).c_str());
}

bool TryResolve(bool wait) {
    if (!g_cap.pending || !g_cap.ctx || !g_cap.disjoint) return false;
    const UINT flags = wait ? 0u : D3D11_ASYNC_GETDATA_DONOTFLUSH;
    D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
    HRESULT hr = S_FALSE;
    for (int tries = 0; tries < (wait ? 1000 : 1); ++tries) {
        hr = g_cap.ctx->GetData(g_cap.disjoint.Get(), &dj, sizeof(dj), flags);
        if (hr != S_FALSE) break;
        Sleep(1);
    }
    if (hr == S_FALSE) return false;

    bool haveTiming = (hr == S_OK && !dj.Disjoint && dj.Frequency > 0);
    double toMs = haveTiming ? 1000.0 / static_cast<double>(dj.Frequency) : 0.0;
    std::vector<uint64_t> ts;
    if (haveTiming) {
        ts.resize(g_cap.used, 0);
        for (uint32_t i = 0; i < g_cap.used; ++i) {
            HRESULT r = S_FALSE;
            for (int tries = 0; tries < (wait ? 1000 : 1); ++tries) {
                r = g_cap.ctx->GetData(g_cap.timestamps[i].Get(), &ts[i], sizeof(ts[i]), flags);
                if (r != S_FALSE) break;
                Sleep(1);
            }
            if (r == S_FALSE) return false;
            if (r != S_OK) {
                haveTiming = false;
                ts.clear();
                break;
            }
        }
    }

    WriteReportAndDumps(haveTiming, ts, toMs);
    g_cap.pending = false;
    g_pending.store(false, std::memory_order_relaxed);
    if (g_cap.outDir.empty()) {
        std::thread([] {
            Beep(1760, 70);
            Sleep(50);
            Beep(1760, 70);
        }).detach();
    }
    return true;
}

void ResetCaptureData() {
    g_cap.used = 0;
    g_cap.incomplete = false;
    g_cap.activeGroup = -1;
    memset(g_cap.afterPhase3, 0, sizeof(g_cap.afterPhase3));
    g_cap.taskStack.clear();
    g_cap.tasks.clear();
    g_cap.phase2Draws.clear();
    g_cap.postDraws.clear();
    g_cap.hitPhase2Ps.clear();
    g_cap.hitSsaoPs.clear();
    g_cap.hitPostPs.clear();
    g_cap.sampledEnvPs.clear();
    g_cap.sampledP3Ps.clear();
    g_cap.openPhase2Idx = -1;
    g_cap.openPostIdx = -1;
}

bool g_f7WasDown = false;

}  // namespace

void OnPixelShaderMade(ID3D11PixelShader* ps, const void* code, size_t len) {
    if (!ps || !code || len < 20) return;
    std::lock_guard lock(g_shaderMutex);
    const auto existing = g_shaders.find(ps);
    if (existing != g_shaders.end()) {
        g_shaderBytes -= existing->second->bytes.size();
        g_shaders.erase(existing);
    }
    if (g_shaderBytes + len > kMaxShaderCacheBytes) return;
    auto entry = std::make_shared<ShaderEntry>();
    uint32_t s[4] = {};
    memcpy(s, static_cast<const uint8_t*>(code) + 4, sizeof(s));
    snprintf(entry->sum, sizeof(entry->sum), "%08x-%08x-%08x-%08x", s[0], s[1], s[2], s[3]);
    entry->bytes.assign(static_cast<const uint8_t*>(code), static_cast<const uint8_t*>(code) + len);
    g_shaderBytes += len;
    g_shaders[ps] = std::move(entry);
}

bool Recording() { return g_recording.load(std::memory_order_relaxed); }
bool Pending() { return g_pending.load(std::memory_order_relaxed); }

bool Request(ID3D11DeviceContext* imm, const fs::path& outDir) {
    if (!imm || imm->GetType() != D3D11_DEVICE_CONTEXT_IMMEDIATE || Recording() || Pending()) return false;
    if (imm != g_cap.ctx) {
        g_cap = Capture{};
        g_cap.ctx = imm;
    }
    if (!g_cap.disjoint) {
        ComPtr<ID3D11Device> dev;
        imm->GetDevice(&dev);
        const D3D11_QUERY_DESC desc{D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
        if (!dev || FAILED(dev->CreateQuery(&desc, &g_cap.disjoint))) {
            Log("Lighting probe: WARNING: could not create disjoint timestamp query");
            return false;
        }
    }
    ResetCaptureData();
    g_cap.outDir = outDir;
    imm->Begin(g_cap.disjoint.Get());
    g_recording.store(true, std::memory_order_relaxed);
    Log("Lighting probe: armed for next frame");
    return true;
}

void OnFrameStart(ID3D11DeviceContext* imm) {
    if (g_cap.ctx && imm != g_cap.ctx) {
        g_recording.store(false, std::memory_order_relaxed);
        g_pending.store(false, std::memory_order_relaxed);
        g_cap = Capture{};
    }
    if (Recording()) {
        g_recording.store(false, std::memory_order_relaxed);
        if (g_cap.ctx && g_cap.disjoint) {
            g_cap.ctx->End(g_cap.disjoint.Get());
            g_cap.pending = true;
            g_pending.store(true, std::memory_order_relaxed);
        }
    }
    if (Pending()) TryResolve(false);

    const bool f7 = (GetAsyncKeyState(VK_F7) & 0x8000) && (GetAsyncKeyState(VK_RCONTROL) & 0x8000) &&
                    !(GetAsyncKeyState(VK_SHIFT) & 0x8000);
    if (f7 && !g_f7WasDown) {
        if (Request(imm)) std::thread([] { Beep(1400, 60); }).detach();
    }
    g_f7WasDown = f7;
}

bool FlushForTest(ID3D11DeviceContext* imm) {
    if (Recording() && imm == g_cap.ctx && g_cap.disjoint) {
        g_recording.store(false, std::memory_order_relaxed);
        imm->End(g_cap.disjoint.Get());
        g_cap.pending = true;
        g_pending.store(true, std::memory_order_relaxed);
    }
    if (!Pending() || imm != g_cap.ctx) return false;
    imm->Flush();
    return TryResolve(true);
}

void BeginGroup(int group) {
    if (!Recording()) return;
    g_cap.activeGroup = group;
}

void EndGroup() {
    if (!Recording()) return;
    g_cap.activeGroup = -1;
}

int BeginTask(const char* name, int group, bool isPhase2) {
    if (!Recording() || !name) return -1;
    const int effGroup = (group >= 0 && group < 4) ? group : g_cap.activeGroup;
    TaskSpan ts{};
    ts.start = Stamp();
    ts.group = effGroup;
    snprintf(ts.name, sizeof(ts.name), "%s", name);
    ts.isPhase2 = isPhase2;
    ts.isSsao = strcmp(name, "CSSAORender") == 0;
    ts.isEnvOrP3 = strcmp(name, "CFinishDynEnvMapRender") == 0 || strcmp(name, "CPhase3Render") == 0;
    ts.isPost = IsPostProcessTask(name);
    const int idx = static_cast<int>(g_cap.tasks.size());
    g_cap.tasks.push_back(ts);
    g_cap.taskStack.push_back(idx);
    return idx;
}

void EndTask(int token) {
    if (token < 0 || !Recording() || static_cast<size_t>(token) >= g_cap.tasks.size()) return;
    TaskSpan& ts = g_cap.tasks[token];
    ts.end = Stamp();
    if (ts.group >= 0 && ts.group < 4 &&
        (strcmp(ts.name, "CPhase3Render") == 0 || strcmp(ts.name, "CForwardRender") == 0)) {
        g_cap.afterPhase3[ts.group] = true;
    }
    if (!g_cap.taskStack.empty() && g_cap.taskStack.back() == token) {
        g_cap.taskStack.pop_back();
    } else {
        auto it = std::find(g_cap.taskStack.begin(), g_cap.taskStack.end(), token);
        if (it != g_cap.taskStack.end()) g_cap.taskStack.erase(it);
    }
}

void BeforeDraw(ID3D11DeviceContext* c, ID3D11PixelShader* ps, bool isIndexed, uint32_t count) {
    if (!Recording() || c != g_cap.ctx || g_cap.taskStack.empty()) return;
    TaskSpan& t = g_cap.tasks[g_cap.taskStack.back()];
    ++t.draws;

    if (t.isPhase2) {
        Phase2Draw d{};
        d.start = Stamp();
        d.group = t.group;
        d.role = deferred::Classify(ps);
        d.ps = ps;
        g_cap.openPhase2Idx = static_cast<int>(g_cap.phase2Draws.size());
        g_cap.phase2Draws.push_back(d);
        if (ps && g_cap.hitPhase2Ps.find(ps) == g_cap.hitPhase2Ps.end()) {
            if (auto se = LookupShader(ps)) g_cap.hitPhase2Ps[ps] = std::move(se);
        }
        return;
    }

    if (t.isEnvOrP3 && t.group == 0 && ps) {
        if (strcmp(t.name, "CFinishDynEnvMapRender") == 0)
            g_cap.sampledEnvPs.insert(ps);
        else
            g_cap.sampledP3Ps.insert(ps);
        return;
    }

    const bool blurLimited = strcmp(t.name, "CPostForwardBlurRender") == 0 && (t.group != 0 || t.draws > 8);
    if ((t.isSsao || (t.isPost && !blurLimited)) && g_cap.postDraws.size() < kMaxPostDraws) {
        PostDraw d{};
        d.start = Stamp();
        d.group = t.group;
        snprintf(d.task, sizeof(d.task), "%s", t.name);
        d.isSsao = t.isSsao;
        d.isIndexed = isIndexed;
        d.count = count;
        d.ps = ps;

        ID3D11RenderTargetView* rtvs[kMaxRtvs] = {};
        c->OMGetRenderTargets(kMaxRtvs, rtvs, nullptr);
        for (UINT r = 0; r < kMaxRtvs; ++r) {
            FillRtvInfo(rtvs[r], d.rtv[r]);
            if (rtvs[r]) rtvs[r]->Release();
        }
        ComPtr<ID3D11BlendState> bs;
        float factor[4] = {};
        UINT mask = 0;
        c->OMGetBlendState(&bs, factor, &mask);
        if (bs) {
            D3D11_BLEND_DESC bd{};
            bs->GetDesc(&bd);
            d.blendEnable = bd.RenderTarget[0].BlendEnable;
            d.srcBlend = bd.RenderTarget[0].SrcBlend;
            d.dstBlend = bd.RenderTarget[0].DestBlend;
        }
        ID3D11ShaderResourceView* srvs[kMaxSrvs] = {};
        c->PSGetShaderResources(0, kMaxSrvs, srvs);
        for (UINT s = 0; s < kMaxSrvs; ++s) {
            FillSrvInfo(srvs[s], d.srv[s]);
            if (srvs[s]) srvs[s]->Release();
        }
        g_cap.openPostIdx = static_cast<int>(g_cap.postDraws.size());
        g_cap.postDraws.push_back(d);
        if (ps) {
            auto& pool = t.isSsao ? g_cap.hitSsaoPs : g_cap.hitPostPs;
            if (pool.find(ps) == pool.end()) {
                if (auto se = LookupShader(ps)) pool[ps] = std::move(se);
            }
        }
    }
}

void AfterDraw(ID3D11DeviceContext* c) {
    if (!Recording() || c != g_cap.ctx) return;
    if (g_cap.openPhase2Idx >= 0) {
        g_cap.phase2Draws[g_cap.openPhase2Idx].end = Stamp();
        g_cap.openPhase2Idx = -1;
    }
    if (g_cap.openPostIdx >= 0) {
        g_cap.postDraws[g_cap.openPostIdx].end = Stamp();
        g_cap.openPostIdx = -1;
    }
}

void Shutdown() {
    g_recording.store(false, std::memory_order_relaxed);
    g_pending.store(false, std::memory_order_relaxed);
    g_f7WasDown = false;
    g_cap = Capture{};
    std::lock_guard lock(g_shaderMutex);
    g_shaders.clear();
    g_shaderBytes = 0;
}

}  // namespace qvfr::lighting::probe
