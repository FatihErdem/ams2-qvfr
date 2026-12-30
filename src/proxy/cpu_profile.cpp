#include "cpu_profile.h"

#include <windows.h>
#include <psapi.h>
#include <timeapi.h>
#include <tlhelp32.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common.h"

namespace qvfr::cpu_profile {

namespace {

constexpr size_t kMaxDepth = 32;
constexpr size_t kMaxThreads = 8;
constexpr DWORD kSampleIntervalMs = 2;  // 500 Hz

struct Sample {
    uint16_t depth = 0;
    uintptr_t pcs[kMaxDepth]{};
};

struct TrackedThread {
    DWORD tid = 0;
    HANDLE handle = nullptr;
    bool isRender = false;
    ULONG64 startCpu100ns = 0;
    ULONG64 endCpu100ns = 0;
    ULONG64 lastCycles = 0;
    uint32_t running = 0;
    uint32_t blocked = 0;
    uint32_t unreadable = 0;
    std::vector<Sample> samples;
};

struct ModRange {
    uintptr_t base = 0;
    uintptr_t end = 0;
    DWORD size = 0;
    std::string name;
    std::string fullPath;
};

std::mutex g_mu;
std::thread g_worker;
HANDLE g_stopEvent = nullptr;
std::atomic<bool> g_running{false};
bool g_hotkeyDown = false;

ULONG64 ThreadCpu100ns(HANDLE h) {
    FILETIME ct{}, et{}, kt{}, ut{};
    if (!GetThreadTimes(h, &ct, &et, &kt, &ut)) return 0;
    const ULONG64 k = (static_cast<ULONG64>(kt.dwHighDateTime) << 32) | kt.dwLowDateTime;
    const ULONG64 u = (static_cast<ULONG64>(ut.dwHighDateTime) << 32) | ut.dwLowDateTime;
    return k + u;
}

// Fast x64 stack unwind while the target thread is suspended: no allocations, no locks, no dbghelp.
uint16_t UnwindContextNoAlloc(CONTEXT ctx, uintptr_t* out, size_t maxDepth) {
    uint16_t depth = 0;
    __try {
        while (depth < maxDepth && ctx.Rip != 0) {
            out[depth++] = static_cast<uintptr_t>(ctx.Rip);
            const DWORD64 prevRip = ctx.Rip;
            const DWORD64 prevRsp = ctx.Rsp;
            DWORD64 imageBase = 0;
            PRUNTIME_FUNCTION fn = RtlLookupFunctionEntry(ctx.Rip, &imageBase, nullptr);
            if (fn) {
                PVOID handlerData = nullptr;
                DWORD64 establisherFrame = 0;
                RtlVirtualUnwind(UNW_FLAG_NHANDLER, imageBase, ctx.Rip, fn, &ctx, &handlerData, &establisherFrame,
                                 nullptr);
            } else {
                // Leaf function without unwind info: return address is at [Rsp].
                if (!ctx.Rsp || (ctx.Rsp & 7) != 0) break;
                ctx.Rip = *reinterpret_cast<const DWORD64*>(ctx.Rsp);
                ctx.Rsp += 8;
            }
            if (ctx.Rip == prevRip && ctx.Rsp == prevRsp) break;
        }
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        // Return whatever valid frames we unwound before hitting an unreadable stack page.
    }
    return depth;
}

std::vector<TrackedThread> PickThreads(DWORD renderTid, DWORD samplerTid, float durationS) {
    const DWORD pid = GetCurrentProcessId();
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return {};

    struct Cand {
        DWORD tid = 0;
        HANDLE h = nullptr;
        bool isRender = false;
        ULONG64 t0 = 0;
        ULONG64 delta = 0;
    };
    std::vector<Cand> cands;

    THREADENTRY32 te{};
    te.dwSize = sizeof(te);
    if (Thread32First(snap, &te)) {
        do {
            if (te.th32OwnerProcessID != pid) continue;
            if (te.th32ThreadID == samplerTid) continue;
            HANDLE h = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE,
                                  te.th32ThreadID);
            if (!h) continue;
            Cand c;
            c.tid = te.th32ThreadID;
            c.h = h;
            c.isRender = (te.th32ThreadID == renderTid);
            c.t0 = ThreadCpu100ns(h);
            cands.push_back(c);
        } while (Thread32Next(snap, &te));
    }
    CloseHandle(snap);

    // Brief 150 ms pre-scan to rank threads by current CPU activity.
    if (g_stopEvent) WaitForSingleObject(g_stopEvent, 150);

    for (auto& c : cands) {
        const ULONG64 t1 = ThreadCpu100ns(c.h);
        c.delta = t1 >= c.t0 ? (t1 - c.t0) : 0;
    }

    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.isRender != b.isRender) return a.isRender;
        return a.delta > b.delta;
    });

    const size_t reserveCount = static_cast<size_t>(durationS * (1000.0f / kSampleIntervalMs)) + 256;
    std::vector<TrackedThread> out;
    out.reserve(kMaxThreads);

    for (size_t i = 0; i < cands.size(); ++i) {
        if (out.size() < kMaxThreads && (cands[i].isRender || cands[i].delta > 0 || out.size() < 4)) {
            TrackedThread t;
            t.tid = cands[i].tid;
            t.handle = cands[i].h;
            t.isRender = cands[i].isRender;
            t.startCpu100ns = ThreadCpu100ns(t.handle);
            QueryThreadCycleTime(t.handle, &t.lastCycles);
            t.samples.reserve(reserveCount);
            out.push_back(std::move(t));
        } else {
            CloseHandle(cands[i].h);
        }
    }
    return out;
}

std::vector<ModRange> SnapshotModules() {
    std::vector<ModRange> mods;
    HANDLE proc = GetCurrentProcess();
    DWORD needed = 0;
    std::vector<HMODULE> handles(256);
    if (!EnumProcessModules(proc, handles.data(), static_cast<DWORD>(handles.size() * sizeof(HMODULE)), &needed))
        return mods;
    const size_t count = needed / sizeof(HMODULE);
    if (count > handles.size()) {
        handles.resize(count);
        if (!EnumProcessModules(proc, handles.data(), needed, &needed)) return mods;
    }
    for (size_t i = 0; i < count; ++i) {
        MODULEINFO mi{};
        char name[MAX_PATH]{};
        char path[MAX_PATH]{};
        if (!GetModuleInformation(proc, handles[i], &mi, sizeof(mi))) continue;
        if (!GetModuleBaseNameA(proc, handles[i], name, MAX_PATH)) continue;
        GetModuleFileNameExA(proc, handles[i], path, MAX_PATH);
        ModRange r;
        r.base = reinterpret_cast<uintptr_t>(mi.lpBaseOfDll);
        r.size = mi.SizeOfImage;
        r.end = r.base + mi.SizeOfImage;
        r.name = name;
        r.fullPath = path[0] ? path : name;
        mods.push_back(std::move(r));
    }
    std::sort(mods.begin(), mods.end(), [](const ModRange& a, const ModRange& b) { return a.base < b.base; });
    return mods;
}

const ModRange* FindMod(const std::vector<ModRange>& mods, uintptr_t pc) {
    auto it = std::upper_bound(mods.begin(), mods.end(), pc,
                               [](uintptr_t p, const ModRange& m) { return p < m.base; });
    if (it == mods.begin()) return nullptr;
    --it;
    return (pc >= it->base && pc < it->end) ? &(*it) : nullptr;
}

// Optional dynamic dbghelp symbol resolution using an isolated synthetic handle (never collides with BugSplat
// or other process dbghelp users) and lazy per-module loading for only the modules hit in samples.
struct DbgHelp {
    HMODULE mod = nullptr;
    HANDLE symHandle = reinterpret_cast<HANDLE>(static_cast<uintptr_t>(0x51564652));
    using FnSetOptions = DWORD(WINAPI*)(DWORD);
    using FnInit = BOOL(WINAPI*)(HANDLE, PCSTR, BOOL);
    using FnCleanup = BOOL(WINAPI*)(HANDLE);
    using FnLoadModEx = DWORD64(WINAPI*)(HANDLE, HANDLE, PCSTR, PCSTR, DWORD64, DWORD, void*, DWORD);
    using FnFromAddr = BOOL(WINAPI*)(HANDLE, DWORD64, PDWORD64, void*);
    FnSetOptions setOpts = nullptr;
    FnInit init = nullptr;
    FnCleanup cleanup = nullptr;
    FnLoadModEx loadModEx = nullptr;
    FnFromAddr fromAddr = nullptr;
    bool ready = false;
    std::unordered_set<uintptr_t> loadedBases;

    struct SymBuf {
        uint32_t SizeOfStruct;
        uint32_t TypeIndex;
        uint64_t Reserved[2];
        uint32_t Index;
        uint32_t Size;
        uint64_t ModBase;
        uint32_t Flags;
        uint64_t Value;
        uint64_t Address;
        uint32_t Register;
        uint32_t Scope;
        uint32_t Tag;
        uint32_t NameLen;
        uint32_t MaxNameLen;
        char Name[256];
    };

    DbgHelp() {
        mod = LoadLibraryW(L"dbghelp.dll");
        if (!mod) return;
        setOpts = reinterpret_cast<FnSetOptions>(GetProcAddress(mod, "SymSetOptions"));
        init = reinterpret_cast<FnInit>(GetProcAddress(mod, "SymInitialize"));
        cleanup = reinterpret_cast<FnCleanup>(GetProcAddress(mod, "SymCleanup"));
        loadModEx = reinterpret_cast<FnLoadModEx>(GetProcAddress(mod, "SymLoadModuleEx"));
        fromAddr = reinterpret_cast<FnFromAddr>(GetProcAddress(mod, "SymFromAddr"));
        if (!setOpts || !init || !cleanup || !loadModEx || !fromAddr) return;
        setOpts(0x00000002);  // SYMOPT_UNDNAME
        const std::string search = Narrow(ModuleDir().wstring()) + ";" + Narrow(BaseDir().wstring());
        ready = init(symHandle, search.c_str(), FALSE) != FALSE;
    }
    ~DbgHelp() {
        if (ready && cleanup) cleanup(symHandle);
        if (mod) FreeLibrary(mod);
    }

    std::string Resolve(uintptr_t pc, const std::vector<ModRange>& mods) {
        const ModRange* m = FindMod(mods, pc);
        if (ready && m && fromAddr) {
            if (loadedBases.insert(m->base).second) {
                loadModEx(symHandle, nullptr, m->fullPath.c_str(), m->name.c_str(), static_cast<DWORD64>(m->base),
                          m->size, nullptr, 0);
            }
            SymBuf sb{};
            sb.SizeOfStruct = 88;
            sb.MaxNameLen = 255;
            DWORD64 disp = 0;
            if (fromAddr(symHandle, static_cast<DWORD64>(pc), &disp, &sb) && sb.Name[0]) {
                // Only use symbol name when displacement is reasonable (avoids bogus distant exports).
                if (disp < 0x10000) return m->name + "!" + sb.Name;
            }
        }
        uintptr_t displayPc = pc;
        DWORD64 imgBase = 0;
        if (PRUNTIME_FUNCTION fn = RtlLookupFunctionEntry(static_cast<DWORD64>(pc), &imgBase, nullptr)) {
            displayPc = static_cast<uintptr_t>(imgBase + fn->BeginAddress);
        }
        char buf[128];
        if (m && displayPc >= m->base && displayPc < m->end) {
            snprintf(buf, sizeof(buf), "%s+0x%llx", m->name.c_str(),
                     static_cast<unsigned long long>(displayPc - m->base));
        } else if (m) {
            snprintf(buf, sizeof(buf), "%s+0x%llx", m->name.c_str(),
                     static_cast<unsigned long long>(pc - m->base));
        } else {
            snprintf(buf, sizeof(buf), "?+0x%llx", static_cast<unsigned long long>(pc));
        }
        return buf;
    }
};

void WriteReport(const std::vector<TrackedThread>& threads, double actualS) {
    const fs::path dir = LogDir();
    std::error_code ec;
    fs::create_directories(dir, ec);
    const fs::path outPath = dir / Widen("cpu-profile-" + LocalTimeStamp() + ".txt");

    FILE* f = _wfopen(outPath.c_str(), L"w");
    if (!f) {
        Log("CPU profile: failed to write %s", Narrow(outPath.wstring()).c_str());
        return;
    }

    const auto mods = SnapshotModules();
    DbgHelp dbg;
    std::unordered_map<uintptr_t, std::string> symCache;
    auto symOf = [&](uintptr_t pc) -> const std::string& {
        auto it = symCache.find(pc);
        if (it != symCache.end()) return it->second;
        return symCache.emplace(pc, dbg.Resolve(pc, mods)).first->second;
    };

    fprintf(f,
            "ams2-qvfr CPU profile: %.1f s, a sample every %lu ms per thread. 'Of a core' is the thread's CPU time.\n"
            "Samples where the thread was blocked in a wait (no CPU cycles since the previous sample) are counted "
            "apart.\n"
            "Self = leaf function; Total = function or anything it called (counted once per sample), as %% of "
            "running samples.\n\n",
            actualS, static_cast<unsigned long>(kSampleIntervalMs));

    // Sort by core load descending, render thread first on tie.
    std::vector<size_t> order(threads.size());
    for (size_t i = 0; i < threads.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const ULONG64 da = threads[a].endCpu100ns >= threads[a].startCpu100ns
                               ? (threads[a].endCpu100ns - threads[a].startCpu100ns)
                               : 0;
        const ULONG64 db = threads[b].endCpu100ns >= threads[b].startCpu100ns
                               ? (threads[b].endCpu100ns - threads[b].startCpu100ns)
                               : 0;
        if (da != db) return da > db;
        return threads[a].isRender && !threads[b].isRender;
    });

    for (size_t idx : order) {
        const auto& t = threads[idx];
        const ULONG64 cpu100ns = t.endCpu100ns >= t.startCpu100ns ? (t.endCpu100ns - t.startCpu100ns) : 0;
        const double corePct = actualS > 0.0 ? (static_cast<double>(cpu100ns) / (actualS * 1e7)) * 100.0 : 0.0;
        auto isWait = [](const std::string& sym) {
            static const char* const kWaits[] = {
                "!NtWaitForSingleObject",        "!ZwWaitForSingleObject",
                "!NtWaitForMultipleObjects",     "!ZwWaitForMultipleObjects",
                "!NtDelayExecution",             "!ZwDelayExecution",
                "!NtRemoveIoCompletion",         "!ZwRemoveIoCompletion",
                "!NtRemoveIoCompletionEx",       "!ZwRemoveIoCompletionEx",
                "!NtWaitForWorkViaWorkerFactory","!ZwWaitForWorkViaWorkerFactory",
                "!NtWaitForAlertByThreadId",     "!ZwWaitForAlertByThreadId",
                "!NtSignalAndWaitForSingleObject","!ZwSignalAndWaitForSingleObject",
            };
            for (const char* w : kWaits)
                if (sym.ends_with(w)) return true;
            return false;
        };

        std::unordered_map<std::string, uint32_t> byMod;
        std::unordered_map<std::string, uint32_t> selfCounts;
        std::unordered_map<std::string, uint32_t> totalCounts;
        std::unordered_set<std::string> seen;
        uint32_t activeRunning = 0;
        uint32_t blockedCount = t.blocked;

        for (const auto& s : t.samples) {
            if (s.depth == 0) continue;
            const std::string& leafSym = symOf(s.pcs[0]);
            if (isWait(leafSym)) {
                ++blockedCount;
                continue;
            }
            ++activeRunning;
            const ModRange* leafMod = FindMod(mods, s.pcs[0]);
            ++byMod[leafMod ? leafMod->name : "?"];
            ++selfCounts[leafSym];

            seen.clear();
            for (uint16_t d = 0; d < s.depth; ++d) {
                const std::string& nm = symOf(s.pcs[d]);
                if (seen.insert(nm).second) ++totalCounts[nm];
            }
        }

        const uint32_t totalSamples = activeRunning + blockedCount + t.unreadable;
        if (totalSamples == 0) continue;

        fprintf(f, "Thread %lu%s: %.0f%% of a core (%u samples: %u running, %u blocked in a wait, %u unreadable)\n",
                static_cast<unsigned long>(t.tid), t.isRender ? " (render)" : "", corePct, totalSamples, activeRunning,
                blockedCount, t.unreadable);

        if (activeRunning == 0) {
            fprintf(f, "\n");
            continue;
        }

        auto topList = [](const std::unordered_map<std::string, uint32_t>& m, size_t limit) {
            std::vector<std::pair<std::string, uint32_t>> v(m.begin(), m.end());
            std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
                return a.second != b.second ? a.second > b.second : a.first < b.first;
            });
            if (v.size() > limit) v.resize(limit);
            return v;
        };

        const auto modTop = topList(byMod, 10);
        fprintf(f, "  By module (self): ");
        for (size_t i = 0; i < modTop.size(); ++i) {
            const double pct = 100.0 * modTop[i].second / activeRunning;
            if (pct < 0.1) break;
            fprintf(f, "%s%s %.1f%%", i ? ", " : "", modTop[i].first.c_str(), pct);
        }
        fprintf(f, "\n");

        fprintf(f, "  Self time:\n");
        for (const auto& [name, cnt] : topList(selfCounts, 25)) {
            const double pct = 100.0 * cnt / activeRunning;
            if (pct < 0.1) break;
            fprintf(f, "    %5.1f%%  %s\n", pct, name.c_str());
        }

        fprintf(f, "  Total time:\n");
        for (const auto& [name, cnt] : topList(totalCounts, 25)) {
            const double pct = 100.0 * cnt / activeRunning;
            if (pct < 0.5) break;
            fprintf(f, "    %5.1f%%  %s\n", pct, name.c_str());
        }
        fprintf(f, "\n");
    }

    fclose(f);
    Log("CPU profile: saved %.1f s capture (%zu threads) to %s", actualS, threads.size(),
        Narrow(outPath.wstring()).c_str());
}

void RunCapture(DWORD renderTid, float durationS, bool beep) {
    if (beep) Beep(880, 100);
    Log("CPU profile: sampling for %.0f s at %lu Hz (render thread %lu)...", durationS,
        static_cast<unsigned long>(1000 / kSampleIntervalMs), static_cast<unsigned long>(renderTid));

    timeBeginPeriod(1);
    auto threads = PickThreads(renderTid, GetCurrentThreadId(), durationS);

    const double t0 = NowMs();
    const double endMs = t0 + static_cast<double>(durationS) * 1000.0;

    while (NowMs() < endMs) {
        if (WaitForSingleObject(g_stopEvent, kSampleIntervalMs) == WAIT_OBJECT_0) break;

        for (auto& t : threads) {
            ULONG64 cycles = 0;
            if (!QueryThreadCycleTime(t.handle, &cycles)) {
                ++t.unreadable;
                continue;
            }
            if (cycles == t.lastCycles) {
                ++t.blocked;
                continue;
            }
            t.lastCycles = cycles;

            if (SuspendThread(t.handle) == static_cast<DWORD>(-1)) {
                ++t.unreadable;
                continue;
            }
            CONTEXT ctx{};
            ctx.ContextFlags = CONTEXT_CONTROL | CONTEXT_INTEGER;
            const BOOL ok = GetThreadContext(t.handle, &ctx);
            Sample s{};
            if (ok) s.depth = UnwindContextNoAlloc(ctx, s.pcs, kMaxDepth);
            ResumeThread(t.handle);

            if (ok && s.depth > 0) {
                t.samples.push_back(s);
                ++t.running;
            } else {
                ++t.unreadable;
            }
        }
    }

    const double actualS = (NowMs() - t0) / 1000.0;
    for (auto& t : threads) {
        t.endCpu100ns = ThreadCpu100ns(t.handle);
        CloseHandle(t.handle);
        t.handle = nullptr;
    }
    timeEndPeriod(1);

    WriteReport(threads, actualS);
    if (beep) {
        Beep(1320, 80);
        Beep(1320, 80);
    }
    g_running.store(false, std::memory_order_release);
}

void StartOrCancel(DWORD renderTid) {
    std::lock_guard lock(g_mu);
    if (g_running.load(std::memory_order_acquire)) {
        if (g_stopEvent) SetEvent(g_stopEvent);
        Log("CPU profile: stopped early by hotkey");
        return;
    }
    if (g_worker.joinable()) g_worker.join();
    if (!g_stopEvent) g_stopEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    ResetEvent(g_stopEvent);

    const float dur = std::clamp(Cfg().cpuProfileDurationS, 2.0f, 120.0f);
    const bool beep = Cfg().benchBeep;
    g_running.store(true, std::memory_order_release);
    g_worker = std::thread(RunCapture, renderTid, dur, beep);
}

}  // namespace

void PollHotkey() {
    const auto& c = Cfg();
    const bool down = c.cpuProfileKey && (GetAsyncKeyState(c.cpuProfileKey) & 0x8000) &&
                      (!c.cpuProfileKeyMod || (GetAsyncKeyState(c.cpuProfileKeyMod) & 0x8000));
    if (down && !g_hotkeyDown) StartOrCancel(GetCurrentThreadId());
    g_hotkeyDown = down;
}

bool IsRunning() {
    return g_running.load(std::memory_order_acquire);
}

void OnShutdown() {
    std::thread toJoin;
    {
        std::lock_guard lock(g_mu);
        if (g_stopEvent) SetEvent(g_stopEvent);
        toJoin = std::move(g_worker);
    }
    if (toJoin.joinable()) toJoin.join();
    std::lock_guard lock(g_mu);
    if (g_stopEvent) {
        CloseHandle(g_stopEvent);
        g_stopEvent = nullptr;
    }
    g_hotkeyDown = false;
}

}  // namespace qvfr::cpu_profile
