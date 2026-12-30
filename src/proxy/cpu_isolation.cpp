#include "cpu_isolation.h"

#include <windows.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "common.h"

namespace qvfr::cpu_isolation {

namespace {

using FnGetSysCpuSets = BOOL(WINAPI*)(PSYSTEM_CPU_SET_INFORMATION, ULONG, PULONG, HANDLE, ULONG);
using FnSetProcCpuSets = BOOL(WINAPI*)(HANDLE, const ULONG*, ULONG);
using FnSetThreadCpuSets = BOOL(WINAPI*)(HANDLE, const ULONG*, ULONG);

bool g_lastRequested = false;
bool g_applied = false;
bool g_checkedApi = false;
bool g_apiReady = false;
DWORD g_renderTid = 0;

FnGetSysCpuSets g_getSysCpuSets = nullptr;
FnSetProcCpuSets g_setProcCpuSets = nullptr;
FnSetThreadCpuSets g_setThreadCpuSets = nullptr;

bool EnsureApi() {
    if (g_checkedApi) return g_apiReady;
    g_checkedApi = true;
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    if (!k32) return false;
    g_getSysCpuSets = reinterpret_cast<FnGetSysCpuSets>(GetProcAddress(k32, "GetSystemCpuSetInformation"));
    g_setProcCpuSets = reinterpret_cast<FnSetProcCpuSets>(GetProcAddress(k32, "SetProcessDefaultCpuSets"));
    g_setThreadCpuSets = reinterpret_cast<FnSetThreadCpuSets>(GetProcAddress(k32, "SetThreadSelectedCpuSets"));
    g_apiReady = (g_getSysCpuSets && g_setProcCpuSets && g_setThreadCpuSets);
    if (!g_apiReady) Log("CPU isolation: Win32 CPU Set APIs not available on this OS");
    return g_apiReady;
}

struct PhysCore {
    WORD group = 0;
    BYTE coreIndex = 0;
    BYTE efficiency = 0;
    BYTE llcIndex = 0;
    bool parkedOrReserved = false;
    std::vector<ULONG> ids;
    std::vector<BYTE> logicals;
};

bool ApplyIsolation() {
    if (!EnsureApi()) return false;

    ULONG needed = 0;
    g_getSysCpuSets(nullptr, 0, &needed, GetCurrentProcess(), 0);
    if (needed == 0) {
        Log("CPU isolation: GetSystemCpuSetInformation returned 0 bytes");
        return false;
    }

    std::vector<uint8_t> buf(needed);
    if (!g_getSysCpuSets(reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buf.data()), needed, &needed,
                         GetCurrentProcess(), 0)) {
        Log("CPU isolation: GetSystemCpuSetInformation failed (err %lu)", GetLastError());
        return false;
    }

    std::map<std::pair<WORD, BYTE>, PhysCore> coreMap;
    ULONG offset = 0;
    while (offset + sizeof(ULONG) <= needed) {
        auto* info = reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buf.data() + offset);
        if (info->Size == 0 || offset + info->Size > needed) break;
        if (info->Type == CpuSetInformation) {
            const auto& cs = info->CpuSet;
            const auto key = std::make_pair(cs.Group, cs.CoreIndex);
            auto& pc = coreMap[key];
            pc.group = cs.Group;
            pc.coreIndex = cs.CoreIndex;
            pc.efficiency = (std::max)(pc.efficiency, cs.EfficiencyClass);
            pc.llcIndex = cs.LastLevelCacheIndex;
            if (cs.Parked || cs.Allocated || cs.RealTime) pc.parkedOrReserved = true;
            pc.ids.push_back(cs.Id);
            pc.logicals.push_back(cs.LogicalProcessorIndex);
        }
        offset += info->Size;
    }

    size_t usableCores = 0;
    for (const auto& [key, pc] : coreMap)
        if (!pc.parkedOrReserved) ++usableCores;

    if (usableCores < 4) {
        Log("CPU isolation: skipped (only %zu unparked physical cores detected; need at least 4)", usableCores);
        return false;
    }

    // Pick the best unparked physical core for the render thread:
    // 1. Highest EfficiencyClass (P-cores over E-cores on hybrid CPUs).
    // 2. Lowest Group & LastLevelCacheIndex (CCD0 = 3D V-Cache CCD on dual-CCD X3D CPUs).
    // 3. Highest CoreIndex within that LLC group (furthest from Core 0's OS interrupts/DPCs).
    const PhysCore* chosen = nullptr;
    for (const auto& [key, pc] : coreMap) {
        if (pc.parkedOrReserved) continue;
        if (!chosen) {
            chosen = &pc;
            continue;
        }
        if (pc.efficiency != chosen->efficiency) {
            if (pc.efficiency > chosen->efficiency) chosen = &pc;
        } else if (pc.group != chosen->group) {
            if (pc.group < chosen->group) chosen = &pc;
        } else if (pc.llcIndex != chosen->llcIndex) {
            if (pc.llcIndex < chosen->llcIndex) chosen = &pc;
        } else if (pc.coreIndex > chosen->coreIndex) {
            chosen = &pc;
        }
    }
    if (!chosen) return false;

    std::vector<ULONG> renderIds = chosen->ids;
    std::vector<ULONG> otherIds;
    for (const auto& [key, pc] : coreMap) {
        if (&pc == chosen) continue;
        otherIds.insert(otherIds.end(), pc.ids.begin(), pc.ids.end());
    }

    const BOOL okProc =
        g_setProcCpuSets(GetCurrentProcess(), otherIds.data(), static_cast<ULONG>(otherIds.size()));
    const BOOL okThread =
        g_setThreadCpuSets(GetCurrentThread(), renderIds.data(), static_cast<ULONG>(renderIds.size()));

    if (!okProc || !okThread) {
        Log("CPU isolation: failed to set CPU sets (proc=%d thread=%d err=%lu)", okProc, okThread, GetLastError());
        g_setThreadCpuSets(GetCurrentThread(), nullptr, 0);
        g_setProcCpuSets(GetCurrentProcess(), nullptr, 0);
        return false;
    }

    std::string logList;
    for (size_t i = 0; i < chosen->logicals.size(); ++i) {
        if (i) logList += "+";
        logList += std::to_string(chosen->logicals[i]);
    }
    g_renderTid = GetCurrentThreadId();
    Log("CPU isolation: on (render thread %lu alone on core %u [logical %s, LLC %u]; other threads on %zu logical "
        "processors)",
        static_cast<unsigned long>(g_renderTid), static_cast<unsigned>(chosen->coreIndex), logList.c_str(),
        static_cast<unsigned>(chosen->llcIndex), otherIds.size());
    return true;
}

void ClearIsolation(const char* reason) {
    if (!g_applied || !g_apiReady) return;
    if (g_renderTid == GetCurrentThreadId()) {
        g_setThreadCpuSets(GetCurrentThread(), nullptr, 0);
    } else if (g_renderTid != 0) {
        if (HANDLE h = OpenThread(THREAD_SET_LIMITED_INFORMATION, FALSE, g_renderTid)) {
            g_setThreadCpuSets(h, nullptr, 0);
            CloseHandle(h);
        }
    }
    g_setProcCpuSets(GetCurrentProcess(), nullptr, 0);
    g_applied = false;
    g_renderTid = 0;
    Log("CPU isolation: off (%s)", reason);
}

}  // namespace

void Sync(bool enabled) {
    if (enabled == g_lastRequested) return;
    g_lastRequested = enabled;
    if (enabled) {
        g_applied = ApplyIsolation();
    } else {
        ClearIsolation("disabled in settings");
    }
}

void OnShutdown() {
    ClearIsolation("session end");
    g_lastRequested = false;
}

}  // namespace qvfr::cpu_isolation
