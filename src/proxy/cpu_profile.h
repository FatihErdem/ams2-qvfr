// Low-overhead 500 Hz background sampling CPU profiler (hotkey-triggered, default 30 s).
// Writes per-thread core load, module breakdown, Self % and Total % to x64\qvfr\logs\cpu-profile-*.txt.
#pragma once

namespace qvfr::cpu_profile {

// Render thread, once per frame: polls [debug] cpu_profile_modifier + cpu_profile_key.
void PollHotkey();

// True while a background capture is in progress (for future HUD/overlay notification).
bool IsRunning();

// Stops any active capture and joins the sampler thread cleanly on VR_Shutdown.
void OnShutdown();

}  // namespace qvfr::cpu_profile
