// Configuration types for the modular lighting engine (src/render/lighting/).
// Pillar settings will expand here as post-process, deferred, reflection, and shadow stages come online.
#pragma once

namespace qvfr::lighting {

// Current active settings derived from qvfr::Cfg() (live-reloaded per frame).
struct Settings {
    bool cockpitLightFix = true;  // Fade unshadowed rear local lights inside the cockpit (1.5..2.1 m).
};

}  // namespace qvfr::lighting
