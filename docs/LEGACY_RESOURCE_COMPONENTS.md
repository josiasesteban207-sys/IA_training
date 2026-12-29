# Legacy resource monitor and scheduler rebuild

These modules are retained for backward compatibility. New training code should
use core.telemetry.resources.

Changes:
- Construct the resource snapshot before generating recommendations.
- Preserve missing CPU, RAM, disk and GPU measurements as unknown (None).
- Distinguish unknown measurements from low resource pressure.
- Use package-qualified imports so core.resourcescheduler works as a package.
- Remove the duplicate level-decision method and preserve critical pressure.
- Do not infer available VRAM from a static hardware profile.
- Keep the scheduler advisory-only; it does not pause, migrate, or stop jobs.
- Keep hybrid training capability disabled while the hybrid engine is blocked.

No training engine or modern telemetry module is modified by this change.
