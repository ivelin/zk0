# Smoothing pilots — harness and solver code (published 2026-12-04)

Code for the two PRIM-001 smoothing pilots, published under the founder's
2026-12-04 ruling ("if there is nothing private, let's upload them") as the
code half of reconciliation gap G7. Sanitized before publication: private
local paths replaced with `<run-home>` / `<workspace>` placeholders; no
logic, number, or date altered.

- `pilot-1-harness/` — pilot 1 (2026-12-03, `smooth-resolve-pilot-20261203`):
  the candidate author, dwell author, mirror executor, measurement scripts,
  batch drivers, and the staged sim-stack code (`stage/simstack/`, scene
  Python). Binary scene assets (`.stl`, `.png`, scene `.xml`) are not
  included — they are the shared sim-stack scene assets, not pilot code.
- `pilot-2-harness/` — pilot 2 (2026-12-03, `smooth-resolve-pilot-2-20261203`):
  the frontier-model author (`author2.py`), batch drivers, cable probe.
- `pilot-2-runs/` — pilot 2's run/batch scripts and measurement code as
  filed under its `runs/` folder.

The pilots' raw binaries (candidate `.npz` trajectories, `multiview.mp4`
panel videos, execution records) are on Hugging Face:
dataset `zk0bot/prim-001-20261202-assets`.
