---
name: tool-selection-gate
description: >-
  Mandatory 60-second pre-build gate ("No Heuristic Before SOTA Lookup") across
  software, video, ML, web, and robotics tasks: classify the subproblem, filter
  vetted SOTA options by hard constraints (license, hardware, budget),
  pre-register measurable quality-floor tripwires, block silent weak fallbacks
  unless explicitly waived, and refresh registries weekly with a monthly
  first-Monday deep review.
---
# Tool Selection Gate ("No Heuristic Before SOTA Lookup")

Agents often waste cycles writing brittle custom heuristics (regex scrapers, color thresholding, hand-rolled parsers, ad-hoc media math, or stale libraries) when a permissively licensed, off-the-shelf tool solves the subproblem cleanly within the machine's memory and budget.

Instead of fixing sub-par tool choices in code review after the fact, run a 60-second lookup **before** writing code.

## 1. When This Gate Fires
Run it whenever you start a new task or subtask that involves:
- Perception, segmentation, detection, OCR, transcription, or media processing
- Parsing, formatting, schema validation, charting, or document conversion
- Simulation, optimization, routing, search, or ranking
- Adding a new dependency, external model, API, or CLI tool

Skip it only for trivial glue code, bug fixes inside an existing pinned module, or edits reusing an already-vetted registry entry.

## 2. The 60-Second Pre-Build Procedure
1. **Name the subproblem in one line** (for example: "instance segmentation of dark objects on textured wood" or "extract tables from PDFs").
2. **Check hard constraints first** — reject any candidate that fails even one:
   - **License:** matches the project's allowlist (for public/permissive stacks: `MIT`, `Apache-2.0`, `CC-BY-4.0`; reject copyleft/NC/geo-MAU traps unless explicitly approved).
   - **Hardware / runtime:** fits the target memory/CPU/accelerator budget (no hidden GPU-only extensions when laptop portability is required).
   - **Cost & ops:** no unexpected paid SaaS lock-in, fragile auth, or unmaintained repos.
   - **Privacy / security:** keeps private data local where required; zero telemetry surprises.
3. **Check the project's vetted registry (or run a 60-second lookup):**
   - Look for an existing domain registry in the repo (for example `sota-stack-registry.yaml` or `approved_tool_stack.json`).
   - Pick the top 2 candidates that pass step 2 and compare briefly on quality, latency, memory, and maintenance health.
4. **Pre-register a quality-floor tripwire before building:**
   - Write down the minimum acceptable metric on a **real sample** (not a toy fixture) — e.g., `mask_iou >= 0.85`, `recall >= 0.90`, `parse_accuracy >= 0.98`, or `latency <= 1.0 s`.
   - Run a 5-minute falsifier test on 3–5 real inputs.
5. **Escalate instead of silently downgrading:**
   - If the top candidate misses the floor, move to the next vetted tier, refine prompts/config, or follow your project's escalation/review policy.
   - **Never silently ship a brittle custom heuristic.** A fallback requires an explicit inline waiver (`TOOL_SELECTION_WAIVER: <benchmark_id>, <reason>, <expires>`) so future contributors know it is temporary debt.

## 3. Structural Enforcement (`scripts/tool_selection_gate.py`)
Encode project-specific banned traps and deprecated heuristics in a JSON registry matching `templates/approved_tool_stack.example.json`, then run:

```bash
python3 scripts/tool_selection_gate.py --registry path/to/approved_tool_stack.json --check-script path/to/script.py
```

The checker reads a **JSON** registry (`approved_tool_stack.json`, not YAML), requires at least one of `--check-script` or `--check-manifest`, and exits non-zero when a script imports a disqualified library/license trap, pulls a banned runtime extension, uses a deprecated heuristic pattern without either an executable vetted replacement or a valid `TOOL_SELECTION_WAIVER: <benchmark_id>, <reason>, <expires>`, or checks a manifest with a missing, empty, non-string, or disallowed license.

## 4. Generalized "Explore -> Benchmark -> Record -> Share" Loop
Treat every tool choice — across building a sim twin, finding a solution, executing in the real world, or general engineering tasks — as a reusable asset instead of a one-off chat reply:
1. **Explore** against hard constraints (license, hardware, cost, privacy) and record disqualified traps so the next contributor doesn't re-hit them.
2. **Benchmark** top 2 candidates with a 5-minute falsifier on real inputs against a pre-registered quality floor.
3. **Record** the outcome in the machine-readable schema at `templates/tool-exploration-record.example.json` (`candidates_tested` entries with per-item `status`: `"winner" | "disqualified" | "deprecated"`, `falsifier_metric`, and `reason`, plus `quality_floor_tripwire`).
4. **Share** winners and traps into the domain registry and gate script (`scripts/tool_selection_gate.py`), leaving a clean `SKILL.md` for collaborators.

## 5. Weekly Scout & Monthly First-Monday Refresh Cadence
Tooling moves fast across robotics, ML, and software stacks.
- **Weekly scout (every Monday morning):** run a lightweight read-only check across open-source hubs (Hugging Face, GitHub) for newer permissive models, tools, skills, and assets. Record candidates worth a head-to-head bake-off without disrupting active runs.
- **Monthly deep refresh (first Monday of every month):** review any `TOOL_SELECTION_WAIVER:` entries logged in the past 30 days, promote benchmark winners, and retire broken framework/compatibility traps in the domain registry.

## 6. Companion Skills
- `zk0-sota-robotics-stack` — vetted `MIT` / `Apache-2.0` / `CC-BY-4.0` robotics defaults, hardware memory profiles (`M16`, `M24`, `GPU24`), disqualified traps, and quality-floor tripwires.
- `zk0-certified-asset-and-privacy-gate` — asset certification, intrinsic-vs-extrinsic bump recovery, fail-closed release privacy/provenance scanning, and physical-arm gentleness checks.
