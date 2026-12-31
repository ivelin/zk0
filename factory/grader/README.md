# C12 Independent Grader Enclosure

This directory is the **structural enclosure** implementing Rule C12 (three-level
builder/grader separation) for all scenes, arms (SO-101, TX-101), and future tasks.

## Separation Boundary

1. **Enclosure infrastructure (this PR):**
   - Path lock and hash-lock verifier (`enclosure_check.py`, `LOCK.json`).
   - Fail-closed verdict and metric-registry JSON schemas (`schemas/`).
   - AST import firewall ensuring grader code never imports builder modules.
   - CI wiring (`.github/workflows/factory-gates.yml`) and `.github/CODEOWNERS`.
   - **Zero metric definitions, zero thresholds, and zero grading logic** are
     authored here.

2. **Grader implementation (`referee/`, `adapters/`, `verdicts/` — intentionally empty):**
   - Must be authored and signed by an independent **non-builder model family**
     seat running in a separate session and machine from the builder seat.
   - Reads raw frames and exported artifacts from first principles; importing
     builder packages (such as `ooda`, `lerobot`, or bench helpers) is rejected
     by CI via AST check.
   - Metric definitions require versioned registration (`metric_registry.schema.json`)
     plus synthetic known-answer tests including negative controls for:
     - 1-DOF epipolar proxy scored as rigid-3D pinhole reprojection;
     - whole-frame score masking per-object region failure.

3. **Sealed Evaluation Sets (NOT stored in this public repository):**
   - Per-scene, multi-pose raw frames and hand-labeled ground-truth anchors MUST
     live in a **private, access-controlled store** (for example, a dedicated
     private repository or encrypted object bucket).
   - Builder seats have zero read access; only the grader seat appends captures
     and commits SHA-256 capture manifests.

## Fail-Closed Status Semantics

Status surfaces MUST render **`BENCH-REPORTED / NOT VERIFIED`** by default unless
a valid grader-signed verdict document exists matching:

- the exact `claim_id` and `input_bundle_sha256`;
- `builder.family != signer.family`, `builder.seat != signer.seat`, and
  `builder.host != signer.host`;
- `independent_raw_frame_code == true`;
- `known_answer_negative_controls_passed == true`;
- `held_out_pose_count >= 2`;
- a pinned `metric_registry_version`, `metric_definition`, and `grader_commit_sha`.

Builder code has no write path to `binding_status` or `all_pass`.
