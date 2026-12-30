# Community Asset Index & Collaboration Guide (`zk0-asset-index-v1`)

A plain-English 4-step guide for collaborating end-to-end on the `zk0` shared robotics asset index (`SO-101 only, TX-101 parity owed`). Every asset stays reproducible across laptops, Macs (16/24 GB RAM), and GPU workstations with **zero CUDA required** for lookup.

## Embedding Index Specification (Reproducibility Contract)

The canonical spec lives directly inside `assets/index.json` under `embedding_index_spec` and inside every `embeddings/<encoder_version>/manifest.json`. Always check it before generating or querying local vectors:

| Field | Default Value |
| :--- | :--- |
| **Model ID** | `facebook/dinov2-small` (`Apache-2.0`, ~85 MB RAM, zero CUDA) |
| **Vector shape & norm** | `384`-d, `float16`, `L2_unit_norm`, similarity = `cosine_dot` |
| **Preprocessing** | `224×224` square crop, `pad_frac=0.10`, neutral-gray `[128,128,128]` background, WebP q90 (EXIF-stripped) |
| **Canonical STL views** | `16` views/asset: 8 side (`25°`), 4 oblique (`48°`), 2 top (`65°`), 2 fallen (`35°`), dark + light finish |
| **Shape descriptor** | `64×64` horizontal-flip-invariant binary silhouette IoU + `16`-bin width profile + `(log_ar, solidity, cy_rel)` |
| **Fusion weights** | Vis+Shape: `0.45` DINO + `0.30` Sil IoU + `0.25` Profile · +Bounds: `0.30/0.25/0.20/0.25` (`sigma=0.12`) |
| **View-hint weighting** | Matching/untagged view: `1.0×` · mismatched canonical view: `0.78×` |
| **Alternative encoder** | `google/siglip2-base-patch16-224` (`Apache-2.0`, `768`-d, opt-in via `--model-id`) |

> **Never mix embedding models.** Cosine dot products are only valid when the query vector and gallery `multiview.fp16.npy` share the exact same `model_id` recorded in `manifest.json`.

---

## Step 1 — Discover & Verify the Index

Inspect the active embedding spec, collaboration protocol, and asset counts, then verify SHA-256 hashes, permissive SPDX licenses (`MIT`, `Apache-2.0`, `CC-BY-4.0`), and fail-closed `T0_UNTRUSTED` fallback:

```bash
python asset_registry.py --info
python asset_registry.py --verify
```

To rebuild your local embedding cache offline after adding views or switching encoders:

```bash
# Public canonical STL renders only (safe to share upstream)
HF_HUB_OFFLINE=1 python asset_registry.py --render-views 16 --reindex-public

# Local hybrid cache (includes your private real-camera crops, NEVER published)
HF_HUB_OFFLINE=1 python asset_registry.py --reindex-local
```

---

## Step 2 — Match Local Objects (Single-View & Dual-Camera Fusion)

Use **single-view lookup** when only one camera sees the object, passing `view_hint` (`"side"`, `"top"`, `"oblique"`, or `"fallen"`) and 2-camera metric bounds in millimeters (`bounds_mm`) whenever available:

```python
import asset_registry as ar

hit = ar.match_asset_from_crop(
    crop_bgr,
    mask_u8,
    bounds_mm=[20.0, 20.0, 36.0],  # optional 2-cam / depth metric size
    category="chess_piece",
    view_hint="side",
    use_silhouette_fusion=True,
    use_continuous_bounds=True,
)
```

When two or more cameras see the same object, fuse them with `match_asset_multiview(...)` to reduce single-angle ambiguity (e.g., top-down cylindrical pieces):

```python
hit = ar.match_asset_multiview(
    [
        {"image_bgr": top_bgr, "mask_u8": top_mask, "view_hint": "top", "label": "cam_top"},
        {"image_bgr": side_bgr, "mask_u8": side_mask, "view_hint": "side", "label": "cam_side"},
    ],
    bounds_mm=[20.0, 20.0, 36.0],
    category="chess_piece",
    encoder_version="dinov2_vits14_public_sim_v1",  # or "dinov2_vits14_v1" for local hybrid
)
```

**Visibility split:**
- **`public_sim` (`dinov2_vits14_public_sim_v1`)** embeds **only** synthetic MuJoCo STL renders (`visibility="public"`). Share these vectors freely.
- **`local_hybrid` (`dinov2_vits14_v1`)** adds real-camera crops (`visibility="local_only"`). Keep those crops and hybrid vectors strictly on your local bench unless every contributor gave explicit crop consent.

---

## Step 3 — Add & Certify a New Asset (`T0 → T1 → T2 → T3`)

1. Start at **`T0_UNTRUSTED`**: package clean watertight visual STLs + convex collision hulls with a permissive SPDX license (`MIT`, `Apache-2.0`, or `CC-BY-4.0`). Unknown or non-permissive assets fail closed.
2. Promote to **`T1_ESTIMATE`**: record intrinsic dimensions, mass intervals, friction estimates, and open caveats (`scale correction pending FK tie-out` until independently measured).
3. Promote to **`T2_BENCH_VERIFIED`**: only after real-robot pick, place, and zero-knock verification passes with fresh visual evidence on a named embodiment. Keep the tier honestly at `T1_ESTIMATE` until tactile execution succeeds.
4. Promote to **`T3_CERTIFIED`**: requires independent cross-embodiment verification (e.g., `SO-101` + `TX-101` parity).
5. Always keep **intrinsic** geometry/physics separate from **extrinsic** runtime checks (board homography, air-close gripper tare, servo temperature/voltage poll). When retiring an old asset, call `supersede_asset(old_id, new_id, reason)` — never silently overwrite history.

---

## Step 4 — Verify Labels & Contribute Back Safely

1. **Inspect contact sheets visually before publishing benchmarks.** Automated crop boxes can clip rims or mislabel look-alike pieces (our own v4 audit caught two rooks mislabelled as pawns and a 25 px clipped top rim on `A8`).
2. **Run the privacy scanner (`0` leaks required):** exclude `reference_samples/*.webp` real-camera crops (`local_only`), hybrid embeddings containing real crops, and any `internal_review/` drafts. Verify zero personal paths, tokens, or private hostnames.
3. **Refresh SHA-256 checksums** across the public bundle (pruning any retired view paths) and run `python asset_registry.py --verify`.
4. **Submit via PR or public dataset repo** with an explicit embodiment parity label (`SO-101 only, TX-101 parity owed` until verified on additional hardware), model ID used for embeddings, and open caveats.

*Benchmark reference: `reports/exploration_retrieval_crossview_v4.json` · Active public dataset: `hf:datasets/zk0bot/3t-ooda-assets` · Code & CLI: `https://github.com/zk0bot/zk0/tree/main/ooda` · External counted nodes as of Dec 29: 0.*
