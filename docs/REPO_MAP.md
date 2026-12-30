# zk0 Organization Repo Map (GitHub + Hugging Face)

*Updated: 2026-12-29 · Scope: `SO-101 only, TX-101 parity owed` (`internal-bench`) · External counted nodes as of Dec 29: `0`*

This document is a **non-authoritative cross-org navigation map** showing **where items currently live** across `zk0bot` GitHub repositories and Hugging Face hubs, and **how humans and AI agents locate code and assets**. Neither `sim-only` assets nor `internal-bench` status establishes real-world validation.

## Platform Split

- **GitHub (`github.com/zk0bot`)** holds **source code, plugins, CI, website, CLI tools, specs, agent skills, tests, and hardware CAD/MJCF design source** (PR reviews, CI checks, DCO sign-offs, Issues).
- **Hugging Face (`huggingface.co/zk0bot`)** holds **data, model weights, sim assets, asset index, and bench status** (`.stl`, `.webp`, `.fp16.npy`, LeRobot datasets, renders, MuJoCo twin bundles, and the **2×/day live bench status card**).
- **Do not** commit Python source code into active HF datasets (`zk0bot/3t-ooda-assets` holds `0` `.py` files), and **do not** commit bulky datasets, raw home photos, or generated renders into GitHub.

---

## 1. GitHub Repositories (`github.com/zk0bot`)

| Repository | What Lives Here | Status |
| :--- | :--- | :--- |
| **[`zk0bot/zk0`](https://github.com/zk0bot/zk0)** | Main platform repo: `src/` (Flower FL + node software), `sim/` (SO-101 MuJoCo staging), `ooda/` (3T OODA tooling & CLI shim), `plugins/zk0-operator/` (agent skills, incl. `scripts/asset_registry.py`, `references/robot_embodiment_schema.json`, & `references/COMMUNITY_ASSET_COLLAB_GUIDE.md`), `docs/3t-ooda/` (specs & status notes), `factory-playbook/`, `tests/`, `ci/`. | Active |
| **[`zk0bot/tx-101`](https://github.com/zk0bot/tx-101)** | TX-101 open robot-arm hardware: design record, MuJoCo physics checks, and built static viewer. Deliberately decoupled from `zk0bot/zk0`. | Active |
| **[`zk0bot/zk0-web`](https://github.com/zk0bot/zk0-web)** | Public `zk0.bot` web application (Next.js App Router, Postgres). Web app only. | Active |
| **[`zk0bot/.github`](https://github.com/zk0bot/.github)** | GitHub organization profile README (`profile/README.md`). | Active |
| **[`zk0bot/zk0bot.github.io`](https://github.com/zk0bot/zk0bot.github.io)** | Static redirect stub. | Stub |
| **[`zk0bot/zk0-embryo-2024`](https://github.com/zk0bot/zk0-embryo-2024)** | Legacy community humanoid project. | Archived |

---

## 2. Hugging Face Hub (`huggingface.co/zk0bot`)

| Resource | Purpose & Contents | Status |
| :--- | :--- | :--- |
| **[`zk0bot` Org Hub & Card](https://huggingface.co/zk0bot)** (`hf:spaces/zk0bot/README`) | Landing overview linking all 4 curated org collections and `github.com/zk0bot/zk0`. | Active |
| **[`zk0 3T OODA Loop & Asset Index`](https://huggingface.co/collections/zk0bot/zk0-3t-ooda-loop-and-asset-index-6b343e24daaf55866fc4dfd4)** | Top-pinned collection (`position = 0`): `3t-ooda-assets` (`sim-only` / `internal-bench`), `tx-101-media` (`sim-only`), `sim-scene-solutions` (`sim-only`), `twin-suite` (`sim-only`). | Pinned #1 |
| **[`zk0bot/3t-ooda-assets`](https://huggingface.co/datasets/zk0bot/3t-ooda-assets)** | Active embodiment-neutral 3T OODA asset index (`sim-only` / `internal-bench`: `10` SHA-256 `T1_ESTIMATE` bundles, `16`-view `fp16` public embeddings, TX-101 sim-only parity report, **2×/day live bench status card** on `README.md` & `docs/BENCH_STATUS.md`, `0` `.py` files). | Active (2×/day) |
| **[`zk0 Simulation Assets`](https://huggingface.co/collections/zk0bot/zk0-simulation-assets)** | Sim-only models & objects; see each card for license and evidence: `so101-realistic`, `ycb-025-mug`, `triposg-mug`, `twin-suite`. | Active (`sim-only`) |
| **[`zk0bot/tx-101-media`](https://huggingface.co/datasets/zk0bot/tx-101-media)** | Companion TX-101 renders, x-ray videos, camera-FOV stills, and textures (`sim-only`; see dataset card for license). | Active (`sim-only`) |
| **[`zk0bot/sim-scene-solutions`](https://huggingface.co/datasets/zk0bot/sim-scene-solutions)** | MuJoCo simulation scenes and reusable motion/grasp solutions (`sim-only`). | Active (`sim-only`) |
| **[`zk0 Certified Real-World Episodes`](https://huggingface.co/collections/zk0bot/zk0-certified-real-world-episodes-6b172171ed8b98cd7d928b92)** | Community recordings and certification annotations (`internal-bench` unless noted on each card). | Active |
| **[`zk0 Harness Records & Metadata`](https://huggingface.co/collections/zk0bot/zk0-harness-records-and-metadata-6b172172607c3c0b24abd1ec)** | Experiment harness records, evaluations, and knowledge base (`internal-bench`). | Active |
| **[`ivelin/zk0-smolvla-fl`](https://huggingface.co/ivelin/zk0-smolvla-fl)** · **[All `zk0bot` models](https://huggingface.co/zk0bot/models)** | Shipped federated SmolVLA checkpoint (`ivelin/zk0-smolvla-fl`) and org model repositories (`zk0bot/models`). | Active |
| **[`zk0bot/so101-popos-community-v3`](https://huggingface.co/datasets/zk0bot/so101-popos-community-v3)** | Historical SO-101 & LeRobot v3 episodes + cited SHA-256 receipts (`internal-bench`). **Do NOT rename or delete.** | **Historical Archive** |

---

## 3. How Humans & AI Agents Find Relevant Assets

### Humans
- Start at [`zk0bot/zk0`](https://github.com/zk0bot/zk0) (code/docs), [`zk0.bot`](https://zk0.bot) (site & roadmap), or the top-pinned [`zk0 3T OODA Loop & Asset Index`](https://huggingface.co/collections/zk0bot/zk0-3t-ooda-loop-and-asset-index-6b343e24daaf55866fc4dfd4) collection on Hugging Face.
- Check live bench status, Retrieval v4 scores, and the Asset Provenance Ledger directly on the [`zk0bot/3t-ooda-assets`](https://huggingface.co/datasets/zk0bot/3t-ooda-assets) dataset card.

### AI Agents
1. Read [`AGENTS.md`](../AGENTS.md) and install or reference [`plugins/zk0-operator/`](../plugins/zk0-operator/).
2. Query machine-readable entrypoints:
   - Site sitemap: `https://zk0.bot/llms.txt`
   - HF collections API: `https://huggingface.co/api/collections?owner=zk0bot`
   - HF datasets API: `https://huggingface.co/api/datasets?author=zk0bot`
3. Inspect and verify `zk0-asset-index-v1` bundles locally (deterministic lookup order: **Local Cache → `hf:datasets/zk0bot/3t-ooda-assets` → Community permissive repos → `T0_UNTRUSTED` quarantine**):
   ```bash
   ZK0_ASSETS_DIR=/path/to/3t-ooda-assets/assets \
     python plugins/zk0-operator/skills/zk0-certified-asset-and-privacy-gate/scripts/asset_registry.py --info
   ZK0_ASSETS_DIR=/path/to/3t-ooda-assets/assets \
     python plugins/zk0-operator/skills/zk0-certified-asset-and-privacy-gate/scripts/asset_registry.py --verify
   ```
   *(Thin shim also available at `ooda/asset_registry.py`; 4-step guide at [`plugins/zk0-operator/skills/zk0-certified-asset-and-privacy-gate/references/COMMUNITY_ASSET_COLLAB_GUIDE.md`](../plugins/zk0-operator/skills/zk0-certified-asset-and-privacy-gate/references/COMMUNITY_ASSET_COLLAB_GUIDE.md).)*

### Privacy & Evidence Reminders
- **Never** publish `local_only` real-camera crops, hybrid embeddings (`embeddings/dinov2_vits14_v1/`), personal paths, secrets, or `internal_review/` drafts.
- Always keep embodiment parity and evidence labels explicit (`SO-101 only, TX-101 parity owed`, `sim-only`, `internal-bench`). Neither `sim-only` assets nor `internal-bench` status establishes real-world validation. See each asset card for license and evidence details.
