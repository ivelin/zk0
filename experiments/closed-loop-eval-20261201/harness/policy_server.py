#!/usr/bin/env python
"""Closed-loop eval — policy server (bench venv: lerobot + torch).

Loads ONE SmolVLA checkpoint exactly as the Q-A eval did (eval_traj.py:
SmolVLAPolicy.from_pretrained + make_pre_post_processors + the A5
rename-step filter + the prereg sec.5 camera mapping), then serves
action-chunk queries over a unix socket for the sim driver.

Protocol: length-prefixed npz. Request keys: state (6,) float32 in the
dataset convention (degrees; wrist_roll in RECORDED convention),
img_front/img_top/img_wrist uint8 HWC, chunk_idx int, seed_base int.
Response: chunk (50, 6) float32 in dataset action units (degrees).
Noise is seeded per (seed_base, chunk_idx), mirroring eval_traj's
epi*1000+chunk determinism.
"""
import argparse, io, json, socket, struct, sys
import numpy as np

CHUNK = 50
DS_CAMS = ["observation.images.front", "observation.images.top",
           "observation.images.wrist"]


def recv_exact(conn, n):
    buf = b""
    while len(buf) < n:
        part = conn.recv(n - len(buf))
        if not part:
            raise ConnectionError("socket closed")
        buf += part
    return buf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-path", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ready-file", required=True)
    args = ap.parse_args()

    import torch
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors

    policy = SmolVLAPolicy.from_pretrained(args.ckpt_path)
    expected = sorted(policy.config.image_features.keys())
    if set(expected) == set(DS_CAMS):
        cam_map = {c: c for c in DS_CAMS}
    else:  # prereg sec.5 mapping: front->camera1, top->camera2, wrist->camera3
        cam_map = dict(zip(DS_CAMS, expected))
    print(f"[policy] image key map: {cam_map}", flush=True)
    policy.to(args.device).eval()
    pre, post = make_pre_post_processors(policy.config,
                                         pretrained_path=args.ckpt_path)
    # A5: drop rename steps that rename AWAY from declared features
    try:
        want = set(policy.config.image_features.keys()) | {"observation.state"}
        kept = []
        for st in pre.steps:
            rn = getattr(st, "rename_map", None)
            if rn and any(k in want and v not in want for k, v in rn.items()):
                print(f"[policy] dropping rename step {rn}", flush=True)
                continue
            kept.append(st)
        pre.steps = kept
    except Exception as e:
        print(f"[policy] rename-step filter skipped: {e}", flush=True)

    import os
    if os.path.exists(args.socket):
        os.unlink(args.socket)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(args.socket)
    srv.listen(1)
    with open(args.ready_file, "w") as f:
        f.write(json.dumps({"cam_map": cam_map, "device": args.device}))
    print("[policy] READY", flush=True)

    conn, _ = srv.accept()
    while True:
        hdr = conn.recv(8)
        if not hdr:
            break
        (n,) = struct.unpack("<Q", hdr)
        payload = recv_exact(conn, n)
        req = np.load(io.BytesIO(payload))
        batch = {}
        for ds_key, pol_key in cam_map.items():
            img = req["img_" + ds_key.rsplit(".", 1)[-1]]  # front/top/wrist
            t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            batch[pol_key] = t.unsqueeze(0)
        batch["observation.state"] = torch.from_numpy(
            req["state"].astype(np.float32)).unsqueeze(0)
        batch["task"] = [args.task]
        batch = pre(batch)
        batch = {k: (v.to(args.device) if torch.is_tensor(v) else v)
                 for k, v in batch.items()}
        chunk_idx = int(req["chunk_idx"])
        seed_base = int(req["seed_base"])
        g = torch.Generator(device=args.device).manual_seed(
            seed_base * 1000 + chunk_idx)
        noise = torch.randn(
            (1, CHUNK, policy.config.max_action_dim), generator=g,
            device=args.device, dtype=batch["observation.state"].dtype)
        with torch.no_grad():
            chunk = policy.predict_action_chunk(batch, noise=noise)
        try:
            act = post({"action": chunk})["action"]
        except Exception:
            act = post(chunk)
        act = act[0].float().cpu().numpy()
        if act.shape[-1] > 6:
            act = act[:, :6]
        out = io.BytesIO()
        np.savez(out, chunk=act.astype(np.float32))
        data = out.getvalue()
        conn.sendall(struct.pack("<Q", len(data)) + data)
    conn.close()
    srv.close()


if __name__ == "__main__":
    main()
