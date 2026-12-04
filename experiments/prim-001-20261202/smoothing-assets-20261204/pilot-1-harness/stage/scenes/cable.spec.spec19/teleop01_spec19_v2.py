#!/usr/bin/env python3
"""Interactive-teleop driver core for cable_raised_clip__spec19 v1 (spec17-class clip redesign on the spec10 layout).

Method (per brief): closed-loop driving through the actuated interface only —
ctrl commands to the stock servos, PinchIK used as the driver's own aiming
aid (as in the family B'2 rig), NO state writes / teleports / welds after the
settled spawn snapshot is restored at the start of each attempt. Every phase
logs contacts (peg strikes included) honestly.

Scene pinned: cable_raised_clip__spec19_v2__v4cam.xml
sha256 adcf644dd325dffe82a4a8d5d663c84a9dc5d944cefb2d3222fd98ae7caeacbb
Stack: VM seat stack, MuJoCo 4.0.1 (torque-screen lane venv).
"""
import mujoco, numpy as np, json, pathlib, hashlib, sys

HERE = pathlib.Path(__file__).parent
WS = HERE.parent
PILOT = pathlib.Path.home()/"workspace/cable-raised-task-20261129/pilot"
SCENE = pathlib.Path(__file__).parent/"cable_raised_clip__spec19_v2__v4cam.xml"
PINNED_SHA = "adcf644dd325dffe82a4a8d5d663c84a9dc5d944cefb2d3222fd98ae7caeacbb"
sys.path.insert(0, str(pathlib.Path(__file__).parent/"scan"))
import ik3; ik3.HI5 = np.array([1.91986, 1.74533, 1.05, 1.78024, 2.84121])
from ik3 import PinchIK

FOLDED = np.array([0, -1.745329252, -1.308996939, 1.570796327, 0, 1.2])
SUB = 20  # physics steps per control update

def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

class Seat:
    def __init__(self):
        assert sha(SCENE) == PINNED_SHA, "scene hash mismatch"
        self.m = mujoco.MjModel.from_xml_path(str(SCENE))
        self.ik = PinchIK(self.m)
        m = self.m
        jaw_bids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("gripper", "moving_jaw_so101_v1")}
        self.jawset = {i for i in range(m.ngeom) if int(m.geom_bodyid[i]) in jaw_bids}
        arm_bids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("base","shoulder","upper_arm","lower_arm","wrist","gripper","moving_jaw_so101_v1")}
        self.armset = {i for i in range(m.ngeom) if int(m.geom_bodyid[i]) in arm_bids}
        self.cableset = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"cable_seg_{i}_geom") for i in range(27)}
        self.peg = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "peg_post")
        self.usb_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "usb_geom")
        self.armgeoms = set()
        for i in range(m.ngeom):
            bid = m.geom_bodyid[i]
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if nm in ("base","shoulder","upper_arm","lower_arm","wrist","gripper","fixed_jaw","moving_jaw") or "jaw" in nm or "arm" in nm:
                self.armgeoms.add(i)
        self.d = mujoco.MjData(m)
        self.pd = mujoco.MjData(m)
        self.trace = []       # ctrl per control update (6,)
        self.events = []      # contact/fault log
        self.step_no = 0

    # ---------- state ----------
    def settle(self, steps=4000):
        d, m = self.d, self.m
        d.qpos[:6] = FOLDED; d.ctrl[:] = FOLDED
        mujoco.mj_forward(m, d)
        for _ in range(steps): mujoco.mj_step(m, d)
        self.spawn = (d.qpos.copy(), d.qvel.copy(), d.act.copy(), float(d.time))
        return self.spawn

    def reset(self):
        d = self.d
        qpos, qvel, act, t = self.spawn
        d.qpos[:] = qpos; d.qvel[:] = qvel; d.act[:] = act; d.time = t
        d.ctrl[:] = FOLDED
        mujoco.mj_forward(self.m, d)
        self.trace = []; self.events = []; self.step_no = 0

    # ---------- reads ----------
    def seg_centre(self, i, d=None):
        d = d or self.d
        bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"cable_seg_{i}")
        R = d.xmat[bid].reshape(3, 3)
        return d.xpos[bid] + R @ np.array([0.014305527/2, 0, 0])
    def run_centre(self, a, b): return 0.5*(self.seg_centre(a) + self.seg_centre(b))
    def plug_pos(self):
        bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "usb")
        R = self.d.xmat[bid].reshape(3, 3)
        return self.d.xpos[bid] + R @ np.array([0.0105, 0, 0.0015]), R
    def pinch(self): return self.ik.pinch(self.d)[0]
    def contacts(self):
        """counts: jaw-cable (body-based jaw assembly), jaw-peg, arm-peg,
        nonjaw_arm_cable (D2 fault class), jaw-other names"""
        out = {"jaw_cable": 0, "jaw_peg": 0, "arm_peg": 0, "nonjaw_arm_cable": 0, "jaw_pairs": {}, "jaw_cable_segs": {}}
        for c in self.d.contact:
            g = {int(c.geom1), int(c.geom2)}
            if self.peg in g and g & self.armset: out["arm_peg"] += 1
            if (g & self.armset) and (g & self.cableset) and not (g & self.jawset): out["nonjaw_arm_cable"] += 1
            if g & self.jawset:
                other = [x for x in g if x not in self.jawset]
                nm = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, other[0]) if other else "jaw-jaw"
                out["jaw_pairs"][nm] = out["jaw_pairs"].get(nm, 0) + 1
                if g & self.cableset:
                    out["jaw_cable"] += 1
                    out["jaw_cable_segs"][nm] = out["jaw_cable_segs"].get(nm, 0) + 1
                if self.peg in g: out["jaw_peg"] += 1
        return out
    def worst_pen(self):
        w = 0.0
        for c in self.d.contact: w = min(w, float(c.dist))
        return 1000*w

    # ---------- driving ----------
    def _step_block(self, ctrl6, tag):
        d, m = self.d, self.m
        ctrl6 = np.asarray(ctrl6, float).copy()
        if getattr(self, "rate_cap", None) is not None:
            prev = d.ctrl[:6].copy()
            delta = ctrl6[:5] - prev[:5]
            ctrl6[:5] = prev[:5] + np.clip(delta, -self.rate_cap, self.rate_cap)
        d.ctrl[:6] = ctrl6
        self.trace.append(ctrl6.copy())
        peg_before = self.contacts()["arm_peg"]
        for _ in range(SUB):
            mujoco.mj_step(m, d)
            self.step_no += 1
            if not np.all(np.isfinite(d.qpos)):
                self.events.append({"step": self.step_no, "tag": tag, "fault": "nonfinite qpos"})
                raise RuntimeError("nonfinite state")
        c = self.contacts()
        if c["arm_peg"] > 0:
            self.events.append({"step": self.step_no, "tag": tag, "arm_peg_contacts": c["arm_peg"],
                                "jaw_pairs": c["jaw_pairs"]})

    def drive_q(self, q_target6, n, tag, grip_from=None, grip_to=None):
        """Interpolate ctrl from current to q_target6 over n control updates."""
        q0 = self.d.ctrl[:6].copy(); qt = np.asarray(q_target6, float).copy()
        if grip_from is not None: q0[5] = grip_from
        if grip_to is not None: qt[5] = grip_to
        for i in range(n):
            a = (i+1)/n
            self._step_block(q0 + a*(qt-q0), tag)
        return self.pinch()

    def drive_pinch(self, target_fn, n, tag, grip=None, seed=None):
        """Closed-loop pinch-IK drive like the family rig: re-solve every 10
        control updates, chain the seed, ramp ctrl toward the solution."""
        st = {"seed": seed if seed is not None else np.array([-0.165, -0.001, 1.0, 0.596, -1.647]),
              "qf": None, "qt": None, "bs": -10**9}
        for i in range(n):
            if i % 10 == 0 or st["qt"] is None:
                full = self.d.qpos[:].copy()
                q, err, F, M = self.ik.solve(self.pd, target_fn(), st["seed"], full)
                st["seed"] = q[:5]; st["qf"] = self.d.ctrl[:6].copy(); st["qt"] = q; st["bs"] = i
            a = min(1.0, (i - st["bs"] + 1)/10.0)
            ctrl = st["qf"] + a*(st["qt"] - st["qf"])
            if grip is not None: ctrl[5] = grip
            self._step_block(ctrl, tag)
        return st["seed"]

    def hold(self, n, tag, grip=None):
        ctrl = self.d.ctrl[:6].copy()
        if grip is not None: ctrl[5] = grip
        for _ in range(n): self._step_block(ctrl, tag)
