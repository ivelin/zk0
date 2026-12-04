import mujoco, numpy as np

LO5 = np.array([-1.91986, -1.83260, -1.69, -1.65806, -2.74385])
HI5 = np.array([ 1.91986,  1.74533,  1.91986, 1.78024, 2.84121])

def tip_ids(m):
    """Distal tip geom ids: local x < -0.045 in the folded reference pose."""
    d = mujoco.MjData(m)
    d.qpos[:6] = [0, -1.745329252, -1.308996939, 1.570796327, 0, 1.2]
    mujoco.mj_forward(m, d)
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    sp = d.site_xpos[sid]; R = d.site_xmat[sid].reshape(3, 3)
    fixed, moving = [], []
    for i in range(m.ngeom):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if n.startswith("fixed_jaw_mesh"): lst = fixed
        elif n.startswith("moving_jaw_mesh"): lst = moving
        else: continue
        loc = (d.geom_xpos[i] - sp) @ R
        if loc[0] < -0.045: lst.append(i)
    return fixed, moving

class PinchIK:
    def __init__(self, m):
        self.m = m; self.fixed, self.moving = tip_ids(m)
    def pinch(self, d):
        F = d.geom_xpos[self.fixed].mean(0); M = d.geom_xpos[self.moving].mean(0)
        return (F + M) / 2, F, M
    def solve(self, pd, desired, seed_q, seed_full, iters=120):
        m = self.m; pd.qpos[:] = seed_full; pd.qpos[:5] = seed_q
        mujoco.mj_kinematics(m, pd)
        for it in range(iters):
            P, F, M = self.pinch(pd); ep = desired - P
            if np.linalg.norm(ep) < 0.002: break
            J = np.zeros((3, 5)); h = 1e-4; q0 = pd.qpos[:5].copy()
            for j in range(5):
                pd.qpos[j] = q0[j] + h; mujoco.mj_kinematics(m, pd)
                J[:, j] = (self.pinch(pd)[0] - P) / h
                pd.qpos[j] = q0[j]
            mujoco.mj_kinematics(m, pd)
            dq = J.T @ np.linalg.solve(J @ J.T + 0.02*np.eye(3), ep)
            dq = np.clip(dq, -0.1, 0.1)
            pd.qpos[:5] = np.clip(q0 + dq, LO5, HI5)
            mujoco.mj_kinematics(m, pd)
        P, F, M = self.pinch(pd)
        return pd.qpos[:6].copy(), float(np.linalg.norm(desired - P)), F, M
