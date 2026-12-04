"""Check that the body names used for the dwell contact census exist."""
import sys

import mujoco

for xml in sys.argv[1:]:
    m = mujoco.MjModel.from_xml_path(xml)
    out = {}
    for b in ("carton", "cube_a", "cube_b", "moving_jaw_so101_v1", "gripper"):
        out[b] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)
    print(xml.split("/")[-1], out)
