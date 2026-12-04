#!/usr/bin/env python3
"""Smooth-resolve pilot — whole-trajectory smoothness measures.

Uses the slicing pilot's own kin_measures, imported unmodified from
slicing-pilot-20261203/work/slice.py, on the 5 arm joints of a 20 Hz
command stream (period 0.05 s) — the identical measurement the slicing
pilot applied per segment, applied here to the whole stream.
Usage: measure.py <traj.npz> [more.npz ...]  -> JSON lines on stdout.
"""
import importlib.util
import json
import sys

import numpy as np

SLICE = "<workspace>/research_notes/primitive-grid-search-20261202/slicing-pilot-20261203/work/slice.py"


def load_kin():
    spec = importlib.util.spec_from_file_location("slicing_slice", SLICE)
    mod = importlib.util.module_from_spec(spec)
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(mod)  # slice.py re-runs its own main on import; its prints are not ours
    return mod.kin_measures


def measure(path, kin_measures):
    d = np.load(path, allow_pickle=True)
    gt = np.asarray(d["gt"], float)
    m = kin_measures(gt[:, :5], 0.05)
    m["n_frames"] = int(len(gt))
    m["duration_s"] = round(len(gt) * 0.05, 2)
    return m


if __name__ == "__main__":
    km = load_kin()
    for p in sys.argv[1:]:
        out = measure(p, km)
        out["file"] = p
        print(json.dumps(out))
