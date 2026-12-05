#!/usr/bin/env python
"""Closed-loop eval — compose frames/*.jpg (top|front|wrist grid) to mp4."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import av


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=20)
    args = ap.parse_args()
    files = sorted(Path(args.frames).glob("frame_*.jpg"))
    assert files, "no frames"
    first = np.asarray(Image.open(files[0]))
    h, w = first.shape[:2]
    container = av.open(args.out, mode="w")
    stream = container.add_stream("libx264", rate=args.fps)
    stream.width, stream.height = w, h
    stream.pix_fmt = "yuv420p"
    for fp in files:
        frame = av.VideoFrame.from_ndarray(
            np.asarray(Image.open(fp)), format="rgb24")
        for pkt in stream.encode(frame):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()
    print(f"encoded {len(files)} frames -> {args.out}")


if __name__ == "__main__":
    main()
