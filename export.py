"""Export trained weights to the challenge's ONNX format.

    python export.py runs/main/final.pt model.onnx            # EMA weights, first 768 dims, float16 storage

Inputs: frames float32 [64, 3, 3, 64, 64] in [0, 1], actions float32 [64, 5, 10]; output z float32 [64, 6, 768].
Large weights are stored as float16 with a Cast back to float32 (inference still runs in float32), which keeps the
file under the 20 MiB cap. Check the result with the challenge's `test_submission.py` before uploading.
"""

from __future__ import annotations

import argparse
import copy
import os

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

from model import ADIM, HIST, HORIZON, SIZE, Exported, build


def export_onnx(model, path):
    m = copy.deepcopy(model).eval().to("cpu").float()
    frames = torch.rand(64, HIST, 3, SIZE, SIZE)
    actions = torch.randn(64, HORIZON, ADIM)
    torch.onnx.export(m, (frames, actions), str(path), input_names=["frames", "actions"], output_names=["z"],
                      opset_version=17, dynamo=False)


def to_fp16_storage(src, dst, min_elems=4096):
    """Store float32 initializers with >= min_elems entries as float16 plus a Cast node back to float32."""
    m = onnx.load(src)
    g = m.graph
    new_inits, casts = [], []
    for init in g.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size >= min_elems:
            h = numpy_helper.from_array(arr.astype(np.float16), init.name + "__fp16")
            new_inits.append(h)
            casts.append(helper.make_node("Cast", [h.name], [init.name], to=TensorProto.FLOAT,
                                          name=init.name + "__cast"))
        else:
            new_inits.append(init)
    del g.initializer[:]
    g.initializer.extend(new_inits)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodes)
    onnx.checker.check_model(m)
    onnx.save(m, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="final.pt or a snapshot from train.py")
    ap.add_argument("out", help="output .onnx")
    ap.add_argument("--online", action="store_true", help="export the online weights instead of the EMA weights")
    ap.add_argument("--fp32", action="store_true", help="keep float32 storage (about 31 MiB, over the size cap)")
    args = ap.parse_args()
    s = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = s["cfg"]
    model = build(cfg)
    model.load_state_dict(s["model"] if args.online else s["ema"])
    keep = cfg["dim"]  # drop the keypoint skip dims
    if args.fp32:
        export_onnx(Exported(model, keep), args.out)
    else:
        tmp = args.out + ".fp32.tmp"
        export_onnx(Exported(model, keep), tmp)
        to_fp16_storage(tmp, args.out)
        os.remove(tmp)
    print(f"step {s['step']} -> {args.out} ({os.path.getsize(args.out) / 2 ** 20:.2f} MiB)")


if __name__ == "__main__":
    main()
