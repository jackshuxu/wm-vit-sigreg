"""Leave-one-out ablation of the submitted model (config.json), for the report.

Every variant changes one thing and keeps the rest of config.json. Each run holds out every 10th episode
(val_every=10, the local judge's episodes), trains to step 5,000 of the 10,000-step schedule like the submission,
and is exported from its EMA weights. Three seeds per variant.

    python ablation/ablate.py write              # ablation/cfgs/<variant>_s<seed>.json and ablation/runs.txt
    python ablation/ablate.py table DIR          # mean over seeds from DIR/<run>/score.json (score_onnx.py --out)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = dict(json.loads((HERE.parent / "config.json").read_text()), val_every=10, stop_at=5000, snap_every=0)
SEEDS = (0, 1, 2)

VARIANTS = {
    "full": {},
    "no_temporal_infonce": {"w_nce_t": 0.0},
    "no_horizon_infonce": {"w_nce": 0.0},
    "no_planning_loss": {"w_act": 0.0},
    "no_inverse_heads": {"w_inv": 0.0, "w_inv_cycle": 0.0},
    "no_clip_sigreg": {"lam_t": 0.0},
    "mixed_batch_sigreg": {"sig_per_env": False},
    "no_keypoints": {"kp": 0, "kp_skip": False},
    "plain_mlp_predictor": {"pred_film": False},
    "plain_patch_vit": {"stem": "patch"},
    "no_pred_dropout": {"pred_drop": 0.0},
}


def names():
    return [f"{v}_s{s}" for v in VARIANTS for s in SEEDS]


def write():
    out = HERE / "cfgs"
    out.mkdir(exist_ok=True)
    for v, change in VARIANTS.items():
        for s in SEEDS:
            (out / f"{v}_s{s}.json").write_text(json.dumps(dict(BASE, **change, seed=s)) + "\n")
    (HERE / "runs.txt").write_text("\n".join(names()) + "\n")
    print(f"{len(names())} runs")


def table(root):
    root = Path(root)
    tasks = ["wall_pos", "maze_pos", "maze_vel", "wall_inv", "maze_inv", "wall_plan", "maze_plan", "score"]
    rows = {}
    for n in names():
        f = root / n / "score.json"
        if not f.exists():
            continue
        v = n.rsplit("_s", 1)[0]
        for key, r in json.loads(f.read_text()).items():
            rows.setdefault((v, key.rsplit(":", 1)[1]), []).append(r["normalized"])
    full = {sp: sum(r["score"] for r in rows[("full", sp)]) / len(rows[("full", sp)])
            for sp in ("A", "B") if ("full", sp) in rows}
    print(f"{'variant':22s} {'sp':2s} {'n':>1s} " + " ".join(f"{t:>9s}" for t in tasks) + "  vs full  seeds")
    for v in VARIANTS:
        for sp in ("A", "B"):
            rs = rows.get((v, sp))
            if not rs:
                continue
            mean = {t: sum(r[t] for r in rs) / len(rs) for t in tasks}
            d = mean["score"] - full.get(sp, float("nan"))
            seeds = " ".join(f"{r['score']:.3f}" for r in rs)
            print(f"{v:22s} {sp:2s} {len(rs)} " + " ".join(f"{mean[t]:9.3f}" for t in tasks) + f"  {d:+.3f}  {seeds}")


if __name__ == "__main__":
    {"write": write, "table": lambda: table(sys.argv[2])}[sys.argv[1]]()
