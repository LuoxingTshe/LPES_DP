"""Exercise IV – least-cost connectivity for the hedgehog in Zürich-Oerlikon.

Run from the LPES folder:
    python Exercise_IV               # all stages that exist
    python Exercise_IV --stages 1 2  # selected stages
"""
from pathlib import Path
import argparse
import importlib
import yaml

HERE = Path(__file__).resolve().parent

# Stage number -> module in V_scripts (imported only when its stage runs)
STAGES = {
    1: "t1_prep",           # land cover -> resistance raster (2 m) and source habitat patches
    2: "t2_connectivity",   # cost-distance, least-cost paths between patches, bottlenecks, maps
}


def load_cfg(path=HERE / "cfg.yaml"):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["paths"] = {k: (path.parent / v).resolve() for k, v in cfg["paths"].items()}
    for k, p in cfg["paths"].items():
        if k != "raw":
            p.mkdir(parents=True, exist_ok=True)
    return cfg


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(HERE))
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", type=int, nargs="+", default=list(STAGES))
    ap.add_argument("--config", default=HERE / "cfg.yaml")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    for s in args.stages:
        module = importlib.import_module("V_scripts." + STAGES[s])
        print(f"== Stage {s}: {STAGES[s]}")
        module.run(cfg)
