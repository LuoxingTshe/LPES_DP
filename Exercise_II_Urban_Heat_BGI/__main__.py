"""Exercise II – urban heat and blue-green infrastructure in Basel (InVEST Urban Cooling).

The InVEST runs themselves are done in the Workbench GUI; these stages prepare its inputs
and analyse its outputs.

Run from the LPES folder:
    python Exercise_II_Urban_Heat_BGI               # all stages
    python Exercise_II_Urban_Heat_BGI --stages 1    # selected stages
"""
from pathlib import Path
import argparse
import yaml

from V_scripts import t1_prep, t1_invest_setup, t1_calibration, t1_results, t2_bivariate, t3_siting, t3_site_map, t3_scenario, t3_benefit

HERE = Path(__file__).resolve().parent
STAGES = {1: t1_prep, 2: t1_invest_setup, 3: t1_calibration, 4: t1_results, 5: t2_bivariate, 6: t3_siting, 7: t3_site_map, 8: t3_scenario, 9: t3_benefit}


def load_cfg(path=HERE / "cfg.yaml"):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["paths"] = {k: (path.parent / v).resolve() for k, v in cfg["paths"].items()}
    for k, p in cfg["paths"].items():
        if k != "raw":
            p.mkdir(parents=True, exist_ok=True)
    return cfg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", type=int, nargs="+", default=list(STAGES))
    ap.add_argument("--config", default=HERE / "cfg.yaml")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    for s in args.stages:
        print(f"== Stage {s}: {STAGES[s].__name__}")
        STAGES[s].run(cfg)
