"""Exercise III – standalone (ground-mounted) PV siting MCDA for the canton of Bern.

Run from the LPES folder:
    python Exercise_III_PV_Siting               # all stages that exist
    python Exercise_III_PV_Siting --stages 1 2  # selected stages
"""
from pathlib import Path
import argparse
import importlib
import yaml

HERE = Path(__file__).resolve().parent

# Stage number -> module in V_scripts (modules are imported only when their stage runs)
STAGES = {
    0: "t0_export",        # gdb rasters -> GeoTIFF (needs a full GDAL: brew install gdal)
    1: "t1_prep",          # read gdb, rasterise vector layers to the 50 m snap grid, slope/aspect
    2: "t2_exclusion",     # exclusion raster, key figures vs ARE
    3: "t3_suitability",   # criteria, normalisation, weighted sum per scenario
    4: "t4_sites",         # threshold -> regions -> >= 5 ha -> mean score -> top 50
    5: "t5_compare_are",   # agreement with are_pruefenswerte_gebiete, portfolio map page 3
    6: "t6_portfolio",     # area-of-interest maps and the filled portfolio deck
    7: "t7_simplex_probe", # extension: LandSimplex-style reverse probe of the national-interest sites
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", type=int, nargs="+", default=list(STAGES))
    ap.add_argument("--config", default=HERE / "cfg.yaml")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    for s in args.stages:
        module = importlib.import_module("V_scripts." + STAGES[s])
        print(f"== Stage {s}: {STAGES[s]}")
        module.run(cfg)
