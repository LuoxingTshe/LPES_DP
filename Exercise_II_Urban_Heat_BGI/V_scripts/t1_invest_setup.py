"""Stage 2 – write InVEST Workbench parameter files for the Task 1 calibration runs.

One file per air-blending distance in cfg["invest"]["air_blending_candidates"]:
    V_scripts/invest/T1_r{distance}.invest.json
In the Workbench: Urban Cooling -> "Load parameters" (or drag the file onto the window) -> Run.
Input paths are relative to the JSON file, so the files work wherever the LPES folder is.
Only mandatory inputs are set; the optional cc weights are left out (defaults 0.6 / 0.2 / 0.2).
"""
import json
import os

INVEST_VERSION = "3.20.2"
MODEL_ID = "urban_cooling_model"


def relative_to(path, folder):
    """Path written with forward slashes, relative to the folder of the JSON file."""
    return os.path.relpath(path, folder).replace("\\", "/")


def run(cfg):
    out_dir = cfg["paths"]["processed"].parent / "V_scripts" / "invest"
    out_dir.mkdir(parents=True, exist_ok=True)
    processed = cfg["paths"]["processed"]
    p = cfg["invest"]

    common = {
        "workspace_dir": p["workspace"],   # "~" is expanded by InVEST when the file is loaded
        "lulc_raster_path": relative_to(processed / "T1_lulc_current_2m_BS.tif", out_dir),
        "ref_eto_raster_path": relative_to(processed / "T1_et0_BS.tif", out_dir),
        "aoi_vector_path": relative_to(processed / "T1_aoi_municipalities_BS.gpkg", out_dir),
        "biophysical_table_path": relative_to(processed / "T1_biophysical_table.csv", out_dir),
        "t_ref": str(p["t_ref"]),
        "uhi_max": str(p["uhi_max"]),
        "green_area_cooling_distance": str(p["green_area_cooling_distance"]),
        "cc_method": "factors",
        "do_energy_valuation": False,
        "do_productivity_valuation": False,
    }

    for distance in p["air_blending_candidates"]:
        args = dict(common)
        args["t_air_average_radius"] = str(distance)
        args["results_suffix"] = "r" + str(distance)        # outputs: T_air_r{distance}.tif etc.
        paramset = {"model_id": MODEL_ID, "invest_version": INVEST_VERSION, "args": args}
        path = out_dir / ("T1_r" + str(distance) + ".invest.json")
        path.write_text(json.dumps(paramset, indent=4, sort_keys=True), encoding="utf-8")
        print("  wrote", path.name)

    # Task 3 scenario runs: same parameters, scenario LULC, own workspace
    sc = cfg.get("scenario")
    if sc:
        lulc = processed / ("T3_" + sc["name"] + "_lulc_2m_BS.tif")
        for distance in sc["air_blending_runs"]:
            args = dict(common)
            args["workspace_dir"] = sc["workspace"]
            args["lulc_raster_path"] = relative_to(lulc, out_dir)
            args["t_air_average_radius"] = str(distance)
            args["results_suffix"] = sc["name"] + "_r" + str(distance)
            paramset = {"model_id": MODEL_ID, "invest_version": INVEST_VERSION, "args": args}
            path = out_dir / ("T3_" + sc["name"] + "_r" + str(distance) + ".invest.json")
            path.write_text(json.dumps(paramset, indent=4, sort_keys=True), encoding="utf-8")
            print("  wrote", path.name)
