"""Stage 6 – Task 3 site selection: where do the priority hectares lie, and which of these Wohnviertel are low-income?

Priority hectares = bivariate class "high cooling deficit x many residents 65+" (Task 2).
Low income = median net income per tax assessment below the cantonal median (tax statistics).

Outputs:
    VI_outputs/tables/T3_wohnviertel_priority.csv   per Wohnviertel: priority hectares, residents 65+ in them, income
    VI_outputs/maps/T3_siting_BS.png                priority hectares + Wohnviertel outlines, low-income Wohnviertel hatched
"""
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from V_scripts import plotting

PRIORITY_COLOUR = "#574249"   # same as the top-right cell of the bivariate legend
OTHER_COLOUR = "#e8e8e8"
CANTON_CODE = 99


def load_wohnviertel(cfg, crs):
    wv = gpd.read_file(cfg["paths"]["raw"] / cfg["files"]["wohnviertel"]).to_crs(crs)
    wv["wov_code"] = wv["wov_id"].astype(int)
    return wv[["wov_code", "wov_name", "gemeinde_name", "geometry"]]


def load_income(cfg):
    tax = pd.read_csv(cfg["paths"]["raw"] / cfg["files"]["tax"], sep=";")
    tax = tax[tax["Steuerjahr"] == cfg["task3"]["tax_year"]]
    col = cfg["task3"]["income_column"]
    canton = float(tax.loc[tax["Wohnviertel"] == CANTON_CODE, col].iloc[0])
    tax = tax[tax["Wohnviertel"] != CANTON_CODE][["Wohnviertel", col]].rename(
        columns={"Wohnviertel": "wov_code", col: "income_median"})
    tax["low_income"] = tax["income_median"] < canton
    print("  cantonal median net income", cfg["task3"]["tax_year"], ":", int(canton), "CHF")
    return tax, canton


def run(cfg):
    hect = gpd.read_file(cfg["paths"]["processed"] / "T2_hectares_BS.gpkg")
    wv = load_wohnviertel(cfg, hect.crs)
    income, canton = load_income(cfg)

    centres = hect.copy()
    centres["geometry"] = hect.geometry.centroid
    joined = gpd.sjoin(centres, wv[["wov_code", "geometry"]], how="left", predicate="within")
    hect["wov_code"] = joined["wov_code"].to_numpy()
    hect["priority"] = hect["biv_class"] == cfg["task3"]["priority_class"]

    per_wv = hect.groupby("wov_code").agg(
        hectares=("priority", "size"),
        priority_hectares=("priority", "sum"),
        residents_65plus=("elderly", "sum"),
    ).reset_index()
    pri = hect[hect["priority"]].groupby("wov_code").agg(
        priority_65plus=("elderly", "sum"), priority_mean_tair=("tair", "mean"),
        priority_mean_deficit=("heat", "mean")).reset_index()
    table = (wv.drop(columns="geometry").merge(per_wv, on="wov_code", how="left")
             .merge(pri, on="wov_code", how="left").merge(income, on="wov_code", how="left"))
    table = table.fillna({"priority_hectares": 0, "priority_65plus": 0})
    table["priority_share_pct"] = 100 * table["priority_hectares"] / table["hectares"]
    table["share_of_all_priority_65plus_pct"] = 100 * table["priority_65plus"] / table["priority_65plus"].sum()
    table = table.sort_values("priority_65plus", ascending=False).round(2)
    table.to_csv(cfg["paths"]["tables"] / "T3_wohnviertel_priority.csv", index=False)
    print(table[["wov_code", "wov_name", "priority_hectares", "priority_65plus", "share_of_all_priority_65plus_pct",
                 "priority_share_pct", "income_median", "low_income"]].to_string(index=False))

    # map
    wv_map = wv.merge(income, on="wov_code")
    fig, ax = plt.subplots(figsize=(10, 8.5))
    hect[~hect["priority"]].plot(ax=ax, color=OTHER_COLOUR, edgecolor="none")
    hect[hect["priority"]].plot(ax=ax, color=PRIORITY_COLOUR, edgecolor="none")
    wv_map[wv_map["low_income"]].plot(ax=ax, facecolor="none", edgecolor="#b8431a", hatch="////", linewidth=0)
    wv_map.boundary.plot(ax=ax, color="#2c2c2a", linewidth=0.6)
    for _, r in wv_map.iterrows():
        p = r.geometry.representative_point()
        ax.annotate(r["wov_name"], (p.x, p.y), fontsize=6.5, ha="center", color="#2c2c2a",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    handles = [Patch(color=PRIORITY_COLOUR, label="priority hectare (high cooling deficit × many 65+)"),
               Patch(color=OTHER_COLOUR, label="other residential hectare"),
               Patch(facecolor="none", edgecolor="#b8431a", hatch="////",
                     label=f"median net income < cantonal median ({int(canton):,} CHF, {cfg['task3']['tax_year']})")]
    ax.legend(handles=handles, loc="lower right", fontsize=8, frameon=True)
    plotting.add_map_furniture(ax, corner="lower left")
    ax.set_title("Where cooling is most needed: priority hectares and low-income Wohnviertel", loc="left", fontsize=12)
    plotting.add_note(ax, "Priority = top tercile of both cooling deficit (1 − HM) and residents 65+ per ha (Task 2). "
                      "Income: Steuerstatistik Basel-Stadt, median Reineinkommen per assessment. LV95.")
    ax.set_axis_off()
    fig.savefig(cfg["paths"]["maps"] / "T3_siting_BS.png", dpi=250, bbox_inches="tight")
    plt.close(fig)
