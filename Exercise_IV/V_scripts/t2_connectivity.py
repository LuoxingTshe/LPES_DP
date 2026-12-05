"""Stage 2 – cost-distance, least-cost paths (LCPs) between source patches, bottlenecks (Task 2).

Cost model
    Moving through a cell costs resistance x metres; a diagonal step is sqrt(2) longer
    (skimage.graph.MCP_Geometric). Cost units: "resistance-metres".

Steps
    1. cost-distance from all source patches at once -> the map asked for in Task 2
    2. one cost-distance run per patch -> least cost from every patch to every other patch (= LCP cost)
    3. links with LCP cost <= budget are "feasible"; feasible links form sub-networks (graph components)
    4. network backbone = minimum spanning forest of the feasible links (drawn on the map)
    5. bridges = the cheapest links that would join the sub-networks (minimum spanning tree over the
       sub-networks, using the cheapest patch-to-patch LCP between each pair of sub-networks)
    6. bottlenecks = stretches of a bridge LCP through cells with resistance >= bottleneck_min_resistance;
       they are ranked by the cost they add -> candidate places for NbS (Task 3)

Outputs (IV_data_processed)
    T2_cost_distance.tif          cumulative cost to the nearest source patch (float32)
    T2_network.gpkg               layers: links (backbone LCPs), bridges (bridge LCPs), bottlenecks
Outputs (VI_outputs)
    tables/T2_links.csv           all patch pairs: LCP cost, feasible yes/no, sub-network of each patch
    tables/T2_bridges.csv         bridge LCPs: cost, length, mean resistance along the path
    tables/T2_bottlenecks.csv     bottleneck stretches: bridge, length, max resistance, added cost, location
    tables/T2_indicators.csv      connectivity indicators of the scenario (used again in Task 3)
    maps/T2_cost_distance.png     cost-distance with backbone, bridges and bottlenecks
"""
import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from scipy import ndimage
from shapely.geometry import LineString
from skimage.graph import MCP_Geometric

from V_scripts import utils


# ---------------------------------------------------------------- cost-distance
def patch_edges(patches, pid):
    """Boundary cells of one patch (starting cells; the inside of a patch costs nothing anyway)."""
    inside = patches == pid
    edge = inside & ~ndimage.binary_erosion(inside)
    return list(zip(*np.nonzero(edge)))


def all_pairs(mcp, patches):
    """Step 2: LCP cost and end cell from every patch to every other patch.

    cost[i, j] = least cost from patch i to patch j; end[i][j] = cell of patch j where that path ends.
    The link cost of a pair is taken from the run of the lower id (MCP costs are almost symmetric).
    """
    ids = np.arange(1, patches.max() + 1)
    n = len(ids)
    cost = np.full((n, n), np.inf)
    end = {}
    for i in ids:
        cd, _ = mcp.find_costs(patch_edges(patches, i))
        cost[i - 1] = ndimage.minimum(cd, patches, ids)
        end[i] = ndimage.minimum_position(cd, patches, ids)
    return cost, end


_last_source = {"id": None}


def trace(mcp, patches, i, end_cell):
    """LCP from patch i to end_cell as an (n, 2) array of row/col (reruns MCP only when the source changes)."""
    if _last_source["id"] != i:
        mcp.find_costs(patch_edges(patches, i))
        _last_source["id"] = i
    return np.array(mcp.traceback(end_cell))


# ---------------------------------------------------------------- network
def build_network(cost, area_ha, budget, min_component_ha):
    """Step 3–5: feasible graph, sub-networks, backbone, bridges."""
    n = cost.shape[0]
    g_all = nx.Graph()
    g_all.add_nodes_from(range(1, n + 1))
    links = []
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            c = cost[i - 1, j - 1]
            links.append((i, j, c))
            if c <= budget:
                g_all.add_edge(i, j, weight=c)

    components = sorted(nx.connected_components(g_all), key=lambda c: -sum(area_ha[p] for p in c))
    comp_of = {p: k + 1 for k, comp in enumerate(components) for p in comp}
    backbone = nx.minimum_spanning_tree(g_all, weight="weight")

    # cheapest patch pair between every two sub-networks (only sub-networks >= min_component_ha)
    comp_ha = {k + 1: sum(area_ha[p] for p in comp) for k, comp in enumerate(components)}
    g_comp = nx.Graph()
    best = {}
    for i, j, c in links:
        a, b = comp_of[i], comp_of[j]
        if a == b or not np.isfinite(c) or comp_ha[a] < min_component_ha or comp_ha[b] < min_component_ha:
            continue
        key = (min(a, b), max(a, b))
        if key not in best or c < best[key][2]:
            best[key] = (i, j, c)
    for (a, b), (i, j, c) in best.items():
        g_comp.add_edge(a, b, weight=c, pair=(i, j))
    bridge_tree = nx.minimum_spanning_tree(g_comp, weight="weight")
    bridges = [(d["pair"][0], d["pair"][1], d["weight"], a, b) for a, b, d in bridge_tree.edges(data=True)]
    return links, components, comp_of, backbone, bridges


def bottleneck_stretches(path, resistance, g, min_res):
    """Step 6: consecutive cells of a path with resistance >= min_res -> one stretch each."""
    res_on_path = resistance[path[:, 0], path[:, 1]]
    hot = res_on_path >= min_res
    labels, n = ndimage.label(hot)
    step = np.r_[0, np.hypot(*np.diff(path, axis=0).T)] * g["res"]   # metres between consecutive cells
    rows = []
    for k in range(1, n + 1):
        idx = np.nonzero(labels == k)[0]
        cells = path[idx]
        rows.append({
            "length_m": float(step[idx].sum() + g["res"]),
            "max_resistance": float(res_on_path[idx].max()),
            "added_cost": float((res_on_path[idx] * g["res"]).sum()),
            "E": float(g["xs"][cells[:, 1]].mean()),
            "N": float(g["ys"][cells[:, 0]].mean()),
            "geometry": line_from_path(cells, g) if len(cells) > 1 else None,
        })
    return rows


def line_from_path(path, g):
    return LineString(zip(g["xs"][path[:, 1]], g["ys"][path[:, 0]]))


# ---------------------------------------------------------------- outputs
def indicators(cost, area_ha, components, bridges, budget):
    n = cost.shape[0]
    upper = cost[np.triu_indices(n, 1)]
    total = sum(area_ha.values())
    largest = sum(area_ha[p] for p in components[0])
    return pd.DataFrame([
        ("source patches", n, ""),
        ("habitat in source patches (ha)", round(total, 1), ""),
        ("feasible links (LCP cost <= budget)", int((upper <= budget).sum()), f"budget = {budget:,}"),
        ("sub-networks", len(components), "groups of patches joined by feasible links"),
        ("habitat in largest sub-network (ha)", round(largest, 1), ""),
        ("habitat in largest sub-network (%)", round(100 * largest / total, 1), ""),
        ("mean LCP cost to nearest other patch", round(float(np.mean(np.min(cost + np.diag([np.inf] * n), axis=1))), 0), ""),
        ("bridges needed to join all sub-networks", len(bridges), "sub-networks >= min_component_ha only"),
        ("total cost of these bridges", round(sum(b[2] for b in bridges), 0), "lower = better connected"),
    ], columns=["indicator", "value", "note"])


def plot_map(cd, patches, comp_raster, links_gdf, bridges_gdf, bottle_gdf, g, path, title):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(11, 11), dpi=150)
    shown = np.where(patches > 0, np.nan, np.maximum(cd, 1))
    im = ax.imshow(shown, extent=g["extent"], cmap="magma_r", norm=LogNorm(10, max(1e5, np.nanmax(shown))),
                   interpolation="nearest")
    ax.imshow(np.where(patches > 0, 1, np.nan), extent=g["extent"], cmap="Greens", vmin=0, vmax=1.6,
              interpolation="nearest")
    ax.contour(g["xs"], g["ys"], comp_raster, levels=np.arange(0.5, comp_raster.max() + 1), colors="#14532d",
               linewidths=0.5)
    if len(links_gdf):
        links_gdf.plot(ax=ax, color="#38bdf8", linewidth=1.2)
    if len(bridges_gdf):
        bridges_gdf.plot(ax=ax, color="#2563eb", linewidth=2.2, linestyle="--")
    top = bottle_gdf[bottle_gdf["rank_in_bridge"] == 1]
    if len(top):
        ax.scatter(top["E"], top["N"], s=90, facecolor="#facc15", edgecolor="black", zorder=5)
        for _, r in top.iterrows():
            ax.annotate(f"B{int(r['bridge'])}", (r["E"], r["N"]), xytext=(5, 5), textcoords="offset points",
                        fontsize=8, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("cost-distance to nearest source patch (resistance × m)", fontsize=8)
    handles = [
        Line2D([], [], color="#4d9e4d", lw=6, label="source patch (habitat ≥ 1 ha)"),
        Line2D([], [], color="#38bdf8", lw=1.5, label="feasible LCP (backbone)"),
        Line2D([], [], color="#2563eb", lw=2.2, ls="--", label="bridge LCP between sub-networks"),
        Line2D([], [], marker="o", color="none", markerfacecolor="#facc15", markeredgecolor="black", ms=9,
               label="main bottleneck of each bridge"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=7, framealpha=0.9)
    utils.decorate(ax, g, title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(cfg, scenario="baseline", resistance_path=None):
    """scenario / resistance_path let Task 3 rerun the same analysis on an NbS resistance raster."""
    g = utils.grid(cfg)
    prof = utils.profile(g)
    processed, tables, maps = cfg["paths"]["processed"], cfg["paths"]["tables"], cfg["paths"]["maps"]
    con = cfg["connectivity"]
    tag = "T2" if scenario == "baseline" else "T3_" + scenario

    resistance, _ = utils.read_tif(resistance_path or processed / "T1_resistance.tif")
    patches, _ = utils.read_tif(processed / "T1_patches.tif")
    area_ha = dict(pd.read_csv(tables / "T1_patches.csv")[["patch", "area_ha"]].values)
    area_ha = {int(k): v for k, v in area_ha.items()}
    mcp = MCP_Geometric(resistance.astype("float64") * g["res"])

    # 1. cost-distance from all patches
    starts = [cell for pid in range(1, patches.max() + 1) for cell in patch_edges(patches, pid)]
    cd, _ = mcp.find_costs(starts)
    cd = cd.copy()                     # MCP reuses its result array on the next run -> keep our own copy
    cd[patches > 0] = 0
    utils.save_tif(cd.astype("float32"), processed / f"{tag}_cost_distance.tif", prof)

    # 2.–5. pairwise LCP costs and network
    cost, end = all_pairs(mcp, patches)
    links, components, comp_of, backbone, bridges = build_network(cost, area_ha, con["budget"], con["min_component_ha"])
    print(f"   sub-networks: {len(components)}, backbone links: {backbone.number_of_edges()}, bridges: {len(bridges)}")

    table = pd.DataFrame(links, columns=["patch_a", "patch_b", "lcp_cost"])
    table["feasible"] = table["lcp_cost"] <= con["budget"]
    table["subnet_a"] = table["patch_a"].map(comp_of)
    table["subnet_b"] = table["patch_b"].map(comp_of)
    table.round({"lcp_cost": 0}).to_csv(tables / f"{tag}_links.csv", index=False)

    # geometry of backbone links and bridges
    link_rows = []
    _last_source["id"] = None
    for i, j in sorted((min(e), max(e)) for e in backbone.edges()):
        a, b = i, j
        p = trace(mcp, patches, a, end[a][b - 1])
        link_rows.append({"patch_a": a, "patch_b": b, "lcp_cost": cost[a - 1, b - 1], "geometry": line_from_path(p, g)})
    bridge_rows, bottle_rows = [], []
    _last_source["id"] = None
    for k, (i, j, c, sa, sb) in enumerate(sorted(bridges, key=lambda b: b[2]), start=1):
        a, b = min(i, j), max(i, j)
        p = trace(mcp, patches, a, end[a][b - 1])
        res_on = resistance[p[:, 0], p[:, 1]]
        length = float(np.hypot(*np.diff(p, axis=0).T).sum() * g["res"])
        bridge_rows.append({"bridge": k, "patch_a": a, "patch_b": b, "subnet_a": sa, "subnet_b": sb,
                            "lcp_cost": c, "length_m": length, "mean_resistance": c / max(length, 1),
                            "geometry": line_from_path(p, g)})
        stretches = bottleneck_stretches(p, resistance, g, con["bottleneck_min_resistance"])
        stretches.sort(key=lambda s: -s["added_cost"])
        for rank, s in enumerate(stretches, start=1):
            s.update({"bridge": k, "rank_in_bridge": rank, "share_of_bridge_cost": s["added_cost"] / c})
            bottle_rows.append(s)

    crs = g["crs"]
    links_gdf = gpd.GeoDataFrame(link_rows, geometry="geometry", crs=crs) if link_rows else gpd.GeoDataFrame(geometry=[], crs=crs)
    bridges_gdf = gpd.GeoDataFrame(bridge_rows, geometry="geometry", crs=crs) if bridge_rows else gpd.GeoDataFrame(geometry=[], crs=crs)
    bottle_gdf = gpd.GeoDataFrame(bottle_rows, geometry="geometry", crs=crs) if bottle_rows else gpd.GeoDataFrame(
        {"rank_in_bridge": []}, geometry=[], crs=crs)

    import shutil, tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:          # write in a temp folder, then copy (mounted folders)
        tmp_gpkg = Path(tmp) / f"{tag}_network.gpkg"
        for layer, gdf in [("links", links_gdf), ("bridges", bridges_gdf),
                           ("bottlenecks", bottle_gdf.dropna(subset=["geometry"]))]:
            if len(gdf):
                gdf.to_file(tmp_gpkg, layer=layer, driver="GPKG")
        shutil.copyfile(tmp_gpkg, processed / f"{tag}_network.gpkg")
    cols_b = ["bridge", "patch_a", "patch_b", "subnet_a", "subnet_b", "lcp_cost", "length_m", "mean_resistance"]
    bridges_gdf.drop(columns="geometry").reindex(columns=cols_b).round(1).to_csv(tables / f"{tag}_bridges.csv", index=False)
    cols_n = ["bridge", "rank_in_bridge", "length_m", "max_resistance", "added_cost", "share_of_bridge_cost", "E", "N"]
    bottle_gdf.drop(columns="geometry").reindex(columns=cols_n).round(
        {"length_m": 1, "added_cost": 0, "share_of_bridge_cost": 3, "E": 0, "N": 0}).to_csv(
        tables / f"{tag}_bottlenecks.csv", index=False)

    ind = indicators(cost, area_ha, components, bridges, con["budget"])
    ind.to_csv(tables / f"{tag}_indicators.csv", index=False)
    print(ind.to_string(index=False))

    comp_raster = np.zeros(patches.shape, dtype="int32")
    for pid, k in comp_of.items():
        comp_raster[patches == pid] = k
    plot_map(cd, patches, comp_raster, links_gdf, bridges_gdf, bottle_gdf, g, maps / f"{tag}_cost_distance.png",
             f"Cost-distance, least-cost network and bottlenecks – {scenario}")
    return ind
