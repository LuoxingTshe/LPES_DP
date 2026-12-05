"""Stage 3 – suitability criteria, normalisation and weighted sum per scenario (Task 3).

All criteria are normalised to 0-1 inside the candidate area of Stage 2 only (cells outside = NoData),
so excluded areas cannot stretch the scales. Scenarios change only the weights.

Outputs (IV_data_processed, on the Stage 1 window):
    T3_protection_class.tif      C4 input: 0 none, 1 low, 2 medium, 3 high federal protection interest (uint8)
    T3_ground_unfavourable.tif   C8 input: 1 = unfavourable ground (uint8)
    T3_<criterion>.tif           normalised criterion, 0-1 (float32, NoData -9999 outside the candidate area)
    T3_suit_<scenario>.tif       weighted sum, 0-1 (float32)
Outputs (VI_outputs):
    tables/T3_normalisation.csv  control points actually used (x0 -> 0, x1 -> 1) and score summary
    tables/T3_weights.csv        weights per scenario (portfolio page 2)
    tables/T3_criteria_corr.csv  Spearman correlation between the normalised criteria (redundancy check)
    tables/T3_scenarios.csv      suitability summary and pairwise correlation of the scenarios
    maps/T3_criteria.png, maps/T3_scenarios.png   quick-look maps
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from V_scripts import utils, t2_exclusion

NODATA = -9999.0
OUTSIDE = 255
PROTECTION_CODES = {"low": 1, "medium": 2, "high": 3}


def protection_class(profile, cfg):
    """Highest federal protection class per cell (ARE Table 7), from the rules in cfg['protection']."""
    result = np.zeros((profile["height"], profile["width"]), dtype="uint8")
    for level in ["low", "medium", "high"]:          # higher classes overwrite lower ones
        for rule in cfg["protection"][level]:
            mask, n = t2_exclusion.vector_mask(rule, profile, cfg)
            result[mask] = PROTECTION_CODES[level]
            print("  %-7s %-28s features %6d" % (level, rule["name"], n))
    return result


def ground_unfavourable(profile, cfg):
    result = np.zeros((profile["height"], profile["width"]), dtype="uint8")
    for rule in cfg["ground_unfavourable"]:
        mask, n = t2_exclusion.vector_mask(rule, profile, cfg)
        result[mask] = 1
        print("  ground  %-28s features %6d" % (rule["name"], n))
    return result


def read_values(name, cfg):
    """Raster values as float64 with NaN for NoData (-9999 in float rasters)."""
    array, _ = utils.read_tif(cfg["paths"]["processed"] / name)
    array = array.astype("float64")
    array[array == NODATA] = np.nan
    return array


def normalise(values, candidate, spec):
    """
    Score 0-1 inside the candidate area, NaN outside.
    Returns (score, x0, x1); for 'classes' x0 / x1 are empty.
    """
    score = np.full(values.shape, np.nan)
    x0 = np.nan
    x1 = np.nan
    if spec["method"] == "classes":
        for value, class_score in spec["scores"].items():
            score[candidate & (values == value)] = class_score
    else:
        if spec["method"] == "linear":
            x0 = spec["x0"]
            x1 = spec["x1"]
        elif spec["method"] == "percentile":
            inside = values[candidate & ~np.isnan(values)]
            x0 = float(np.percentile(inside, spec["p0"]))
            x1 = float(np.percentile(inside, spec["p1"]))
        else:
            raise ValueError("unknown method " + spec["method"])
        scaled = np.clip((values - x0) / (x1 - x0), 0.0, 1.0)
        score[candidate] = scaled[candidate]

    missing = candidate & np.isnan(score)
    score[missing] = spec.get("nodata_score", 0.0)
    return score, x0, x1


def weighted_sum(scores, weights):
    total = sum(weights.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError("weights must sum to 1, got " + str(total))
    result = None
    for name, w in weights.items():
        if result is None:
            result = w * scores[name]
        else:
            result = result + w * scores[name]
    return result


def spearman(columns):
    """Spearman correlation = Pearson correlation of the ranks."""
    table = pd.DataFrame(columns)
    return table.rank().corr().round(2)


def save_score(array, name, profile, cfg):
    out = np.where(np.isnan(array), NODATA, array).astype("float32")
    utils.save_tif(out, cfg["paths"]["processed"] / name, profile, nodata=NODATA)


def panel_maps(arrays, titles, path, profile, ncols):
    t = profile["transform"]
    extent = [t.c, t.c + profile["width"] * t.a, t.f + profile["height"] * t.e, t.f]
    nrows = int(np.ceil(len(arrays) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.2 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, array, title in zip(axes, arrays, titles):
        image = ax.imshow(np.ma.masked_invalid(array), cmap="viridis", vmin=0, vmax=1,
                          extent=extent, interpolation="nearest")
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[len(arrays):]:
        ax.axis("off")
    fig.colorbar(image, ax=axes.tolist(), shrink=0.6, label="score (0-1)")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run(cfg):
    processed = cfg["paths"]["processed"]
    tables = cfg["paths"]["tables"]
    maps = cfg["paths"]["maps"]

    canton_raw, profile = utils.read_tif(processed / "T1_canton.tif")
    candidate_raw, _ = utils.read_tif(processed / "T2_candidate.tif")
    candidate = candidate_raw == 1
    print("  candidate cells:", int(candidate.sum()))

    utils.save_tif(protection_class(profile, cfg), processed / "T3_protection_class.tif", profile)
    utils.save_tif(ground_unfavourable(profile, cfg), processed / "T3_ground_unfavourable.tif", profile)

    # normalise every criterion
    scores = {}
    rows = []
    for name, spec in cfg["criteria"].items():
        values = read_values(spec["raster"], cfg)
        score, x0, x1 = normalise(values, candidate, spec)
        scores[name] = score
        save_score(score, "T3_" + name + ".tif", profile, cfg)
        inside = score[candidate]
        rows.append({
            "criterion": name,
            "label": spec["label"],
            "method": spec["method"],
            "x0_score0": x0,
            "x1_score1": x1,
            "nodata_pct": round(100.0 * np.mean(np.isnan(values[candidate])), 2),
            "mean_score": inside.mean(),
            "share_score0_pct": 100.0 * np.mean(inside == 0),
            "share_score1_pct": 100.0 * np.mean(inside == 1),
        })
    norm_table = pd.DataFrame(rows).round(3)
    norm_table.to_csv(tables / "T3_normalisation.csv", index=False)
    print(norm_table.drop(columns="label").to_string(index=False))

    columns = {name: scores[name][candidate] for name in scores}
    spearman(columns).to_csv(tables / "T3_criteria_corr.csv")

    # weighted sum per scenario
    weight_rows = []
    suit = {}
    for key, scenario in cfg["scenarios"].items():
        suit[key] = weighted_sum(scores, scenario["weights"])
        save_score(suit[key], "T3_suit_" + key + ".tif", profile, cfg)
        row = {"scenario": key, "name": scenario["name"], "blocks": scenario["blocks"]}
        row.update(scenario["weights"])
        weight_rows.append(row)
    pd.DataFrame(weight_rows).to_csv(tables / "T3_weights.csv", index=False)

    summary = []
    for key in suit:
        values = suit[key][candidate]
        summary.append({"scenario": key, "mean": values.mean(), "p10": np.percentile(values, 10),
                        "p50": np.median(values), "p90": np.percentile(values, 90),
                        "max": values.max()})
    summary = pd.DataFrame(summary).set_index("scenario")
    corr = spearman({key: suit[key][candidate] for key in suit})
    corr.columns = ["rho_" + c for c in corr.columns]
    summary = summary.join(corr).round(3)
    summary.to_csv(tables / "T3_scenarios.csv")
    print(summary.to_string())

    panel_maps([scores[n] for n in scores], list(scores), maps / "T3_criteria.png", profile, ncols=4)
    panel_maps([suit[k] for k in suit], [k + ": " + cfg["scenarios"][k]["name"] for k in suit],
               maps / "T3_scenarios.png", profile, ncols=3)
