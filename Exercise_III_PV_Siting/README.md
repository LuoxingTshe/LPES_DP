# Exercise III – Ground-mounted PV siting in the Canton of Bern

LPES Computational Approaches, HS26. Python workflow for Exercise III: *Where should the Canton of Bern designate priority areas for ground-mounted (standalone) photovoltaics, and where and why does its own assessment differ from the federal ARE recommendation?*

The whole analysis is one parameterised pipeline. Every threshold, buffer, normalisation control point and weight is a parameter in `cfg.yaml`, and every choice is recorded with its reason in `DECISIONS.md` (German/Chinese working log). The analysis can be re-run with other rules or weights without changing the code.

## Main results

| | ha | % of canton |
|---|---|---|
| Excluded area | 523,392 | 87.5 |
| Remaining candidate area | 74,857 | 12.5 |
| ARE areas worth examining | 45,899 | 7.7 |
| Candidate area inside ARE areas | 33,946 | 5.7 (45 % of the candidate area, 74 % of the ARE areas) |

| Top 50 sites per scenario | A energy first (NRG) | **B nature and landscape first (ESS)** | C social acceptance first (SOC) |
|---|---|---|---|
| Winter production (Oct–Mar) | 996 GWh | **442 GWh** | 204 GWh |
| Sites ≥ 5 GWh (national interest) | 44 | **27** | 10 |
| Site area inside ARE areas | 74 % | **67 %** | 26 % |

- **Recommended scenario: B.** It keeps the conflicts with federal protection interests and biodiversity lowest and produces twice the winter energy of C. A doubles production but ignores protection and acceptance; C reaches national interest at only 10 sites, mostly on farmland.
- **The weights alone decide where the sites go.** With identical exclusion and criteria, A selects southern alpine slopes, B the pre-Alps and the Jura, C the Mittelland fringe. A and C share no cell; A–B share 10 of 50 sites, B–C 5.
- **What people accept is where the winter sun is weakest.** Winter yield and social acceptance are negatively correlated in the candidate area (Spearman ρ = −0.45).
- **Reverse probe (LandSimplex, see below):** the 81 national-interest sites of the three scenarios are selected almost only through the yield weight. The nature weight hardly changes which of them pass, so B still keeps 68 % of them (A 88 %, C 20 %).

## How to run

Requirements: Python ≥ 3.10 and the packages in `../requirements.txt`. Stage 0 also needs a full GDAL ≥ 3.7 on the command line (`brew install gdal`), because pip wheels of rasterio cannot read rasters from a file geodatabase.

```bash
pip install -r requirements.txt
python Exercise_III_PV_Siting                          # all stages, from the LPES folder
python Exercise_III_PV_Siting --stages 1 2 3 4         # selected stages only
python Exercise_III_PV_Siting --stages 4 5 7 6         # after a change of weights: sites, ARE comparison, probe, deck
```

Stages run in the order given. Stage 6 reads the result of stage 7 for the portfolio text, so run 7 before 6. A full run (stages 1–7) takes about 2 minutes. Close the portfolio deck in PowerPoint before stage 6.

### Input data

Raw data are not part of the repository (`III_data_raw/` is git-ignored).

| File in `III_data_raw/` | Content | Source |
|---|---|---|
| `pv_siting_geodatabase.gdb` | 31 vector layers (legal, protected areas, grid) and 8 rasters on the 50 m snap grid, clipped to Bern | course (swisstopo, BAFU, BLW, ARE, BFE and others, see the data dictionary in `I_brief/`) |
| `Einstrahlung_Neigung_75.gpkg` | Solar irradiation and PV production at 75° tilt, one 50 m cell per polygon | BFE, `solarenergie-einstrahlung_75_grad_2056.gpkg.zip` from data.geo.admin.ch (unzipped) |

## Structure

| Folder / file | Content |
|---|---|
| `cfg.yaml` | All parameters: exclusion rules, protection classes, criteria and normalisation, scenarios, site rule, portfolio windows |
| `DECISIONS.md` | Decision log: what was chosen, why (ARE, literature or own judgement), alternatives, deviations from ARE |
| `__main__.py` | Runs the stages in order |
| `V_scripts/t0_export.py` | Stage 0: geodatabase rasters → GeoTIFF (format conversion only) |
| `V_scripts/t1_prep.py` | Stage 1: analysis window, slope and aspect, winter yield per ha, access and substation distances |
| `V_scripts/t2_exclusion.py` | Task 2: 31 exclusion rules in 4 groups → exclusion raster, key figures, comparison with ARE |
| `V_scripts/t3_suitability.py` | Task 3: protection classes, unfavourable ground, normalisation of 8 criteria, weighted sum per scenario |
| `V_scripts/t4_sites.py` | Task 4: P90 threshold → D8 regions → ≥ 5 ha → mean score → top 50, winter production, scenario comparison, final site raster |
| `V_scripts/t5_compare_are.py` | Task 5: agreement with the ARE areas, portfolio map of page 14 |
| `V_scripts/t6_portfolio.py` | Area-of-interest maps and the filled portfolio deck (pages 12–16) |
| `V_scripts/t7_simplex_probe.py` | Extension: reverse weight-space probe of the national-interest sites (LandSimplex method) |
| `V_scripts/utils.py` | Raster read/write, rasterisation and distance helpers |
| `IV_data_processed/` | Intermediate rasters (all regenerated by the pipeline); **`T4_final_sites.tif` is the final site raster** (rank 1–50 of scenario B, 0 = no site) |
| `VI_outputs/tables`, `figures`, `maps` | Results (CSV tables prefixed `T1_`–`T6_`, maps, the probe figure) |
| `VII_portfolio/` | Course template and the filled portfolio deck `Portfolio_Exercise_3_filled.pptx` |

## Methodological choices and why

The full reasoning, with every alternative considered, is in `DECISIONS.md`. In short:

### Task 1 – Framework

- **Exclusion and suitability are kept apart, as in the ARE report.** What the ARE treats as not considered, without balancing of interests, excluded in principle or technically unsuitable (Table 3) is excluded; the high / medium / low federal protection interests (Table 7) enter the suitability as one graded criterion, so the candidate area stays comparable with the ARE areas.
- **The ARE point system is replaced by continuous 0–1 criteria and a weighted sum**, as the exercise asks, and **cantonal criteria are added** that the federal analysis does not cover: biodiversity (SDM index), wilderness, social acceptance and distance to the grid.

### Task 2 – Exclusion

- **31 rules in four groups**, each a line in `cfg.yaml` (layer, SQL filter, buffer). A cell is reported under the first group that hits it.
- **Polygons are rasterised by cell centre, lines and points by every touched cell; buffers are applied on the vectors before rasterising.** On the 50 m grid a 30 m forest buffer applied after rasterising would hardly remove anything.
- **Deviations from ARE (marked * in the portfolio):** inhabited hectares with ≥ 10 residents (STATPOP) stand in for groups of buildings outside building zones, for which there is no layer; planned groundwater zones S1/S2 are treated like S2; motorways and railways exclude only the cells they cross, because legal setbacks are within one cell and visual effects are handled by the wilderness and acceptance criteria.
- **ARE rules not applied for lack of data:** winter horizontal irradiation < 250 kWh/m² (only 75° data available; north slopes are removed by the yield rules), avalanche terrain, military areas, VAEW areas and the river space.
- **Winter yield per ha** follows ARE ch. 2.1.4 (module efficiency 0.24, ground cover ratio interpolated in ARE Table 2, divided by cos(slope)).

### Task 3 – Criteria, normalisation and weights

- **Eight criteria:** C1 winter yield per ha, C2 distance to substation, C3 distance to main access road, C4 federal protection interest, C5 biodiversity, C6 wilderness, C7 social acceptance, C8 unfavourable ground. Slope is not a criterion of its own because C1 already contains it; the open-space layer is left out (32 % missing in the canton, and close to C6).
- **Fuzzy linear functions with meaningful control points** (Jiang & Eastman 2000), computed inside the candidate area only. C1: 0.12 GWh/ha → 0 (the ARE floor), 1.0 GWh/ha → 1 (a 5 ha site then reaches 5 GWh). C2: 10 km → 0. C3: 3 km → 0 (the ARE access limit). C5 and C7: robust min–max between the 1st and 99th percentile.
- **Three scenarios after Salak et al. (2024): energy (NRG), nature and landscape (ESS), society (SOC).** Criteria form three blocks: energy C1 C2 C3 C8 (order inside after Al Garni & Awasthi 2017), nature C4 C5 C6 (equal), society C7. Block weights: A 0.70/0.15/0.15, B 0.35/0.50/0.15, C 0.35/0.15/0.50. No weight is zero, so all scenarios use the same eight criteria.

### Task 4 – Sites

- **Threshold = P90 of each scenario's suitability in the candidate area.** It is the highest percentile at which every scenario still yields at least 50 sites ≥ 5 ha (B has 41 at P95), it gives each scenario the same selected area so that the comparison shows only the effect of the weights, and lower thresholds merge patches into blocks of several hundred hectares. The top 50 change little between P80 and P90.
- **D8 regions**, because ARE also merges patches up to 100 m apart; **minimum 5 ha (20 cells)**; ranking by mean suitability.
- **Winter production per site** = sum of the cells' GWh/ha × 0.25 ha, compared with the national-interest threshold of 5 GWh (Art. 9a EnV).

### Task 5 – Comparison with ARE

- The ARE areas are 7.7 % of the canton, our candidate area 12.5 %: the ARE also drops cells with a negative summed use interest and clusters below 6 GWh, which our workflow leaves to the weighted suitability and the 5 ha rule.
- We exclude 26 % of the ARE areas, mostly through the 30 m forest buffer and the yield floor, and mostly on the rims of ARE patches (consistent with the ARE cluster buffering of 25 + 50 m).

## Extension: reverse weight-space probe with LandSimplex

[**LandSimplex**](https://github.com/LuoxingTshe/landsimplex) is the author's own open-source research prototype for simplex-sampled weight-space sensitivity of raster suitability analysis (weighted linear combination over every weight vector of a uniform simplex lattice, with a pixel probe that shows which weight vectors make a location pass). It was developed independently of this course and published before this exercise (v1.0.0-beta.1, October 2026).

Stage 7 applies its probe logic to the sites instead of single pixels: for every weight vector w on the lattice, score(w) = Σ wᵢ·vᵢ of a site's mean criterion values, and the site passes when its score reaches the 90th percentile of all candidate cells under w (the Task 4 rule). The lattice is the same as LandSimplex's nimplex grid (all compositions of T into n parts, divided by T), rebuilt in Python because the bundled `nimplex.so` is a macOS binary. Two views:

- **Block level (n = 3, step 1/20, 231 vectors):** energy, nature and society, where the three scenarios are points of the triangle.
- **Criteria level (n = 6, step 1/10, 3,003 vectors):** six criteria (access and ground left out, they hardly vary).

Every site passes at the weights of its own scenario (100 %), which checks the method. Result (`VI_outputs/figures/simplex_probe_national_interest.png`): the national-interest sites need a high yield weight (mean selecting weights E/N/S 0.47/0.32/0.21) and lie in wilder, less accepted landscapes; the other sites lean on acceptance (0.28/0.32/0.40). The nature weight is the same for both groups, so emphasising nature costs few national-interest sites, which supports recommending B.

## Limitations

- No data on avalanche terrain, military areas, VAEW areas or the river space; the horizontal-irradiation rule of ARE was not applied.
- The acceptance layer is a model and nearly mirrors wilderness (ρ = 0.82), so scenario C mainly prefers pre-impacted land.
- Grid distance uses substations only and ignores capacity.
- Ranking by mean suitability favours small, uniform sites (median 9–12 ha), many of them below 5 GWh.
- The 50 m grid and the ARE Table 2 ground cover ratios are coarse for actual project design; natural hazards beyond slope and ground are not assessed.

## Use of generative AI

The course permits the use of AI. This exercise used an AI-assisted, not AI-only, workflow. The Python code, map and slide generation were written with an AI assistant (Claude, Anthropic). Every methodological decision (which ARE rules to adopt or drop, proxies, buffers, normalisation, weighting scenarios, threshold, connectivity, recommended scenario) was discussed and decided by the author and is logged with its reason in `DECISIONS.md`. The weight-space extension relies on the author's own tool LandSimplex (<https://github.com/LuoxingTshe/landsimplex>), which predates this exercise.

## References

- ARE (2025). *Freistehende Photovoltaikanlagen – Methodische Grundlage des Bundes für die Evaluation geeigneter Gebiete.* Bundesamt für Raumentwicklung.
- Al Garni, H. Z., & Awasthi, A. (2017). Solar PV power plant site selection using a GIS-AHP based approach with application in Saudi Arabia. *Applied Energy*, 206, 1225–1240.
- Jiang, H., & Eastman, J. R. (2000). Application of fuzzy measures in multi-criteria evaluation in GIS. *International Journal of Geographical Information Science*, 14(2), 173–184.
- Salak, B., Hunziker, M., Grêt-Regamey, A., Spielhofer, R., Wissen Hayek, U., & Kienast, F. (2024). Shifting from techno-economic to socio-ecological priorities: Incorporating landscape preferences and ecosystem services into the siting of renewable energy infrastructure. *PLOS ONE*, 19(4), e0298430.
- Shao, M., Han, Z., Sun, J., Xiao, C., Zhang, S., & Zhao, Y. (2020). A review of multi-criteria decision making applications for renewable energy site selection. *Renewable Energy*, 157, 377–403.
- Vuichard, P., Stauch, A., & Wüstenhagen, R. (2021). Keep it local and low-key: Social acceptance of alpine solar power projects. *Renewable and Sustainable Energy Reviews*, 138, 110516.
