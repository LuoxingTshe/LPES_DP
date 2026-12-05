# Exercise II – InVEST Urban Cooling parameters and sources (Task 1)

Values are set in `cfg.yaml`; Stage 1 writes `IV_data_processed/T1_biophysical_table.csv`.
LULC: Amtliche Vermessung (AV) Bodenbedeckung, Basel-Stadt, 29 classes merged to 11, 2 m raster.
Bosch et al. (2021a) use the same AV classification for Lausanne, so their table is the closest analogue.

## Biophysical table

| lucode | class | shade | Kc | albedo | green_area | justification |
|---|---|---|---|---|---|---|
| 1 | building | 0 | 0.001 | 0.15 | 0 | Pure sealed 2 m cells: Kc 0.001 as in Zawadzka et al. (2021, Table 2), who also model at 2 m (a small value instead of 0 avoids empty cells). Albedo 0.15: middle of 0.10–0.20 for compact LCZ 1–3 (Stewart & Oke, 2012), same as Bosch et al. (2021a). |
| 2 | road | 0 | 0.001 | 0.14 | 0 | Kc as class 1. Albedo 0.14 for paved surfaces (Zawadzka et al., 2021); Bosch 0.15, Paris roads 0.16 (Hamel et al., 2024). |
| 3 | other_paved | 0 | 0.001 | 0.20 | 0 | Squares, yards, industrial and port areas, hard sports grounds: mix of asphalt, concrete and gravel; albedo inside LCZ E "bare rock or paved" 0.15–0.30 (Stewart & Oke, 2012). |
| 4 | rail | 0 | 0.48 | 0.265 | 0 | AV rail areas include ballast and vegetated verges; values of the Paris class "rail transport land takes" (Hamel et al., 2024, Supplement). |
| 5 | tree | 1 | 0.95 | 0.20 | 1 | Cell = tree crown, so shade 1 (shade = tree-cover share; Bosch et al., 2021a, b). Kc 0.95 for broadleaf trees (Zawadzka et al., 2021, after FAO-56 deciduous orchards, mid-season). Albedo 0.20 (Zawadzka et al., 2021; LCZ B 0.15–0.25). |
| 6 | forest | 1 | 1.00 | 0.15 | 1 | Bosch et al. (2021a) "dense forest" Kc 1.0, albedo 0.15; FAO-56 conifer trees Kc 1.00; LCZ A 0.10–0.20. |
| 7 | other_wooded | 0.5 | 0.95 | 0.15 | 1 | Open woodland and groves: shade 0.5 for land with partial tree cover (Hamel et al., 2024, rule for mixed land with trees). Kc and albedo between tree and forest. |
| 8 | park_garden | 0 | 0.83 | 0.20 | 1 | Trees are a separate class in the AV data, so the remaining park/garden cells are mostly lawn and beds: shade 0 to avoid double counting. Kc 0.83 and green_area 1 as Paris "parks or gardens" (Hamel et al., 2024); FAO-56 turf grass 0.85–0.95. Albedo 0.20 (Bosch "garden"; LCZ D 0.15–0.25). |
| 9 | other_grass | 0 | 0.83 | 0.20 | 1 | Verges, embankments, riverbanks: Paris "grassed surfaces" Kc 0.83 (Hamel et al., 2024); Bosch "other green" albedo 0.20, green_area 1. |
| 10 | agriculture | 0 | 0.75 | 0.20 | 1 | Fields, meadows, pasture: Bosch et al. (2021a) Kc 0.75, albedo 0.20, green_area 1; FAO-56 extensive grazing Kc mid 0.75. |
| 11 | water | 0 | 0.75 | 0.05 | 1 | Course work-around (script; Zawadzka et al., 2021): shade 0, albedo ≈ 0.05, Kc 0.75–1, green_area 1. Lower end chosen because the class is dominated by the Rhine (deep water: FAO-56 Kc 0.65 for > 5 m depth vs 1.05 for < 2 m). |

## Other model inputs

| input | value | justification |
|---|---|---|
| Calculation method | factors | Required by the script; daytime cooling from shade, albedo and ET. |
| Weights shade / albedo / ETI | 0.6 / 0.2 / 0.2 (defaults) | Script: mandatory fields only, so the optional weights keep the defaults. Bosch et al. (2021a) calibrated 0.59 / 0.24 / 0.17 for Lausanne, i.e. almost the defaults; Hamel et al. (2024) found the weights have little influence. |
| Green-area cooling distance | 100 m | InVEST default. Zawadzka et al. (2021) obtained the best agreement with LST at 100 m (vs 200, 300 m) with a 2 m model; Bosch et al. (2021a) calibrated 89 m. |
| T_ref | 28.1 °C (provisional) | Bosch et al. (2021a, b): coolest station at the time of observation. Here: coolest of the 84 AOI stations (Paul-Sacher-Anlage). To be confirmed once the measurement date/time is known (alternative: MeteoSwiss Basel-Binningen at the same time). |
| UHI_max | 10.3 °C (provisional) | Warmest (38.4 °C) minus coolest station (Bosch et al., 2021a). Hamel et al. (2024) use the 99th minus 1st percentile instead, which here gives 9.8 °C. |
| Air-blending distance | calibrate: 100, 200, 300, 500, 750, 1000, 1500, 2000 m | Default 500 m; Hamel et al. (2024) tested 50–5000 m and found it the most influential parameter; calibrated values 236 m (Lausanne, Bosch et al., 2021a) and 660–771 m (Twin Cities). |
| Reference ET | T1_et0_BS.tif | Provided FAO summer mean; 130–143 inside the AOI (almost uniform). |
| AOI | T1_aoi_municipalities_BS.gpkg | Basel, Riehen, Bettingen (= Canton Basel-Stadt = LULC extent). |

## Known issues to discuss
- Trees in the AV data are standard 4 m circles (max 12.57 m² = π·2²), not crowns: tree cover (1.1 % of the area) and shade are underestimated.
- The station file has no measurement date/time, only `mean_temp`; one station is named "Offline", and a park station (Kannenfeldpark) is among the warmest – station quality to be checked.
- Air mixing is an empirical approximation: InVEST 3.20.2 convolves T_air_nomix with an isotropic exponential-decay kernel e^(−d/r) (cut at 5r), i.e. a weighted moving average. No wind direction, no flow obstruction by buildings, no energy balance; all lateral mixing is collapsed into r. Hamel et al. (2024) found r_mix the only influential parameter and judged the Paris daytime calibration unsuccessful – as here in Basel. Calibrated r in the literature: 236 m (Lausanne), 660–771 m (Twin Cities, consistent with ~600 m from Schatz & Kucharik, 2014).
- Water cooling is a work-around; InVEST does not represent blue-space cooling explicitly.
- The LULC covers only Basel-Stadt: cooling from green areas in neighbouring municipalities (BL, DE, FR) is missing at the border.

## References
Allen, R. G., Pereira, L. S., Raes, D., & Smith, M. (1998). Crop evapotranspiration. FAO Irrigation and Drainage Paper 56.
Bosch, M. et al. (2021a). Geoscientific Model Development, 14, 3521–3537. https://doi.org/10.5194/gmd-14-3521-2021 (data: https://doi.org/10.5281/zenodo.4384675)
Bosch, M. et al. (2021b). Royal Society Open Science, 8, 202174. https://doi.org/10.1098/rsos.202174
Hamel, P. et al. (2024). Geoscientific Model Development, 17, 4755–4771. https://doi.org/10.5194/gmd-17-4755-2024
Schatz, J., & Kucharik, C. J. (2014). Journal of Applied Meteorology and Climatology, 53, 2371–2386. https://doi.org/10.1175/JAMC-D-14-0107.1
Stewart, I. D., & Oke, T. R. (2012). Bulletin of the American Meteorological Society, 93, 1879–1900. https://doi.org/10.1175/BAMS-D-11-00019.1
Zawadzka, J. E., Harris, J. A., & Corstanje, R. (2021). Landscape and Urban Planning, 214, 104163. https://doi.org/10.1016/j.landurbplan.2021.104163
