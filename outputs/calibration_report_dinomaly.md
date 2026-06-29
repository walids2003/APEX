# Anomaly threshold calibration report

- policy: `f1`  target_recall: `0.95`  normal_percentile: `99.0`

| part | status | policy | thr | AUROC | recall | FPR | n_norm | n_anom | warnings |
|---|---|---|---|---|---|---|---|---|---|
| aileron_left | OK | f1 | 0.039 | 0.783 | 0.591 | 0.041 | 748 | 66 | low recall 0.59 at chosen threshold |
| aileron_right | OK | f1 | 0.586 | 0.763 | 0.411 | 0.013 | 743 | 56 | low recall 0.41 at chosen threshold |
| chocks | OK | f1 | 0.558 | 0.882 | 0.692 | 0.015 | 539 | 52 | low recall 0.69 at chosen threshold |
| cowl_plug | OK | percentile | 0.512 | — | — | 0.029 | 35 | 0 | no anomaly crops -> falling back to percentile@99.0 |
| elevator | OK | f1 | 0.502 | 0.957 | 0.550 | 0.000 | 713 | 20 | low recall 0.55 at chosen threshold |
| flap_left | OK | f1 | 0.236 | 0.775 | 0.588 | 0.056 | 904 | 80 | low recall 0.59 at chosen threshold |
| flap_right | OK | f1 | 0.513 | 0.823 | 0.597 | 0.022 | 858 | 72 | low recall 0.60 at chosen threshold |
| fuselage.001 | OK | f1 | 0.677 | 0.903 | 0.625 | 0.010 | 1000 | 80 | low recall 0.62 at chosen threshold |
| horizontal_stabilizer | OK | f1 | 0.154 | 0.817 | 0.550 | 0.024 | 825 | 40 | low recall 0.55 at chosen threshold |
| main_gear_left | OK | f1 | 0.166 | 0.708 | 0.400 | 0.022 | 989 | 80 | low recall 0.40 at chosen threshold |
| main_gear_right | OK | f1 | 0.651 | 0.783 | 0.425 | 0.009 | 979 | 80 | low recall 0.42 at chosen threshold |
| nose_gear | OK | f1 | 0.396 | 0.842 | 0.512 | 0.047 | 985 | 80 | low recall 0.51 at chosen threshold |
| pitot_cover | OK | f1 | 1.000 | 0.973 | 0.250 | 0.000 | 431 | 4 | low recall 0.25 at chosen threshold |
| pitot_tube | OK | f1 | 0.187 | 0.955 | 0.750 | 0.035 | 719 | 4 | low recall 0.75 at chosen threshold |
| rbf_streamer | OK | f1 | 0.313 | 0.997 | 1.000 | 0.003 | 334 | 2 | — |
| rudder | OK | f1 | 0.156 | 0.743 | 0.471 | 0.046 | 700 | 68 | low recall 0.47 at chosen threshold |
| spinner | OK | f1 | 0.105 | 0.841 | 0.671 | 0.024 | 669 | 76 | low recall 0.67 at chosen threshold |
| tiedown_rope | OK | percentile | 0.124 | — | — | 0.012 | 511 | 0 | no anomaly crops -> falling back to percentile@99.0 |
| tow_bar | OK | f1 | 1.000 | 0.822 | 0.250 | 0.000 | 750 | 4 | low recall 0.25 at chosen threshold |
| vertical_stabilizer | OK | f1 | 0.104 | 0.725 | 0.455 | 0.027 | 559 | 22 | low recall 0.45 at chosen threshold |
| windshield.001 | OK | f1 | 0.182 | 0.714 | 0.438 | 0.051 | 1000 | 80 | low recall 0.44 at chosen threshold |
| wing_left.001 | OK | f1 | 0.259 | 0.857 | 0.603 | 0.016 | 950 | 78 | low recall 0.60 at chosen threshold |
| wing_right.001 | OK | f1 | 0.100 | 0.819 | 0.622 | 0.043 | 935 | 74 | low recall 0.62 at chosen threshold |
| wing_strut_left | OK | f1 | 0.295 | 0.711 | 0.351 | 0.046 | 808 | 74 | low recall 0.35 at chosen threshold |
| wing_strut_right | OK | f1 | 0.002 | 0.626 | 0.324 | 0.078 | 781 | 74 | low recall 0.32 at chosen threshold |
