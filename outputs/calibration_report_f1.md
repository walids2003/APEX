# Anomaly threshold calibration report

- policy: `f1`  target_recall: `0.95`  normal_percentile: `99.0`

| part | status | policy | thr | AUROC | recall | FPR | n_norm | n_anom | warnings |
|---|---|---|---|---|---|---|---|---|---|
| aileron_left | OK | f1 | 0.047 | 0.655 | 0.409 | 0.130 | 748 | 66 | low recall 0.41 at chosen threshold |
| aileron_right | OK | f1 | 0.416 | 0.660 | 0.304 | 0.054 | 743 | 56 | low recall 0.30 at chosen threshold |
| chocks | OK | f1 | 0.260 | 0.848 | 0.692 | 0.033 | 539 | 52 | low recall 0.69 at chosen threshold |
| cowl_plug | OK | percentile | 0.368 | — | — | 0.029 | 35 | 0 | no anomaly crops -> falling back to percentile@99.0 |
| elevator | OK | f1 | 0.372 | 0.863 | 0.450 | 0.042 | 713 | 20 | low recall 0.45 at chosen threshold |
| flap_left | OK | f1 | 0.295 | 0.727 | 0.450 | 0.102 | 904 | 80 | low recall 0.45 at chosen threshold |
| flap_right | OK | f1 | 0.504 | 0.786 | 0.486 | 0.040 | 858 | 72 | low recall 0.49 at chosen threshold |
| fuselage.001 | OK | f1 | 0.696 | 0.837 | 0.463 | 0.017 | 1000 | 80 | low recall 0.46 at chosen threshold |
| horizontal_stabilizer | OK | f1 | 0.357 | 0.817 | 0.450 | 0.029 | 825 | 40 | low recall 0.45 at chosen threshold |
| main_gear_left | OK | f1 | 0.340 | 0.662 | 0.250 | 0.023 | 989 | 80 | low recall 0.25 at chosen threshold |
| main_gear_right | OK | f1 | 0.571 | 0.710 | 0.338 | 0.023 | 979 | 80 | low recall 0.34 at chosen threshold |
| nose_gear | OK | f1 | 0.488 | 0.782 | 0.338 | 0.027 | 985 | 80 | low recall 0.34 at chosen threshold |
| pitot_cover | OK | f1 | 0.614 | 0.977 | 0.500 | 0.000 | 431 | 4 | low recall 0.50 at chosen threshold |
| pitot_tube | OK | f1 | 0.840 | 0.817 | 0.250 | 0.000 | 719 | 4 | low recall 0.25 at chosen threshold |
| rbf_streamer | OK | f1 | 0.390 | 0.996 | 1.000 | 0.006 | 334 | 2 | — |
| rudder | OK | f1 | 0.112 | 0.745 | 0.500 | 0.076 | 700 | 68 | low recall 0.50 at chosen threshold |
| spinner | OK | f1 | 0.028 | 0.848 | 0.724 | 0.036 | 669 | 76 | low recall 0.72 at chosen threshold |
| tiedown_rope | OK | percentile | 0.464 | — | — | 0.012 | 511 | 0 | no anomaly crops -> falling back to percentile@99.0 |
| tow_bar | OK | f1 | 0.279 | 0.623 | 0.250 | 0.059 | 750 | 4 | low recall 0.25 at chosen threshold |
| vertical_stabilizer | OK | f1 | 0.081 | 0.651 | 0.273 | 0.029 | 559 | 22 | low recall 0.27 at chosen threshold |
| windshield.001 | OK | f1 | 0.729 | 0.720 | 0.237 | 0.014 | 1000 | 80 | low recall 0.24 at chosen threshold |
| wing_left.001 | OK | f1 | 0.407 | 0.837 | 0.526 | 0.071 | 950 | 78 | low recall 0.53 at chosen threshold |
| wing_right.001 | OK | f1 | 0.057 | 0.777 | 0.662 | 0.141 | 935 | 74 | low recall 0.66 at chosen threshold |
| wing_strut_left | OK | f1 | 0.147 | 0.626 | 0.338 | 0.118 | 808 | 74 | low recall 0.34 at chosen threshold |
| wing_strut_right | OK | f1 | 0.318 | 0.577 | 0.203 | 0.052 | 781 | 74 | low recall 0.20 at chosen threshold |
