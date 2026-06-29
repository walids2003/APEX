# Anomaly threshold calibration report

- policy: `percentile`  target_recall: `0.95`  normal_percentile: `99.5`

| part | status | policy | thr | AUROC | recall | FPR | n_norm | n_anom | warnings |
|---|---|---|---|---|---|---|---|---|---|
| aileron_left | OK | percentile | 0.461 | 0.655 | 0.091 | 0.005 | 748 | 66 | low recall 0.09 at chosen threshold |
| aileron_right | OK | percentile | 0.779 | 0.660 | 0.036 | 0.005 | 743 | 56 | low recall 0.04 at chosen threshold |
| chocks | OK | percentile | 0.583 | 0.848 | 0.462 | 0.006 | 539 | 52 | low recall 0.46 at chosen threshold |
| cowl_plug | OK | percentile | 0.434 | — | — | 0.029 | 35 | 0 | — |
| elevator | OK | percentile | 0.603 | 0.863 | 0.150 | 0.006 | 713 | 20 | low recall 0.15 at chosen threshold |
| flap_left | OK | percentile | 0.920 | 0.727 | 0.025 | 0.006 | 904 | 80 | low recall 0.03 at chosen threshold |
| flap_right | OK | percentile | 0.794 | 0.786 | 0.125 | 0.006 | 858 | 72 | low recall 0.12 at chosen threshold |
| fuselage.001 | OK | percentile | 0.756 | 0.837 | 0.375 | 0.005 | 1000 | 80 | low recall 0.38 at chosen threshold |
| horizontal_stabilizer | OK | percentile | 0.678 | 0.817 | 0.225 | 0.006 | 825 | 40 | low recall 0.23 at chosen threshold |
| main_gear_left | OK | percentile | 0.497 | 0.662 | 0.113 | 0.005 | 989 | 80 | low recall 0.11 at chosen threshold |
| main_gear_right | OK | percentile | 0.772 | 0.710 | 0.200 | 0.005 | 979 | 80 | low recall 0.20 at chosen threshold |
| nose_gear | OK | percentile | 0.626 | 0.782 | 0.188 | 0.005 | 985 | 80 | low recall 0.19 at chosen threshold |
| pitot_cover | OK | percentile | 0.417 | 0.977 | 0.500 | 0.007 | 431 | 4 | low recall 0.50 at chosen threshold |
| pitot_tube | OK | percentile | 0.608 | 0.817 | 0.250 | 0.006 | 719 | 4 | low recall 0.25 at chosen threshold |
| rbf_streamer | OK | percentile | 0.372 | 0.996 | 1.000 | 0.006 | 334 | 2 | — |
| rudder | OK | percentile | 0.480 | 0.745 | 0.147 | 0.006 | 700 | 68 | low recall 0.15 at chosen threshold |
| spinner | OK | percentile | 0.319 | 0.848 | 0.408 | 0.006 | 669 | 76 | low recall 0.41 at chosen threshold |
| tiedown_rope | OK | percentile | 0.509 | — | — | 0.006 | 511 | 0 | — |
| tow_bar | OK | percentile | 0.692 | 0.623 | 0.000 | 0.005 | 750 | 4 | low recall 0.00 at chosen threshold |
| vertical_stabilizer | OK | percentile | 0.334 | 0.651 | 0.136 | 0.005 | 559 | 22 | low recall 0.14 at chosen threshold |
| windshield.001 | OK | percentile | 1.000 | 0.720 | 0.100 | 0.006 | 1000 | 80 | low recall 0.10 at chosen threshold |
| wing_left.001 | OK | percentile | 0.727 | 0.837 | 0.038 | 0.005 | 950 | 78 | low recall 0.04 at chosen threshold |
| wing_right.001 | OK | percentile | 0.444 | 0.777 | 0.027 | 0.005 | 935 | 74 | low recall 0.03 at chosen threshold |
| wing_strut_left | OK | percentile | 0.465 | 0.626 | 0.054 | 0.006 | 808 | 74 | low recall 0.05 at chosen threshold |
| wing_strut_right | OK | percentile | 0.523 | 0.577 | 0.054 | 0.005 | 781 | 74 | low recall 0.05 at chosen threshold |
