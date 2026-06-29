# Anomaly threshold calibration report

- policy: `recall`  target_recall: `0.95`  normal_percentile: `99.0`

| part | status | policy | thr | AUROC | recall | FPR | n_norm | n_anom | warnings |
|---|---|---|---|---|---|---|---|---|---|
| aileron_left | OK | recall | 0.000 | 0.614 | 1.000 | 1.000 | 748 | 124 | — |
| aileron_right | OK | recall | 0.000 | 0.652 | 1.000 | 1.000 | 743 | 120 | — |
| chocks | OK | recall | 0.000 | 0.822 | 1.000 | 1.000 | 539 | 115 | — |
| cowl_plug | OK | percentile | 0.368 | — | — | 0.029 | 35 | 0 | no anomaly crops -> falling back to percentile@99.0 |
| elevator | OK | recall | 0.025 | 0.859 | 0.950 | 0.482 | 713 | 20 | — |
| flap_left | OK | recall | 0.000 | 0.703 | 1.000 | 1.000 | 904 | 80 | — |
| flap_right | OK | recall | 0.000 | 0.773 | 1.000 | 1.000 | 858 | 72 | — |
| fuselage.001 | OK | recall | 0.000 | 0.809 | 1.000 | 1.000 | 1000 | 80 | — |
| horizontal_stabilizer | OK | recall | 0.000 | 0.799 | 1.000 | 1.000 | 825 | 40 | — |
| main_gear_left | OK | recall | 0.000 | 0.649 | 1.000 | 1.000 | 989 | 80 | — |
| main_gear_right | OK | recall | 0.000 | 0.707 | 1.000 | 1.000 | 979 | 80 | — |
| nose_gear | OK | recall | 0.000 | 0.759 | 1.000 | 1.000 | 985 | 80 | — |
| pitot_cover | OK | recall | 0.215 | 0.979 | 1.000 | 0.042 | 431 | 4 | — |
| pitot_tube | FAILED: | — | — | — | — | — | — | — | — |
| rbf_streamer | FAILED: | — | — | — | — | — | — | — | — |
| rudder | FAILED: | — | — | — | — | — | — | — | — |
| spinner | FAILED: | — | — | — | — | — | — | — | — |
| tiedown_rope | OK | percentile | 0.464 | — | — | 0.012 | 511 | 0 | no anomaly crops -> falling back to percentile@99.0 |
| tow_bar | OK | recall | 0.000 | 0.619 | 1.000 | 1.000 | 750 | 4 | — |
| vertical_stabilizer | OK | recall | 0.000 | 0.651 | 1.000 | 1.000 | 559 | 22 | — |
| windshield.001 | OK | recall | 0.000 | 0.704 | 1.000 | 1.000 | 1000 | 80 | — |
| wing_left.001 | OK | recall | 0.000 | 0.789 | 1.000 | 1.000 | 950 | 78 | — |
| wing_right.001 | OK | recall | 0.000 | 0.721 | 1.000 | 1.000 | 935 | 74 | — |
| wing_strut_left | OK | recall | 0.000 | 0.623 | 1.000 | 1.000 | 808 | 74 | — |
| wing_strut_right | OK | recall | 0.000 | 0.570 | 1.000 | 1.000 | 781 | 74 | — |
