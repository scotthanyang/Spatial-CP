# Processed mobile-network data

This directory contains the processed real-data inputs used by `real_data.py`.

| File | Region | Rows | Target column |
| --- | --- | ---: | --- |
| `weight_NM.csv` | New Mexico | 24,983 | `average_score` |
| `weight_GA.csv` | Georgia | 28,587 | `averge_score` |

The Georgia file retains the legacy spelling `averge_score`. The experiment driver accepts either spelling without modifying the data files.

## Source

The measurements are derived from the [Speedtest by Ookla Global Fixed and Mobile Network Performance Maps](https://registry.opendata.aws/speedtest-global-performance/), which provide tile-level download speed, upload speed, latency, test-count, device-count, and spatial information.

The source data are distributed under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International license](https://creativecommons.org/licenses/by-nc-sa/4.0/). Users of these processed files are responsible for complying with the source terms and attribution requirements.

## Reproduction limitation

The repository does not currently include the raw-download and preprocessing scripts or record the source quarter used to construct these files. The committed CSVs are therefore sufficient to run the provided real-data experiment, but not to recreate the processed datasets from the original Ookla release.
