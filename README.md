# Shifting power dynamics: Does hydrogen diplomacy follow hydrogen potential in ASEAN?

This repository (`geopol_h2_asean`) provides the Python code for data extraction, spatial analysis and figure generation associated with the manuscript.

## Data sources

| Dataset | Source |
| --- | --- |
| Grid-level green hydrogen costs, production potential, suitability and hazard indicators | [optimaH2sites — Zun and McLellan (2027)](https://doi.org/10.1016/j.apenergy.2026.128952) |
| Country risk premium (CRP) | [Damodaran](https://doi.org/10.2139/ssrn.4161010) |
| Hydrogen demand projections (2050) | [NGFS Phase V climate scenarios](https://doi.org/10.5281/zenodo.13989530) — downscaled REMIND-MAgPIE 3.3-4.8 |
| Steel plant locations | [Global Iron and Steel Tracker](https://globalenergymonitor.org/projects/global-iron-steel-tracker/) — March 2026 |
| Chemical plant locations | [Global Chemicals Inventory](https://globalenergymonitor.org/projects/global-chemicals-inventory/) — November 2025 |
| Cement plant locations | [Global Cement and Concrete Tracker](https://globalenergymonitor.org/projects/global-cement-and-concrete-tracker/) — July 2025 |
| Port locations | [World Bank Global International Ports](https://datacatalog.worldbank.org/search/dataset/0038118/global-international-ports) |
| Bilateral merchandise trade (2025) | [UN Comtrade](https://comtradeplus.un.org/) |
| Ammonia shipping cost coefficient | [Schuler et al. (2024)](https://doi.org/10.1016/j.ijhydene.2023.10.004) |
| Maritime routing | [SeaRoute](https://github.com/genthalili/searoute-py) |

The analysis uses precomputed techno-economic outputs from optimaH2sites and does not rerun the underlying production model. Reproduction requires the corrected upstream model outputs corresponding to the manuscript, together with the relevant input dataset versions. Additional inputs include country boundaries and country-level hydrogen export classifications.

Third-party datasets should be obtained from their original providers, subject to the applicable access and redistribution conditions.

## Code and computational environment
TBD

The original analysis was developed using **Python 3.12.8**. The principal dependencies are:

```bash
TBD
```

Exact package versions, script names and execution order are to be documented once the modular Python workflow is finalised. End-to-end execution of the refactored scripts has not yet been verified.

## Citation

TBD

## Licence

All original code in this repository is released under the [MIT Licence](https://opensource.org/license/mit). Third-party datasets remain subject to their respective original licences and terms of use.

