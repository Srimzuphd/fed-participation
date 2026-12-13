# Data Provenance

All real-data experiments use the public 2018 1-Year American Community Survey (ACS) Public Use Microdata Sample (PUMS) distributed by the U.S. Census Bureau and accessed programmatically via `folktables` (Ding et al., NeurIPS 2021) across a fixed 15-state federation:

- `D1_ACSIncome` (income classification, 15 US states)
- `D2_ACSEmployment` (employment classification, 15 US states)
- `D3_ACSPublicCoverage` (public health coverage classification, 15 US states — an additional hold-out task drawn from the same 2018 1-Year ACS source, not an independent external dataset)

No raw Census microdata files (`psam_p*.csv`) are redistributed in this repository. Static repository checks confirm absence of raw microdata files; full runtime split isolation is enforced in `src/run_g4_confirmatory_real.py` during Mode C execution.
