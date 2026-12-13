# Experimental Protocol

- **Benchmarks:** 2018 1-Year US Census ACS PUMS via `folktables` (`ACSIncome` $D_1$, `ACSEmployment` $D_2$, untouched hold-out `ACSPublicCoverage` $D_3$) over 15 fixed states (`CA, TX, FL, NY, PA, IL, OH, GA, NC, MI, WA, MA, AZ, CO, VT`).
- **Splits:** 50% training, 20% development, 30% evaluation per state.
- **Loss & Models:** Clipped normalized logistic loss ($M=5.0$) across 4 regimes ($R_1$--$R_4$).
- **Participation Grid:** 5 mechanisms ($P_0$--$P_4$) $\times$ 6 target masses $q \in \{0.2, 0.3, 0.4, 0.5, 0.6, 0.8\}$ $\times$ 10 held-out seeds (`1001..1010`) = 3,600 runs/method.
- **Monte Carlo Stress Tests:** 1,000 independent replications per scenario ($S_{01}$--$S_{14}$, seed `20270401`) with Wilson 95% score CIs.
- **Frozen Config:** See `configs/02_FROZEN_PROTOCOL_V1_1.json`.
