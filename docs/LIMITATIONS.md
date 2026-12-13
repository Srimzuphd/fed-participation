# Limitations and Threats to Validity

- Clipped logistic regression on bounded tabular features (deep non-convex networks require separate studies).
- Single 2018 ACS 1-Year frame over 15 fixed US states (finite empirical federation estimand, not national survey inference).
- Low cross-state ranking heterogeneity ($B/C \le 1.0107\times$) on real ACS models.
- $C_3$ validity is conditional on $\|Q_{k,\mathrm{eval}} - Q_{k,\mathrm{hist}}\|_{\mathrm{op}} \le \eta_{\mathrm{shift}}$ and fixed model separation; $C_4$ removes drift assumptions using held-out unlabeled evaluation covariates.
