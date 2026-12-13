# Mathematical Assumptions

- **Finite-Federation Estimand:** $\Delta_{\mathrm{pop}} = \sum_{k=1}^K w_k (r_{k,1} - r_{k,2})$ with known strictly positive weights $\sum_k w_k = 1$.
- **Theorem 1 (Box-and-Strip):** Valid for arbitrary MNAR participation conditional on valid marginal boxes and coupling radii $|r_{k,1} - r_{k,2}| \le d_k$.
- **Proposition 2 (Local Perturbation):** Under $C^2$ smoothness of $R_{\mathrm{pop}}$ at $\theta_1$ with $g^\top v = 0$ and $v^\top H v \neq 0$, $\bar{d}(t)/|\Delta(t)| = 2\bar{c}(v)/(|v^\top H v|t) + o(1/t) = \Theta(1/t)$ (sharpening to $+O(1)$ under $C^3$ smoothness).
- **Theorem 3 & Proposition 3 (Simultaneous & Sequential Validity):** Conditioned on realized participation partitions and fixed $n_k$ (participation independent of local evaluation sample noise), fixed candidate models $(f_1, f_2)$, single fixed-$n_k$ evaluation per client primitive, and conditional drift $\|Q_{k,\mathrm{eval}} - Q_{k,\mathrm{hist}}\|_{\mathrm{op}} \le \eta_{\mathrm{shift}}$ for $C_3$ (unneeded for $C_4$).
