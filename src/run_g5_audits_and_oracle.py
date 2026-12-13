#!/usr/bin/env python3
"""
G5 Audit & Exact Acquisition Oracle Reconciliation Script
Paper 01/10 (fed-participation) — G5 Final Scientific Validation
Reuses G4 artifacts and cached checkpoints without retraining models.
Computes:
  - 03_CANCELLATION_DECOMPOSITION_AUDIT.csv (C02)
  - 05_SEED_LEVEL_EFFECTS.csv (C03)
  - 07_CORRECTED_ACQUISITION_RESULTS.csv (C04: exact 2^|U| subset enumeration for A5_ExactRealizedOpt)
  - Auxiliary summary JSON for figure/table generation and T33-T41 verification.
"""
import gc
import importlib.util
import json
import math
import os
import resource
import time
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from folktables import ACSIncome, ACSEmployment, ACSPublicCoverage

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("FED_PARTICIPATION_ROOT", REPO_ROOT)
G4_DIR = os.environ.get("FED_PARTICIPATION_OUT_DIR", os.path.join(ROOT, "outputs"))
G5_DIR = os.environ.get("FED_PARTICIPATION_G5_DIR", G4_DIR)
SRC_DIR = os.environ.get("FED_PARTICIPATION_SRC_DIR", os.path.join(ROOT, "src"))
CKPT_DIR = os.environ.get("FED_PARTICIPATION_CKPT_DIR", os.path.join(ROOT, "checkpoints"))
os.makedirs(G5_DIR, exist_ok=True)

# Import reusable helpers from G4 confirmatory source (read-only)
spec = importlib.util.spec_from_file_location(
    "g4_real",
    os.path.join(SRC_DIR, "run_g4_confirmatory_real.py"),
)
g4_real = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g4_real)


def exact_realized_min_cost_subset(deltas_u, costs_u, threshold):
    """
    Exact 2^|U| subset enumeration for minimum-cost realized certification:
    Find S subset U minimizing sum_{i in S} costs_u[i] subject to
    sum_{i in S} deltas_u[i] > threshold (strict inequality Uc < 0).
    Returns (feasible, min_cost, selected_indices).
    """
    m = len(deltas_u)
    if threshold < 0.0:
        return True, 0.0, []
    if m == 0:
        return False, float("inf"), []
    masks = np.arange(1, 1 << m, dtype=np.uint32)
    bits = ((masks[:, None] >> np.arange(m, dtype=np.uint32)) & 1).astype(np.float64)
    gains = bits @ np.asarray(deltas_u, dtype=np.float64)
    tot_costs = bits @ np.asarray(costs_u, dtype=np.float64)
    valid = gains > (threshold + 1e-12)
    if not np.any(valid):
        return False, float("inf"), []
    valid_costs = np.where(valid, tot_costs, np.inf)
    best_idx = int(np.argmin(valid_costs))
    best_cost = float(valid_costs[best_idx])
    best_mask = int(masks[best_idx])
    sel = [i for i in range(m) if (best_mask >> i) & 1]
    return True, best_cost, sel


def run_c02_cancellation_audit():
    df = pd.read_csv(os.path.join(G4_DIR, "11_CANCELLATION_DECOMPOSITION_RESULTS.csv"))
    rows = []
    for _, r in df.iterrows():
        D_A = float(r["D_over_A_lipschitz_gap"])
        A_B = float(r["A_over_B_within_client_cancel"])
        B_C = float(r["B_over_C_between_client_cancel"])
        D_C = float(r["D_over_C_total_ratio"])
        ln_DA = math.log(D_A)
        ln_AB = math.log(A_B)
        ln_BC = math.log(B_C)
        ln_DC = math.log(D_C)
        add_err = abs(ln_DC - (ln_DA + ln_AB + ln_BC))
        share_DA = ln_DA / ln_DC if ln_DC > 0 else 0.0
        share_AB = ln_AB / ln_DC if ln_DC > 0 else 0.0
        share_BC = ln_BC / ln_DC if ln_DC > 0 else 0.0
        shares = {
            "D/A_LipschitzGap": share_DA,
            "A/B_WithinClientCancel": share_AB,
            "B/C_BetweenClientCancel": share_BC,
        }
        dom = max(shares, key=shares.get)
        rows.append({
            "dataset": r["dataset"],
            "regime": r["regime"],
            "coupling": r["coupling"],
            "C_abs_delta_pop": r["C_abs_delta_pop"],
            "B_sum_w_abs_EkZ": r["B_sum_w_abs_EkZ"],
            "A_sum_w_Ek_absZ": r["A_sum_w_Ek_absZ"],
            "D_sum_w_dk": r["D_sum_w_dk"],
            "ordering_valid": bool(r["ordering_C_le_B_le_A_le_D"]),
            "D_over_A": round(D_A, 4),
            "A_over_B": round(A_B, 4),
            "B_over_C": round(B_C, 4),
            "D_over_C": round(D_C, 4),
            "ln_D_over_A": round(ln_DA, 6),
            "ln_A_over_B": round(ln_AB, 6),
            "ln_B_over_C": round(ln_BC, 6),
            "ln_D_over_C": round(ln_DC, 6),
            "log_additivity_err": round(add_err, 8),
            "share_D_over_A_pct": round(100.0 * share_DA, 2),
            "share_A_over_B_pct": round(100.0 * share_AB, 2),
            "share_B_over_C_pct": round(100.0 * share_BC, 2),
            "dominant_factor": dom,
        })
    out_df = pd.DataFrame(rows)
    out_df.to_csv(os.path.join(G5_DIR, "03_CANCELLATION_DECOMPOSITION_AUDIT.csv"), index=False)
    return out_df


def run_c04_exact_oracle_reconciliation():
    """
    Re-evaluate acquisition on exact same G4 instances (D1, D2, D3; R1, R3, R4;
    3 cost regimes; ExactRisk & FiniteSampleSeq; P0 & P3; 10 confirmatory seeds)
    using cached G4 checkpoints, adding exact 2^|U| subset-enumerated A5_ExactRealizedOpt.
    """
    tasks = [
        ("D1_ACSIncome", ACSIncome),
        ("D2_ACSEmployment", ACSEmployment),
        ("D3_ACSPublicCoverage", ACSPublicCoverage),
    ]
    ckpt_dir = CKPT_DIR
    acq_rows = []
    oracle_violations = 0
    total_cert_checks = 0
    g4_match_errors = 0

    g4_acq_ref = pd.read_csv(os.path.join(G4_DIR, "13_ACQUISITION_RESULTS.csv"))

    for task_name, task_cls in tasks:
        t0 = time.perf_counter()
        train_data, dev_data, eval_data, w, manifest = g4_real.load_dataset_low_mem(task_name, task_cls)
        ckpt = np.load(os.path.join(ckpt_dir, f"{task_name}_g4_models.npz"))
        K = len(w)
        d_dim = train_data[0][0].shape[1]
        alpha_coup_k = 0.025 / K

        Q_hist = np.zeros((K, d_dim, d_dim), dtype=np.float64)
        n_hist = np.zeros(K, dtype=int)
        n_ev = np.zeros(K, dtype=int)
        for k in range(K):
            Xh = np.vstack([train_data[k][0], dev_data[k][0]]).astype(np.float64)
            Xev = eval_data[k][0].astype(np.float64)
            n_hist[k] = Xh.shape[0]
            n_ev[k] = Xev.shape[0]
            Q_hist[k] = (Xh.T @ Xh) / float(n_hist[k])

        theta1 = ckpt["theta1"].astype(np.float64)
        regimes = [
            ("R1_OrigFedLogReg", np.tile(ckpt["theta2_r1"].astype(np.float64), (K, 1))),
            ("R3_ERM_vs_GroupRewt", np.tile(ckpt["theta2_r3"].astype(np.float64), (K, 1))),
            ("R4_Global_vs_Personalized", ckpt["theta2_r4_mat"].astype(np.float64)),
        ]

        for reg_name, th2_mat in regimes:
            R1_ev, R2_ev = np.zeros(K), np.zeros(K)
            var1_ev, var2_ev = np.zeros(K), np.zeros(K)
            z_pair, var_pair = np.zeros(K), np.zeros(K)
            d_C3 = np.zeros(K)

            for k in range(K):
                Xe = eval_data[k][0].astype(np.float64)
                ye = eval_data[k][1].astype(np.float64)
                th2_k = th2_mat[k]
                v_k = theta1 - th2_k
                v_norm = float(np.linalg.norm(v_k))

                l1, _ = g4_real.clipped_logistic_loss(theta1, Xe, ye)
                l2, _ = g4_real.clipped_logistic_loss(th2_k, Xe, ye)
                z = l1 - l2
                R1_ev[k], R2_ev[k] = float(np.mean(l1)), float(np.mean(l2))
                var1_ev[k], var2_ev[k] = float(np.var(l1, ddof=1)), float(np.var(l2, ddof=1))
                z_pair[k], var_pair[k] = float(np.mean(z)), float(np.var(z, ddof=1))

                proj_h = float(max(0.0, v_k @ Q_hist[k] @ v_k))
                rng_sq = (g4_real.B_NORM * v_norm) ** 2
                eps_q_h = rng_sq * math.sqrt(math.log(1.0 / alpha_coup_k) / (2.0 * n_hist[k]))
                d_C3[k] = min(1.0, math.sqrt(proj_h + eps_q_h + 0.01 * (v_norm ** 2)) / g4_real.M_CLIP)

            delta_pop = float(np.sum(w * (R1_ev - R2_ev)))
            cost_regimes = [
                ("Equal", np.ones(K, dtype=np.float64)),
                ("WeightProp", 1.0 + 5.0 * w),
                ("HeteroNonWeight", np.array([3.0, 1.0, 4.0, 1.5, 2.5, 1.0, 3.5, 1.2, 2.0, 1.0, 4.5, 1.5, 2.8, 1.0, 3.2])),
            ]
            d_acq = d_C3.copy()

            for cost_name, costs in cost_regimes:
                for acq_mode in ["ExactRisk", "FiniteSampleSeq"]:
                    for part_reg in ["P0", "P3"]:
                        for seed in g4_real.CONF_SEEDS:
                            S1, S2, _ = g4_real.generate_participation(
                                part_reg, w, 0.2, manifest, R1_ev, seed, asymmetric=True
                            )
                            sign_t = -1.0 if delta_pop < 0 else 1.0
                            R1_s = R1_ev if sign_t < 0 else R2_ev
                            R2_s = R2_ev if sign_t < 0 else R1_ev
                            z_s = z_pair if sign_t < 0 else -z_pair
                            S1_s = S1 if sign_t < 0 else S2
                            S2_s = S2 if sign_t < 0 else S1

                            def eval_b(s1c, s2c):
                                if acq_mode == "ExactRisk":
                                    _, Lc, Uc, aks, bks = g4_real.coupled_joint_bounds(w, s1c, s2c, R1_s, R2_s, d=d_acq)
                                    return Lc, Uc, aks, bks
                                else:
                                    _, Lc, Uc = g4_real.ci_expanded_coupled_bounds(
                                        w, s1c, s2c, R1_s, R2_s, n_ev, z_s, var_pair, var1_ev, var2_ev,
                                        d=d_acq, alpha_risk=0.025, method="emp_bernstein", fixed_budget_prims=2 * K
                                    )
                                    _, _, _, aks, bks = g4_real.coupled_joint_bounds(w, s1c, s2c, R1_s, R2_s, d=d_acq)
                                    return Lc, Uc, aks, bks

                            L0, U0, ak0, bk0 = eval_b(S1_s, S2_s)
                            unobs_init = [k for k in range(K) if not (S1_s[k] == 1 and S2_s[k] == 1)]
                            gammas = {k: float(w[k] * (bk0[k] - ak0[k])) for k in unobs_init}
                            rng_a = np.random.default_rng(seed * 97 + sum(ord(c) for c in cost_name))

                            ord_rand = list(rng_a.permutation(unobs_init))
                            ord_w = sorted(unobs_init, key=lambda k: -w[k])
                            ord_g = sorted(unobs_init, key=lambda k: -gammas[k])
                            ord_gpc = sorted(unobs_init, key=lambda k: -gammas[k] / costs[k])
                            opt_f, _, sel_l = g4_real.exact_min_cost_cover(
                                [gammas[k] for k in unobs_init], [costs[k] for k in unobs_init], max(0.0, U0)
                            )
                            sel_k = [unobs_init[i] for i in sel_l]
                            ord_ex = sel_k + [k for k in ord_gpc if k not in sel_k]
                            ord_or_greedy = sorted(
                                unobs_init,
                                key=lambda k: -(w[k] * (bk0[k] - (R1_s[k] - R2_s[k]))) / costs[k]
                            )

                            # Exact realized marginal drop per unacquired client k
                            realized_drops = []
                            for k in unobs_init:
                                s1_one, s2_one = S1_s.copy(), S2_s.copy()
                                s1_one[k], s2_one[k] = 1, 1
                                _, U_one, _, _ = eval_b(s1_one, s2_one)
                                realized_drops.append(float(U0 - U_one))

                            exact_feas, exact_min_cost, exact_sel_idx = exact_realized_min_cost_subset(
                                realized_drops, [float(costs[k]) for k in unobs_init], U0
                            )
                            exact_sel_k = [unobs_init[i] for i in exact_sel_idx]

                            if exact_feas:
                                s1_ex, s2_ex = S1_s.copy(), S2_s.copy()
                                for k in exact_sel_k:
                                    s1_ex[k], s2_ex[k] = 1, 1
                                L_ex, U_ex, _, _ = eval_b(s1_ex, s2_ex)
                                assert U_ex < 0.0, f"Exact subset failed to certify: U_ex={U_ex}"
                                exact_mass = float(sum(w[k] for k in exact_sel_k))
                                exact_cnt = len(exact_sel_k)
                                exact_rem_w = float(U_ex - L_ex)
                                exact_rcert = 1
                                exact_wc = int(U_ex < 0 and (sign_t * delta_pop <= 0))
                            else:
                                s1_ex, s2_ex = S1_s.copy(), S2_s.copy()
                                for k in unobs_init:
                                    s1_ex[k], s2_ex[k] = 1, 1
                                L_ex, U_ex, _, _ = eval_b(s1_ex, s2_ex)
                                exact_min_cost = float(sum(costs[k] for k in unobs_init))
                                exact_mass = float(sum(w[k] for k in unobs_init))
                                exact_cnt = len(unobs_init)
                                exact_rem_w = float(U_ex - L_ex)
                                exact_rcert = int(U_ex < 0)
                                exact_wc = int(U_ex < 0 and (sign_t * delta_pop <= 0))

                            for pol, order in [
                                ("A0_Random", ord_rand),
                                ("A1_Weight", ord_w),
                                ("A2_Gamma", ord_g),
                                ("A3_GammaPerCost", ord_gpc),
                                ("A4_ExactOptCover", ord_ex),
                                ("A5_GreedyOracle", ord_or_greedy),
                            ]:
                                s1c, s2c = S1_s.copy(), S2_s.copy()
                                Lc, Uc, _, _ = eval_b(s1c, s2c)
                                cnt, mass, cost = 0, 0.0, 0.0
                                for k in order:
                                    if Uc < 0:
                                        break
                                    s1c[k], s2c[k] = 1, 1
                                    cnt += 1
                                    mass += float(w[k])
                                    cost += float(costs[k])
                                    Lc, Uc, _, _ = eval_b(s1c, s2c)
                                rcert = int(Uc < 0)
                                if rcert == 1:
                                    total_cert_checks += 1
                                    if exact_min_cost > cost + 1e-9:
                                        oracle_violations += 1
                                acq_rows.append({
                                    "dataset": task_name, "model_regime": reg_name, "cost_regime": cost_name,
                                    "acq_mode": acq_mode, "part_regime": part_reg, "seed": seed, "policy": pol,
                                    "opt_feasible": int(opt_f), "exact_realized_feasible": int(exact_feas),
                                    "clients_acquired": cnt, "mass_acquired": round(mass, 4),
                                    "total_cost": round(cost, 4), "rem_width": round(Uc - Lc, 6),
                                    "realized_certified": rcert, "wrong_cert": int(Uc < 0 and (sign_t * delta_pop <= 0)),
                                    "abstain": int(1 - rcert),
                                })

                            acq_rows.append({
                                "dataset": task_name, "model_regime": reg_name, "cost_regime": cost_name,
                                "acq_mode": acq_mode, "part_regime": part_reg, "seed": seed,
                                "policy": "A5_ExactRealizedOpt",
                                "opt_feasible": int(opt_f), "exact_realized_feasible": int(exact_feas),
                                "clients_acquired": exact_cnt, "mass_acquired": round(exact_mass, 4),
                                "total_cost": round(exact_min_cost, 4), "rem_width": round(exact_rem_w, 6),
                                "realized_certified": exact_rcert, "wrong_cert": exact_wc,
                                "abstain": int(1 - exact_rcert),
                            })

        del train_data, dev_data, eval_data
        gc.collect()
        print(f"C04 oracle reconciliation finished {task_name} in {time.perf_counter() - t0:.2f}s")

    out_df = pd.DataFrame(acq_rows)

    # Cross-check exact reproduction of G4 A0..A4 & A5_GreedyOracle (named A5_Oracle_Diag in G4)
    for pol_g5, pol_g4 in [
        ("A0_Random", "A0_Random"), ("A1_Weight", "A1_Weight"), ("A2_Gamma", "A2_Gamma"),
        ("A3_GammaPerCost", "A3_GammaPerCost"), ("A4_ExactOptCover", "A4_ExactOptCover"),
        ("A5_GreedyOracle", "A5_Oracle_Diag"),
    ]:
        m5 = out_df[out_df["policy"] == pol_g5]["total_cost"].mean()
        m4 = g4_acq_ref[g4_acq_ref["policy"] == pol_g4]["total_cost"].mean()
        if abs(m5 - m4) > 1e-6:
            g4_match_errors += 1
            print(f"WARNING mismatch {pol_g5}: g5={m5:.6f} vs g4={m4:.6f}")

    out_df.to_csv(os.path.join(G5_DIR, "07_CORRECTED_ACQUISITION_RESULTS.csv"), index=False)
    print(f"Total certifying checks: {total_cert_checks}, oracle lower-bound violations: {oracle_violations}, G4 match errors: {g4_match_errors}")
    return out_df, total_cert_checks, oracle_violations, g4_match_errors


def run_c03_seed_level_effects(acq_df):
    w_df = pd.read_csv(os.path.join(G4_DIR, "09_IDENTIFICATION_WIDTH_RESULTS.csv"))
    c_df = pd.read_csv(os.path.join(G4_DIR, "10_RANKING_CERTIFICATION_RESULTS.csv"))

    w_piv = w_df.groupby(["seed", "method"])["ci_width"].mean().unstack()
    a_hnw = acq_df[(acq_df["cost_regime"] == "HeteroNonWeight") & (acq_df["acq_mode"] == "ExactRisk")]
    a_piv = a_hnw.groupby(["seed", "policy"])["total_cost"].mean().unstack()
    a_wp = acq_df[(acq_df["cost_regime"] == "WeightProp") & (acq_df["acq_mode"] == "ExactRisk")]
    a_wp_piv = a_wp.groupby(["seed", "policy"])["total_cost"].mean().unstack()

    comparisons = [
        ("PC1_Width_C3_vs_M0", "Primary", "CI Width", "C3_HistQ_Drift", "M0_Manski",
         w_piv["C3_HistQ_Drift"], w_piv["M0_Manski"]),
        ("PC2_Width_C3_vs_C0", "Primary", "CI Width", "C3_HistQ_Drift", "C0_Global",
         w_piv["C3_HistQ_Drift"], w_piv["C0_Global"]),
        ("PC3_AcqCost_A3_vs_A1_HeteroNonWeight_ExactRisk", "Primary", "Acquisition Cost", "A3_GammaPerCost", "A1_Weight",
         a_piv["A3_GammaPerCost"], a_piv["A1_Weight"]),
        ("PC4_AcqCost_A4_vs_A1_HeteroNonWeight_ExactRisk", "Primary", "Acquisition Cost", "A4_ExactOptCover", "A1_Weight",
         a_piv["A4_ExactOptCover"], a_piv["A1_Weight"]),
        ("SC1_AcqCost_A4_vs_A5Exact_HeteroNonWeight_ExactRisk", "Secondary", "Acquisition Cost", "A4_ExactOptCover", "A5_ExactRealizedOpt",
         a_piv["A4_ExactOptCover"], a_piv["A5_ExactRealizedOpt"]),
        ("SC2_AcqCost_A3_vs_A0_HeteroNonWeight_ExactRisk", "Secondary", "Acquisition Cost", "A3_GammaPerCost", "A0_Random",
         a_piv["A3_GammaPerCost"], a_piv["A0_Random"]),
        ("SC3_AcqCost_A4_vs_A1_WeightProp_ExactRisk", "Secondary", "Acquisition Cost", "A4_ExactOptCover", "A1_Weight",
         a_wp_piv["A4_ExactOptCover"], a_wp_piv["A1_Weight"]),
    ]

    raw_rows = []
    primary_pvals = []
    for cid, fam, metric, m_a, m_b, s_a, s_b in comparisons:
        diffs = (s_a - s_b).values
        mean_a, mean_b = float(np.mean(s_a)), float(np.mean(s_b))
        mean_d = float(np.mean(diffs))
        med_d = float(np.median(diffs))
        sd_d = float(np.std(diffs, ddof=1))
        rel_pct = 100.0 * mean_d / mean_b if mean_b != 0 else 0.0
        n_neg = int(np.sum(diffs < -1e-12))
        n_pos = int(np.sum(diffs > 1e-12))
        n_zero = int(np.sum(np.abs(diffs) <= 1e-12))
        if n_neg + n_pos == 0:
            w_stat, p_raw = 0.0, 1.0
        else:
            res = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided", method="exact")
            w_stat, p_raw = float(res.statistic), float(res.pvalue)
        raw_rows.append({
            "comparison_id": cid, "family": fam, "metric": metric,
            "method_A": m_a, "method_B": m_b, "n_seeds": len(diffs),
            "mean_A": round(mean_a, 6), "mean_B": round(mean_b, 6),
            "mean_diff_A_minus_B": round(mean_d, 6),
            "median_diff_A_minus_B": round(med_d, 6),
            "sd_diff": round(sd_d, 6),
            "rel_change_pct": round(rel_pct, 2),
            "n_neg": n_neg, "n_zero": n_zero, "n_pos": n_pos,
            "wilcoxon_W": round(w_stat, 4),
            "p_raw_exact": round(p_raw, 6),
            "p_holm_primary4": None,
            "seed_diffs_json": json.dumps({str(int(k)): round(float(v), 6) for k, v in (s_a - s_b).items()}),
        })
        if fam == "Primary":
            primary_pvals.append((len(raw_rows) - 1, p_raw))

    primary_pvals.sort(key=lambda x: x[1])
    m_prim = len(primary_pvals)
    running_max = 0.0
    for rank, (idx, pval) in enumerate(primary_pvals):
        adj = min(1.0, pval * (m_prim - rank))
        running_max = max(running_max, adj)
        raw_rows[idx]["p_holm_primary4"] = round(running_max, 6)

    out_df = pd.DataFrame(raw_rows)
    out_df.to_csv(os.path.join(G5_DIR, "05_SEED_LEVEL_EFFECTS.csv"), index=False)

    c3 = c_df[c_df["method"] == "C3_HistQ_Drift"]
    seed_cert = c3.groupby("seed").agg(
        n_runs=("correct_cert", "count"),
        n_cert=("correct_cert", "sum"),
        cert_rate=("correct_cert", "mean"),
        n_wrong=("wrong_cert", "sum"),
        n_cov=("covers_oracle", "sum"),
    ).reset_index()
    return out_df, seed_cert


def main():
    t_start = time.perf_counter()
    c02_df = run_c02_cancellation_audit()
    acq_df, total_cert_checks, oracle_violations, g4_match_errors = run_c04_exact_oracle_reconciliation()
    c03_df, seed_cert = run_c03_seed_level_effects(acq_df)

    print("\n=== C02 C3 DOMINANT FACTOR SUMMARY ===")
    c3_dec = c02_df[c02_df["coupling"] == "C3_HistQ_Drift"]
    print(c3_dec[["dataset", "regime", "D_over_A", "A_over_B", "B_over_C", "D_over_C",
                  "share_D_over_A_pct", "share_A_over_B_pct", "dominant_factor"]].to_string(index=False))

    print("\n=== C03 SEED-LEVEL EFFECTS ===")
    print(c03_df[["comparison_id", "mean_A", "mean_B", "rel_change_pct", "wilcoxon_W", "p_raw_exact", "p_holm_primary4"]].to_string(index=False))

    print("\n=== C03 SEED-LEVEL C3 CERTIFICATION SUMMARY ===")
    print(f"Pooled: {int(seed_cert['n_cert'].sum())}/{int(seed_cert['n_runs'].sum())} ({100*seed_cert['n_cert'].sum()/seed_cert['n_runs'].sum():.3f}%)")
    print(f"Seed-level cert_rate: mean={100*seed_cert['cert_rate'].mean():.3f}%, sd={100*seed_cert['cert_rate'].std(ddof=1):.3f}%, "
          f"min={100*seed_cert['cert_rate'].min():.3f}%, max={100*seed_cert['cert_rate'].max():.3f}%")

    print("\n=== C04 ACQUISITION SUMMARY (BY COST REGIME & MODE) ===")
    summary_acq = acq_df.groupby(["cost_regime", "acq_mode", "policy"]).agg(
        mean_cost=("total_cost", "mean"),
        cert_rate=("realized_certified", "mean"),
        mean_clients=("clients_acquired", "mean"),
        wrong_cert=("wrong_cert", "sum"),
    ).reset_index()
    print(summary_acq.to_string(index=False))

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    wall_s = time.perf_counter() - t_start
    audit_meta = {
        "audit_wall_seconds": round(wall_s, 3),
        "audit_peak_rss_mb": round(peak_rss_mb, 2),
        "total_certifying_checks": total_cert_checks,
        "oracle_lower_bound_violations": oracle_violations,
        "g4_exact_match_errors": g4_match_errors,
        "seed_cert_summary": {
            "pooled_cert": int(seed_cert["n_cert"].sum()),
            "pooled_n": int(seed_cert["n_runs"].sum()),
            "seed_mean_pct": round(100.0 * float(seed_cert["cert_rate"].mean()), 4),
            "seed_sd_pct": round(100.0 * float(seed_cert["cert_rate"].std(ddof=1)), 4),
            "seed_min_pct": round(100.0 * float(seed_cert["cert_rate"].min()), 4),
            "seed_max_pct": round(100.0 * float(seed_cert["cert_rate"].max()), 4),
        },
    }
    os.makedirs(os.path.join(G5_DIR, "17_FIGURE_TABLE_GENERATION_SOURCE"), exist_ok=True)
    with open(os.path.join(G5_DIR, "17_FIGURE_TABLE_GENERATION_SOURCE", "g5_audit_meta.json"), "w") as f:
        json.dump(audit_meta, f, indent=2)
    print(f"\nCompleted G5 audits in {wall_s:.2f}s, peak RSS {peak_rss_mb:.2f} MB")


if __name__ == "__main__":
    main()
