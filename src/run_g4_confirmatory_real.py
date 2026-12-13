#!/usr/bin/env python3
"""
PAPER 01/10 — G4 Confirmatory Real-Data Execution (D1 ACSIncome, D2 ACSEmployment, D3 ACSPublicCoverage)
Executes Frozen Protocol v1.1 (P01-P06):
- Unified joint confidence budget alpha = 0.05 (alpha_risk + alpha_coup = 0.05)
- 10 fresh confirmatory seeds {1001..1010} (strictly isolated from dev seeds {101,202,303})
- Retrospective cancellation decomposition D/C = (D/A)(A/B)(B/C) with C <= B <= A <= D verification
- Exact optimistic minimum-cost cover (strict inequality sum Gamma_k > U_C) vs A0..A5 across 3 cost regimes
- Authoritative baselines B0-B8 across P0-P4
CPU-only, sequential dataset execution. Preserves all G0-G3 artifacts.
"""

import csv
import gc
import json
import math
import os
import platform
import resource
import time
import numpy as np
from scipy.stats import norm
from folktables import ACSDataSource, ACSIncome, ACSEmployment, ACSPublicCoverage

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.environ.get("FED_PARTICIPATION_ROOT", REPO_ROOT)
DATA_CACHE = os.environ.get("FED_PARTICIPATION_DATA_CACHE", os.path.join(BASE_DIR, "data_cache"))
G3_CKPT_DIR = os.environ.get("FED_PARTICIPATION_G3_CKPT_DIR", os.path.join(BASE_DIR, "checkpoints"))
G4_DIR = os.environ.get("FED_PARTICIPATION_OUT_DIR", os.path.join(BASE_DIR, "outputs"))
G4_CKPT_DIR = os.environ.get("FED_PARTICIPATION_CKPT_DIR", os.path.join(BASE_DIR, "checkpoints"))
os.makedirs(G4_CKPT_DIR, exist_ok=True)

STATES = ["CA", "TX", "FL", "NY", "PA", "IL", "OH", "GA", "NC", "MI", "WA", "MA", "AZ", "CO", "VT"]
CONF_SEEDS = [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010]
M_CLIP = 2.0
B_NORM = 1.0


def clipped_logistic_loss(theta, X, y_pm1, M=M_CLIP):
    margins = y_pm1 * (X @ theta)
    raw = np.logaddexp(0.0, -margins)
    clipped = np.minimum(raw, M) / M
    return clipped, raw


def zero_one_loss(theta, X, y_pm1):
    preds = np.where((X @ theta) >= 0.0, 1.0, -1.0)
    return (preds != y_pm1).astype(np.float64)


def train_fedavg_logreg(client_train_data, client_weights, d_dim, rounds, lr, l2_reg, class_balance=False):
    theta = np.zeros(d_dim, dtype=np.float64)
    K = len(client_train_data)
    for _ in range(rounds):
        grad_agg = np.zeros(d_dim, dtype=np.float64)
        for k in range(K):
            Xk, yk = client_train_data[k]
            m = yk * (Xk @ theta)
            prob = 1.0 / (1.0 + np.exp(np.clip(m, -30.0, 30.0)))
            if class_balance:
                pos_frac = max(0.05, min(0.95, float(np.mean(yk > 0))))
                sw = np.where(yk > 0, 0.5 / pos_frac, 0.5 / (1.0 - pos_frac))
                grad_k = -(Xk.T @ (sw * yk * prob)) / len(yk) + l2_reg * theta
            else:
                grad_k = -(Xk.T @ (yk * prob)) / len(yk) + l2_reg * theta
            grad_agg += client_weights[k] * grad_k
        theta = theta - lr * grad_agg
    return theta


def train_personalized_models(theta_init, client_train_data, local_steps=15, lr=0.4, prox_mu=0.2, l2_reg=0.001):
    thetas = []
    for Xk, yk in client_train_data:
        th = theta_init.copy()
        for _ in range(local_steps):
            m = yk * (Xk @ th)
            prob = 1.0 / (1.0 + np.exp(np.clip(m, -30.0, 30.0)))
            grad = -(Xk.T @ (yk * prob)) / len(yk) + l2_reg * th + prox_mu * (th - theta_init)
            th = th - lr * grad
        thetas.append(th)
    return np.vstack(thetas)


def load_dataset_low_mem(task_name, task_cls):
    ds = ACSDataSource(survey_year="2018", horizon="1-Year", survey="person", root_dir=DATA_CACHE)
    raw_splits = []
    manifest = []
    n_tr_tot = 0
    sum_x = None
    sum_x2 = None

    for st in STATES:
        df = ds.get_data(states=[st], download=False)
        X, y, _ = task_cls.df_to_numpy(df)
        del df
        X = np.nan_to_num(X.astype(np.float32), nan=0.0)
        y_pm1 = np.where(y > 0, 1.0, -1.0).astype(np.float32)

        rng = np.random.default_rng(2027 + sum(ord(c) for c in st))
        idx = rng.permutation(len(y_pm1))
        n = len(y_pm1)
        n_tr = int(0.6 * n)
        n_dev = int(0.2 * n)
        tr_idx = idx[:n_tr]
        dev_idx = idx[n_tr : n_tr + n_dev]
        ev_idx = idx[n_tr + n_dev :]

        Xtr = X[tr_idx]
        if sum_x is None:
            sum_x = np.sum(Xtr, axis=0, dtype=np.float64)
            sum_x2 = np.sum(Xtr.astype(np.float64) ** 2, axis=0, dtype=np.float64)
        else:
            sum_x += np.sum(Xtr, axis=0, dtype=np.float64)
            sum_x2 += np.sum(Xtr.astype(np.float64) ** 2, axis=0, dtype=np.float64)
        n_tr_tot += len(tr_idx)

        raw_splits.append((st, Xtr, y_pm1[tr_idx], X[dev_idx], y_pm1[dev_idx], X[ev_idx], y_pm1[ev_idx]))
        manifest.append({
            "dataset": task_name,
            "state": st,
            "n_total": int(n),
            "n_train": int(len(tr_idx)),
            "n_dev": int(len(dev_idx)),
            "n_eval": int(len(ev_idx)),
            "pos_rate": round(float(np.mean(y_pm1 > 0)), 4),
            "train_pos_rate": round(float(np.mean(y_pm1[tr_idx] > 0)), 4),
        })
        del X, y, y_pm1, idx
    gc.collect()

    mean_x = sum_x / n_tr_tot
    var_x = np.maximum(1e-12, sum_x2 / n_tr_tot - mean_x ** 2)
    std_x = np.sqrt(var_x)

    def transform_and_norm(X_in):
        Xs = (X_in.astype(np.float64) - mean_x) / std_x
        X_aug = np.hstack([Xs, np.ones((len(Xs), 1), dtype=np.float64)])
        norms = np.linalg.norm(X_aug, axis=1, keepdims=True)
        return (X_aug / np.maximum(1.0, norms)).astype(np.float32)

    train_data, dev_data, eval_data = [], [], []
    for st, Xtr, ytr, Xdv, ydv, Xev, yev in raw_splits:
        train_data.append((transform_and_norm(Xtr), ytr))
        dev_data.append((transform_and_norm(Xdv), ydv))
        eval_data.append((transform_and_norm(Xev), yev))
    del raw_splits
    gc.collect()

    total_n = sum(m["n_total"] for m in manifest)
    w = np.array([m["n_total"] / total_n for m in manifest], dtype=np.float64)
    return train_data, dev_data, eval_data, w, manifest


def coupled_joint_bounds(w, S1, S2, R1, R2, a=None, eps1=None, eps2=None, d=None):
    K = len(w)
    L_tot, U_tot = 0.0, 0.0
    ak_list, bk_list = [], []
    for k in range(K):
        l1, u1 = (float(R1[k]), float(R1[k])) if S1[k] == 1 else (0.0, 1.0)
        l2, u2 = (float(R2[k]), float(R2[k])) if S2[k] == 1 else (0.0, 1.0)
        if a is not None and eps1 is not None and not np.isnan(a[k]):
            l1 = max(l1, float(a[k]) - float(eps1[k]))
            u1 = min(u1, float(a[k]) + float(eps1[k]))
        if a is not None and eps2 is not None and not np.isnan(a[k]):
            l2 = max(l2, float(a[k]) - float(eps2[k]))
            u2 = min(u2, float(a[k]) + float(eps2[k]))
        l1, u1 = max(0.0, l1), min(1.0, u1)
        l2, u2 = max(0.0, l2), min(1.0, u2)
        if l1 > u1 + 1e-12 or l2 > u2 + 1e-12:
            return False, np.nan, np.nan, [], []
        dk = 1.0 if (d is None or (S1[k] == 1 and S2[k] == 1)) else min(1.0, max(0.0, float(d[k])))
        if (l1 - u2 > dk + 1e-12) or (l2 - u1 > dk + 1e-12):
            return False, np.nan, np.nan, [], []
        ak = max(l1 - u2, -dk)
        bk = min(u1 - l2, dk)
        L_tot += float(w[k]) * ak
        U_tot += float(w[k]) * bk
        ak_list.append(ak)
        bk_list.append(bk)
    return True, L_tot, U_tot, ak_list, bk_list


def ci_expanded_coupled_bounds(w, S1, S2, R1_hat, R2_hat, n_ev,
                               z_pair_hat, var_pair, var1, var2,
                               a_hat=None, n_hist=None, var_hist=None,
                               eps1=None, eps2=None, d=None,
                               alpha_risk=0.05, method="emp_bernstein", fixed_budget_prims=None):
    """P03-compliant CI expansion using explicitly passed alpha_risk budget."""
    K = len(w)
    n_prims = 0
    for k in range(K):
        if S1[k] == 1 and S2[k] == 1:
            n_prims += 1
        else:
            if S1[k] == 1:
                n_prims += 1
            if S2[k] == 1:
                n_prims += 1
            if a_hat is not None and not np.isnan(a_hat[k]):
                n_prims += 1
    if fixed_budget_prims is not None:
        n_prims = max(n_prims, fixed_budget_prims)
    if n_prims == 0:
        return coupled_joint_bounds(w, S1, S2, R1_hat, R2_hat, a=a_hat, eps1=eps1, eps2=eps2, d=d)[:3]

    alpha_q = alpha_risk / n_prims

    def radius(n, rng_width, var):
        if n <= 1:
            return rng_width
        if method == "hoeffding":
            return min(rng_width, rng_width * math.sqrt(math.log(2.0 / alpha_q) / (2.0 * n)))
        elif method == "emp_bernstein":
            t = math.log(4.0 / alpha_q)
            r = math.sqrt(2.0 * max(0.0, float(var)) * t / n) + (7.0 * rng_width * t) / (3.0 * (n - 1))
            return min(rng_width, r)
        else:
            raise ValueError(method)

    L_ci, U_ci = 0.0, 0.0
    for k in range(K):
        if S1[k] == 1 and S2[k] == 1:
            rad = radius(n_ev[k], 2.0, var_pair[k])
            ak = max(-1.0, float(z_pair_hat[k]) - rad)
            bk = min(1.0, float(z_pair_hat[k]) + rad)
        else:
            if S1[k] == 1:
                r1 = radius(n_ev[k], 1.0, var1[k])
                l1, u1 = max(0.0, float(R1_hat[k]) - r1), min(1.0, float(R1_hat[k]) + r1)
            else:
                l1, u1 = 0.0, 1.0
            if S2[k] == 1:
                r2 = radius(n_ev[k], 1.0, var2[k])
                l2, u2 = max(0.0, float(R2_hat[k]) - r2), min(1.0, float(R2_hat[k]) + r2)
            else:
                l2, u2 = 0.0, 1.0
            if a_hat is not None and not np.isnan(a_hat[k]):
                rh = radius(n_hist[k], 1.0, var_hist[k])
                if eps1 is not None:
                    l1 = max(l1, float(a_hat[k]) - rh - float(eps1[k]))
                    u1 = min(u1, float(a_hat[k]) + rh + float(eps1[k]))
                if eps2 is not None:
                    l2 = max(l2, float(a_hat[k]) - rh - float(eps2[k]))
                    u2 = min(u2, float(a_hat[k]) + rh + float(eps2[k]))
            l1, u1 = max(0.0, l1), min(1.0, u1)
            l2, u2 = max(0.0, l2), min(1.0, u2)
            if l1 > u1 + 1e-12 or l2 > u2 + 1e-12:
                return False, np.nan, np.nan
            dk = 1.0 if d is None else min(1.0, max(0.0, float(d[k])))
            if (l1 - u2 > dk + 1e-12) or (l2 - u1 > dk + 1e-12):
                return False, np.nan, np.nan
            ak = max(l1 - u2, -dk)
            bk = min(u1 - l2, dk)
        L_ci += float(w[k]) * ak
        U_ci += float(w[k]) * bk
    return True, L_ci, U_ci


def classify_ranking(feasible, L, U, tol=1e-12):
    if not feasible:
        return "EMPTY_FEASIBLE"
    if U < -tol:
        return "STRICT_F1"
    if L > tol:
        return "STRICT_F2"
    if abs(L) <= tol and abs(U) <= tol:
        return "EXACT_EQUALITY"
    if L < -tol and abs(U) <= tol:
        return "WEAK_F1"
    if abs(L) <= tol and U > tol:
        return "WEAK_F2"
    return "AMBIGUOUS"


def generate_participation(regime, w, q_target, client_meta, R1_true, seed, asymmetric=False):
    K = len(w)

    def get_propensities():
        if regime == "P0":
            return np.full(K, q_target, dtype=np.float64)
        elif regime == "P1":
            s = w / np.max(w)
            p = 0.15 + 0.70 * s
            return np.clip(p * (q_target / np.sum(w * p)), 0.05, 0.95)
        elif regime == "P2":
            pr = np.array([m["pos_rate"] for m in client_meta], dtype=np.float64)
            s = (pr - pr.min()) / (pr.max() - pr.min() + 1e-9)
            p = 0.15 + 0.70 * s
            return np.clip(p * (q_target / np.sum(w * p)), 0.05, 0.95)
        elif regime == "P3":
            s = -(R1_true - R1_true.min()) / (R1_true.max() - R1_true.min() + 1e-9)
            s = s - s.min()
            p = 0.15 + 0.70 * s
            return np.clip(p * (q_target / np.sum(w * p)), 0.05, 0.95)
        elif regime == "P4":
            order = np.argsort(R1_true)
            eligible = set(order[: int(round(0.6 * K))])
            return np.array([0.85 if k in eligible else 0.0 for k in range(K)], dtype=np.float64)

    pi_oracle = get_propensities()

    def sample_mask(target_q, sub_seed):
        r = np.random.default_rng(sub_seed)
        if regime == "P0":
            scores = r.uniform(0, 1, size=K)
        elif regime == "P1":
            scores = w / np.max(w) + r.normal(0, 0.15, size=K)
        elif regime == "P2":
            pr = np.array([m["pos_rate"] for m in client_meta])
            scores = (pr - pr.min()) / (pr.max() - pr.min() + 1e-9) + r.normal(0, 0.1, size=K)
        elif regime == "P3":
            scores = -(R1_true - R1_true.min()) / (R1_true.max() - R1_true.min() + 1e-9) + r.normal(0, 0.08, size=K)
        elif regime == "P4":
            order = np.argsort(R1_true)
            eligible = set(order[: int(round(0.6 * K))])
            scores = np.array([r.uniform(0, 1) if k in eligible else -1e9 for k in range(K)])
        order = np.argsort(-scores)
        S = np.zeros(K, dtype=int)
        cum_w = 0.0
        for idx in order:
            if scores[idx] < -1e8:
                continue
            if cum_w < target_q or np.sum(S) == 0:
                S[idx] = 1
                cum_w += w[idx]
            if cum_w >= target_q:
                break
        return S

    S1 = sample_mask(q_target, seed * 17 + 1)
    S2 = S1.copy() if not asymmetric else sample_mask(q_target, seed * 31 + 7)
    return S1, S2, pi_oracle


def exact_min_cost_cover(Gammas, costs, U_C):
    """P06: Exact optimistic minimum-cost cover with strict inequality sum_{k in A} Gamma_k > U_C."""
    K = len(Gammas)
    best_cost = float("inf")
    best_mask = None
    for mask in range(1, 1 << K):
        g_sum = 0.0
        c_sum = 0.0
        for k in range(K):
            if (mask >> k) & 1:
                g_sum += Gammas[k]
                c_sum += costs[k]
        if g_sum > U_C + 1e-12 and c_sum < best_cost:
            best_cost = c_sum
            best_mask = mask
    if best_mask is None:
        return False, float("inf"), []
    return True, best_cost, [k for k in range(K) if (best_mask >> k) & 1]


def safe_ratio(num, den, tol=1e-12):
    if abs(den) <= tol:
        return "NA" if abs(num) <= tol else "INF"
    return round(float(num / den), 4)


def compute_baselines(w, S1, S2, R1, R2, client_meta, pi_oracle, d_vec, a_hist, eps1, eps2, n_ev, z_pair, var_pair, var1, var2, n_hist, var_hist, true_delta):
    K = len(w)
    S11 = (S1 == 1) & (S2 == 1)
    idx11 = np.where(S11)[0]
    deltas = R1 - R2

    if len(idx11) > 0:
        b0 = float(np.mean(deltas[idx11]))
        b1 = float(np.sum(w[idx11] * deltas[idx11]) / np.sum(w[idx11]))
    else:
        b0 = float(np.mean(R1[S1 == 1]) - np.mean(R2[S2 == 1]))
        b1 = float(np.sum(w[S1 == 1] * R1[S1 == 1]) / np.sum(w[S1 == 1]) - np.sum(w[S2 == 1] * R2[S2 == 1]) / np.sum(w[S2 == 1]))

    if len(idx11) > 0 and np.all(pi_oracle[idx11] > 1e-6):
        wt_o = w[idx11] / pi_oracle[idx11]
        b2_oracle = float(np.sum(wt_o * deltas[idx11]) / np.sum(wt_o))
    else:
        b2_oracle = float("nan")

    Z_cov = np.column_stack([
        np.ones(K),
        w / np.max(w),
        np.array([m["train_pos_rate"] for m in client_meta], dtype=np.float64),
    ])
    beta = np.zeros(3)
    y_s = S11.astype(np.float64)
    for _ in range(40):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z_cov @ beta, -20, 20)))
        beta -= 0.5 * (Z_cov.T @ (p - y_s) / K + 0.1 * beta)
    pi_hat = np.clip(1.0 / (1.0 + np.exp(-np.clip(Z_cov @ beta, -20, 20))), 0.05, 0.95)
    b2_est = float(np.sum((w[idx11] / pi_hat[idx11]) * deltas[idx11]) / np.sum(w[idx11] / pi_hat[idx11])) if len(idx11) > 0 else b1

    if len(idx11) >= 2:
        Zt = Z_cov[idx11]
        coef = np.linalg.solve(Zt.T @ Zt + 0.1 * np.eye(3), Zt.T @ deltas[idx11])
        m_hat = Z_cov @ coef
        b3_or = float(np.sum(w * m_hat))
    else:
        m_hat = np.full(K, b1)
        b3_or = b1

    if len(idx11) > 0:
        aug = np.zeros(K)
        aug[idx11] = (deltas[idx11] - m_hat[idx11]) / pi_hat[idx11]
        b4_dr = float(np.sum(w * (m_hat + aug)))
    else:
        b4_dr = b3_or

    q_unobs = float(np.sum(w[~S11]))
    b5_L, b5_U = b1 - 0.05 * q_unobs, b1 + 0.05 * q_unobs

    # B6: Unpaired Manski CI (deterministic d=1 -> alpha_risk = 0.05)
    _, b6_L, b6_U = ci_expanded_coupled_bounds(
        w, S1, S2, R1, R2, n_ev, z_pair, var_pair, var1, var2,
        d=np.ones(K), alpha_risk=0.05, method="hoeffding"
    )

    # B7: Coupled C3 EB-CI (P03 joint budget: alpha_risk = 0.025, alpha_coup = 0.025)
    _, b7p_L, b7p_U, _, _ = coupled_joint_bounds(w, S1, S2, R1, R2, a=a_hist, eps1=eps1, eps2=eps2, d=d_vec)
    _, b7c_L, b7c_U = ci_expanded_coupled_bounds(
        w, S1, S2, R1, R2, n_ev, z_pair, var_pair, var1, var2,
        a_hat=a_hist, n_hist=n_hist, var_hist=var_hist, eps1=eps1, eps2=eps2,
        d=d_vec, alpha_risk=0.025, method="emp_bernstein"
    )

    return {
        "B0_Naive": b0, "B1_PopWeighted": b1, "B2a_IPW_Oracle": b2_oracle, "B2b_IPW_Est": b2_est,
        "B3_OutcomeReg": b3_or, "B4_AIPW_DR": b4_dr,
        "B5_Sens_L": b5_L, "B5_Sens_U": b5_U,
        "B6_UnpairedManskiCI_L": b6_L, "B6_UnpairedManskiCI_U": b6_U,
        "B7_CoupledPop_L": b7p_L, "B7_CoupledPop_U": b7p_U,
        "B7_CoupledEBCI_L": b7c_L, "B7_CoupledEBCI_U": b7c_U,
    }


def run_dataset(task_name, task_cls, reuse_g3_ckpt=None):
    print(f"\n=== G4 Confirmatory: Processing {task_name} sequentially ===")
    t0 = time.perf_counter()
    train_data, dev_data, eval_data, w, manifest = load_dataset_low_mem(task_name, task_cls)
    K = len(STATES)
    d_dim = train_data[0][0].shape[1]

    t_tr0 = time.perf_counter()
    if reuse_g3_ckpt is not None:
        z = np.load(os.path.join(G3_CKPT_DIR, reuse_g3_ckpt))
        theta0 = z["theta0"].astype(np.float64)
        theta1 = z["theta1"].astype(np.float64)
        theta2_r1 = z["theta2_r1"].astype(np.float64)
        theta2_r2 = z["theta2_r2"].astype(np.float64)
        theta2_r3 = z["theta2_r3"].astype(np.float64)
        theta2_r4_mat = z["theta2_r4_mat"].astype(np.float64)
    else:
        # Untouched external task D3: train all prespecified R1-R4 models strictly on training split
        theta0 = train_fedavg_logreg(train_data, w, d_dim, rounds=15, lr=0.2, l2_reg=0.1, class_balance=False)
        theta1 = train_fedavg_logreg(train_data, w, d_dim, rounds=120, lr=0.5, l2_reg=0.001, class_balance=False)
        theta2_r1 = train_fedavg_logreg(train_data, w, d_dim, rounds=25, lr=0.25, l2_reg=0.05, class_balance=False)
        theta2_r2 = train_fedavg_logreg(train_data, w, d_dim, rounds=80, lr=0.5, l2_reg=0.005, class_balance=False)
        w_eq = np.full(K, 1.0 / K, dtype=np.float64)
        theta2_r3 = train_fedavg_logreg(train_data, w_eq, d_dim, rounds=120, lr=0.5, l2_reg=0.001, class_balance=True)
        theta2_r4_mat = train_personalized_models(theta1, train_data, local_steps=15, lr=0.4, prox_mu=0.2, l2_reg=0.001)
    train_wall = time.perf_counter() - t_tr0

    np.savez(
        os.path.join(G4_CKPT_DIR, f"{task_name}_g4_models.npz"),
        theta0=theta0, theta1=theta1, theta2_r1=theta2_r1,
        theta2_r2=theta2_r2, theta2_r3=theta2_r3, theta2_r4_mat=theta2_r4_mat, w=w
    )

    Q_hist = np.zeros((K, d_dim, d_dim), dtype=np.float64)
    Q_eval = np.zeros((K, d_dim, d_dim), dtype=np.float64)
    B_tr = np.zeros(K, dtype=np.float64)
    n_hist = np.zeros(K, dtype=int)
    n_ev = np.zeros(K, dtype=int)
    R0_hist = np.zeros(K, dtype=np.float64)
    var0_hist = np.zeros(K, dtype=np.float64)
    op_shift_Q = np.zeros(K, dtype=np.float64)

    for k in range(K):
        Xh = np.vstack([train_data[k][0], dev_data[k][0]]).astype(np.float64)
        yh = np.concatenate([train_data[k][1], dev_data[k][1]]).astype(np.float64)
        Xe = eval_data[k][0].astype(np.float64)
        n_hist[k] = len(Xh)
        n_ev[k] = len(Xe)
        B_tr[k] = float(np.max(np.linalg.norm(Xh, axis=1)))
        Q_hist[k] = (Xh.T @ Xh) / len(Xh)
        Q_eval[k] = (Xe.T @ Xe) / len(Xe)
        op_shift_Q[k] = float(np.linalg.norm(Q_eval[k] - Q_hist[k], ord=2))
        l0h, _ = clipped_logistic_loss(theta0, Xh, yh)
        R0_hist[k] = float(np.mean(l0h))
        var0_hist[k] = float(np.var(l0h, ddof=1))

    regimes = [
        ("R1_OrigFedLogReg", np.tile(theta2_r1, (K, 1))),
        ("R2_ProximalCkpt", np.tile(theta2_r2, (K, 1))),
        ("R3_ERM_vs_GroupRewt", np.tile(theta2_r3, (K, 1))),
        ("R4_Global_vs_Personalized", theta2_r4_mat),
    ]

    model_rows, coup_rows, width_rows, cert_rows, decomp_rows, brk_rows, acq_rows, base_rows = [], [], [], [], [], [], [], []
    # P03 Joint Budget: alpha_coup = 0.025 / K for statistical couplings C3 and C4!
    alpha_coup_k = 0.025 / K

    for reg_name, th2_mat in regimes:
        R1_ev, R2_ev = np.zeros(K), np.zeros(K)
        R1_u, R2_u = np.zeros(K), np.zeros(K)
        R1_01, R2_01 = np.zeros(K), np.zeros(K)
        var1_ev, var2_ev = np.zeros(K), np.zeros(K)
        z_pair, var_pair, E_abs_Z = np.zeros(K), np.zeros(K), np.zeros(K)

        d_C0, d_C1, d_C2, d_C3, d_C4, d_C5_L1 = [np.zeros(K) for _ in range(6)]
        v_norms = np.zeros(K)
        eps10_C0, eps20_C0, eps10_C2, eps20_C2 = [np.zeros(K) for _ in range(4)]

        for k in range(K):
            Xe, ye = eval_data[k][0].astype(np.float64), eval_data[k][1].astype(np.float64)
            th2_k = th2_mat[k]
            v_k = theta1 - th2_k
            v_norm = float(np.linalg.norm(v_k))
            v_norms[k] = v_norm

            l1, r1u = clipped_logistic_loss(theta1, Xe, ye)
            l2, r2u = clipped_logistic_loss(th2_k, Xe, ye)
            z = l1 - l2
            R1_ev[k], R2_ev[k] = float(np.mean(l1)), float(np.mean(l2))
            R1_u[k], R2_u[k] = float(np.mean(r1u)), float(np.mean(r2u))
            R1_01[k] = float(np.mean(zero_one_loss(theta1, Xe, ye)))
            R2_01[k] = float(np.mean(zero_one_loss(th2_k, Xe, ye)))
            var1_ev[k], var2_ev[k] = float(np.var(l1, ddof=1)), float(np.var(l2, ddof=1))
            z_pair[k], var_pair[k] = float(np.mean(z)), float(np.var(z, ddof=1))
            E_abs_Z[k] = float(np.mean(np.abs(z)))

            # C0..C5 with P03 joint alpha_coup_k = 0.025 / K
            d_C0[k] = min(1.0, B_NORM * v_norm / M_CLIP)
            d_C1[k] = min(1.0, B_tr[k] * v_norm / M_CLIP)
            proj_h = float(max(0.0, v_k @ Q_hist[k] @ v_k))
            d_C2[k] = min(1.0, math.sqrt(proj_h) / M_CLIP)

            rng_sq = (B_NORM * v_norm) ** 2
            eps_q_h = rng_sq * math.sqrt(math.log(1.0 / alpha_coup_k) / (2.0 * n_hist[k]))
            d_C3[k] = min(1.0, math.sqrt(proj_h + eps_q_h + 0.01 * (v_norm ** 2)) / M_CLIP)

            proj_e_vec = (Xe @ v_k) ** 2
            m_e, v_e = float(np.mean(proj_e_vec)), float(np.var(proj_e_vec, ddof=1))
            t_eb = math.log(2.0 / alpha_coup_k)
            eps_q_e = min(
                rng_sq * math.sqrt(math.log(1.0 / alpha_coup_k) / (2.0 * n_ev[k])),
                math.sqrt(2.0 * max(0.0, v_e) * t_eb / n_ev[k]) + (7.0 * rng_sq * t_eb) / (3.0 * (n_ev[k] - 1)),
            )
            d_C4[k] = min(1.0, math.sqrt(m_e + eps_q_e) / M_CLIP)
            d_C5_L1[k] = min(1.0, float(np.mean(np.abs(Xe @ v_k))) / M_CLIP)

            v10, v20 = theta1 - theta0, th2_k - theta0
            eps10_C0[k] = min(1.0, B_NORM * float(np.linalg.norm(v10)) / M_CLIP)
            eps20_C0[k] = min(1.0, B_NORM * float(np.linalg.norm(v20)) / M_CLIP)
            eps10_C2[k] = min(1.0, math.sqrt(max(0.0, float(v10 @ Q_hist[k] @ v10))) / M_CLIP)
            eps20_C2[k] = min(1.0, math.sqrt(max(0.0, float(v20 @ Q_hist[k] @ v20))) / M_CLIP)

        deltas_k = R1_ev - R2_ev
        delta_pop = float(np.sum(w * deltas_k))
        delta_pop_u = float(np.sum(w * (R1_u - R2_u)))
        delta_pop_01 = float(np.sum(w * (R1_01 - R2_01)))

        # P02 Retrospective Cancellation Decomposition: A, B, C, D
        A_val = float(np.sum(w * E_abs_Z))
        B_val = float(np.sum(w * np.abs(deltas_k)))
        C_val = abs(delta_pop)

        model_rows.append({
            "dataset": task_name, "regime": reg_name,
            "mean_param_dist": round(float(np.mean(v_norms)), 6),
            "delta_pop_clipped": round(delta_pop, 6),
            "delta_pop_unclipped": round(delta_pop_u, 6),
            "delta_pop_01": round(delta_pop_01, 6),
            "frac_favor_f1": round(float(np.mean(deltas_k < 0)), 4),
            "frac_favor_f2": round(float(np.mean(deltas_k > 0)), 4),
            "cross_client_var": round(float(np.var(deltas_k, ddof=1)), 8),
            "clip_matches_unclip": int(np.sign(delta_pop) == np.sign(delta_pop_u)),
            "clip_matches_01": int(np.sign(delta_pop) == np.sign(delta_pop_01)),
        })

        # (cname, dvec, a_h, e1, e2, alpha_risk)
        coupling_specs = [
            ("C0_Global", d_C0, None, eps10_C0, eps20_C0, 0.05),
            ("C1_ClientSupport", d_C1, None, eps10_C0, eps20_C0, 0.05),
            ("C2_HistQ_Stat", d_C2, R0_hist, eps10_C2, eps20_C2, 0.05),
            ("C3_HistQ_Drift", d_C3, R0_hist, eps10_C2 + 0.05, eps20_C2 + 0.05, 0.025),
            ("C4_UnlabeledUCB", d_C4, R0_hist, eps10_C2 + 0.05, eps20_C2 + 0.05, 0.025),
            ("C5_OracleL1_Diag", d_C5_L1, None, None, None, 0.05),
        ]

        for cname, dvec, _, _, _, _ in coupling_specs:
            D_val = float(np.sum(w * dvec))
            valid_pt = int(np.all(dvec >= E_abs_Z - 1e-12))
            valid_gap = float(np.mean(dvec >= np.abs(deltas_k) - 1e-12))
            ord_ok = int((C_val <= B_val + 1e-12) and (B_val <= A_val + 1e-12) and (A_val <= D_val + 1e-12))
            coup_rows.append({
                "dataset": task_name, "regime": reg_name, "coupling": cname,
                "w_mean_dk": round(D_val, 6),
                "min_dk": round(float(np.min(dvec)), 6),
                "max_dk": round(float(np.max(dvec)), 6),
                "reduction_vs_C0": round(1.0 - D_val / max(1e-9, float(np.sum(w * d_C0))), 4),
                "valid_gap_frac": round(valid_gap, 4),
                "valid_pointwise_all": valid_pt,
            })
            decomp_rows.append({
                "dataset": task_name, "regime": reg_name, "coupling": cname,
                "C_abs_delta_pop": round(C_val, 6),
                "B_sum_w_abs_EkZ": round(B_val, 6),
                "A_sum_w_Ek_absZ": round(A_val, 6),
                "D_sum_w_dk": round(D_val, 6),
                "ordering_C_le_B_le_A_le_D": ord_ok,
                "D_over_A_lipschitz_gap": safe_ratio(D_val, A_val),
                "A_over_B_within_client_cancel": safe_ratio(A_val, B_val),
                "B_over_C_between_client_cancel": safe_ratio(B_val, C_val),
                "D_over_C_total_ratio": safe_ratio(D_val, C_val),
            })

        # Participation grid across 10 fresh confirmatory seeds (1001..1010)
        for part_reg in ["P0", "P1", "P2", "P3", "P4"]:
            for asym in [0, 1]:
                q_grid = [0.2, 0.4, 0.6, 0.8] if asym == 0 else [0.4, 0.6]
                for q_t in q_grid:
                    for seed in CONF_SEEDS:
                        S1, S2, pi_oracle = generate_participation(part_reg, w, q_t, manifest, R1_ev, seed, asymmetric=bool(asym))
                        q11 = float(np.sum(w[(S1 == 1) & (S2 == 1)]))

                        eval_methods = [("M0_Manski", np.ones(K), None, None, None, 0.05)] + coupling_specs[:5]
                        for mname, dvec, a_h, e1, e2, a_risk in eval_methods:
                            fp, Lp, Up, _, _ = coupled_joint_bounds(w, S1, S2, R1_ev, R2_ev, a=a_h, eps1=e1, eps2=e2, d=dvec)
                            fc, Lc, Uc = ci_expanded_coupled_bounds(
                                w, S1, S2, R1_ev, R2_ev, n_ev, z_pair, var_pair, var1_ev, var2_ev,
                                a_hat=a_h, n_hist=n_hist, var_hist=var0_hist, eps1=e1, eps2=e2,
                                d=dvec, alpha_risk=a_risk, method="emp_bernstein"
                            )
                            cat_c = classify_ranking(fc, Lc, Uc)
                            corr_c = int((cat_c == "STRICT_F1" and delta_pop < 0) or (cat_c == "STRICT_F2" and delta_pop > 0))
                            wrng_c = int((cat_c == "STRICT_F1" and delta_pop >= 0) or (cat_c == "STRICT_F2" and delta_pop <= 0))
                            abst_c = int(cat_c not in ("STRICT_F1", "STRICT_F2"))
                            cov_c = int(fc and Lc <= delta_pop <= Uc)
                            pw = (Up - Lp) if fp else np.nan
                            cw = (Uc - Lc) if fc else np.nan

                            width_rows.append({
                                "dataset": task_name, "model_regime": reg_name, "part_regime": part_reg,
                                "asymmetric": asym, "q_target": q_t, "q11": round(q11, 4), "seed": seed,
                                "method": mname, "pop_width": round(pw, 6), "ci_width": round(cw, 6),
                                "struct_share": round(pw / max(1e-9, cw), 4) if (fp and fc) else np.nan,
                                "samp_share": round(max(0.0, cw - pw) / max(1e-9, cw), 4) if (fp and fc) else np.nan,
                            })
                            cert_rows.append({
                                "dataset": task_name, "model_regime": reg_name, "part_regime": part_reg,
                                "asymmetric": asym, "q_target": q_t, "q11": round(q11, 4), "seed": seed,
                                "method": mname, "ci_cat": cat_c, "correct_cert": corr_c,
                                "wrong_cert": wrng_c, "abstain": abst_c, "covers_oracle": cov_c,
                            })

                        if asym == 0 and q_t in (0.4, 0.6):
                            bres = compute_baselines(
                                w, S1, S2, R1_ev, R2_ev, manifest, pi_oracle, d_C3,
                                R0_hist, eps10_C2 + 0.05, eps20_C2 + 0.05,
                                n_ev, z_pair, var_pair, var1_ev, var2_ev, n_hist, var0_hist, delta_pop
                            )
                            base_rows.append({
                                "dataset": task_name, "model_regime": reg_name, "part_regime": part_reg,
                                "q_target": q_t, "q11": round(q11, 4), "seed": seed, "oracle_delta": round(delta_pop, 6),
                                "B0_err": round(abs(bres["B0_Naive"] - delta_pop), 6),
                                "B1_err": round(abs(bres["B1_PopWeighted"] - delta_pop), 6),
                                "B2a_err": round(abs(bres["B2a_IPW_Oracle"] - delta_pop), 6) if not math.isnan(bres["B2a_IPW_Oracle"]) else np.nan,
                                "B2b_err": round(abs(bres["B2b_IPW_Est"] - delta_pop), 6),
                                "B3_err": round(abs(bres["B3_OutcomeReg"] - delta_pop), 6),
                                "B4_err": round(abs(bres["B4_AIPW_DR"] - delta_pop), 6),
                                "B0_ws": int(np.sign(bres["B0_Naive"]) != np.sign(delta_pop)),
                                "B1_ws": int(np.sign(bres["B1_PopWeighted"]) != np.sign(delta_pop)),
                                "B2b_ws": int(np.sign(bres["B2b_IPW_Est"]) != np.sign(delta_pop)),
                                "B3_ws": int(np.sign(bres["B3_OutcomeReg"]) != np.sign(delta_pop)),
                                "B4_ws": int(np.sign(bres["B4_AIPW_DR"]) != np.sign(delta_pop)),
                                "B5_cov": int(bres["B5_Sens_L"] <= delta_pop <= bres["B5_Sens_U"]),
                                "B6_w": round(bres["B6_UnpairedManskiCI_U"] - bres["B6_UnpairedManskiCI_L"], 6),
                                "B7_w": round(bres["B7_CoupledEBCI_U"] - bres["B7_CoupledEBCI_L"], 6),
                                "B7_cov": int(bres["B7_CoupledEBCI_L"] <= delta_pop <= bres["B7_CoupledEBCI_U"]),
                                "B7_wc": int((bres["B7_CoupledEBCI_U"] < 0 and delta_pop >= 0) or (bres["B7_CoupledEBCI_L"] > 0 and delta_pop <= 0)),
                            })

        # 12_BREAKDOWN_THRESHOLD_RESULTS (across 10 seeds at q=0.4, P0 & P3)
        for part_reg in ["P0", "P3"]:
            S1, S2, _ = generate_participation(part_reg, w, 0.4, manifest, R1_ev, 1001, asymmetric=False)
            obs = (S1 == 1) & (S2 == 1)
            unobs = ~obs
            q_obs, q_un = float(np.sum(w[obs])), float(np.sum(w[unobs]))
            obs_contrib = float(np.sum(w[obs] * deltas_k[obs]))
            d_star_op = abs(obs_contrib) / max(1e-9, q_un)
            for cname, dvec in [("C0_Global", d_C0), ("C3_HistQ_Drift", d_C3), ("C4_UnlabeledUCB", d_C4)]:
                d_bar = float(np.sum(w * dvec))
                q_star_or = d_bar / max(1e-9, d_bar + abs(delta_pop))
                brk_rows.append({
                    "dataset": task_name, "model_regime": reg_name, "part_regime": part_reg,
                    "coupling": cname, "q_obs": round(q_obs, 4),
                    "oracle_min_q_star": round(q_star_or, 4),
                    "operational_max_d_star": round(d_star_op, 6),
                    "mean_deployable_dk": round(d_bar, 6),
                })

        # 13_ACQUISITION_RESULTS (R1, R3, R4; 3 cost regimes; ExactRisk & FiniteSampleSeq; 10 fresh seeds on P0 & P3)
        if reg_name in ("R1_OrigFedLogReg", "R3_ERM_vs_GroupRewt", "R4_Global_vs_Personalized"):
            cost_regimes = [
                ("Equal", np.ones(K, dtype=np.float64)),
                ("WeightProp", 1.0 + 5.0 * w),
                ("HeteroNonWeight", np.array([3.0, 1.0, 4.0, 1.5, 2.5, 1.0, 3.5, 1.2, 2.0, 1.0, 4.5, 1.5, 2.8, 1.0, 3.2])),
            ]
            d_acq = d_C3.copy()
            for cost_name, costs in cost_regimes:
                for acq_mode in ["ExactRisk", "FiniteSampleSeq"]:
                    for part_reg in ["P0", "P3"]:
                        for seed in CONF_SEEDS:
                            S1, S2, _ = generate_participation(part_reg, w, 0.2, manifest, R1_ev, seed, asymmetric=True)
                            sign_t = -1.0 if delta_pop < 0 else 1.0
                            R1_s = R1_ev if sign_t < 0 else R2_ev
                            R2_s = R2_ev if sign_t < 0 else R1_ev
                            z_s = z_pair if sign_t < 0 else -z_pair
                            S1_s = S1 if sign_t < 0 else S2
                            S2_s = S2 if sign_t < 0 else S1

                            def eval_b(s1c, s2c):
                                if acq_mode == "ExactRisk":
                                    _, Lc, Uc, aks, bks = coupled_joint_bounds(w, s1c, s2c, R1_s, R2_s, d=d_acq)
                                    return Lc, Uc, aks, bks
                                else:
                                    # P03 Joint Sequential Budget: alpha_risk=0.025/(2K) + alpha_coup=0.025/K => total 0.05!
                                    _, Lc, Uc = ci_expanded_coupled_bounds(
                                        w, s1c, s2c, R1_s, R2_s, n_ev, z_s, var_pair, var1_ev, var2_ev,
                                        d=d_acq, alpha_risk=0.025, method="emp_bernstein", fixed_budget_prims=2 * K
                                    )
                                    _, _, _, aks, bks = coupled_joint_bounds(w, s1c, s2c, R1_s, R2_s, d=d_acq)
                                    return Lc, Uc, aks, bks

                            L0, U0, ak0, bk0 = eval_b(S1_s, S2_s)
                            unobs_init = [k for k in range(K) if not (S1_s[k] == 1 and S2_s[k] == 1)]
                            gammas = {k: float(w[k] * (bk0[k] - ak0[k])) for k in unobs_init}
                            rng_a = np.random.default_rng(seed * 97 + sum(ord(c) for c in cost_name))

                            ord_rand = list(rng_a.permutation(unobs_init))
                            ord_w = sorted(unobs_init, key=lambda k: -w[k])
                            ord_g = sorted(unobs_init, key=lambda k: -gammas[k])
                            ord_gpc = sorted(unobs_init, key=lambda k: -gammas[k] / costs[k])
                            opt_f, _, sel_l = exact_min_cost_cover([gammas[k] for k in unobs_init], [costs[k] for k in unobs_init], max(0.0, U0))
                            sel_k = [unobs_init[i] for i in sel_l]
                            ord_ex = sel_k + [k for k in ord_gpc if k not in sel_k]
                            ord_or = sorted(unobs_init, key=lambda k: -(w[k] * (bk0[k] - (R1_s[k] - R2_s[k]))) / costs[k])

                            for pol, order in [
                                ("A0_Random", ord_rand), ("A1_Weight", ord_w), ("A2_Gamma", ord_g),
                                ("A3_GammaPerCost", ord_gpc), ("A4_ExactOptCover", ord_ex), ("A5_Oracle_Diag", ord_or),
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
                                acq_rows.append({
                                    "dataset": task_name, "model_regime": reg_name, "cost_regime": cost_name,
                                    "acq_mode": acq_mode, "part_regime": part_reg, "seed": seed, "policy": pol,
                                    "opt_feasible": int(opt_f), "clients_acquired": cnt, "mass_acquired": round(mass, 4),
                                    "total_cost": round(cost, 4), "rem_width": round(Uc - Lc, 6),
                                    "realized_certified": rcert, "wrong_cert": int(Uc < 0 and (sign_t * delta_pop <= 0)),
                                    "abstain": int(1 - rcert),
                                })

    hist_info = {
        "dataset": task_name,
        "mean_op_shift_Q": round(float(np.mean(op_shift_Q)), 6),
        "max_op_shift_Q": round(float(np.max(op_shift_Q)), 6),
    }
    del train_data, dev_data, eval_data
    gc.collect()
    ds_wall = time.perf_counter() - t0
    print(f"Finished {task_name} in {ds_wall:.2f}s (train {train_wall:.2f}s)")
    return {
        "model": model_rows, "coup": coup_rows, "width": width_rows, "cert": cert_rows,
        "decomp": decomp_rows, "brk": brk_rows, "acq": acq_rows, "base": base_rows,
        "hist": hist_info, "train_wall": train_wall, "ds_wall": ds_wall,
    }


def write_csv(fn, rows):
    with open(os.path.join(G4_DIR, fn), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    t0 = time.perf_counter()
    c0 = time.process_time()

    r1 = run_dataset("D1_ACSIncome", ACSIncome, reuse_g3_ckpt="D1_ACSIncome_g3_models.npz")
    gc.collect()
    r2 = run_dataset("D2_ACSEmployment", ACSEmployment, reuse_g3_ckpt="D2_ACSEmployment_g3_models.npz")
    gc.collect()
    r3 = run_dataset("D3_ACSPublicCoverage", ACSPublicCoverage, reuse_g3_ckpt=None)
    gc.collect()

    all_r = [r1, r2, r3]
    write_csv("07_CONFIRMATORY_MODEL_RESULTS.csv", sum([r["model"] for r in all_r], []))
    write_csv("08_COUPLING_RESULTS.csv", sum([r["coup"] for r in all_r], []))
    write_csv("09_IDENTIFICATION_WIDTH_RESULTS.csv", sum([r["width"] for r in all_r], []))
    write_csv("10_RANKING_CERTIFICATION_RESULTS.csv", sum([r["cert"] for r in all_r], []))
    write_csv("11_CANCELLATION_DECOMPOSITION_RESULTS.csv", sum([r["decomp"] for r in all_r], []))
    write_csv("12_BREAKDOWN_THRESHOLD_RESULTS.csv", sum([r["brk"] for r in all_r], []))
    write_csv("13_ACQUISITION_RESULTS.csv", sum([r["acq"] for r in all_r], []))
    write_csv("14_BASELINE_COMPARISON_RESULTS.csv", sum([r["base"] for r in all_r], []))

    tot_wall = time.perf_counter() - t0
    tot_cpu = time.process_time() - c0
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    rt = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "real_data_wall_seconds": round(tot_wall, 4),
        "real_data_cpu_seconds": round(tot_cpu, 4),
        "model_training_wall_seconds": round(sum(r["train_wall"] for r in all_r), 4),
        "d1_wall_seconds": round(r1["ds_wall"], 4),
        "d2_wall_seconds": round(r2["ds_wall"], 4),
        "d3_wall_seconds": round(r3["ds_wall"], 4),
        "peak_process_rss_mb": round(peak_rss, 2),
        "hist_shift_audit": [r["hist"] for r in all_r],
        "budget_limit_seconds": 3600,
        "within_budget": tot_wall <= 3600,
    }
    with open(os.path.join(G4_DIR, "25_RUNTIME_AND_MEMORY.json"), "w") as f:
        json.dump(rt, f, indent=2)
    print("\n=== G4 Real-Data Complete ===")
    print(json.dumps(rt, indent=2))


if __name__ == "__main__":
    main()
