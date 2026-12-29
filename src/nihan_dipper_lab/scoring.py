"""Locked primary benchmark metric S for Project Eclipse-Ice (nihan-dipper-lab)."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, fbeta_score


def compute_benchmark_score(
    preds_df: pd.DataFrame, labels_df: pd.DataFrame, score_threshold: float = 0.5
) -> Dict[str, float]:
    """
    Compute locked Project Eclipse-Ice benchmark score:
        S = 0.50 * PR_AUC + 0.35 * F0.5 + 0.15 * ParamRecovery - 0.50 * FPR_impostor

    Required columns in preds_df:
        source_id, prob_dipper, pred_depth_mag, pred_tau_dip_d, pred_dust_ice_flag
    Required columns in labels_df:
        source_id, is_true_dipper, true_depth_mag, true_tau_dip_d, true_dust_ice_flag
    """
    df = labels_df.merge(preds_df, on="source_id", how="inner", validate="one_to_one")
    if len(df) != len(labels_df):
        raise ValueError(f"Prediction count mismatch: got {len(df)}, expected {len(labels_df)}")

    y_true = df["is_true_dipper"].astype(int).to_numpy()
    y_prob = df["prob_dipper"].astype(float).to_numpy()
    if not np.all(np.isfinite(y_prob)):
        raise ValueError("Non-finite values in prob_dipper")
    if np.any((y_prob < 0.0) | (y_prob > 1.0)):
        raise ValueError("prob_dipper must lie in [0, 1]")

    y_pred = (y_prob >= float(score_threshold)).astype(int)

    pr_auc = float(average_precision_score(y_true, y_prob))
    f05 = float(fbeta_score(y_true, y_pred, beta=0.5, zero_division=0))

    neg = y_true == 0
    pos = y_true == 1
    fpr = float(np.mean(y_pred[neg] == 1)) if np.any(neg) else 0.0
    recall = float(np.mean(y_pred[pos] == 1)) if np.any(pos) else 0.0
    precision = float(np.sum((y_pred == 1) & pos) / max(int(np.sum(y_pred == 1)), 1))

    # Parameter recovery on true positives with known ground-truth parameters
    # (1) Depth accuracy (within +/- 25% relative or +/- 0.15 mag)
    # (2) Duration tau_dip accuracy (within factor of 1.6x in log-space)
    # (3) Dust/Ice/PAH spectral signature flag accuracy
    tp_mask = pos & np.isfinite(df["true_depth_mag"].to_numpy(dtype=float))
    if np.any(tp_mask):
        t_dep = df.loc[tp_mask, "true_depth_mag"].to_numpy(dtype=float)
        p_dep = df.loc[tp_mask, "pred_depth_mag"].to_numpy(dtype=float)
        dep_err = np.abs(p_dep - t_dep) / np.maximum(t_dep, 0.35)
        dep_score = float(np.mean(np.clip(1.0 - dep_err / 0.50, 0.0, 1.0)))

        t_tau = df.loc[tp_mask, "true_tau_dip_d"].to_numpy(dtype=float)
        p_tau = np.maximum(df.loc[tp_mask, "pred_tau_dip_d"].to_numpy(dtype=float), 1.0)
        has_tau = np.isfinite(t_tau) & (t_tau > 0)
        if np.any(has_tau):
            log_err = np.abs(np.log10(p_tau[has_tau]) - np.log10(t_tau[has_tau]))
            tau_score = float(np.mean(np.clip(1.0 - log_err / 0.45, 0.0, 1.0)))
        else:
            tau_score = 0.0

        t_di = df.loc[tp_mask, "true_dust_ice_flag"].astype(int).to_numpy()
        p_di = df.loc[tp_mask, "pred_dust_ice_flag"].astype(int).to_numpy()
        di_score = float(np.mean(t_di == p_di))

        param_rec = float(0.40 * dep_score + 0.35 * tau_score + 0.25 * di_score)
    else:
        dep_score = tau_score = di_score = param_rec = 0.0

    score = float(0.50 * pr_auc + 0.35 * f05 + 0.15 * param_rec - 0.50 * fpr)
    return {
        "score_S": score,
        "pr_auc": pr_auc,
        "f05": f05,
        "param_recovery": param_rec,
        "depth_recovery": dep_score,
        "tau_recovery": tau_score,
        "dust_ice_acc": di_score,
        "fpr_impostor": fpr,
        "recall": recall,
        "precision": precision,
        "n_total": int(len(df)),
        "n_pos": int(np.sum(pos)),
        "n_neg": int(np.sum(neg)),
        "n_fp": int(np.sum((y_pred == 1) & neg)),
        "n_tp": int(np.sum((y_pred == 1) & pos)),
    }
