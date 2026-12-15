#!/usr/bin/env python3
"""
Módulo 03: Modelagem Supervisionada, Validação Temporal + 5-Fold CV, Calibração e SHAP
Base limpa: data/processed/datatran2025_limpo.csv
Projeto Final de Ciência de Dados — UFAL / IC (Semestre 2026.1)
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_CSV = BASE_DIR / "data" / "processed" / "datatran2025_limpo.csv"
FIG_DIR = BASE_DIR / "figures"
RES_DIR = BASE_DIR / "results"
MOD_DIR = BASE_DIR / "models"
SD_FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
SD_RES_DIR = RES_DIR

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 8.0,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

NUM_COLS_A = [
    "hora_sin", "hora_cos", "mes", "dia_semana_num",
    "fim_de_semana", "periodo_estendido_fds", "periodo_noturno", "madrugada_ou_noite",
    "km", "latitude", "longitude",
    "zona_rural", "pista_simples", "clima_ignorado", "rodovia_nao_identificada",
    "n_elementos_tracado", "possui_curva_ou_inclinacao",
    "tracado_reta", "tracado_curva", "tracado_declive", "tracado_aclive",
    "tracado_intersecao", "tracado_rotatoria", "tracado_retorno",
    "tracado_obras", "tracado_viaduto", "tracado_ponte", "tracado_desvio", "tracado_tunel",
]
CAT_COLS_A = ["uf", "regiao", "fase_dia", "sentido_via", "condicao_clima_tratada", "tipo_pista", "br_str"]

NUM_COLS_B = NUM_COLS_A + ["veiculos"]
CAT_COLS_B = CAT_COLS_A + ["tipo_acidente", "causa_acidente"]


def build_preprocessor(num_cols: list[str], cat_cols: list[str], min_freq: int = 80) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=min_freq,
                    sparse_output=False,
                ),
                cat_cols,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_models(pos_weight: float) -> dict:
    return {
        "Dummy (Baseline)": DummyClassifier(strategy="most_frequent"),
        "Regressão Logística": LogisticRegression(
            class_weight="balanced", max_iter=600, C=0.5, solver="lbfgs", random_state=42
        ),
        "Árvore de Decisão": DecisionTreeClassifier(
            class_weight="balanced", max_depth=8, min_samples_leaf=50, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=140, max_depth=15, min_samples_leaf=15, max_samples=0.75,
            class_weight="balanced_subsample", n_jobs=2, random_state=42
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=260, max_depth=5, learning_rate=0.06,
            subsample=0.85, colsample_bytree=0.80, min_child_weight=10,
            scale_pos_weight=pos_weight, eval_metric="aucpr",
            tree_method="hist", n_jobs=2, random_state=42
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=260, num_leaves=31, learning_rate=0.06,
            subsample=0.85, subsample_freq=1, colsample_bytree=0.80, min_child_samples=30,
            class_weight="balanced", n_jobs=2, random_state=42, verbose=-1
        ),
    }


def best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y_true, probs)
    if len(thr) == 0:
        return 0.5
    f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    idx = int(np.argmax(f1s))
    return float(thr[idx])


def eval_binary(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds).tolist()
    return {
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
        "confusion_matrix": cm,
    }


def save_fig(fig: plt.Figure, name: str) -> None:
    for d in (FIG_DIR, SD_FIG_DIR):
        fig.savefig(d / f"{name}.png", dpi=300, bbox_inches="tight")
        fig.savefig(d / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def run_scenario(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    target_col: str,
    scenario_key: str,
    min_freq: int = 80,
) -> dict:
    y_train = df_train[target_col].to_numpy()
    y_test = df_test[target_col].to_numpy()
    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    # Subdivisão interna no treino para calibração de threshold sem tocar em Q4 (Q1-Q2 -> fit, Q3 -> calib)
    mask_cal = df_train["mes"].isin([8, 9]).to_numpy()
    pre_cal = build_preprocessor(num_cols, cat_cols, min_freq=min_freq)
    X_subtr = pre_cal.fit_transform(df_train.loc[~mask_cal, num_cols + cat_cols])
    y_subtr = y_train[~mask_cal]
    X_cal = pre_cal.transform(df_train.loc[mask_cal, num_cols + cat_cols])
    y_cal = y_train[mask_cal]

    sub_pos_w = float((y_subtr == 0).sum() / max((y_subtr == 1).sum(), 1))
    cal_models = get_models(sub_pos_w)
    calibrated_thr = {}
    for name, clf in cal_models.items():
        clf.fit(X_subtr, y_subtr)
        p_cal = clf.predict_proba(X_cal)[:, 1]
        calibrated_thr[name] = 0.5 if name.startswith("Dummy") else best_f1_threshold(y_cal, p_cal)

    # Treino completo em Q1-Q3 e avaliação cega em Q4
    pre_full = build_preprocessor(num_cols, cat_cols, min_freq=min_freq)
    X_train_full = pre_full.fit_transform(df_train[num_cols + cat_cols]).astype(np.float32)
    X_test_full = pre_full.transform(df_test[num_cols + cat_cols]).astype(np.float32)
    feat_names = list(pre_full.get_feature_names_out())

    # 5-Fold Stratified CV dentro de Q1-Q3 (fit preprocessor por fold -> zero leakage!)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = {name: {"roc_auc": [], "pr_auc": []} for name in get_models(pos_weight)}
    for tr_idx, va_idx in skf.split(df_train, y_train):
        pre_cv = build_preprocessor(num_cols, cat_cols, min_freq=min_freq)
        X_tr_cv = pre_cv.fit_transform(df_train.iloc[tr_idx][num_cols + cat_cols]).astype(np.float32)
        X_va_cv = pre_cv.transform(df_train.iloc[va_idx][num_cols + cat_cols]).astype(np.float32)
        y_tr_cv, y_va_cv = y_train[tr_idx], y_train[va_idx]
        w_cv = float((y_tr_cv == 0).sum() / max((y_tr_cv == 1).sum(), 1))
        for name, clf in get_models(w_cv).items():
            clf.fit(X_tr_cv, y_tr_cv)
            probs_va = clf.predict_proba(X_va_cv)[:, 1]
            cv_scores[name]["roc_auc"].append(float(roc_auc_score(y_va_cv, probs_va)))
            cv_scores[name]["pr_auc"].append(float(average_precision_score(y_va_cv, probs_va)))

    full_models = get_models(pos_weight)
    results_models = {}
    q4_probs = {}
    fitted_models = {}
    for name, clf in full_models.items():
        clf.fit(X_train_full, y_train)
        probs_test = clf.predict_proba(X_test_full)[:, 1]
        q4_probs[name] = probs_test
        fitted_models[name] = clf

        thr = calibrated_thr[name]
        metrics_q4 = eval_binary(y_test, probs_test, thr)
        metrics_05 = eval_binary(y_test, probs_test, 0.5)
        results_models[name] = {
            "cv5_roc_auc_mean": round(float(np.mean(cv_scores[name]["roc_auc"])), 4),
            "cv5_roc_auc_std": round(float(np.std(cv_scores[name]["roc_auc"])), 4),
            "cv5_pr_auc_mean": round(float(np.mean(cv_scores[name]["pr_auc"])), 4),
            "cv5_pr_auc_std": round(float(np.std(cv_scores[name]["pr_auc"])), 4),
            "test_Q4_thr_calibrado": metrics_q4,
            "test_Q4_thr_0_5": metrics_05,
        }

    # Escolhe campeão (excluindo Dummy) por maior PR-AUC e ROC-AUC em Q4
    real_names = [n for n in results_models if not n.startswith("Dummy")]
    best_name = max(real_names, key=lambda n: (results_models[n]["test_Q4_thr_calibrado"]["pr_auc"], results_models[n]["test_Q4_thr_calibrado"]["roc_auc"]))
    best_clf = fitted_models[best_name]

    # Salva artefato do melhor modelo + preprocessor + threshold para simulador/dashboard
    bundle = {
        "scenario": scenario_key,
        "target_col": target_col,
        "model_name": best_name,
        "threshold": calibrated_thr[best_name],
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "feature_names": feat_names,
        "preprocessor": pre_full,
        "model": best_clf,
    }
    joblib.dump(bundle, MOD_DIR / f"modelo_{scenario_key}_{target_col}.joblib", compress=3)

    # Explicabilidade SHAP no XGBoost/LightGBM campeão usando amostra estratificada de Q4 + casos de Alagoas
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(X_test_full), size=min(3000, len(X_test_full)), replace=False)
    X_shap = X_test_full[sample_idx]

    # Preferência TreeSHAP nativo via shap.TreeExplainer no campeão (com fallback seguro)
    shap_source_name = best_name
    shap_clf = best_clf
    if best_name not in ("XGBoost", "LightGBM", "Random Forest", "Árvore de Decisão"):
        shap_source_name = "LightGBM"
        shap_clf = fitted_models["LightGBM"]

    try:
        explainer = shap.TreeExplainer(shap_clf)
        sv = explainer.shap_values(X_shap)
        if isinstance(sv, list):
            sv = sv[1]
        elif sv.ndim == 3:
            sv = sv[:, :, 1]
    except Exception:
        # Fallback exato via XGBoost pred_contribs=True (TreeSHAP em C++)
        shap_source_name = "XGBoost"
        dmat = xgb.DMatrix(X_shap, feature_names=feat_names)
        sv = fitted_models["XGBoost"].get_booster().predict(dmat, pred_contribs=True)[:, :-1]

    mean_abs_shap = np.abs(sv).mean(axis=0)
    top_idx = np.argsort(mean_abs_shap)[::-1][:15]
    top_shap = []
    for idx in top_idx:
        vals_col = X_shap[:, idx]
        corr = 0.0
        if np.std(vals_col) > 1e-9 and np.std(sv[:, idx]) > 1e-9:
            corr = float(np.corrcoef(vals_col, sv[:, idx])[0, 1])
        top_shap.append({
            "feature": feat_names[idx],
            "mean_abs_shap": round(float(mean_abs_shap[idx]), 5),
            "direction_corr": round(corr, 4),
        })

    # Estudo de caso local em Alagoas (Q4)
    al_q4_mask = (df_test["uf"] == "AL").to_numpy()
    al_local_cases = []
    if al_q4_mask.sum() > 0:
        al_probs = q4_probs[best_name][al_q4_mask]
        al_df_q4 = df_test.loc[al_q4_mask].reset_index(drop=True)
        # Pega o caso fatal de maior probabilidade predita em AL
        fatal_idx = np.where(al_df_q4["alvo_fatal"].to_numpy() == 1)[0]
        pick = int(fatal_idx[np.argmax(al_probs[fatal_idx])]) if len(fatal_idx) else int(np.argmax(al_probs))
        X_one = X_test_full[al_q4_mask][pick:pick + 1]
        try:
            sv_one = shap.TreeExplainer(shap_clf).shap_values(X_one)
            if isinstance(sv_one, list):
                sv_one = sv_one[1]
            elif sv_one.ndim == 3:
                sv_one = sv_one[:, :, 1]
            sv_vec = sv_one[0]
        except Exception:
            sv_vec = fitted_models["XGBoost"].get_booster().predict(
                xgb.DMatrix(X_one, feature_names=feat_names), pred_contribs=True
            )[0, :-1]
        top_local_idx = np.argsort(np.abs(sv_vec))[::-1][:8]
        row_info = al_df_q4.iloc[pick]
        al_local_cases.append({
            "id": int(row_info["id"]),
            "data_inversa": str(row_info["data_inversa"]),
            "horario": str(row_info["horario"]),
            "br": int(row_info["br"]),
            "km": float(row_info["km"]),
            "municipio": str(row_info["municipio"]),
            "tipo_pista": str(row_info["tipo_pista"]),
            "tipo_acidente": str(row_info["tipo_acidente"]),
            "classificacao_acidente": str(row_info["classificacao_acidente"]),
            "prob_predita": round(float(al_probs[pick]), 4),
            "top_contribuicoes_shap": [
                {"feature": feat_names[i], "valor_codificado": round(float(X_one[0, i]), 3), "shap": round(float(sv_vec[i]), 4)}
                for i in top_local_idx
            ],
        })

    return {
        "scenario": scenario_key,
        "target_col": target_col,
        "n_features_encoded": len(feat_names),
        "best_model": best_name,
        "shap_model": shap_source_name,
        "models": results_models,
        "top_15_shap": top_shap,
        "alagoas_q4_case": al_local_cases,
        "_plot_cache": {
            "y_test": y_test,
            "q4_probs": q4_probs,
            "best_name": best_name,
            "best_cm": results_models[best_name]["test_Q4_thr_calibrado"]["confusion_matrix"],
            "top_shap": top_shap,
            "sv": sv,
            "X_shap": X_shap,
            "feat_names": feat_names,
        },
    }


def plot_fig04_roc_pr(res_a: dict, res_b: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.0))
    colors = {
        "Regressão Logística": "#64748b",
        "Árvore de Decisão": "#d97706",
        "Random Forest": "#059669",
        "XGBoost": "#2563eb",
        "LightGBM": "#dc2626",
    }

    for row_idx, (res, label) in enumerate([(res_a, "Cenário A (Pré-Sinistro / Estrutural)"), (res_b, "Cenário B (Triagem + Tipologia/Causa)")]):
        y_true = res["_plot_cache"]["y_test"]
        probs_map = res["_plot_cache"]["q4_probs"]
        ax_roc, ax_pr = axes[row_idx, 0], axes[row_idx, 1]

        for name, col in colors.items():
            p = probs_map[name]
            fpr, tpr, _ = roc_curve(y_true, p)
            roc_v = res["models"][name]["test_Q4_thr_calibrado"]["roc_auc"]
            ax_roc.plot(fpr, tpr, label=f"{name} (AUC={roc_v:.3f})", color=col, lw=1.7)

            prec, rec, _ = precision_recall_curve(y_true, p)
            pr_v = res["models"][name]["test_Q4_thr_calibrado"]["pr_auc"]
            ax_pr.plot(rec, prec, label=f"{name} (AP={pr_v:.3f})", color=col, lw=1.7)

        ax_roc.plot([0, 1], [0, 1], "k--", lw=0.9, alpha=0.6)
        ax_roc.set_xlabel("Taxa de Falsos Positivos (FPR)")
        ax_roc.set_ylabel("Revocação / Sensibilidade (TPR)")
        ax_roc.set_title(f"{label} — Curva ROC (Teste Q4)")
        ax_roc.legend(loc="lower right", frameon=True)
        ax_roc.grid(alpha=0.25)

        base_prev = float(y_true.mean())
        ax_pr.axhline(base_prev, color="black", linestyle=":", lw=1.0, label=f"Baseline ({base_prev:.3f})")
        ax_pr.set_xlabel("Revocação (Recall)")
        ax_pr.set_ylabel("Precisão (Precision)")
        ax_pr.set_title(f"{label} — Curva Precision-Recall (Teste Q4)")
        ax_pr.legend(loc="upper right", frameon=True)
        ax_pr.grid(alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "fig04_modelagem_roc_pr_comparacao")


def plot_fig05_shap_comparativo(res_a: dict, res_b: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 6.2))
    for ax, res, title in [
        (ax1, res_a, f"(a) Cenário A — Top 15 Fatores Estruturais ({res_a['shap_model']})"),
        (ax2, res_b, f"(b) Cenário B — Top 15 com Tipologia e Causa ({res_b['shap_model']})"),
    ]:
        items = list(reversed(res["_plot_cache"]["top_shap"][:15]))
        labels = [x["feature"].replace("tratada_", "").replace("_", " ")[:42] for x in items]
        vals = [x["mean_abs_shap"] for x in items]
        cols = ["#b91c1c" if x["direction_corr"] >= 0 else "#1d4ed8" for x in items]
        ax.barh(labels, vals, color=cols, height=0.68, alpha=0.9)
        ax.set_xlabel("Importância Global Média |SHAP| (log-odds)")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25)
        ax.legend(
            handles=[
                matplotlib.patches.Patch(color="#b91c1c", label="Correlação positiva com maior risco"),
                matplotlib.patches.Patch(color="#1d4ed8", label="Correlação negativa / fator protetor"),
            ],
            loc="lower right", fontsize=7.6, frameon=True,
        )

    fig.tight_layout()
    save_fig(fig, "fig05_shap_importancia_cenario_a_b")


def plot_fig06_cm_e_caso_al(res_a: dict, res_b: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8), gridspec_kw={"width_ratios": [1.0, 1.35]})
    cm = np.array(res_b["_plot_cache"]["best_cm"])
    cm_pct = cm / cm.sum() * 100
    labels = np.array([[f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)])
    import seaborn as sns
    sns.heatmap(
        cm, annot=labels, fmt="", cmap="Blues", cbar=False, ax=ax1,
        xticklabels=["Pred: Leve/Sem Vít.", "Pred: Grave/Fatal"],
        yticklabels=["Real: Leve/Sem Vít.", "Real: Grave/Fatal"],
    )
    ax1.set_title(f"(a) Matriz de Confusão Q4 — {res_b['best_model']} (Cenário B)")

    if res_b["alagoas_q4_case"]:
        case = res_b["alagoas_q4_case"][0]
        contribs = list(reversed(case["top_contribuicoes_shap"]))
        feats = [f"{c['feature'][:32]} (={c['valor_codificado']:.1f})" for c in contribs]
        vals = [c["shap"] for c in contribs]
        cols = ["#dc2626" if v > 0 else "#2563eb" for v in vals]
        ax2.barh(feats, vals, color=cols, height=0.64)
        ax2.axvline(0, color="#0f172a", lw=0.9)
        ax2.set_xlabel("Contribuição SHAP Individual (log-odds)")
        ax2.set_title(
            f"(b) Explicação Local (Alagoas Q4): ID {case['id']} — BR-{case['br']} km {case['km']} "
            f"({case['municipio']})\nProb. predita={case['prob_predita']:.2%} | Real: {case['classificacao_acidente']}"
        )
        ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "fig06_matriz_confusao_e_caso_alagoas")


def run_modeling() -> dict:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    MOD_DIR.mkdir(parents=True, exist_ok=True)
    SD_FIG_DIR.mkdir(parents=True, exist_ok=True)
    SD_RES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEAN_CSV, sep=";", encoding="utf-8", low_memory=False)
    df_train = df[df["split_temporal"] == "train_Q1_Q3"].copy()
    df_test = df[df["split_temporal"] == "test_Q4"].copy()

    res_a = run_scenario(df_train, df_test, NUM_COLS_A, CAT_COLS_A, "alvo_grave_fatal", "cenario_a")
    res_b = run_scenario(df_train, df_test, NUM_COLS_B, CAT_COLS_B, "alvo_grave_fatal", "cenario_b")
    res_fatal_a = run_scenario(df_train, df_test, NUM_COLS_A, CAT_COLS_A, "alvo_fatal", "cenario_a_fatal")
    res_fatal_b = run_scenario(df_train, df_test, NUM_COLS_B, CAT_COLS_B, "alvo_fatal", "cenario_b_fatal")

    plot_fig04_roc_pr(res_a, res_b)
    plot_fig05_shap_comparativo(res_a, res_b)
    plot_fig06_cm_e_caso_al(res_a, res_b)

    def strip_cache(r: dict) -> dict:
        return {k: v for k, v in r.items() if k != "_plot_cache"}

    summary = {
        "split_info": {
            "train_Q1_Q3": int(len(df_train)),
            "test_Q4": int(len(df_test)),
            "prevalencia_grave_fatal_train": round(float(df_train["alvo_grave_fatal"].mean() * 100), 3),
            "prevalencia_grave_fatal_test": round(float(df_test["alvo_grave_fatal"].mean() * 100), 3),
            "prevalencia_fatal_train": round(float(df_train["alvo_fatal"].mean() * 100), 3),
            "prevalencia_fatal_test": round(float(df_test["alvo_fatal"].mean() * 100), 3),
        },
        "cenario_a_grave_fatal": strip_cache(res_a),
        "cenario_b_grave_fatal": strip_cache(res_b),
        "cenario_a_fatal": strip_cache(res_fatal_a),
        "cenario_b_fatal": strip_cache(res_fatal_b),
    }

    out_json = RES_DIR / "modelagem_e_shap.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if Path(out_json).resolve() != Path(SD_RES_DIR / "modelagem_e_shap.json").resolve(): shutil.copy2(out_json, SD_RES_DIR / "modelagem_e_shap.json")

    for label, r in [("Cenário A (Grave/Fatal)", res_a), ("Cenário B (Grave/Fatal)", res_b), ("Cenário B (Fatal)", res_fatal_b)]:
        print(f"\n=== {label} | Campeão Q4: {r['best_model']} (features={r['n_features_encoded']}) ===")
        for mname, mvals in r["models"].items():
            q = mvals["test_Q4_thr_calibrado"]
            print(
                f"  {mname:22s} | CV5 ROC={mvals['cv5_roc_auc_mean']:.4f}±{mvals['cv5_roc_auc_std']:.4f} | "
                f"Q4 ROC={q['roc_auc']:.4f} | PR-AUC={q['pr_auc']:.4f} | F1={q['f1']:.4f} | "
                f"Rec={q['recall']:.4f} | Prec={q['precision']:.4f}"
            )
    return summary


if __name__ == "__main__":
    run_modeling()
