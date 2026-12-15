#!/usr/bin/env python3
"""
Módulo 02: Estatística Descritiva, Testes de Hipótese e Visualizações (300 DPI)
Base limpa: data/processed/datatran2025_limpo.csv
Projeto Final de Ciência de Dados — UFAL / IC (Semestre 2026.1)
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint, proportions_ztest

BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_CSV = BASE_DIR / "data" / "processed" / "datatran2025_limpo.csv"
FIG_DIR = BASE_DIR / "figures"
RES_DIR = BASE_DIR / "results"
SD_FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
SD_RES_DIR = RES_DIR

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def wilson_ci_pct(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    low, high = proportion_confint(k, n, alpha=0.05, method="wilson")
    return float(low * 100.0), float(high * 100.0)


def binary_group_test(
    df: pd.DataFrame,
    group_mask: pd.Series,
    target_col: str,
    hipotese: str,
    descricao: str,
    grupo_exposto: str,
    grupo_ref: str,
) -> dict:
    """Executa tabela 2x2, Qui-quadrado, Cramér's V, Odds Ratio (IC 95% Woolf) e z-teste."""
    exp = df.loc[group_mask, target_col]
    ref = df.loc[~group_mask, target_col]

    a = int(exp.sum())
    n_exp = int(len(exp))
    b = n_exp - a

    c = int(ref.sum())
    n_ref = int(len(ref))
    d = n_ref - c

    table = np.array([[a, b], [c, d]], dtype=float)
    chi2, p_chi2, _, _ = stats.chi2_contingency(table, correction=False)
    n_tot = table.sum()
    cramers_v = float(np.sqrt(chi2 / n_tot)) if n_tot > 0 else 0.0

    # Haldane-Anscombe só se houver célula zero
    adj = 0.5 if min(a, b, c, d) == 0 else 0.0
    aa, bb, cc, dd = a + adj, b + adj, c + adj, d + adj
    odds_ratio = (aa * dd) / (bb * cc)
    se_log_or = np.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    or_ci_low = float(np.exp(np.log(odds_ratio) - 1.96 * se_log_or))
    or_ci_high = float(np.exp(np.log(odds_ratio) + 1.96 * se_log_or))

    z_stat, p_z = proportions_ztest([a, c], [n_exp, n_ref])
    mw_stat, p_mw = stats.mannwhitneyu(
        df.loc[group_mask, "severidade_ord"],
        df.loc[~group_mask, "severidade_ord"],
        alternative="two-sided",
    )

    pct_exp = a / n_exp * 100.0 if n_exp else 0.0
    pct_ref = c / n_ref * 100.0 if n_ref else 0.0
    ci_exp = wilson_ci_pct(a, n_exp)
    ci_ref = wilson_ci_pct(c, n_ref)

    return {
        "hipotese": hipotese,
        "alvo": target_col,
        "descricao": descricao,
        "grupo_exposto": grupo_exposto,
        "grupo_ref": grupo_ref,
        "n_exposto": n_exp,
        "eventos_exposto": a,
        "taxa_exposto_pct": round(pct_exp, 4),
        "ic95_exposto_pct": [round(ci_exp[0], 3), round(ci_exp[1], 3)],
        "n_ref": n_ref,
        "eventos_ref": c,
        "taxa_ref_pct": round(pct_ref, 4),
        "ic95_ref_pct": [round(ci_ref[0], 3), round(ci_ref[1], 3)],
        "diferenca_pp": round(pct_exp - pct_ref, 4),
        "risco_relativo": round(pct_exp / pct_ref, 4) if pct_ref > 0 else None,
        "odds_ratio": round(float(odds_ratio), 4),
        "or_ic95": [round(or_ci_low, 4), round(or_ci_high, 4)],
        "chi2": round(float(chi2), 4),
        "p_valor_chi2": float(p_chi2),
        "cramers_v": round(cramers_v, 5),
        "z_stat": round(float(z_stat), 4),
        "p_valor_z": float(p_z),
        "mann_whitney_u_severidade": float(mw_stat),
        "p_valor_mw_severidade": float(p_mw),
    }


def multi_group_test(df: pd.DataFrame, col: str, target_col: str, hipotese: str, descricao: str) -> dict:
    ct = pd.crosstab(df[col], df[target_col])
    chi2, p_chi2, dof, _ = stats.chi2_contingency(ct, correction=False)
    k = min(ct.shape) - 1
    n_tot = float(ct.values.sum())
    cramers_v = float(np.sqrt(chi2 / (n_tot * k))) if (n_tot > 0 and k > 0) else 0.0

    groups = [grp["severidade_ord"].values for _, grp in df.groupby(col, observed=True)]
    kw_stat, p_kw = stats.kruskal(*groups)
    return {
        "hipotese": hipotese,
        "tipo_teste": "Qui-quadrado multigrupo + Kruskal-Wallis",
        "variavel": col,
        "alvo": target_col,
        "descricao": descricao,
        "graus_liberdade": int(dof),
        "chi2": round(float(chi2), 4),
        "p_valor_chi2": float(p_chi2),
        "cramers_v": round(cramers_v, 5),
        "kruskal_h_severidade": round(float(kw_stat), 4),
        "p_valor_kruskal_severidade": float(p_kw),
    }


def summarize_by(df: pd.DataFrame, col: str) -> list[dict]:
    grp = df.groupby(col, observed=True).agg(
        ocorrencias=("id", "count"),
        mortos=("mortos", "sum"),
        feridos_graves=("feridos_graves", "sum"),
        fatais=("alvo_fatal", "sum"),
        graves_ou_fatais=("alvo_grave_fatal", "sum"),
    ).reset_index()
    grp["pct_total"] = (grp["ocorrencias"] / len(df) * 100.0).round(2)
    grp["taxa_fatal_pct"] = (grp["fatais"] / grp["ocorrencias"] * 100.0).round(2)
    grp["taxa_grave_fatal_pct"] = (grp["graves_ou_fatais"] / grp["ocorrencias"] * 100.0).round(2)
    grp = grp.sort_values("ocorrencias", ascending=False)
    return grp.to_dict("records")


def save_fig(fig: plt.Figure, name: str) -> None:
    for d in (FIG_DIR, SD_FIG_DIR):
        fig.savefig(d / f"{name}.png", dpi=300, bbox_inches="tight")
        fig.savefig(d / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig01_ufs_e_alagoas(df: pd.DataFrame) -> None:
    uf_agg = df.groupby("uf").agg(
        n=("id", "count"),
        fatais=("alvo_fatal", "sum"),
        mortos=("mortos", "sum"),
        graves_fatais=("alvo_grave_fatal", "sum"),
    ).reset_index()
    uf_agg["taxa_fatal"] = uf_agg["fatais"] / uf_agg["n"] * 100.0
    uf_agg["ci_low"] = [wilson_ci_pct(int(k), int(n))[0] for k, n in zip(uf_agg["fatais"], uf_agg["n"])]
    uf_agg["ci_high"] = [wilson_ci_pct(int(k), int(n))[1] for k, n in zip(uf_agg["fatais"], uf_agg["n"])]
    uf_top = uf_agg.sort_values("taxa_fatal", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    colors = ["#b91c1c" if u == "AL" else ("#1d4ed8" if r > 7.18 else "#64748b")
              for u, r in zip(uf_top["uf"], uf_top["taxa_fatal"])]
    y_pos = np.arange(len(uf_top))
    ax1.barh(y_pos, uf_top["taxa_fatal"], color=colors, height=0.72, alpha=0.9)
    ax1.errorbar(
        uf_top["taxa_fatal"], y_pos,
        xerr=[uf_top["taxa_fatal"] - uf_top["ci_low"], uf_top["ci_high"] - uf_top["taxa_fatal"]],
        fmt="none", ecolor="#1e293b", elinewidth=0.9, capsize=2,
    )
    mean_br = df["alvo_fatal"].mean() * 100.0
    ax1.axvline(mean_br, color="#0f172a", linestyle="--", linewidth=1.2, label=f"Média Nacional ({mean_br:.2f}%)")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([f"{u} (n={n})" for u, n in zip(uf_top["uf"], uf_top["n"])], fontsize=7.6)
    ax1.set_xlabel("Taxa de Acidentes Fatais (%) com IC Wilson 95%")
    ax1.set_title("(a) Letalidade por UF — Destaque para Alagoas (13,67%)")
    ax1.legend(loc="lower right", frameon=True)
    ax1.grid(axis="x", alpha=0.25)

    # Painel (b): Alagoas por BR
    al = df[df["uf"] == "AL"].copy()
    al["br_grp"] = np.where(al["br"].isin([101, 316, 104]), "BR-" + al["br"].astype(str), "Outras BRs")
    al_br = al.groupby("br_grp").agg(
        n=("id", "count"),
        fatais=("alvo_fatal", "sum"),
        graves=("alvo_grave_fatal", "sum"),
        mortos=("mortos", "sum"),
    ).reindex(["BR-101", "BR-316", "BR-104", "Outras BRs"]).dropna()
    al_br["taxa_fatal"] = al_br["fatais"] / al_br["n"] * 100.0
    al_br["taxa_gf"] = al_br["graves"] / al_br["n"] * 100.0

    x = np.arange(len(al_br))
    w = 0.36
    b1 = ax2.bar(x - w / 2, al_br["taxa_gf"], width=w, color="#f59e0b", label="Grave ou Fatal (%)")
    b2 = ax2.bar(x + w / 2, al_br["taxa_fatal"], width=w, color="#b91c1c", label="Fatal (%)")
    ax2.axhline(df["alvo_fatal"].mean() * 100, color="#b91c1c", linestyle=":", linewidth=1.1, label="Fatal BR (7,18%)")
    ax2.axhline(df["alvo_grave_fatal"].mean() * 100, color="#b45309", linestyle="--", linewidth=1.1, label="Grave/Fatal BR (28,25%)")
    for bar, n_val in zip(b1, al_br["n"]):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                 f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for bar, m_val in zip(b2, al_br["mortos"]):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                 f"{bar.get_height():.1f}%\n({int(m_val)}†)", ha="center", va="bottom", fontsize=7.4, color="#7f1d1d")

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{idx}\n(n={int(r['n'])})" for idx, r in al_br.iterrows()])
    ax2.set_ylim(0, max(al_br["taxa_gf"].max() + 14, 70))
    ax2.set_ylabel("Proporção de Ocorrências (%)")
    ax2.set_title("(b) Alagoas: Gravidade e Óbitos (†) por Rodovia Federal")
    ax2.legend(loc="upper left", ncol=2, fontsize=7.5, frameon=True)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "fig01_eda_letalidade_ufs_br_al")


def plot_fig02_hipoteses(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.8))

    # (a) H1: Tipo de pista & Traçado
    ax = axes[0, 0]
    p1 = df.groupby("tipo_pista")["alvo_fatal"].agg(["count", "mean"]).reindex(["Múltipla", "Dupla", "Simples"])
    p1["pct"] = p1["mean"] * 100
    bars = ax.bar(p1.index, p1["pct"], color=["#0284c7", "#2563eb", "#dc2626"], width=0.55)
    for b, (idx, r) in zip(bars, p1.iterrows()):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.2,
                f"{r['pct']:.2f}%\n(n={int(r['count'])})", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, 12.2)
    ax.set_ylabel("Taxa Fatal (%)")
    ax.set_title("H1: Tipo de Pista (Pista Simples > 2x mais letal)")
    ax.grid(axis="y", alpha=0.25)

    # (b) H2: Fase do dia x Fim de semana
    ax = axes[0, 1]
    order_fase = ["Pleno dia", "Anoitecer", "Plena Noite", "Amanhecer"]
    piv = df.pivot_table(index="fase_dia", columns="fim_de_semana", values="alvo_fatal", aggfunc="mean") * 100
    piv = piv.reindex(order_fase)
    x = np.arange(len(order_fase))
    w = 0.36
    b_wk = ax.bar(x - w / 2, piv[0], width=w, color="#334155", label="Dias úteis (Seg–Sex)")
    b_we = ax.bar(x + w / 2, piv[1], width=w, color="#e11d48", label="Fim de semana (Sáb–Dom)")
    for b in list(b_wk) + list(b_we):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.2,
                f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(order_fase)
    ax.set_ylim(0, 14.5)
    ax.set_ylabel("Taxa Fatal (%)")
    ax.set_title("H2: Fase do Dia e Efeito Fim de Semana")
    ax.legend(loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # (c) H3: Zona Rural vs Urbana & Top Tipologias Críticas
    ax = axes[1, 0]
    top_tipos = [
        "Atropelamento de Pedestre",
        "Colisão frontal",
        "Colisão lateral sentido oposto",
        "Saída de leito carroçável",
        "Colisão transversal",
        "Colisão traseira",
    ]
    t_agg = df[df["tipo_acidente"].isin(top_tipos)].groupby("tipo_acidente")["alvo_fatal"].agg(["count", "mean"])
    t_agg["pct"] = t_agg["mean"] * 100
    t_agg = t_agg.sort_values("pct", ascending=True)
    cols = ["#94a3b8" if p < 10 else "#b91c1c" for p in t_agg["pct"]]
    bars = ax.barh(t_agg.index, t_agg["pct"], color=cols, height=0.62)
    for b, (_, r) in zip(bars, t_agg.iterrows()):
        ax.text(b.get_width() + 0.5, b.get_y() + b.get_height() / 2,
                f"{r['pct']:.1f}% (n={int(r['count'])})", va="center", fontsize=7.8)
    ax.set_xlim(0, 38)
    ax.set_xlabel("Taxa Fatal (%)")
    ax.set_title("H3: Letalidade por Tipologia de Sinistro")
    ax.grid(axis="x", alpha=0.25)

    # (d) H4: Clima (incluindo 'Ignorado') e Zona Rural
    ax = axes[1, 1]
    clima_agg = df.groupby("condicao_clima_tratada")["alvo_fatal"].agg(["count", "mean"])
    clima_agg["pct"] = clima_agg["mean"] * 100
    clima_agg = clima_agg.sort_values("pct", ascending=True)
    c_cols = ["#f59e0b" if idx == "Ignorado" else ("#7c3aed" if idx == "Nevoeiro/Neblina" else "#475569")
              for idx in clima_agg.index]
    bars = ax.barh(clima_agg.index, clima_agg["pct"], color=c_cols, height=0.62)
    for b, (_, r) in zip(bars, clima_agg.iterrows()):
        ax.text(b.get_width() + 0.25, b.get_y() + b.get_height() / 2,
                f"{r['pct']:.2f}% (n={int(r['count'])})", va="center", fontsize=7.7)
    ax.set_xlim(0, max(clima_agg["pct"].max() + 5.5, 16))
    ax.set_xlabel("Taxa Fatal (%)")
    ax.set_title("H3/H4: Condição Meteorológica (Destaque: Neblina e 'Ignorado')")
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "fig02_eda_fatores_hipoteses")


def plot_fig03_heatmap_dia_hora(df: pd.DataFrame) -> None:
    dias_ordem = [
        "segunda-feira", "terça-feira", "quarta-feira",
        "quinta-feira", "sexta-feira", "sábado", "domingo",
    ]
    dias_curtos = ["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"]
    piv_cnt = df.pivot_table(index="dia_semana", columns="hora", values="id", aggfunc="count").reindex(dias_ordem)
    piv_fat = df.pivot_table(index="dia_semana", columns="hora", values="alvo_fatal", aggfunc="mean").reindex(dias_ordem) * 100

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.6, 6.8), sharex=True)
    sns.heatmap(piv_cnt, cmap="YlGnBu", ax=ax1, cbar_kws={"label": "Nº Acidentes"}, linewidths=0.2)
    ax1.set_yticklabels(dias_curtos, rotation=0)
    ax1.set_ylabel("Dia")
    ax1.set_xlabel("")
    ax1.set_title("(a) Volume Horário de Ocorrências (Picos Diurnos e Sexta–Domingo)")

    sns.heatmap(piv_fat, cmap="YlOrRd", ax=ax2, cbar_kws={"label": "Taxa Fatal (%)"}, linewidths=0.2, vmin=2, vmax=18)
    ax2.set_yticklabels(dias_curtos, rotation=0)
    ax2.set_ylabel("Dia")
    ax2.set_xlabel("Hora do Dia (00h–23h)")
    ax2.set_title("(b) Letalidade Horária (% Fatais) — Risco Crítico na Madrugada (00h–05h)")

    fig.tight_layout()
    save_fig(fig, "fig03_eda_heatmap_dia_hora")


def run_eda_and_inference() -> dict:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    SD_FIG_DIR.mkdir(parents=True, exist_ok=True)
    SD_RES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEAN_CSV, sep=";", encoding="utf-8", low_memory=False)

    # Estatísticas numéricas contínuas/ordinais
    num_cols = ["km", "veiculos", "pessoas", "mortos", "feridos_graves", "feridos_leves", "ilesos", "hora", "n_elementos_tracado"]
    desc_num = {}
    for col in num_cols:
        s = df[col]
        desc_num[col] = {
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std()), 4),
            "median": round(float(s.median()), 4),
            "iqr": round(float(s.quantile(0.75) - s.quantile(0.25)), 4),
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
        }

    # Testes binários formais (H1–H4 + Alagoas)
    binary_tests = [
        binary_group_test(
            df, df["tipo_pista"] == "Simples", "alvo_fatal", "H1a",
            "Pista Simples vs Dupla/Múltipla (Letalidade Fatal)", "Simples", "Dupla/Múltipla"
        ),
        binary_group_test(
            df, df["tipo_pista"] == "Simples", "alvo_grave_fatal", "H1a_GF",
            "Pista Simples vs Dupla/Múltipla (Grave ou Fatal)", "Simples", "Dupla/Múltipla"
        ),
        binary_group_test(
            df, df["possui_curva_ou_inclinacao"] == 1, "alvo_fatal", "H1b",
            "Traçado com Curva/Declive/Aclive vs Reta/Outros (Fatal)", "Curva/Declive/Aclive", "Sem Curva/Inclinação"
        ),
        binary_group_test(
            df, df["madrugada_ou_noite"] == 1, "alvo_fatal", "H2a",
            "Plena Noite + Amanhecer vs Pleno Dia + Anoitecer (Fatal)", "Noite/Amanhecer", "Dia/Anoitecer"
        ),
        binary_group_test(
            df, df["fase_dia"] == "Plena Noite", "alvo_fatal", "H2a_noite",
            "Plena Noite vs Demais Fases (Fatal)", "Plena Noite", "Demais"
        ),
        binary_group_test(
            df, df["fim_de_semana"] == 1, "alvo_fatal", "H2b",
            "Fim de Semana (Sáb/Dom) vs Dias Úteis (Fatal)", "Sáb/Dom", "Seg–Sex"
        ),
        binary_group_test(
            df, df["fim_de_semana"] == 1, "alvo_grave_fatal", "H2b_GF",
            "Fim de Semana (Sáb/Dom) vs Dias Úteis (Grave/Fatal)", "Sáb/Dom", "Seg–Sex"
        ),
        binary_group_test(
            df, df["zona_rural"] == 1, "alvo_fatal", "H3a",
            "Zona Rural (uso_solo=Não) vs Urbana (Fatal)", "Rural", "Urbana"
        ),
        binary_group_test(
            df, df["zona_rural"] == 1, "alvo_grave_fatal", "H3a_GF",
            "Zona Rural (uso_solo=Não) vs Urbana (Grave/Fatal)", "Rural", "Urbana"
        ),
        binary_group_test(
            df, df["condicao_metereologica"] == "Nevoeiro/Neblina", "alvo_fatal", "H3b",
            "Nevoeiro/Neblina vs Demais Condições (Fatal)", "Nevoeiro/Neblina", "Demais"
        ),
        binary_group_test(
            df, df["tipo_acidente"].isin(["Colisão frontal", "Atropelamento de Pedestre"]), "alvo_fatal", "H3c",
            "Colisão Frontal / Atropelamento de Pedestre vs Demais (Fatal)", "Frontal/Pedestre", "Demais Tipos"
        ),
        binary_group_test(
            df, df["clima_ignorado"] == 1, "alvo_fatal", "H4a",
            "Clima 'Ignorado' vs Clima Informado — Omissão Não Aleatória (Fatal)", "Clima Ignorado", "Clima Informado"
        ),
        binary_group_test(
            df, df["clima_ignorado"] == 1, "zona_rural", "H4b_mecanismo_rural",
            "Clima 'Ignorado' associado a Zona Rural (Quebra de MCAR)", "Clima Ignorado", "Clima Informado"
        ),
        binary_group_test(
            df, df["uf"] == "AL", "alvo_fatal", "H_AL_fatal",
            "Alagoas vs Demais UFs (Letalidade Fatal)", "Alagoas (AL)", "Resto do Brasil"
        ),
        binary_group_test(
            df, df["uf"] == "AL", "alvo_grave_fatal", "H_AL_gf",
            "Alagoas vs Demais UFs (Grave ou Fatal)", "Alagoas (AL)", "Resto do Brasil"
        ),
    ]

    # Correção de Holm-Bonferroni para múltiplas comparações
    raw_pvals = [t["p_valor_chi2"] for t in binary_tests]
    reject_holm, pvals_holm, _, _ = multipletests(raw_pvals, alpha=0.05, method="holm")
    for t, r_h, p_h in zip(binary_tests, reject_holm, pvals_holm):
        t["p_valor_holm"] = float(p_h)
        t["significativo_holm_0_05"] = bool(r_h)

    multi_tests = [
        multi_group_test(df, "tipo_pista", "alvo_fatal", "H1_multi", "Independência entre tipo_pista e fatalidade"),
        multi_group_test(df, "fase_dia", "alvo_fatal", "H2_multi", "Independência entre fase_dia e fatalidade"),
        multi_group_test(df, "dia_semana", "alvo_fatal", "H2_dia_multi", "Independência entre dia_semana e fatalidade"),
        multi_group_test(df, "condicao_clima_tratada", "alvo_fatal", "H3_H4_clima_multi", "Independência entre clima tratado e fatalidade"),
        multi_group_test(df, "regiao", "alvo_fatal", "H_regiao_multi", "Independência entre macrorregião e fatalidade"),
    ]

    # Análise estratificada Alagoas vs Brasil (verificando peso estrutural da pista simples)
    al_df = df[df["uf"] == "AL"]
    br_no_al = df[df["uf"] != "AL"]
    al_composicao = {
        "al_pista_simples_pct": round(float((al_df["tipo_pista"] == "Simples").mean() * 100), 2),
        "br_pista_simples_pct": round(float((br_no_al["tipo_pista"] == "Simples").mean() * 100), 2),
        "al_zona_rural_pct": round(float(al_df["zona_rural"].mean() * 100), 2),
        "br_zona_rural_pct": round(float(br_no_al["zona_rural"].mean() * 100), 2),
        "al_fatal_pista_simples_pct": round(float(al_df.loc[al_df["tipo_pista"] == "Simples", "alvo_fatal"].mean() * 100), 2),
        "al_fatal_pista_dupla_pct": round(float(al_df.loc[al_df["tipo_pista"] == "Dupla", "alvo_fatal"].mean() * 100), 2),
        "al_pedestre_pct": round(float((al_df["tipo_acidente"] == "Atropelamento de Pedestre").mean() * 100), 2),
        "br_pedestre_pct": round(float((br_no_al["tipo_acidente"] == "Atropelamento de Pedestre").mean() * 100), 2),
    }

    # Correlações de Spearman
    spearman_cols = ["severidade_ord", "pista_simples", "possui_curva_ou_inclinacao", "zona_rural", "madrugada_ou_noite", "fim_de_semana", "veiculos", "n_elementos_tracado"]
    corr_spearman = df[spearman_cols].corr(method="spearman").round(4).to_dict()

    report = {
        "estatistica_numerica": desc_num,
        "testes_hipotese_binarios": binary_tests,
        "testes_multigrupo": multi_tests,
        "alagoas_composicao_risco": al_composicao,
        "resumo_por_uf": summarize_by(df, "uf"),
        "resumo_por_regiao": summarize_by(df, "regiao"),
        "resumo_por_mes": sorted(summarize_by(df, "mes"), key=lambda x: x["mes"]),
        "resumo_por_tipo_pista": summarize_by(df, "tipo_pista"),
        "resumo_por_fase_dia": summarize_by(df, "fase_dia"),
        "resumo_por_dia_semana": summarize_by(df, "dia_semana"),
        "resumo_por_uso_solo": summarize_by(df, "uso_solo"),
        "resumo_por_clima": summarize_by(df, "condicao_clima_tratada"),
        "resumo_por_tipo_acidente": summarize_by(df, "tipo_acidente"),
        "resumo_por_causa_top20": summarize_by(df, "causa_acidente")[:20],
        "correlacao_spearman": corr_spearman,
    }

    out_json = RES_DIR / "eda_e_inferencia.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if Path(out_json).resolve() != Path(SD_RES_DIR / "eda_e_inferencia.json").resolve(): shutil.copy2(out_json, SD_RES_DIR / "eda_e_inferencia.json")

    plot_fig01_ufs_e_alagoas(df)
    plot_fig02_hipoteses(df)
    plot_fig03_heatmap_dia_hora(df)

    print("=== TESTES DE HIPÓTESE (HOLM-BONFERRONI) ===")
    for t in binary_tests:
        print(
            f"[{t['hipotese']}] {t['grupo_exposto']} ({t['taxa_exposto_pct']:.2f}%) vs "
            f"{t['grupo_ref']} ({t['taxa_ref_pct']:.2f}%) | OR={t['odds_ratio']:.2f} "
            f"[{t['or_ic95'][0]:.2f}, {t['or_ic95'][1]:.2f}] | p_holm={t['p_valor_holm']:.3e}"
        )
    print("\n=== ALAGOAS COMPOSIÇÃO DE RISCO ===")
    print(json.dumps(al_composicao, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    run_eda_and_inference()
