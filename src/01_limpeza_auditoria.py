#!/usr/bin/env python3
"""
Módulo 01: Auditoria de Qualidade, Limpeza e Engenharia de Atributos (Anti-Leakage)
Base: Boletim de Acidentes PRF 2025 (datatran2025.csv)
Projeto Final de Ciência de Dados — UFAL / IC (Semestre 2026.1)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import unicodedata

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_CSV = Path(os.environ.get("PRF_RAW_CSV", str(ROOT_DIR / "data" / "raw" / "datatran2025.csv")))
OUT_DIR = Path(__file__).resolve().parent.parent
SD_RES_DIR = RES_DIR

REGIAO_MAP = {
    "AC": "Norte", "AP": "Norte", "AM": "Norte", "PA": "Norte",
    "RO": "Norte", "RR": "Norte", "TO": "Norte",
    "AL": "Nordeste", "BA": "Nordeste", "CE": "Nordeste", "MA": "Nordeste",
    "PB": "Nordeste", "PE": "Nordeste", "PI": "Nordeste", "RN": "Nordeste", "SE": "Nordeste",
    "DF": "Centro-Oeste", "GO": "Centro-Oeste", "MT": "Centro-Oeste", "MS": "Centro-Oeste",
    "ES": "Sudeste", "MG": "Sudeste", "RJ": "Sudeste", "SP": "Sudeste",
    "PR": "Sul", "RS": "Sul", "SC": "Sul",
}

TRACADO_TOKENS = {
    "Reta": "tracado_reta",
    "Curva": "tracado_curva",
    "Declive": "tracado_declive",
    "Aclive": "tracado_aclive",
    "Interseção de Vias": "tracado_intersecao",
    "Rotatória": "tracado_rotatoria",
    "Retorno Regulamentado": "tracado_retorno",
    "Em Obras": "tracado_obras",
    "Viaduto": "tracado_viaduto",
    "Ponte": "tracado_ponte",
    "Desvio Temporário": "tracado_desvio",
    "Túnel": "tracado_tunel",
}


def strip_accents(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(ch)
    )


def faixa_horaria_label(h: int) -> str:
    if 0 <= h <= 5:
        return "Madrugada (00-05h)"
    if 6 <= h <= 11:
        return "Manhã (06-11h)"
    if 12 <= h <= 17:
        return "Tarde (12-17h)"
    return "Noite (18-23h)"


def run_cleaning() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "data" / "processed").mkdir(exist_ok=True)
    (OUT_DIR / "results").mkdir(exist_ok=True)
    SD_RES_DIR.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(RAW_CSV, sep=";", encoding="latin1", low_memory=False)
    for col in df_raw.select_dtypes(include="object").columns:
        df_raw[col] = df_raw[col].astype("string").str.strip()

    # Auditoria inicial antes de alterações
    n_rows_raw, n_cols_raw = df_raw.shape
    nulls_raw = {k: int(v) for k, v in df_raw.isna().sum().items() if v > 0}
    dup_ids = int(df_raw["id"].duplicated().sum())
    dup_rows_no_id = int(df_raw.drop(columns=["id"]).duplicated().sum())

    # Conversão numérica de colunas com vírgula decimal
    df = df_raw.copy()
    numeric_comma_cols = ["km", "latitude", "longitude"]
    parse_nans = {}
    for col in numeric_comma_cols:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.replace(",", ".", regex=False),
            errors="coerce",
        )
        parse_nans[col] = int(df[col].isna().sum())

    # Auditoria de consistência das contagens pós-evento
    feridos_mismatch = int((df["feridos"] != (df["feridos_leves"] + df["feridos_graves"])).sum())
    soma_pessoas = df["mortos"] + df["feridos_leves"] + df["feridos_graves"] + df["ilesos"] + df["ignorados"]
    pessoas_mismatch = int((df["pessoas"] != soma_pessoas).sum())

    # Auditoria sentinela br == 0 e km == 0 e sentido_via == 'Não Informado'
    br_zero_count = int((df["br"] == 0).sum())
    br_zero_full_match = int(
        ((df["br"] == 0) & (df["km"] == 0) & (df["sentido_via"] == "Não Informado")).sum()
    )

    # Bounding box geográfico do Brasil e checagem de AL
    out_br_bbox = int(
        ((df["latitude"] < -34.0) | (df["latitude"] > 5.5) |
         (df["longitude"] < -74.5) | (df["longitude"] > -34.0)).sum()
    )
    al_mask = df["uf"] == "AL"
    out_al_bbox = int(
        (al_mask & ((df["latitude"] < -10.6) | (df["latitude"] > -8.7) |
                    (df["longitude"] < -38.3) | (df["longitude"] > -35.0))).sum()
    )

    # 1) Imputação determinística de classificacao_acidente
    mask_cls_na = df["classificacao_acidente"].isna()
    cls_na_details = df.loc[mask_cls_na, ["id", "uf", "br", "km", "municipio", "mortos", "feridos"]].to_dict("records")
    df.loc[mask_cls_na & (df["mortos"] > 0), "classificacao_acidente"] = "Com Vítimas Fatais"
    df.loc[mask_cls_na & (df["mortos"] == 0) & (df["feridos"] > 0), "classificacao_acidente"] = "Com Vítimas Feridas"
    df.loc[mask_cls_na & (df["mortos"] == 0) & (df["feridos"] == 0), "classificacao_acidente"] = "Sem Vítimas"

    # 2) Imputação explícita de nulos administrativos
    df["uop_ausente"] = df["uop"].isna().astype(int)
    for col in ["regional", "delegacia", "uop"]:
        df[col] = df[col].fillna("Não Informado")

    # 3) Tratamento de valor sentinela e categoria climática espúria ('Neve' = 1 caso em Frutal/MG)
    df["rodovia_nao_identificada"] = (df["br"] == 0).astype(int)
    df["br_str"] = np.where(df["br"] == 0, "BR-000 (Não Id.)", "BR-" + df["br"].astype(str).str.zfill(3))
    df["clima_ignorado"] = (df["condicao_metereologica"] == "Ignorado").astype(int)
    df["condicao_clima_tratada"] = df["condicao_metereologica"].replace({"Neve": "Outros/Raro"})

    # 4) Engenharia de atributos temporais (sem leakage)
    dt = pd.to_datetime(df["data_inversa"], format="%Y-%m-%d")
    df["mes"] = dt.dt.month.astype(int)
    df["trimestre"] = dt.dt.quarter.astype(int)
    df["dia_ano"] = dt.dt.dayofyear.astype(int)
    df["dia_semana_num"] = dt.dt.dayofweek.astype(int)  # 0=Segunda, 6=Domingo
    df["fim_de_semana"] = df["dia_semana_num"].isin([5, 6]).astype(int)
    df["periodo_estendido_fds"] = (
        (df["dia_semana_num"].isin([5, 6])) |
        ((df["dia_semana_num"] == 4) & (df["horario"].str.slice(0, 2).astype(int) >= 18))
    ).astype(int)

    parts_time = df["horario"].str.split(":", expand=True)
    df["hora"] = parts_time[0].astype(int)
    df["minuto"] = parts_time[1].astype(int)
    df["hora_decimal"] = df["hora"] + df["minuto"] / 60.0
    df["hora_sin"] = np.sin(2.0 * np.pi * df["hora_decimal"] / 24.0)
    df["hora_cos"] = np.cos(2.0 * np.pi * df["hora_decimal"] / 24.0)
    df["faixa_horaria"] = df["hora"].map(faixa_horaria_label)
    df["periodo_noturno"] = df["fase_dia"].isin(["Plena Noite", "Amanhecer", "Anoitecer"]).astype(int)
    df["madrugada_ou_noite"] = df["fase_dia"].isin(["Plena Noite", "Amanhecer"]).astype(int)

    # 5) Decomposição multi-label de tracado_via (605 combinações -> 12 flags binárias)
    tracado_series = df["tracado_via"].fillna("").astype(str)
    tracado_lists = tracado_series.str.split(";")
    df["n_elementos_tracado"] = tracado_lists.apply(lambda lst: len([x for x in lst if x.strip()])).astype(int)
    for token, col_name in TRACADO_TOKENS.items():
        # Match exato de token entre delimitadores ';' (grupo não-capturante)
        pattern = f"(?:^|;){re.escape(token)}(?:$|;)"
        df[col_name] = tracado_series.str.contains(pattern, regex=True).astype(int)
    df["possui_curva_ou_inclinacao"] = (
        (df["tracado_curva"] == 1) | (df["tracado_declive"] == 1) | (df["tracado_aclive"] == 1)
    ).astype(int)

    # 6) Atributos espaciais e viários
    df["regiao"] = df["uf"].map(REGIAO_MAP)
    # No dicionário PRF, uso_solo == 'Não' representa área rural (sem ocupação urbana lindeira)
    df["zona_rural"] = (df["uso_solo"] == "Não").astype(int)
    df["pista_simples"] = (df["tipo_pista"] == "Simples").astype(int)

    # 7) Definição explícita dos alvos (targets) e severidade ordinal
    df["alvo_grave_fatal"] = ((df["mortos"] > 0) | (df["feridos_graves"] > 0)).astype(int)
    df["alvo_fatal"] = (df["mortos"] > 0).astype(int)
    df["total_vitimas_graves_fatais"] = (df["mortos"] + df["feridos_graves"]).astype(int)
    df["severidade_ord"] = np.select(
        [
            df["mortos"] > 0,
            df["feridos_graves"] > 0,
            df["feridos_leves"] > 0,
        ],
        [3, 2, 1],
        default=0,
    ).astype(int)

    # Divisão temporal prospectiva para modelagem (Q1-Q3 treino, Q4 teste out-of-time)
    df["split_temporal"] = np.where(df["mes"] <= 9, "train_Q1_Q3", "test_Q4")

    out_csv = OUT_DIR / "data" / "processed" / "datatran2025_limpo.csv"
    df.to_csv(out_csv, sep=";", index=False, encoding="utf-8")

    audit_report = {
        "raw_shape": [int(n_rows_raw), int(n_cols_raw)],
        "clean_shape": [int(df.shape[0]), int(df.shape[1])],
        "raw_nulls": nulls_raw,
        "clean_nulls": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
        "duplicate_ids": dup_ids,
        "duplicate_rows_no_id": dup_rows_no_id,
        "numeric_comma_parse_nans": parse_nans,
        "consistency_checks": {
            "feridos_ne_leves_plus_graves": feridos_mismatch,
            "pessoas_ne_sum_outcomes": pessoas_mismatch,
            "br_zero_count": br_zero_count,
            "br_zero_matches_km0_nao_informado": br_zero_full_match,
            "neve_spurious_count": int((df_raw["condicao_metereologica"] == "Neve").sum()),
            "out_of_brazil_bbox": out_br_bbox,
            "alagoas_out_of_al_bbox": out_al_bbox,
        },
        "classificacao_acidente_imputed_rows": cls_na_details,
        "targets_summary": {
            "total_rows": int(len(df)),
            "total_mortos": int(df["mortos"].sum()),
            "total_feridos_graves": int(df["feridos_graves"].sum()),
            "alvo_fatal_count": int(df["alvo_fatal"].sum()),
            "alvo_fatal_pct": round(float(df["alvo_fatal"].mean() * 100), 4),
            "alvo_grave_fatal_count": int(df["alvo_grave_fatal"].sum()),
            "alvo_grave_fatal_pct": round(float(df["alvo_grave_fatal"].mean() * 100), 4),
            "train_Q1_Q3_rows": int((df["split_temporal"] == "train_Q1_Q3").sum()),
            "test_Q4_rows": int((df["split_temporal"] == "test_Q4").sum()),
        },
        "alagoas_summary": {
            "rows": int(al_mask.sum()),
            "mortos": int(df.loc[al_mask, "mortos"].sum()),
            "feridos_graves": int(df.loc[al_mask, "feridos_graves"].sum()),
            "alvo_fatal_count": int(df.loc[al_mask, "alvo_fatal"].sum()),
            "alvo_fatal_pct": round(float(df.loc[al_mask, "alvo_fatal"].mean() * 100), 4),
            "alvo_grave_fatal_count": int(df.loc[al_mask, "alvo_grave_fatal"].sum()),
            "alvo_grave_fatal_pct": round(float(df.loc[al_mask, "alvo_grave_fatal"].mean() * 100), 4),
        },
    }

    audit_json = OUT_DIR / "results" / "auditoria_qualidade.json"
    audit_json.write_text(json.dumps(audit_report, indent=2, ensure_ascii=False), encoding="utf-8")
    if Path(audit_json).resolve() != Path(SD_RES_DIR / "auditoria_qualidade.json").resolve(): shutil.copy2(audit_json, SD_RES_DIR / "auditoria_qualidade.json")
    print(json.dumps(audit_report, indent=2, ensure_ascii=False))
    return audit_report


if __name__ == "__main__":
    run_cleaning()
