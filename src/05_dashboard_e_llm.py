#!/usr/bin/env python3
"""
Módulo 05: Insights Acionáveis, Simulador ML+SHAP, Motor LLM Operacional e Dashboard Web
Projeto Final de Ciência de Dados — UFAL / IC (Semestre 2026.1)
Uso:
  python3 05_dashboard_e_llm.py --build          # Gera lookup, insights.md/json e Dashboard HTML
  python3 05_dashboard_e_llm.py --serve --port 8501  # Sobe servidor Web interativo com inferência ao vivo + LLM
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import urllib.request

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_CSV = BASE_DIR / "data" / "processed" / "datatran2025_limpo.csv"
RES_DIR = BASE_DIR / "results"
MOD_DIR = BASE_DIR / "models"
FIG_DIR = BASE_DIR / "figures"
SD_RES_DIR = RES_DIR
SD_PROJ_DIR = BASE_DIR
SD_EXTRA_DIR = RES_DIR

LLAMA_BIN = Path(os.environ.get("LLAMA_CPP_BIN", "/opt/llama.cpp/llama-cli"))
LLAMA_MODEL_DEFAULT = Path(os.environ.get("LLAMA_MODEL_PATH", "models/llama-3.2-3b-instruct-q4_k_m.gguf"))
LLAMA_MODEL_FAST = Path(os.environ.get("LLAMA_MODEL_FAST_PATH", "models/qwen2.5-coder-1.5b-q4_k_m.gguf"))

REGIAO_MAP = {
    "AC": "Norte", "AP": "Norte", "AM": "Norte", "PA": "Norte", "RO": "Norte", "RR": "Norte", "TO": "Norte",
    "AL": "Nordeste", "BA": "Nordeste", "CE": "Nordeste", "MA": "Nordeste", "PB": "Nordeste",
    "PE": "Nordeste", "PI": "Nordeste", "RN": "Nordeste", "SE": "Nordeste",
    "DF": "Centro-Oeste", "GO": "Centro-Oeste", "MT": "Centro-Oeste", "MS": "Centro-Oeste",
    "ES": "Sudeste", "MG": "Sudeste", "RJ": "Sudeste", "SP": "Sudeste",
    "PR": "Sul", "RS": "Sul", "SC": "Sul",
}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build_geo_lookup_and_options() -> dict:
    df = pd.read_csv(CLEAN_CSV, sep=";", encoding="utf-8", low_memory=False)
    df["km_bucket"] = (df["km"] // 10 * 10).astype(int)

    by_bucket = (
        df.groupby(["uf", "br", "km_bucket"])
        .agg(lat=("latitude", "median"), lon=("longitude", "median"), municipio=("municipio", lambda s: s.mode().iloc[0]))
        .reset_index()
    )
    bucket_map = {
        f"{r['uf']}|{int(r['br'])}|{int(r['km_bucket'])}": {
            "lat": round(float(r["lat"]), 5),
            "lon": round(float(r["lon"]), 5),
            "municipio": str(r["municipio"]),
        }
        for _, r in by_bucket.iterrows()
    }

    by_uf_br = (
        df.groupby(["uf", "br"])
        .agg(lat=("latitude", "median"), lon=("longitude", "median"), municipio=("municipio", lambda s: s.mode().iloc[0]))
        .reset_index()
    )
    uf_br_map = {
        f"{r['uf']}|{int(r['br'])}": {
            "lat": round(float(r["lat"]), 5),
            "lon": round(float(r["lon"]), 5),
            "municipio": str(r["municipio"]),
        }
        for _, r in by_uf_br.iterrows()
    }

    by_uf = df.groupby("uf").agg(lat=("latitude", "median"), lon=("longitude", "median")).reset_index()
    uf_map = {str(r["uf"]): {"lat": round(float(r["lat"]), 5), "lon": round(float(r["lon"]), 5)} for _, r in by_uf.iterrows()}

    brs_por_uf = {
        uf: [int(b) for b in grp["br"].value_counts().head(15).index.tolist()]
        for uf, grp in df.groupby("uf")
    }

    payload = {
        "ufs": sorted(df["uf"].unique().tolist()),
        "brs_por_uf": brs_por_uf,
        "climas": sorted(df["condicao_clima_tratada"].unique().tolist()),
        "fases_dia": ["Pleno dia", "Amanhecer", "Anoitecer", "Plena Noite"],
        "tipos_pista": ["Simples", "Dupla", "Múltipla"],
        "tipos_acidente": df["tipo_acidente"].value_counts().index.tolist(),
        "causas_acidente": df["causa_acidente"].value_counts().head(25).index.tolist(),
        "bucket_map": bucket_map,
        "uf_br_map": uf_br_map,
        "uf_map": uf_map,
    }
    out = RES_DIR / "km_geo_lookup.json"
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def fmt_pt(val: float | int, spec: str = "") -> str:
    """Formata número para padrão PT-BR (vírgula decimal e ponto de milhar para inteiros)."""
    txt = format(val, spec) if spec else str(val)
    if isinstance(val, int):
        return f"{val:,}".replace(",", ".")
    if "." in txt and "e" not in txt.lower():
        whole, frac = txt.split(".", 1)
        if whole.lstrip("-").isdigit() and len(whole.lstrip("-")) >= 4:
            whole = f"{int(whole):,}".replace(",", ".")
        return f"{whole},{frac}"
    return txt.replace(".", ",")


def build_insights(audit: dict, eda: dict, dbscan: dict, modeling: dict) -> list[dict]:
    tests = {t["hipotese"]: t for t in eda["testes_hipotese_binarios"]}
    h1a = tests["H1a"]
    h1b = tests["H1b"]
    h2a = tests["H2a"]
    h2b = tests["H2b"]
    h3a = tests["H3a"]
    h3c = tests["H3c"]
    h4a = tests["H4a"]
    h4b = tests["H4b_mecanismo_rural"]
    h_al = tests["H_AL_fatal"]
    al_comp = eda["alagoas_composicao_risco"]
    al_db = dbscan["alagoas_selecionado"]
    top_al_1 = dbscan["blackspots_alagoas"][0]
    best_a = modeling["cenario_a_grave_fatal"]["best_model"]
    met_a = modeling["cenario_a_grave_fatal"]["models"][best_a]["test_Q4_thr_calibrado"]
    best_b = modeling["cenario_b_grave_fatal"]["best_model"]
    met_b = modeling["cenario_b_grave_fatal"]["models"][best_b]["test_Q4_thr_calibrado"]
    modelos_shap_txt = f"{best_a} (Cenários A e B)" if best_a == best_b else f"{best_a}/{best_b}"

    insights = [
        {
            "id": "INSIGHT-01",
            "titulo": "Sinalização, Controle de Velocidade e Engenharias em Pista Simples (Foco Alagoas)",
            "padrao": (
                f"ocorrências em pista simples apresentaram letalidade de {fmt_pt(h1a['taxa_exposto_pct'], '.2f')}% contra "
                f"{fmt_pt(h1a['taxa_ref_pct'], '.2f')}% em pistas duplas/múltiplas (OR = {fmt_pt(h1a['odds_ratio'], '.2f')}, "
                f"p_holm = {fmt_pt(h1a['p_valor_holm'], '.2e')}), risco amplificado em curvas/declives ({fmt_pt(h1b['taxa_exposto_pct'], '.2f')}% "
                f"vs. {fmt_pt(h1b['taxa_ref_pct'], '.2f')}%, OR = {fmt_pt(h1b['odds_ratio'], '.2f')}). Em Alagoas, onde {fmt_pt(al_comp['al_pista_simples_pct'], '.1f')}% "
                f"dos acidentes ocorrem em pista simples e {fmt_pt(al_comp['al_zona_rural_pct'], '.1f')}% em área rural, a letalidade estadual "
                f"alcançou {fmt_pt(h_al['taxa_exposto_pct'], '.2f')}% contra {fmt_pt(h_al['taxa_ref_pct'], '.2f')}% no resto do país (OR = {fmt_pt(h_al['odds_ratio'], '.2f')}, p_holm = {fmt_pt(h_al['p_valor_holm'], '.2e')})."
            ),
            "interpretacao": (
                "a predominância de rodovias de pista simples sem separação física de fluxos expõe condutores a colisões frontais "
                f"(tipo com {fmt_pt(h3c['taxa_exposto_pct'], '.2f')}% de letalidade somado a atropelamentos, OR = {fmt_pt(h3c['odds_ratio'], '.2f')}) e agrava o desfecho em Alagoas."
            ),
            "acao": (
                f"priorizar instalação de tachões reflexivos, sonorizadores, radares fixos e fiscalização de ultrapassagens em pista simples "
                f"nos {al_db['n_clusters']} blackspots alagoanos identificados pelo DBSCAN — começando pelo corredor crítico #1: BR-{top_al_1['br']} km {fmt_pt(top_al_1['km_inicio'], '.1f')}–{fmt_pt(top_al_1['km_fim'], '.1f')} "
                f"({top_al_1['municipio']}, {top_al_1['ocorrencias']} ocorrências e {top_al_1['mortos']} óbitos)."
            ),
            "sustentacao": (
                f"testes Qui-quadrado com correção de Holm-Bonferroni (H1a/H1b/H3c/H_AL), clusterização DBSCAN Haversine (Silhouette = {fmt_pt(al_db['silhouette_haversine'], '.4f')}, "
                f"capturando {fmt_pt(al_db['pct_mortos_in_clusters'], '.1f')}% dos óbitos estaduais em {al_db['n_clusters']} trechos) e explicações SHAP ({modelos_shap_txt})."
            ),
            "periodo_avaliacao": "6 meses (comparativo semestral antes/depois após implantação nos blackspots)",
            "metrica_principal": "taxa de acidentes graves/fatais e taxa de colisões frontais por km nos 29 blackspots",
            "metrica_auxiliar": "velocidade média operacional medida por radares/lombadas e número de autuações por ultrapassagem proibida",
            "criterio_sucesso": "redução de pelo menos 15% nas ocorrências graves/fatais e de pelo menos 20% nos óbitos nos trechos tratados, sem migração relevante para segmentos adjacentes",
        },
        {
            "id": "INSIGHT-02",
            "titulo": "Realocação Dinâmica de Patrulhamento Noturno / Madrugada e Fins de Semana",
            "padrao": (
                f"os acidentes durante Plena Noite e Amanhecer registram letalidade de {fmt_pt(h2a['taxa_exposto_pct'], '.2f')}% contra {fmt_pt(h2a['taxa_ref_pct'], '.2f')}% "
                f"no período diurno/anoitecer (OR = {fmt_pt(h2a['odds_ratio'], '.2f')}, p_holm = {fmt_pt(h2a['p_valor_holm'], '.2e')}), enquanto os fins de semana "
                f"(sábado/domingo) elevam a mortalidade de {fmt_pt(h2b['taxa_ref_pct'], '.2f')}% para {fmt_pt(h2b['taxa_exposto_pct'], '.2f')}% (OR = {fmt_pt(h2b['odds_ratio'], '.2f')}, p_holm = {fmt_pt(h2b['p_valor_holm'], '.2e')}). "
                "O pico absoluto de letalidade ocorre na madrugada (00h–05h), apesar do menor volume absoluto de tráfego."
            ),
            "interpretacao": (
                "a combinação de fadiga, menor visibilidade, excesso de velocidade em vias menos congestionadas e consumo de álcool fora do horário comercial "
                "torna cada sinistro noturno e de fim de semana mais letal e retarda o socorro pré-hospitalar."
            ),
            "acao": (
                "redistribuir ao menos 25% das horas de patrulhamento móvel preventivo e posicionamento avançado de equipes SAMU/PRF para a janela 22h–05h "
                "e sextas-feiras à noite até domingo, guiando os postos pelo escore do modelo pré-sinistro (Cenário A) combinado ao resumo tático por LLM."
            ),
            "sustentacao": (
                f"testes Qui-quadrado/Mann-Whitney (H2a/H2b), mapa de calor horário de letalidade (Fig. 3) e desempenho prospectivo em Q4 do modelo estrutural {best_a} "
                f"(ROC-AUC = {fmt_pt(met_a['roc_auc'], '.4f')}, PR-AUC = {fmt_pt(met_a['pr_auc'], '.4f')}, Recall = {fmt_pt(met_a['recall'], '.1%')})."
            ),
            "periodo_avaliacao": "90 dias (ciclo trimestral operacional)",
            "metrica_principal": "taxa de letalidade na janela 22h–05h e aos fins de semana",
            "metrica_auxiliar": "tempo médio de resposta da viatura até o local e cobertura de testes de alcoolemia",
            "criterio_sucesso": "queda igual ou superior a 12% na proporção de sinistros fatais noturnos/FDS acompanhada de redução no tempo de atendimento sem elevar custos extras de hora-homem acima de 10%",
        },
        {
            "id": "INSIGHT-03",
            "titulo": "Protocolos Rurais, Passarelas/Travessias de Pedestres e Visibilidade sob Neblina",
            "padrao": (
                f"trechos rurais concentram {fmt_pt(h3a['taxa_exposto_pct'], '.2f')}% de letalidade frente a {fmt_pt(h3a['taxa_ref_pct'], '.2f')}% em áreas urbanas "
                f"(OR = {fmt_pt(h3a['odds_ratio'], '.2f')}, p_holm = {fmt_pt(h3a['p_valor_holm'], '.2e')}), com {fmt_pt(100.0 - dbscan['brasil_selecionado']['pct_mortos_in_clusters'], '.1f')}% "
                f"dos óbitos nacionais ocorrendo fora dos {dbscan['brasil_selecionado']['n_clusters']} clusters urbanos/metropolitanos densos (dispersão rural). "
                f"Além disso, atropelamento de pedestre + colisão frontal respondem por letalidade de {fmt_pt(h3c['taxa_exposto_pct'], '.2f')}% (OR = {fmt_pt(h3c['odds_ratio'], '.2f')}). "
                f"No Cenário B (triagem pós-chamado), {best_b} alcança ROC-AUC = {fmt_pt(met_b['roc_auc'], '.4f')} e PR-AUC = {fmt_pt(met_b['pr_auc'], '.4f')} em Q4."
            ),
            "interpretacao": (
                "enquanto o DBSCAN captura blackspots urbanos/periurbanos concentrados (ex.: BR-316 em Satuba/AL e BR-104 em Rio Largo/AL), "
                "os trechos rurais perdem rapidamente vidas em atropelamentos junto a povoados lindeiros e colisões frontais esparsas — exigindo triagem preditiva imediata."
            ),
            "acao": (
                "integrar o classificador de risco grave/fatal (Cenário B) ao despacho de emergências para acionar suporte avançado (UTI móvel/aeromédico) automaticamente quando ocorrerem "
                "chamados de atropelamento ou colisão frontal em zona rural, e implantar travessias iluminadas nos trechos rurais de Messias, Junqueiro e Santana do Ipanema em Alagoas."
            ),
            "sustentacao": (
                f"contrastes espaciais DBSCAN nacional vs estadual (H3a/H3c) e ganhos de discriminação do modelo {best_b} em Q4 "
                f"(Recall = {fmt_pt(met_b['recall'], '.1%')}, Precisão = {fmt_pt(met_b['precision'], '.1%')}) com justificativa individual via SHAP."
            ),
            "periodo_avaliacao": "6 meses após integração ao despacho e intervenções pontuais",
            "metrica_principal": "taxa de sobrevida em sinistros graves/fatais e redução de atropelamentos em travessias urbanas-rurais",
            "metrica_auxiliar": "índice de acerto da triagem pré-hospitalar (sensibilidade a casos realmente fatais/graves)",
            "criterio_sucesso": "aumento da cobertura prioritária em ocorrências reais graves/fatais para >= 75% nos acionamentos e redução >= 18% de óbitos por atropelamento nos segmentos rurais-lindeiros",
        },
        {
            "id": "INSIGHT-04",
            "titulo": "Qualidade dos Boletins PRF: Tratamento da Omissão Informativa (Clima 'Ignorado')",
            "padrao": (
                f"os 1.000 registros com condição meteorológica 'Ignorado' apresentam letalidade de {fmt_pt(h4a['taxa_exposto_pct'], '.2f')}% contra "
                f"{fmt_pt(h4a['taxa_ref_pct'], '.2f')}% quando o clima é informado (OR = {fmt_pt(h4a['odds_ratio'], '.2f')}, p_holm = {fmt_pt(h4a['p_valor_holm'], '.2e')}), "
                f"e ocorrem mais frequentemente em zona rural ({fmt_pt(h4b['taxa_exposto_pct'], '.2f')}% vs. {fmt_pt(h4b['taxa_ref_pct'], '.2f')}%, p_holm = {fmt_pt(h4b['p_valor_holm'], '.2e')}). "
                f"Também auditamos 1 registro fatal com alvo ausente (id=652519), 1 registro espúrio de 'Neve' em MG, 167 ocorrências sem BR (br=0) e {fmt_pt(audit['consistency_checks']['pessoas_ne_sum_outcomes'])} divergências de soma em pessoas."
            ),
            "interpretacao": (
                "a omissão do clima não é aleatória (rejeita-se MCAR): em atendimentos complexos/rurais de alta gravidade, o agente prioriza o socorro/perícia e marca 'Ignorado'. "
                "Excluir essas linhas em análises tradicionais introduziria viés severo de subestimação da mortalidade."
            ),
            "acao": (
                "manter 'Ignorado' como categoria analítica explícita nos modelos preditivos e implementar validação cruzada automática no sistema de boletim eletrônico da PRF "
                "(bloqueando categorias climaticamente incompatíveis por UF, exigindo coerência de classificacao_acidente quando mortos > 0 e preenchimento pós-ocorrência de clima via API meteorológica georreferenciada)."
            ),
            "sustentacao": (
                f"auditoria sistemática dos {fmt_pt(audit['raw_shape'][0])} registros brutos (auditoria_qualidade.json) e testes H4a/H4b com correção de Holm-Bonferroni."
            ),
            "periodo_avaliacao": "120 dias após atualização do formulário eletrônico/validação de boletim",
            "metrica_principal": "percentual de registros com clima 'Ignorado' ou inconsistências de soma/classificação",
            "metrica_auxiliar": "concordância entre registro humano e dado meteorológico georreferenciado",
            "criterio_sucesso": "redução de pelo menos 50% nos campos 'Ignorado' em sinistros graves/fatais e zero registros sem classificação quando houver óbito registrado",
        },
    ]

    md_lines = [
        "# Insights Acionáveis Consolidados — Projeto Final de Ciência de Dados (UFAL / IC)",
        "",
        "Estruturados segundo o padrão oficial do edital: **Padrão → Interpretação → Recomendação → Sustentação → Acompanhamento → Critério de Sucesso**.",
        "",
    ]
    for ins in insights:
        md_lines.extend([
            f"## {ins['id']}: {ins['titulo']}",
            f"- **Percebemos que** {ins['padrao']}",
            f"- **Isso sugere que** {ins['interpretacao']}",
            f"- **Por isso, recomendamos** {ins['acao']}",
            f"- **A decisão foi sustentada por** {ins['sustentacao']}",
            f"- **Após** {ins['periodo_avaliacao']}, **o sucesso da ação pode ser avaliado por** {ins['metrica_principal']} **e acompanhado por** {ins['metrica_auxiliar']}.",
            f"- **A ação será considerada bem-sucedida se** {ins['criterio_sucesso']}.",
            "",
        ])

    (RES_DIR / "insights_acionaveis.json").write_text(json.dumps(insights, indent=2, ensure_ascii=False), encoding="utf-8")
    (RES_DIR / "insights_acionaveis.md").write_text("\n".join(md_lines), encoding="utf-8")
    if Path(RES_DIR / "insights_acionaveis.json").resolve() != Path(SD_RES_DIR / "insights_acionaveis.json").resolve(): shutil.copy2(RES_DIR / "insights_acionaveis.json", SD_RES_DIR / "insights_acionaveis.json")
    if Path(RES_DIR / "insights_acionaveis.md").resolve() != Path(SD_RES_DIR / "insights_acionaveis.md").resolve(): shutil.copy2(RES_DIR / "insights_acionaveis.md", SD_RES_DIR / "insights_acionaveis.md")
    return insights


def build_feature_row(payload: dict, lookup: dict, include_post_call: bool) -> pd.DataFrame:
    uf = str(payload.get("uf", "AL"))
    br = int(payload.get("br", 316))
    km = float(payload.get("km", 260.0))
    bucket = int(km // 10 * 10)
    geo = (
        lookup["bucket_map"].get(f"{uf}|{br}|{bucket}")
        or lookup["uf_br_map"].get(f"{uf}|{br}")
        or lookup["uf_map"].get(uf, {"lat": -9.65, "lon": -36.5})
    )

    hora = int(payload.get("hora", 2))
    mes = int(payload.get("mes", 10))
    dia_num = int(payload.get("dia_semana_num", 6))  # 0=seg .. 6=dom
    tipo_pista = str(payload.get("tipo_pista", "Simples"))
    uso_solo_rural = int(payload.get("zona_rural", 1))
    clima = str(payload.get("condicao_clima_tratada", "Céu Claro"))
    fase = str(payload.get("fase_dia", "Plena Noite" if (hora >= 18 or hora <= 4) else ("Amanhecer" if hora == 5 else "Pleno dia")))

    curva = int(payload.get("tracado_curva", 1))
    declive = int(payload.get("tracado_declive", 0))
    aclive = int(payload.get("tracado_aclive", 0))
    intersec = int(payload.get("tracado_intersecao", 0))
    obras = int(payload.get("tracado_obras", 0))
    reta = 0 if curva else 1

    hora_rad = 2.0 * np.pi * hora / 24.0
    row = {
        "hora_sin": float(np.sin(hora_rad)),
        "hora_cos": float(np.cos(hora_rad)),
        "mes": mes,
        "dia_semana_num": dia_num,
        "fim_de_semana": int(dia_num in (5, 6)),
        "periodo_estendido_fds": int(dia_num in (5, 6) or (dia_num == 4 and hora >= 18)),
        "periodo_noturno": int(fase in ("Plena Noite", "Amanhecer", "Anoitecer")),
        "madrugada_ou_noite": int(fase in ("Plena Noite", "Amanhecer")),
        "km": km,
        "latitude": float(geo["lat"]),
        "longitude": float(geo["lon"]),
        "zona_rural": uso_solo_rural,
        "pista_simples": int(tipo_pista == "Simples"),
        "clima_ignorado": int(clima == "Ignorado"),
        "rodovia_nao_identificada": int(br == 0),
        "n_elementos_tracado": max(1, reta + curva + declive + aclive + intersec + obras),
        "possui_curva_ou_inclinacao": int(bool(curva or declive or aclive)),
        "tracado_reta": reta,
        "tracado_curva": curva,
        "tracado_declive": declive,
        "tracado_aclive": aclive,
        "tracado_intersecao": intersec,
        "tracado_rotatoria": 0,
        "tracado_retorno": 0,
        "tracado_obras": obras,
        "tracado_viaduto": 0,
        "tracado_ponte": 0,
        "tracado_desvio": 0,
        "tracado_tunel": 0,
        "uf": uf,
        "regiao": REGIAO_MAP.get(uf, "Nordeste"),
        "fase_dia": fase,
        "sentido_via": "Não Informado" if br == 0 else str(payload.get("sentido_via", "Crescente")),
        "condicao_clima_tratada": clima,
        "tipo_pista": tipo_pista,
        "br_str": "BR-000 (Não Id.)" if br == 0 else f"BR-{str(br).zfill(3)}",
        "municipio_estimado": geo.get("municipio", uf),
    }
    if include_post_call:
        row["veiculos"] = int(payload.get("veiculos", 2))
        row["tipo_acidente"] = str(payload.get("tipo_acidente", "Colisão frontal"))
        row["causa_acidente"] = str(payload.get("causa_acidente", "Ultrapassagem Indevida"))
    return pd.DataFrame([row])


def calibrate_prior_shift(prob_balanced: float, base_rate: float) -> float:
    """Corrige deslocamento log-odds introduzido por scale_pos_weight=(1-pi)/pi."""
    p = float(np.clip(prob_balanced, 1e-6, 1.0 - 1e-6))
    pos_weight = (1.0 - base_rate) / base_rate
    logit_cal = np.log(p / (1.0 - p)) - np.log(pos_weight)
    return float(1.0 / (1.0 + np.exp(-logit_cal)))


def predict_with_shap(bundle: dict, row_df: pd.DataFrame) -> dict:
    cols = bundle["num_cols"] + bundle["cat_cols"]
    X = bundle["preprocessor"].transform(row_df[cols]).astype(np.float32)
    prob_raw_bal = float(bundle["model"].predict_proba(X)[0, 1])
    thr_bal = float(bundle["threshold"])
    base_rate = 0.0725 if "fatal" in bundle["target_col"] and "grave" not in bundle["target_col"] else 0.2826
    prob = calibrate_prior_shift(prob_raw_bal, base_rate)
    thr = calibrate_prior_shift(thr_bal, base_rate)

    feat_names = bundle["feature_names"]
    try:
        sv = shap.TreeExplainer(bundle["model"]).shap_values(X)
        if isinstance(sv, list):
            sv = sv[1]
        elif sv.ndim == 3:
            sv = sv[:, :, 1]
        sv_vec = sv[0]
    except Exception:
        if isinstance(bundle["model"], xgb.XGBClassifier):
            sv_vec = bundle["model"].get_booster().predict(xgb.DMatrix(X, feature_names=feat_names), pred_contribs=True)[0, :-1]
        else:
            sv_vec = np.zeros(len(feat_names))

    top_idx = np.argsort(np.abs(sv_vec))[::-1][:7]
    drivers = [
        {
            "fator": feat_names[i],
            "contribuicao_shap": round(float(sv_vec[i]), 4),
            "efeito": "Aumenta Risco" if sv_vec[i] > 0 else "Reduz Risco",
        }
        for i in top_idx
        if abs(sv_vec[i]) > 1e-4
    ]
    rr = prob / base_rate
    nivel = "CRÍTICO" if rr >= 1.65 else ("ALTO" if prob >= thr else ("MODERADO" if rr >= 0.85 else "BAIXO"))
    return {
        "modelo": bundle["model_name"],
        "probabilidade": round(prob, 4),
        "risco_relativo_media": round(rr, 2),
        "threshold_operacional": round(thr, 4),
        "nivel_alerta": nivel,
        "drivers_shap": drivers,
    }


def generate_llm_briefing(context: dict, mode: str = "auto") -> dict:
    """
    Gera plano operacional tático PRF em linguagem natural via:
      1) API externa OpenAI-compatible (se LLM_API_URL e LLM_API_KEY no ambiente),
      2) llama.cpp offline (/opt/llama.cpp/llama-cli + llama-3.2-3b-instruct-q4_k_m.gguf), ou
      3) Motor analítico determinístico baseado nas evidências do modelo + SHAP.
    """
    drivers_txt = "; ".join(f"{d['fator']} ({d['contribuicao_shap']:+.3f})" for d in context.get("drivers_shap", [])[:5])
    prompt = (
        "Você é um assessor de operações rodoviárias da PRF no Brasil. "
        "Com base exclusivamente nos dados reais abaixo, redija um BRIEFING OPERACIONAL TÁTICO completo em 4 tópicos curtos "
        "(1 frase objetiva por tópico, máximo 110 palavras ao todo): 1) Diagnóstico do risco; 2) Patrulhamento/resgate imediato; "
        "3) Medida preventiva viária; 4) Meta quantitativa de monitoramento em 90 dias.\n\n"
        f"Trecho: {context.get('uf')} BR-{context.get('br')} km {context.get('km')} ({context.get('municipio', '')})\n"
        f"Contexto: Pista {context.get('tipo_pista')}, Zona {'Rural' if context.get('zona_rural') else 'Urbana'}, "
        f"{context.get('fase_dia')}, Clima {context.get('condicao_clima_tratada')}\n"
        f"Risco Grave/Fatal predito (Cenário A): {context.get('prob_gf', 0)*100:.1f}% (Alerta {context.get('nivel_alerta')})\n"
        f"Risco Fatal estimado: {context.get('prob_fatal', 0)*100:.1f}%\n"
        f"Principais fatores SHAP: {drivers_txt}"
    )

    api_url = os.environ.get("LLM_API_URL", "").strip()
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if mode in ("auto", "api") and api_url and api_key:
        try:
            body = json.dumps({
                "model": os.environ.get("LLM_MODEL_NAME", "gpt-4o-mini"),
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
                "max_tokens": 260,
            }).encode("utf-8")
            req = urllib.request.Request(
                api_url,
                data=body,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                txt = data["choices"][0]["message"]["content"].strip()
                return {"backend": "api", "prompt": prompt, "briefing": txt}
        except Exception as exc:
            if mode == "api":
                return {"backend": "api_error", "prompt": prompt, "briefing": f"Erro na API: {exc}"}

    model_path = LLAMA_MODEL_DEFAULT if LLAMA_MODEL_DEFAULT.exists() else LLAMA_MODEL_FAST
    if mode in ("auto", "local") and LLAMA_BIN.exists() and model_path.exists():
        try:
            env = os.environ.copy()
            env["LD_LIBRARY_PATH"] = str(LLAMA_BIN.parent)
            if "llama-3" in model_path.name.lower():
                chat_prompt = (
                    "<|start_header_id|>system<|end_header_id|>\n\n"
                    "Você é um analista de Ciência de Dados sintetizando métricas fornecidas pelo usuário em um boletim tático curto em português. "
                    "Nunca recuse a tarefa; trabalhe estritamente com os números e fatores SHAP informados abaixo, em 4 itens diretos."
                    "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
                    f"{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
                )
            else:
                chat_prompt = prompt
            cmd = [
                str(LLAMA_BIN),
                "-m", str(model_path),
                "-p", chat_prompt,
                "-t", "4",
                "-c", "1024",
                "-n", "300",
                "--temp", "0.3",
                "--repeat-penalty", "1.15",
                "--no-warmup",
                "-no-cnv",
            ]
            res = subprocess.run(
                cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=110
            )
            out_txt = res.stdout.strip()
            if "assistant" in out_txt:
                out_txt = out_txt.rsplit("assistant", 1)[-1].strip()
            elif "Briefing:" in out_txt:
                out_txt = out_txt.rsplit("Briefing:", 1)[-1].strip()
            if out_txt and "Lamento não poder" not in out_txt:
                return {"backend": f"llama.cpp offline ({model_path.name})", "prompt": prompt, "briefing": out_txt}
        except Exception:
            pass

    # Fallback determinístico fundamentado nos valores reais do modelo e SHAP
    p_gf = context.get("prob_gf", 0) * 100
    p_f = context.get("prob_fatal", 0) * 100
    pista = context.get("tipo_pista", "Simples")
    rural = bool(context.get("zona_rural", 1))
    fase = context.get("fase_dia", "Plena Noite")
    clima = context.get("condicao_clima_tratada", "Céu Claro")
    top_f = context.get("drivers_shap", [])
    top_desc = ", ".join(f"{d['fator']} ({d['contribuicao_shap']:+.2f})" for d in top_f[:3]) or "fatores estruturais do trecho"

    acao_patrulha = (
        "posicionar viatura em ponto visível na faixa de transição de velocidade e ativar comandos móveis de alcoolemia/ultrapassagem"
        if fase in ("Plena Noite", "Amanhecer")
        else "manter ronda dinâmica com radar móvel e inspeção de fluxo pesado"
    )
    acao_viaria = (
        "verificar sinalização horizontal de proibição de ultrapassagem, tachas refletivas e proteção lateral em pista simples"
        if pista == "Simples"
        else "reforçar iluminação de interseções/retornos e fiscalização de excesso de velocidade"
    )
    if clima == "Ignorado":
        acao_viaria += "; exigir auditoria climática automática no boletim eletrônico para este trecho rural/noturno"

    briefing = (
        f"1) Diagnóstico de Risco [{context.get('nivel_alerta')}]: O modelo estima {p_gf:.1f}% de probabilidade de vítimas graves/fatais "
        f"e {p_f:.1f}% de letalidade fatal na BR-{context.get('br')} km {context.get('km')} ({context.get('uf')} — {context.get('municipio', 'Trecho Federal')}), "
        f"impulsionado principalmente por {top_desc}.\n"
        f"2) Ação Imediata de Patrulhamento e Resgate: {acao_patrulha}; manter ambulância/SAMU em prontidão no raio operacional "
        f"dado o perfil {'rural' if rural else 'urbano'} e janela {fase}.\n"
        f"3) Medida Preventiva Viária: {acao_viaria}.\n"
        "4) Meta de Monitoramento: acompanhar semanalmente a queda de ocorrências graves/fatais nos 5 km adjacentes e revisar a alocação após 90 dias."
    )
    return {"backend": "motor-evidencias-shap (estruturado)", "prompt": prompt, "briefing": briefing}


def render_dashboard_html(
    audit: dict,
    eda: dict,
    dbscan: dict,
    modeling: dict,
    insights: list[dict],
    lookup: dict,
    sample_llm: dict,
) -> str:
    models_a = modeling["cenario_a_grave_fatal"]["models"]
    models_b = modeling["cenario_b_grave_fatal"]["models"]
    al_bs = dbscan["blackspots_alagoas"]
    br_bs = dbscan["top_20_blackspots_brasil"]
    tests = eda["testes_hipotese_binarios"]

    rows_models_html = []
    for mname in ["Regressão Logística", "Árvore de Decisão", "Random Forest", "XGBoost", "LightGBM"]:
        ma = models_a[mname]["test_Q4_thr_calibrado"]
        mb = models_b[mname]["test_Q4_thr_calibrado"]
        ca = models_a[mname]["cv5_roc_auc_mean"]
        cb = models_b[mname]["cv5_roc_auc_mean"]
        rows_models_html.append(
            f"<tr><td><b>{html.escape(mname)}</b></td>"
            f"<td>{ca:.4f}</td><td><b>{ma['roc_auc']:.4f}</b></td><td>{ma['pr_auc']:.4f}</td><td>{ma['f1']:.4f}</td>"
            f"<td>{cb:.4f}</td><td><b>{mb['roc_auc']:.4f}</b></td><td>{mb['pr_auc']:.4f}</td><td>{mb['f1']:.4f}</td></tr>"
        )

    rows_bs_al_html = []
    for idx, r in enumerate(al_bs[:15], start=1):
        rows_bs_al_html.append(
            f"<tr><td>#{idx}</td><td>BR-{r['br']}</td><td>{r['km_inicio']}–{r['km_fim']}</td>"
            f"<td>{html.escape(r['municipio'])}</td><td>{r['ocorrencias']}</td><td><b>{r['mortos']}</b></td>"
            f"<td>{r['taxa_fatal_pct']:.1f}%</td><td>{r['taxa_grave_fatal_pct']:.1f}%</td><td>{html.escape(r['tipo_pista_predom'])}</td></tr>"
        )

    rows_tests_html = []
    for t in tests:
        rows_tests_html.append(
            f"<tr><td><b>{html.escape(t['hipotese'])}</b></td><td>{html.escape(t['descricao'])}</td>"
            f"<td>{t['taxa_exposto_pct']:.2f}% vs {t['taxa_ref_pct']:.2f}%</td>"
            f"<td><b>{t['odds_ratio']:.2f}</b> [{t['or_ic95'][0]:.2f}, {t['or_ic95'][1]:.2f}]</td>"
            f"<td>{t['p_valor_holm']:.2e}</td></tr>"
        )

    insights_cards = []
    for ins in insights:
        insights_cards.append(
            f"""<div class="card insight">
              <h4>{html.escape(ins['id'])}: {html.escape(ins['titulo'])}</h4>
              <p><b>Percebemos que</b> {html.escape(ins['padrao'])}</p>
              <p><b>Isso sugere que</b> {html.escape(ins['interpretacao'])}</p>
              <p><b>Recomendamos:</b> {html.escape(ins['acao'])}</p>
              <p class="meta"><b>Meta de sucesso ({html.escape(ins['periodo_avaliacao'])}):</b> {html.escape(ins['criterio_sucesso'])}.</p>
            </div>"""
        )

    uf_options = "".join(
        f'<option value="{u}" {"selected" if u == "AL" else ""}>{u}</option>'
        for u in lookup["ufs"]
    )
    clima_options = "".join(f'<option value="{html.escape(c)}">{html.escape(c)}</option>' for c in lookup["climas"])
    tipo_options = "".join(f'<option value="{html.escape(c)}">{html.escape(c)}</option>' for c in lookup["tipos_acidente"])
    causa_options = "".join(f'<option value="{html.escape(c)}">{html.escape(c)}</option>' for c in lookup["causas_acidente"])

    t_sum = audit["targets_summary"]
    al_sum = audit["alagoas_summary"]

    map_html_path = RES_DIR / "mapa_blackspots_prf2025.html"
    map_html_raw = map_html_path.read_text(encoding="utf-8") if map_html_path.exists() else ""
    embedded_map_json = json.dumps(map_html_raw, ensure_ascii=False).replace("</", "<\\/")

    offline_map_payload = {
        "alagoas": [
            {
                "rank": idx,
                "uf": "AL",
                "br": int(r["br"]),
                "km_inicio": float(r["km_inicio"]),
                "km_fim": float(r["km_fim"]),
                "municipio": str(r["municipio"]),
                "lat": float(r["lat_centro"]),
                "lon": float(r["lon_centro"]),
                "ocorrencias": int(r["ocorrencias"]),
                "mortos": int(r["mortos"]),
                "graves_fatais": int(r["acidentes_graves_fatais"]),
                "taxa_fatal_pct": float(r["taxa_fatal_pct"]),
                "taxa_grave_fatal_pct": float(r["taxa_grave_fatal_pct"]),
                "tipo_pista": str(r["tipo_pista_predom"]),
                "causa": str(r["causa_predom"]),
            }
            for idx, r in enumerate(al_bs, start=1)
        ],
        "brasil": [
            {
                "rank": idx,
                "uf": str(r["uf"]),
                "br": int(r["br"]),
                "km_inicio": float(r["km_inicio"]),
                "km_fim": float(r["km_fim"]),
                "municipio": str(r["municipio"]),
                "lat": float(r["lat_centro"]),
                "lon": float(r["lon_centro"]),
                "ocorrencias": int(r["ocorrencias"]),
                "mortos": int(r["mortos"]),
                "graves_fatais": int(r["acidentes_graves_fatais"]),
                "taxa_fatal_pct": float(r["taxa_fatal_pct"]),
                "taxa_grave_fatal_pct": float(r["taxa_grave_fatal_pct"]),
                "tipo_pista": str(r["tipo_pista_predom"]),
                "causa": str(r["tipo_acidente_predom"]),
            }
            for idx, r in enumerate(br_bs, start=1)
        ],
    }
    offline_map_json = json.dumps(offline_map_payload, ensure_ascii=False).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Painel de Inteligência Viária PRF 2025 — UFAL / IC</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --card2:#162032; --txt:#f1f5f9; --muted:#94a3b8; --accent:#3b82f6; --danger:#ef4444; --warn:#f59e0b; --ok:#10b981; --border:#334155; }}
  * {{ box-sizing: border-box; font-family: system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; }}
  body {{ margin:0; background:var(--bg); color:var(--txt); line-height:1.5; }}
  header {{ background:linear-gradient(135deg,#183680,#0f172a); padding:18px 24px; border-bottom:2px solid var(--accent); display:flex; justify-content:space-between; flex-wrap:wrap; gap:12px; align-items:center; }}
  header h1 {{ margin:0; font-size:1.3rem; }}
  header p {{ margin:4px 0 0; color:#cbd5e1; font-size:0.88rem; }}
  .wrap {{ max-width:1280px; margin:0 auto; padding:18px; }}
  .tabs {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:16px; }}
  .tab-btn {{ background:var(--card); color:var(--txt); border:1px solid var(--border); padding:9px 15px; border-radius:8px; cursor:pointer; font-weight:600; font-size:0.9rem; }}
  .tab-btn.active {{ background:var(--accent); border-color:var(--accent); }}
  .panel {{ display:none; }}
  .panel.active {{ display:block; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; margin-bottom:16px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; border-top:3px solid var(--accent); }}
  .kpi.red {{ border-top-color:var(--danger); }}
  .kpi .lbl {{ font-size:0.8rem; color:var(--muted); text-transform:uppercase; }}
  .kpi .val {{ font-size:1.55rem; font-weight:800; margin:4px 0; }}
  .kpi .sub {{ font-size:0.8rem; color:#cbd5e1; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; margin-bottom:16px; }}
  .card h3, .card h4 {{ margin-top:0; color:#e2e8f0; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.84rem; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ background:var(--card2); color:#cbd5e1; font-weight:700; }}
  .grid2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:16px; }}
  label {{ display:block; font-size:0.82rem; color:#cbd5e1; margin-top:9px; margin-bottom:3px; font-weight:600; }}
  select, input {{ width:100%; padding:8px 10px; border-radius:6px; border:1px solid var(--border); background:#0f172a; color:var(--txt); font-size:0.9rem; }}
  .btn {{ background:var(--accent); color:#fff; border:none; padding:10px 16px; border-radius:8px; cursor:pointer; font-weight:700; font-size:0.92rem; margin-top:14px; }}
  .btn.green {{ background:var(--ok); }}
  .badge {{ display:inline-block; padding:4px 10px; border-radius:999px; font-weight:800; font-size:0.84rem; }}
  .CRÍTICO {{ background:#7f1d1d; color:#fecaca; }}
  .ALTO {{ background:#9a3412; color:#fed7aa; }}
  .MODERADO {{ background:#78350f; color:#fde68a; }}
  .BAIXO {{ background:#064e3b; color:#a7f3d0; }}
  .shap-row {{ display:flex; align-items:center; gap:8px; margin:6px 0; font-size:0.83rem; }}
  .shap-bar-wrap {{ flex:1; background:#0f172a; height:10px; border-radius:5px; overflow:hidden; }}
  .shap-bar-pos {{ background:var(--danger); height:100%; }}
  .shap-bar-neg {{ background:var(--accent); height:100%; }}
  pre {{ white-space:pre-wrap; background:#0b1220; border:1px solid var(--border); padding:12px; border-radius:8px; font-size:0.88rem; color:#e2e8f0; }}
  .insight {{ border-left:4px solid var(--ok); }}
  .insight .meta {{ color:#93c5fd; font-size:0.84rem; }}
  iframe {{ width:100%; height:520px; border:1px solid var(--border); border-radius:10px; background:#0b1220; }}
  .map-toolbar {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:10px; }}
  .btn-sm {{ background:var(--card2); color:var(--txt); border:1px solid var(--border); padding:7px 12px; border-radius:7px; cursor:pointer; font-weight:600; font-size:0.82rem; }}
  .btn-sm.active {{ background:var(--accent); border-color:var(--accent); color:#fff; }}
  .map-status {{ font-size:0.82rem; color:#cbd5e1; background:#0b1220; border:1px solid var(--border); padding:8px 12px; border-radius:8px; margin-bottom:10px; }}
  .map-status.warn {{ border-color:var(--warn); color:#fde68a; }}
  .svg-box {{ background:#0b1220; border:1px solid var(--border); border-radius:10px; padding:12px; }}
  .svg-detail {{ margin-top:10px; background:var(--card2); border:1px solid var(--border); border-radius:8px; padding:10px 14px; font-size:0.85rem; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>PRF Brasil 2025 — Monitoramento Preditivo de Letalidade &amp; Blackspots</h1>
    <p>UFAL / Instituto de Computação (2026.1) &bull; Robert Rodrigo Oliveira Costa</p>
  </div>
  <div id="mode-pill" class="badge BAIXO">Modo Offline / Verificando Servidor</div>
</header>

<div class="wrap">
  <div class="tabs">
    <button class="tab-btn active" onclick="openTab('visao', this)">1. Visão Geral &amp; Hipóteses</button>
    <button class="tab-btn" onclick="openTab('modelos', this)">2. Comparação de Modelos &amp; SHAP</button>
    <button class="tab-btn" onclick="openTab('mapa', this)">3. Mapa &amp; Blackspots DBSCAN</button>
    <button class="tab-btn" onclick="openTab('simulador', this)">4. Simulador de Risco + LLM Tático</button>
    <button class="tab-btn" onclick="openTab('insights', this)">5. Insights Acionáveis</button>
  </div>

  <div id="visao" class="panel active">
    <div class="kpis">
      <div class="kpi"><div class="lbl">Ocorrências Auditadas (2025)</div><div class="val">{t_sum['total_rows']:,}</div><div class="sub">{t_sum['total_mortos']:,} óbitos e {t_sum['total_feridos_graves']:,} feridos graves</div></div>
      <div class="kpi red"><div class="lbl">Alagoas — Taxa Fatal</div><div class="val">{al_sum['alvo_fatal_pct']:.2f}%</div><div class="sub">Quase 2x a média nacional ({t_sum['alvo_fatal_pct']:.2f}%) &bull; {al_sum['mortos']} óbitos</div></div>
      <div class="kpi red"><div class="lbl">Alagoas — Grave ou Fatal</div><div class="val">{al_sum['alvo_grave_fatal_pct']:.2f}%</div><div class="sub">{al_sum['alvo_grave_fatal_count']} de {al_sum['rows']} ocorrências (Brasil: {t_sum['alvo_grave_fatal_pct']:.2f}%)</div></div>
      <div class="kpi"><div class="lbl">Blackspots AL (DBSCAN)</div><div class="val">{dbscan['alagoas_selecionado']['n_clusters']} trechos</div><div class="sub">Concentram {dbscan['alagoas_selecionado']['pct_mortos_in_clusters']:.1f}% dos óbitos estaduais</div></div>
    </div>

    <div class="card">
      <h3>Validação Estatística das Hipóteses (Holm-Bonferroni &alpha; = 0,05)</h3>
      <div style="overflow-x:auto">
      <table>
        <thead><tr><th>Hipótese</th><th>Contraste Testado</th><th>Taxas Comparadas</th><th>Odds Ratio [IC 95%]</th><th>p-valor (Holm)</th></tr></thead>
        <tbody>{''.join(rows_tests_html)}</tbody>
      </table>
      </div>
    </div>
  </div>

  <div id="modelos" class="panel">
    <div class="card">
      <h3>Desempenho Comparativo — Alvo: Acidente Grave ou Fatal (28,25%)</h3>
      <p style="color:var(--muted);font-size:0.86rem">Protocolo rigoroso sem vazamento: 5-Fold CV em Jan–Set (Q1–Q3) + Teste Cego Prospectivo em Out–Dez (Q4, n={t_sum['test_Q4_rows']:,}).</p>
      <div style="overflow-x:auto">
      <table>
        <thead>
          <tr><th>Modelo</th><th>CV5 ROC (Cen. A)</th><th>Q4 ROC (Cen. A)</th><th>Q4 PR-AUC (Cen. A)</th><th>F1 (Cen. A)</th>
          <th>CV5 ROC (Cen. B)</th><th>Q4 ROC (Cen. B)</th><th>Q4 PR-AUC (Cen. B)</th><th>F1 (Cen. B)</th></tr>
        </thead>
        <tbody>{''.join(rows_models_html)}</tbody>
      </table>
      </div>
    </div>
  </div>

  <div id="mapa" class="panel">
    <div class="card">
      <h3>Mapa Geoestatístico Interativo (Folium + DBSCAN Haversine 1,5 km)</h3>
      <p style="color:var(--muted);font-size:0.85rem">Visualize os Top 60 <i>blackspots</i> nacionais e todos os 29 <i>blackspots</i> e ocorrências fatais de Alagoas em 2025.</p>
      <div class="map-toolbar">
        <button type="button" id="btn-map-folium" class="btn-sm active" onclick="switchMapMode('folium')">Mapa Folium (Online / Interativo)</button>
        <button type="button" id="btn-map-svg" class="btn-sm" onclick="switchMapMode('svg')">Mapa Vetorial Offline (Alagoas / Brasil)</button>
        <button type="button" class="btn-sm" onclick="reloadFoliumMap()">Recarregar Mapa</button>
        <button type="button" class="btn-sm" onclick="openMapFullscreen()">Abrir em Tela Cheia</button>
      </div>
      <div id="map-status" class="map-status">Abra esta aba para inicializar o mapa interativo.</div>
      <iframe id="mapa-iframe" title="Mapa Blackspots PRF 2025"></iframe>
      <div id="mapa-svg-wrap" class="svg-box" style="display:none">
        <div class="map-toolbar" style="justify-content:space-between;margin-bottom:8px">
          <div style="display:flex;gap:8px;flex-wrap:wrap">
            <button type="button" id="btn-scope-al" class="btn-sm active" onclick="setSvgScope('alagoas')">Alagoas (29 Blackspots)</button>
            <button type="button" id="btn-scope-br" class="btn-sm" onclick="setSvgScope('brasil')">Brasil (Top 20 Blackspots)</button>
          </div>
          <span style="font-size:0.78rem;color:var(--muted)">Toque ou clique em qualquer círculo para ver os detalhes do trecho</span>
        </div>
        <svg id="mapa-svg" viewBox="0 0 820 400" style="width:100%;height:auto;max-height:430px;display:block;background:#08101f;border-radius:8px"></svg>
        <div id="svg-detail" class="svg-detail">Selecione um ponto no mapa vetorial acima para inspecionar o blackspot.</div>
      </div>
    </div>
    <div class="card">
      <h3>Top 15 Trechos Críticos em Alagoas (DBSCAN eps=1,5 km, min_samples=5)</h3>
      <div style="overflow-x:auto">
      <table>
        <thead><tr><th>Rank</th><th>Rodovia</th><th>Trecho (km)</th><th>Município</th><th>Ocorr.</th><th>Óbitos</th><th>Fatal %</th><th>Grave/Fatal %</th><th>Pista</th></tr></thead>
        <tbody>{''.join(rows_bs_al_html)}</tbody>
      </table>
      </div>
    </div>
  </div>

  <div id="simulador" class="panel">
    <div class="grid2">
      <div class="card">
        <h3>Parâmetros do Trecho &amp; Contexto (Simulador ML)</h3>
        <label>Unidade da Federação (UF)</label><select id="uf">{uf_options}</select>
        <div class="grid2">
          <div><label>BR (Rodovia)</label><input id="br" type="number" value="316"></div>
          <div><label>km</label><input id="km" type="number" value="260" step="0.5"></div>
        </div>
        <div class="grid2">
          <div><label>Tipo de Pista</label><select id="tipo_pista"><option>Simples</option><option>Dupla</option><option>Múltipla</option></select></div>
          <div><label>Zona</label><select id="zona_rural"><option value="1">Rural (uso_solo = Não)</option><option value="0">Urbana (uso_solo = Sim)</option></select></div>
        </div>
        <div class="grid2">
          <div><label>Hora (0–23)</label><input id="hora" type="number" min="0" max="23" value="2"></div>
          <div><label>Dia da Semana</label><select id="dia_semana_num"><option value="0">Segunda</option><option value="4">Sexta</option><option value="5">Sábado</option><option value="6" selected>Domingo</option></select></div>
        </div>
        <div class="grid2">
          <div><label>Fase do Dia</label><select id="fase_dia"><option>Plena Noite</option><option>Amanhecer</option><option>Pleno dia</option><option>Anoitecer</option></select></div>
          <div><label>Condição Meteorológica</label><select id="condicao_clima_tratada">{clima_options}</select></div>
        </div>
        <div class="grid2">
          <div><label>Possui Curva?</label><select id="tracado_curva"><option value="1">Sim</option><option value="0">Não</option></select></div>
          <div><label>Aclive/Declive?</label><select id="tracado_declive"><option value="1">Sim</option><option value="0" selected>Não</option></select></div>
        </div>
        <label>Modo Triagem Pós-Chamado (Cenário B): Tipo de Acidente</label>
        <select id="tipo_acidente">{tipo_options}</select>
        <label>Causa Aparente (Cenário B)</label>
        <select id="causa_acidente">{causa_options}</select>
        <div style="display:flex;gap:10px;flex-wrap:wrap">
          <button class="btn" onclick="simularRisco()">Calcular Risco (ML + SHAP)</button>
          <button class="btn green" onclick="gerarResumoLLM()">Gerar Plano Tático (LLM)</button>
        </div>
      </div>

      <div>
        <div class="card" id="resultado-card">
          <h3>Previsão de Severidade e Explicação SHAP</h3>
          <div id="sim-output"><p style="color:var(--muted)">Clique em <b>Calcular Risco (ML + SHAP)</b> para avaliar o trecho pelos modelos treinados.</p></div>
        </div>
        <div class="card">
          <h3>Resumo Operacional Tático por LLM</h3>
          <div id="llm-meta" style="font-size:0.8rem;color:var(--muted);margin-bottom:6px">Backend de referência: {html.escape(sample_llm['backend'])}</div>
          <pre id="llm-output">{html.escape(sample_llm['briefing'])}</pre>
        </div>
      </div>
    </div>
  </div>

  <div id="insights" class="panel">
    {''.join(insights_cards)}
  </div>
</div>

<script id="mapa-folium-json" type="application/json">{embedded_map_json}</script>
<script id="blackspots-offline-json" type="application/json">{offline_map_json}</script>
<script>
const SERVER_API = window.location.protocol.startsWith('http');
if (SERVER_API) {{
  const pill = document.getElementById('mode-pill');
  pill.textContent = 'Servidor ML + SHAP + LLM Ativo';
  pill.className = 'badge BAIXO';
}} else {{
  const pill = document.getElementById('mode-pill');
  pill.textContent = 'HTML Portátil (Sem Servidor Python)';
  pill.className = 'badge MODERADO';
}}

let mapMode = 'folium';
let mapInitialized = false;
let foliumReady = false;
let foliumTimer = null;
let svgScope = 'alagoas';
let offlineMapData = null;

function getEmbeddedMapHtml() {{
  try {{
    const el = document.getElementById('mapa-folium-json');
    return el ? JSON.parse(el.textContent) : '';
  }} catch (e) {{
    return '';
  }}
}}

function getOfflineMapData() {{
  if (!offlineMapData) {{
    try {{
      const el = document.getElementById('blackspots-offline-json');
      offlineMapData = el ? JSON.parse(el.textContent) : {{ alagoas: [], brasil: [] }};
    }} catch (e) {{
      offlineMapData = {{ alagoas: [], brasil: [] }};
    }}
  }}
  return offlineMapData;
}}

function setMapStatus(msg, isWarn) {{
  const st = document.getElementById('map-status');
  if (!st) return;
  st.textContent = msg;
  st.className = isWarn ? 'map-status warn' : 'map-status';
}}

function sendInvalidate() {{
  const iframe = document.getElementById('mapa-iframe');
  if (!iframe || !iframe.contentWindow) return;
  [80, 320].forEach(ms => {{
    setTimeout(() => {{
      try {{ iframe.contentWindow.postMessage({{ type: 'invalidate-map' }}, '*'); }} catch (e) {{}}
    }}, ms);
  }});
}}

function loadFoliumIntoIframe(forceReload) {{
  const iframe = document.getElementById('mapa-iframe');
  if (!iframe) return;
  if (mapInitialized && !forceReload) {{
    sendInvalidate();
    return;
  }}
  mapInitialized = true;
  foliumReady = false;
  if (foliumTimer) clearTimeout(foliumTimer);
  setMapStatus('Carregando mapa interativo Folium...', false);

  if (SERVER_API) {{
    iframe.removeAttribute('srcdoc');
    iframe.src = '/mapa_blackspots_prf2025.html?v=' + Date.now();
  }} else {{
    const rawHtml = getEmbeddedMapHtml();
    if (rawHtml) {{
      iframe.removeAttribute('src');
      iframe.srcdoc = rawHtml;
    }} else {{
      iframe.src = 'mapa_blackspots_prf2025.html';
    }}
  }}

  foliumTimer = setTimeout(() => {{
    if (!foliumReady && mapMode === 'folium') {{
      setMapStatus('Sem resposta dos tiles/CDNs do Folium (modo offline ou bloqueio de rede). Alternado para o Mapa Vetorial Offline (SVG).', true);
      switchMapMode('svg', true);
    }}
  }}, 5000);
}}

function switchMapMode(mode, keepStatus) {{
  mapMode = mode;
  const iframe = document.getElementById('mapa-iframe');
  const svgWrap = document.getElementById('mapa-svg-wrap');
  const btnFolium = document.getElementById('btn-map-folium');
  const btnSvg = document.getElementById('btn-map-svg');
  if (mode === 'folium') {{
    iframe.style.display = 'block';
    svgWrap.style.display = 'none';
    btnFolium.classList.add('active');
    btnSvg.classList.remove('active');
    loadFoliumIntoIframe(false);
    sendInvalidate();
  }} else {{
    iframe.style.display = 'none';
    svgWrap.style.display = 'block';
    btnFolium.classList.remove('active');
    btnSvg.classList.add('active');
    if (!keepStatus) {{
      setMapStatus('Exibindo Mapa Vetorial Interativo Offline (100% independente de internet e CDNs).', false);
    }}
    renderOfflineSvgMap();
  }}
}}

function reloadFoliumMap() {{
  mapMode = 'folium';
  document.getElementById('mapa-iframe').style.display = 'block';
  document.getElementById('mapa-svg-wrap').style.display = 'none';
  document.getElementById('btn-map-folium').classList.add('active');
  document.getElementById('btn-map-svg').classList.remove('active');
  loadFoliumIntoIframe(true);
}}

function openMapFullscreen() {{
  if (SERVER_API) {{
    window.open('/mapa_blackspots_prf2025.html', '_blank');
    return;
  }}
  const rawHtml = getEmbeddedMapHtml();
  if (rawHtml) {{
    const blob = new Blob([rawHtml], {{ type: 'text/html;charset=utf-8' }});
    const url = URL.createObjectURL(blob);
    window.open(url, '_blank');
  }} else {{
    window.open('mapa_blackspots_prf2025.html', '_blank');
  }}
}}

function setSvgScope(scope) {{
  svgScope = scope;
  document.getElementById('btn-scope-al').classList.toggle('active', scope === 'alagoas');
  document.getElementById('btn-scope-br').classList.toggle('active', scope === 'brasil');
  renderOfflineSvgMap();
}}

function showSvgDetail(item) {{
  const box = document.getElementById('svg-detail');
  if (!box || !item) return;
  box.innerHTML = `<b>#${{item.rank}} — ${{item.uf}} / BR-${{item.br}}</b> (km ${{item.km_inicio}}–${{item.km_fim}}) &bull; <b>${{item.municipio}}</b><br>
    Ocorrências: <b>${{item.ocorrencias}}</b> | Óbitos: <b>${{item.mortos}}</b> | Graves/Fatais: <b>${{item.graves_fatais}}</b><br>
    Letalidade Fatal: <b>${{item.taxa_fatal_pct}}%</b> | Grave/Fatal: <b>${{item.taxa_grave_fatal_pct}}%</b> | Pista: <b>${{item.tipo_pista}}</b><br>
    <span style="color:#cbd5e1">Predomínio: ${{item.causa}}</span>`;
}}

function renderOfflineSvgMap() {{
  const svg = document.getElementById('mapa-svg');
  if (!svg) return;
  const data = getOfflineMapData();
  const items = (data[svgScope] || []).slice();
  if (!items.length) {{
    svg.innerHTML = '<text x="410" y="200" fill="#94a3b8" text-anchor="middle">Sem dados de blackspots para exibir.</text>';
    return;
  }}
  const lons = items.map(d => d.lon);
  const lats = items.map(d => d.lat);
  const minLon = Math.min(...lons), maxLon = Math.max(...lons);
  const minLat = Math.min(...lats), maxLat = Math.max(...lats);
  const padLon = Math.max(0.25, (maxLon - minLon) * 0.14);
  const padLat = Math.max(0.18, (maxLat - minLat) * 0.18);
  const x0 = minLon - padLon, x1 = maxLon + padLon;
  const y0 = minLat - padLat, y1 = maxLat + padLat;
  const W = 820, H = 400, ML = 56, MR = 24, MT = 28, MB = 36;
  const px = lon => ML + ((lon - x0) / (x1 - x0)) * (W - ML - MR);
  const py = lat => H - MB - ((lat - y0) / (y1 - y0)) * (H - MT - MB);

  let out = '';
  for (let i = 0; i <= 4; i++) {{
    const gx = ML + (i / 4) * (W - ML - MR);
    const gy = MT + (i / 4) * (H - MT - MB);
    const lonVal = (x0 + (i / 4) * (x1 - x0)).toFixed(1);
    const latVal = (y1 - (i / 4) * (y1 - y0)).toFixed(1);
    out += `<line x1="${{gx}}" y1="${{MT}}" x2="${{gx}}" y2="${{H - MB}}" stroke="#1e293b" stroke-width="1"/>`;
    out += `<line x1="${{ML}}" y1="${{gy}}" x2="${{W - MR}}" y2="${{gy}}" stroke="#1e293b" stroke-width="1"/>`;
    out += `<text x="${{gx}}" y="${{H - 12}}" fill="#64748b" font-size="11" text-anchor="middle">${{lonVal}}°</text>`;
    out += `<text x="${{ML - 8}}" y="${{gy + 4}}" fill="#64748b" font-size="11" text-anchor="end">${{latVal}}°</text>`;
  }}
  const titleTxt = svgScope === 'alagoas'
    ? 'Alagoas: 29 Blackspots DBSCAN (eps = 1,5 km, min = 5) — 51,0% dos óbitos'
    : 'Brasil: Top 20 Blackspots DBSCAN (eps = 1,5 km, min = 20)';
  out += `<text x="${{ML}}" y="18" fill="#e2e8f0" font-size="12.5" font-weight="700">${{titleTxt}}</text>`;

  const maxOcc = Math.max(...items.map(d => d.ocorrencias), 1);
  items.slice().reverse().forEach(d => {{
    const cx = px(d.lon), cy = py(d.lat);
    const r = 6 + Math.sqrt(d.ocorrencias / maxOcc) * 18;
    const fill = d.mortos >= 5 || d.taxa_fatal_pct >= 12 ? '#ef4444' : (d.mortos >= 2 ? '#f59e0b' : '#3b82f6');
    out += `<circle cx="${{cx.toFixed(1)}}" cy="${{cy.toFixed(1)}}" r="${{r.toFixed(1)}}" fill="${{fill}}" fill-opacity="0.72" stroke="#f8fafc" stroke-width="1.3" style="cursor:pointer" data-rank="${{d.rank}}"><title>#${{d.rank}} ${{d.uf}} BR-${{d.br}} (${{d.municipio}}): ${{d.ocorrencias}} ocorr., ${{d.mortos}} mortos</title></circle>`;
    if (d.rank <= 8) {{
      out += `<text x="${{(cx + r + 3).toFixed(1)}}" y="${{(cy + 4).toFixed(1)}}" fill="#f1f5f9" font-size="10.5" font-weight="700" style="pointer-events:none">#${{d.rank}} BR-${{d.br}}</text>`;
    }}
  }});
  svg.innerHTML = out;
  svg.querySelectorAll('circle[data-rank]').forEach(el => {{
    el.addEventListener('click', () => {{
      const rk = Number(el.getAttribute('data-rank'));
      const found = items.find(x => x.rank === rk);
      if (found) showSvgDetail(found);
    }});
  }});
  showSvgDetail(items[0]);
}}

window.addEventListener('message', ev => {{
  if (!ev.data) return;
  if (ev.data.type === 'folium-ready') {{
    foliumReady = true;
    if (foliumTimer) clearTimeout(foliumTimer);
    setMapStatus('Mapa Folium interativo carregado. Use os controles no canto superior direito do mapa para alternar entre Esri Rodovias, Cinza Claro, Satélite e OpenTopoMap (sem chave de API).', false);
  }} else if (ev.data.type === 'folium-offline') {{
    foliumReady = false;
    if (foliumTimer) clearTimeout(foliumTimer);
    setMapStatus('Biblioteca Leaflet/CDNs indisponíveis neste dispositivo ou sem internet. Exibindo Mapa Vetorial Offline (SVG).', true);
    switchMapMode('svg', true);
  }}
}});

window.addEventListener('resize', () => {{
  const mapaPanel = document.getElementById('mapa');
  if (mapaPanel && mapaPanel.classList.contains('active') && mapMode === 'folium') {{
    sendInvalidate();
  }}
}});

function openTab(id, btn) {{
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
  if (id === 'mapa') {{
    requestAnimationFrame(() => {{
      if (mapMode === 'folium') {{
        loadFoliumIntoIframe(false);
        sendInvalidate();
      }} else {{
        renderOfflineSvgMap();
      }}
    }});
  }}
}}

function collectForm() {{
  return {{
    uf: document.getElementById('uf').value,
    br: Number(document.getElementById('br').value),
    km: Number(document.getElementById('km').value),
    tipo_pista: document.getElementById('tipo_pista').value,
    zona_rural: Number(document.getElementById('zona_rural').value),
    hora: Number(document.getElementById('hora').value),
    dia_semana_num: Number(document.getElementById('dia_semana_num').value),
    fase_dia: document.getElementById('fase_dia').value,
    condicao_clima_tratada: document.getElementById('condicao_clima_tratada').value,
    tracado_curva: Number(document.getElementById('tracado_curva').value),
    tracado_declive: Number(document.getElementById('tracado_declive').value),
    tipo_acidente: document.getElementById('tipo_acidente').value,
    causa_acidente: document.getElementById('causa_acidente').value,
    veiculos: 2
  }};
}}

let lastSim = null;

function fallbackEstimate(f) {{
  // Estimativa transparente pelos Odds Ratios auditados caso aberto via file://
  let logOdds = -1.2;
  if (f.tipo_pista === 'Simples') logOdds += 0.49;
  if (f.zona_rural === 1) logOdds += 0.17;
  if (f.fase_dia === 'Plena Noite' || f.fase_dia === 'Amanhecer') logOdds += 0.42;
  if (f.dia_semana_num >= 5) logOdds += 0.16;
  if (f.uf === 'AL') logOdds += 0.55;
  if (f.tracado_curva === 1) logOdds += 0.25;
  const p = 1 / (1 + Math.exp(-logOdds));
  return {{
    modo: 'heuristica-file://',
    municipio: 'Estimativa Offline',
    cenario_a: {{ modelo: 'Log-Odds Empírico Offline', probabilidade: p, nivel_alerta: p > 0.5 ? 'CRÍTICO' : (p > 0.35 ? 'ALTO' : 'MODERADO'), drivers_shap: [] }},
    cenario_b: {{ modelo: 'Requer servidor --serve', probabilidade: p, nivel_alerta: 'MODERADO', drivers_shap: [] }},
    cenario_a_fatal: {{ probabilidade: Math.min(0.45, p * 0.38) }}
  }};
}}

async function simularRisco() {{
  const payload = collectForm();
  let data;
  if (SERVER_API) {{
    const res = await fetch('/api/simular', {{ method:'POST', headers:{{'Content-Type':'application/json'}}, body:JSON.stringify(payload) }});
    data = await res.json();
  }} else {{
    data = fallbackEstimate(payload);
  }}
  lastSim = {{ ...payload, ...data }};
  const a = data.cenario_a;
  const b = data.cenario_b;
  const f = data.cenario_a_fatal;
  const bars = (a.drivers_shap || []).map(d => {{
    const w = Math.min(100, Math.abs(d.contribuicao_shap) * 140);
    const cls = d.contribuicao_shap > 0 ? 'shap-bar-pos' : 'shap-bar-neg';
    return `<div class="shap-row"><span style="width:190px;overflow:hidden;text-overflow:ellipsis">${{d.fator}}</span>
      <div class="shap-bar-wrap"><div class="${{cls}}" style="width:${{w}}%"></div></div>
      <span style="width:62px;text-align:right">${{d.contribuicao_shap >= 0 ? '+' : ''}}${{d.contribuicao_shap.toFixed(3)}}</span></div>`;
  }}).join('');
  document.getElementById('sim-output').innerHTML = `
    <p><b>Local estimado:</b> ${{data.municipio}} (${{payload.uf}} &bull; BR-${{payload.br}} km ${{payload.km}})</p>
    <p><b>Cenário A (Pré-Sinistro — ${{a.modelo}}):</b> <span class="badge ${{a.nivel_alerta}}">${{(a.probabilidade*100).toFixed(1)}}% (${{a.nivel_alerta}})</span> &bull; <small>${{a.risco_relativo_media || 1}}x média BR</small></p>
    <p><b>Cenário B (Triagem c/ Tipologia — ${{b.modelo}}):</b> <b>${{(b.probabilidade*100).toFixed(1)}}%</b> (${{b.nivel_alerta}})</p>
    <p><b>Probabilidade Calibrada de Letalidade Fatal (Cenário A):</b> <b>${{(f.probabilidade*100).toFixed(1)}}%</b> &bull; <small>${{f.risco_relativo_media || 1}}x média BR</small></p>
    <h4 style="margin-top:12px">Principais Fatores SHAP (Cenário A)</h4>${{bars || '<p style="color:var(--muted)">Inicie com --serve para TreeSHAP exato.</p>'}}
  `;
}}

async function gerarResumoLLM() {{
  if (!lastSim) await simularRisco();
  if (!SERVER_API) {{
    document.getElementById('llm-output').textContent = 'Para acionar inferência ao vivo da LLM local (llama.cpp) ou API, execute: python3 src/05_dashboard_e_llm.py --serve --port 8501';
    return;
  }}
  document.getElementById('llm-output').textContent = 'Consultando motor operacional LLM...';
  const body = {{
    ...collectForm(),
    municipio: lastSim.municipio,
    prob_gf: lastSim.cenario_a.probabilidade,
    prob_fatal: lastSim.cenario_a_fatal.probabilidade,
    nivel_alerta: lastSim.cenario_a.nivel_alerta,
    drivers_shap: lastSim.cenario_a.drivers_shap
  }};
  const res = await fetch('/api/resumo_llm', {{ method:'POST', headers:{{'Content-Type':'application/json'}}, body:JSON.stringify(body) }});
  const out = await res.json();
  document.getElementById('llm-meta').textContent = 'Backend utilizado: ' + out.backend;
  document.getElementById('llm-output').textContent = out.briefing;
}}
</script>
</body>
</html>
"""


def build_all(use_local_llm_sample: bool = True, reuse_llm_sample: bool = False) -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    SD_RES_DIR.mkdir(parents=True, exist_ok=True)

    audit = load_json(RES_DIR / "auditoria_qualidade.json")
    eda = load_json(RES_DIR / "eda_e_inferencia.json")
    dbscan = load_json(RES_DIR / "dbscan_blackspots.json")
    modeling = load_json(RES_DIR / "modelagem_e_shap.json")

    lookup = build_geo_lookup_and_options()
    insights = build_insights(audit, eda, dbscan, modeling)

    bundle_a = joblib.load(MOD_DIR / "modelo_cenario_a_alvo_grave_fatal.joblib")
    bundle_fa = joblib.load(MOD_DIR / "modelo_cenario_a_fatal_alvo_fatal.joblib")

    sample_input = {
        "uf": "AL", "br": 316, "km": 260.0, "tipo_pista": "Simples", "zona_rural": 1,
        "hora": 2, "dia_semana_num": 6, "fase_dia": "Plena Noite",
        "condicao_clima_tratada": "Céu Claro", "tracado_curva": 1, "tracado_declive": 0,
    }
    row_a = build_feature_row(sample_input, lookup, include_post_call=False)
    pred_a = predict_with_shap(bundle_a, row_a)
    pred_fa = predict_with_shap(bundle_fa, row_a)

    llm_ctx = {
        **sample_input,
        "municipio": str(row_a["municipio_estimado"].iloc[0]),
        "prob_gf": pred_a["probabilidade"],
        "prob_fatal": pred_fa["probabilidade"],
        "nivel_alerta": pred_a["nivel_alerta"],
        "drivers_shap": pred_a["drivers_shap"],
    }
    sample_json_path = RES_DIR / "exemplo_briefing_llm_alagoas.json"
    if reuse_llm_sample and sample_json_path.exists():
        sample_llm = load_json(sample_json_path)["resposta_llm"]
    else:
        sample_llm = generate_llm_briefing(llm_ctx, mode="auto" if use_local_llm_sample else "structured")
        sample_json_path.write_text(
            json.dumps({"simulacao": llm_ctx, "resposta_llm": sample_llm}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    dash_html = render_dashboard_html(audit, eda, dbscan, modeling, insights, lookup, sample_llm)
    out_dash = RES_DIR / "Dashboard_Executivo_PRF2025.html"
    out_dash.write_text(dash_html, encoding="utf-8")
    if Path(out_dash).resolve() != Path(SD_RES_DIR / "Dashboard_Executivo_PRF2025.html").resolve(): shutil.copy2(out_dash, SD_RES_DIR / "Dashboard_Executivo_PRF2025.html")
    if SD_EXTRA_DIR.exists():
        if Path(out_dash).resolve() != Path(SD_EXTRA_DIR / "Dashboard_Executivo_PRF2025.html").resolve(): shutil.copy2(out_dash, SD_EXTRA_DIR / "Dashboard_Executivo_PRF2025.html")
        if Path(RES_DIR / "insights_acionaveis.json").resolve() != Path(SD_EXTRA_DIR / "insights_acionaveis.json").resolve(): shutil.copy2(RES_DIR / "insights_acionaveis.json", SD_EXTRA_DIR / "insights_acionaveis.json")
        if Path(RES_DIR / "insights_acionaveis.md").resolve() != Path(SD_EXTRA_DIR / "insights_acionaveis.md").resolve(): shutil.copy2(RES_DIR / "insights_acionaveis.md", SD_EXTRA_DIR / "insights_acionaveis.md")
    print("Dashboard e Insights gerados com sucesso:", out_dash)
    print("Backend LLM da amostra:", sample_llm["backend"])


def serve(port: int) -> None:
    lookup = load_json(RES_DIR / "km_geo_lookup.json")
    bundle_a = joblib.load(MOD_DIR / "modelo_cenario_a_alvo_grave_fatal.joblib")
    bundle_b = joblib.load(MOD_DIR / "modelo_cenario_b_alvo_grave_fatal.joblib")
    bundle_fa = joblib.load(MOD_DIR / "modelo_cenario_a_fatal_alvo_fatal.joblib")

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, obj: dict, status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            target = self.path.split("?")[0]
            if target in ("/", "/index.html", "/Dashboard_Executivo_PRF2025.html"):
                raw = (RES_DIR / "Dashboard_Executivo_PRF2025.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif target == "/mapa_blackspots_prf2025.html":
                raw = (RES_DIR / "mapa_blackspots_prf2025.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            if self.path == "/api/simular":
                row_a = build_feature_row(payload, lookup, include_post_call=False)
                row_b = build_feature_row(payload, lookup, include_post_call=True)
                self._send_json({
                    "municipio": str(row_a["municipio_estimado"].iloc[0]),
                    "cenario_a": predict_with_shap(bundle_a, row_a),
                    "cenario_b": predict_with_shap(bundle_b, row_b),
                    "cenario_a_fatal": predict_with_shap(bundle_fa, row_a),
                })
            elif self.path == "/api/resumo_llm":
                self._send_json(generate_llm_briefing(payload, mode="auto"))
            else:
                self.send_error(404)

        def log_message(self, fmt: str, *args) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Servidor ativo em http://127.0.0.1:{port} (Ctrl+C para encerrar)")
    server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="Gera insights, briefing LLM e dashboard HTML")
    parser.add_argument("--serve", action="store_true", help="Inicia servidor Web interativo local")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--no-local-llm", action="store_true", help="Pula invocação llama-cli no build")
    parser.add_argument("--reuse-llm", action="store_true", help="Reaproveita exemplo_briefing_llm_alagoas.json existente")
    args = parser.parse_args()

    if args.build or not args.serve:
        build_all(use_local_llm_sample=not args.no_local_llm, reuse_llm_sample=args.reuse_llm)
    if args.serve:
        serve(args.port)
