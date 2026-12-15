# Predição de Severidade Viária, TreeSHAP e Blackspots Geoespaciais (PRF 2025)

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/ML-XGBoost%20%7C%20LightGBM%20%7C%20SHAP-047857)
![Spatial](https://img.shields.io/badge/Geoespacial-DBSCAN%20Haversine%20%7C%20Folium-1D4ED8)
![License](https://img.shields.io/badge/Licen%C3%A7a-MIT-6D28D9)

> **English Summary:** Reproducible End-to-End Data Science, Explainable Machine Learning (TreeSHAP), and Geospatial Clustering (Haversine DBSCAN) pipeline built over all **72,529 Brazilian Federal Highway (PRF 2025)** crash records, featuring strict anti-leakage temporal validation, Holm-Bonferroni statistical inference, an interactive Web/SHAP simulator with local LLM operational briefing support, and an 11-page SBC LaTeX paper.

---

## Autoria e Contexto Acadêmico

- **Projeto Final — Ciência de Dados (`COMP401`, Instituto de Computação — UFAL, 2026)** *(disciplina ministrada pelo Prof. Bruno Almeida Pimentel)*
- **Autor:** **Robert Rodrigo Oliveira Costa**
- **Escopo integral:** Concepção e execução ponta a ponta do pipeline modular (`00`–`06`), auditoria de integridade (`72.529` registros, protocolo *anti-leakage*), análise inferencial (Holm-Bonferroni), modelagem supervisionada com TreeSHAP, clusterização DBSCAN Haversine, servidor Web/SHAP/LLM, artigo SBC e apresentação executiva (`presentation/`).

---

## 1. Problema e Protocolo Anti-Leakage

Os sinistros em rodovias federais brasileiras acumularam **72.529 ocorrências** e **6.043 óbitos** em 2025 (`7,18%` de letalidade fatal e `28,25%` de desfecho grave/fatal), com forte disparidade regional: **Alagoas (AL)** atingiu **13,67% de letalidade fatal** (`629` ocorrências, `96` óbitos — `OR = 2,06`, $p_{\text{holm}} = 9{,}78\times 10^{-10}$).

Para evitar vazamento de dados (*data leakage*), o pipeline bane todas as variáveis pós-desfecho (`mortos`, `feridos*`, `ilesos`, `pessoas`, `classificacao_acidente`) e separa dois cenários operacionais:
- **Cenário A (Pré-Sinistro Estrutural — 143 atributos):** atributos temporais cíclicos (`hora_sin`, `hora_cos`), geográficos, tipo de pista, clima e 12 *flags* de traçado da via. Apoia alocação preventiva de patrulhamento.
- **Cenário B (Triagem Pós-Chamado — 206 atributos):** adiciona variáveis reportadas no acionamento (`veiculos`, `tipo_acidente`, `causa_acidente`). Apoia despacho prioritário de resgate.

---

## 2. Arquitetura do Pipeline

```text
data/raw/datatran2025.csv (PRF Oficial, 72.529 x 30)
   │
   ├── src/01_limpeza_auditoria.py      -> data/processed/datatran2025_limpo.csv (72.529 x 71) + auditoria_qualidade.json
   ├── src/02_eda_e_inferencia.py       -> Testes Qui-quadrado, OR (IC 95%), Mann-Whitney, Holm-Bonferroni + fig01..03
   ├── src/03_modelagem_shap.py         -> 5-Fold CV (Q1–Q3: 53.280) + Teste Cego Q4 (19.249) + TreeSHAP + fig04..06
   ├── src/04_dbscan_blackspots.py      -> DBSCAN Haversine (BR e AL) + Mapa Folium/SVG + fig07
   ├── src/05_dashboard_e_llm.py        -> Dashboard HTML5 + API HTTP (/api/simular, /api/resumo_llm) + Insights
   └── src/06_gerar_slides_pptx.py      -> Apresentação executiva editável (19 slides, 16:9)
```

---

## 3. Resultados Comprovados (Dados Reais Agregados)

### Auditoria e Inferência Estatística (Holm-Bonferroni)
- **Qualidade dos dados:** zero IDs duplicados; reconstrução determinística do registro fatal `id=652519` sem `classificacao_acidente`; tratamento de `167` registros sentinela `br=0`, `1` registro espúrio `'Neve'` e exclusão da coluna `pessoas` (`3.823` divergências internas).
- **Fatores de risco confirmados:**
  - **Pista simples vs. dupla/múltipla:** `9,86%` vs. `4,73%` (`OR = 2,21`, $p_{\text{holm}} = 1{,}94\times 10^{-156}$)
  - **Plena noite / amanhecer vs. diurno:** `10,30%` vs. `5,20%` (`OR = 2,10`, $p_{\text{holm}} = 1{,}55\times 10^{-147}$)
  - **Zona rural vs. urbana:** `9,11%` vs. `4,62%` (`OR = 2,07`, $p_{\text{holm}} = 1{,}33\times 10^{-117}$)
  - **Fins de semana vs. dias úteis:** `8,56%` vs. `6,54%` (`OR = 1,34`, $p_{\text{holm}} = 1{,}11\times 10^{-21}$)
  - **Colisão frontal e atropelamento de pedestre:** `29,48%` de letalidade (`OR = 8,87`)
  - **Omissão informativa — Clima `'Ignorado'` (`1.000` registros):** `9,90%` vs. `7,15%` (`OR = 1,43`, $p_{\text{holm}} = 1{,}60\times 10^{-03}$), refutando hipótese MCAR.

### Modelagem Supervisionada (Validação Temporal Cega em Q4 — 19.249 obs.)
6 famílias avaliadas (`Dummy`, `Regressão Logística`, `Árvore de Decisão`, `Random Forest`, `XGBoost`, `LightGBM`) com calibração de *prior shift*:

| Cenário e Alvo | Modelo Destaque | ROC-AUC (Q4) | PR-AUC (Q4) | Recall (Calibrado) | Precisão | F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Cenário A — Grave/Fatal** | XGBoost | `0,6224` | `0,3949` | `79,77%` | `32,33%` | `0,4601` |
| **Cenário B — Grave/Fatal** | XGBoost | `0,7088` | `0,5285` | `63,09%` | `42,40%` | `0,5071` |
| **Cenário A — Fatal** | XGBoost / LightGBM | `0,7259` / `0,7262` | `0,1877` / `0,1831` | `44,06%` | `16,82%` | `0,2434` |
| **Cenário B — Fatal** | **XGBoost** | **`0,8362`** | **`0,3527`** | `45,54%` | `35,66%` | `0,4000` |

### Clusterização Geoespacial (DBSCAN Haversine)
- **Brasil (`eps = 1,5 km`, `min_samples = 20`):** `330` *blackspots* (`47,4%` das ocorrências, `21,63%` dos óbitos, Silhouette = `0,5304`).
- **Alagoas (`eps = 1,5 km`, `min_samples = 5`):** `29` *blackspots* (`64,39%` das ocorrências, **`51,04%` dos óbitos estaduais**, Silhouette = `0,6554`), liderado pelo corredor **BR-316 km 255,0–271,9 (Satuba/AL)** com `48` ocorrências e `9` óbitos.

---

## 4. Stack Técnica

- **Dados e Estatística:** Python, Pandas, NumPy, SciPy, Statsmodels
- **Machine Learning & XAI:** Scikit-Learn, XGBoost, LightGBM, SHAP (`TreeExplainer`), Joblib
- **Geoespacial & Visualização:** DBSCAN Haversine (`ball_tree`), Folium, Matplotlib, Seaborn, python-pptx
- **Aplicação Web & LLM:** HTML5/CSS3/JS, `ThreadingHTTPServer`, API OpenAI-compatible / `llama.cpp` offline / fallback determinístico
- **Documentação & Apresentação:** LaTeX (template SBC 11 páginas em `paper/`) e slides executivos em `presentation/` (`Slides_Apresentacao_PRF2025.pptx` + fonte LaTeX Beamer `Slides_Apresentacao_PRF2025.tex`)

---

## 5. Como Executar

### 1) Instalar dependências
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Obter os dados oficiais ou testar com amostra sintética
- **Base completa oficial (PRF Dados Abertos):** baixe `datatran2025.csv` (~21 MB) pelo portal oficial da PRF indicado em `data/raw/README_DATA.md` e salve em `data/raw/datatran2025.csv`.
- **Amostra sintética de esquema:** `data/sample/datatran2025_sample_synthetic.csv` reproduz exatamente as 30 colunas para inspeção de formato.
- Os resultados consolidados (`.json`, `.csv`, gráficos 300 DPI em `figures/` e `results/Dashboard_Executivo_PRF2025.html`) já estão disponíveis para visualização imediata.

### 3) Rodar o pipeline completo e subir o servidor Web/SHAP/LLM
```bash
# Pipeline completo (etapas 01 a 05)
python3 src/00_executar_pipeline.py

# Gerar slides executivos editáveis em presentation/Slides_Apresentacao_PRF2025.pptx (19 slides)
python3 src/06_gerar_slides_pptx.py

# Servidor interativo local (requer modelos gerados em models/)
cp .env.example .env  # opcional: configurar LLM_API_URL e LLM_API_KEY
python3 src/05_dashboard_e_llm.py --serve --port 8501
```

---

## 6. Licença

Código distribuído sob licença **MIT**. Os dados originais pertencem ao domínio de Dados Abertos da Polícia Rodoviária Federal (PRF).
