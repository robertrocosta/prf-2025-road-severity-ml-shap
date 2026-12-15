#!/usr/bin/env python3
"""
Módulo 04: Detecção Geoespacial de Blackspots via DBSCAN Haversine (Brasil & Alagoas)
Base limpa: data/processed/datatran2025_limpo.csv
Projeto Final de Ciência de Dados — UFAL / IC (Semestre 2026.1)
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import folium
from folium.plugins import MarkerCluster
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_CSV = BASE_DIR / "data" / "processed" / "datatran2025_limpo.csv"
FIG_DIR = BASE_DIR / "figures"
RES_DIR = BASE_DIR / "results"
SD_FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
SD_RES_DIR = RES_DIR

EARTH_RADIUS_KM = 6371.0088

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


def run_haversine_dbscan(df_sub: pd.DataFrame, eps_km: float, min_samples: int) -> tuple[np.ndarray, dict]:
    coords_rad = np.radians(df_sub[["latitude", "longitude"]].to_numpy())
    eps_rad = eps_km / EARTH_RADIUS_KM
    db = DBSCAN(eps=eps_rad, min_samples=min_samples, metric="haversine", algorithm="ball_tree")
    labels = db.fit_predict(coords_rad)

    mask_cl = labels != -1
    n_clusters = int(len(set(labels)) - (1 if -1 in labels else 0))
    n_cl_pts = int(mask_cl.sum())
    pct_occ = float(n_cl_pts / len(df_sub) * 100.0) if len(df_sub) else 0.0

    tot_mortos = int(df_sub["mortos"].sum())
    cl_mortos = int(df_sub.loc[mask_cl, "mortos"].sum())
    pct_mortos = float(cl_mortos / tot_mortos * 100.0) if tot_mortos else 0.0

    sil = None
    if n_clusters >= 2 and n_cl_pts >= 3:
        # sample_size limita uso de RAM na matriz de distância em recortes nacionais
        s_size = min(4000, n_cl_pts) if n_cl_pts > 4000 else None
        sil = round(
            float(
                silhouette_score(
                    coords_rad[mask_cl],
                    labels[mask_cl],
                    metric="haversine",
                    sample_size=s_size,
                    random_state=42,
                )
            ),
            4,
        )

    metrics = {
        "eps_km": eps_km,
        "min_samples": min_samples,
        "n_clusters": n_clusters,
        "clustered_accidents": n_cl_pts,
        "pct_accidents_in_clusters": round(pct_occ, 2),
        "clustered_mortos": cl_mortos,
        "total_mortos": tot_mortos,
        "pct_mortos_in_clusters": round(pct_mortos, 2),
        "concentracao_mortos_vs_acidentes": round(pct_mortos / pct_occ, 3) if pct_occ > 0 else 0.0,
        "silhouette_haversine": sil,
    }
    return labels, metrics


def profile_clusters(df_sub: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    tmp = df_sub.copy()
    tmp["cluster"] = labels
    tmp = tmp[tmp["cluster"] != -1]
    if tmp.empty:
        return pd.DataFrame()

    rows = []
    for cl_id, grp in tmp.groupby("cluster"):
        uf_top = grp["uf"].mode().iloc[0]
        mun_top = grp["municipio"].mode().iloc[0]
        br_top = int(grp["br"].mode().iloc[0])
        km_sub = grp.loc[grp["br"] == br_top, "km"]
        km_min = float(km_sub.min()) if len(km_sub) else float(grp["km"].min())
        km_max = float(km_sub.max()) if len(km_sub) else float(grp["km"].max())
        pista_top = grp["tipo_pista"].mode().iloc[0]
        tipo_top = grp["tipo_acidente"].mode().iloc[0]
        causa_top = grp["causa_acidente"].mode().iloc[0]

        n_occ = int(len(grp))
        mortos = int(grp["mortos"].sum())
        graves = int(grp["feridos_graves"].sum())
        fatais = int(grp["alvo_fatal"].sum())
        gf_occ = int(grp["alvo_grave_fatal"].sum())
        # Índice de severidade composta ponderando óbito (5), ferido grave (2) e frequência (0.5)
        score_prioridade = round(mortos * 5.0 + graves * 2.0 + n_occ * 0.5, 1)

        rows.append({
            "cluster_id": int(cl_id),
            "uf": str(uf_top),
            "municipio": str(mun_top),
            "br": br_top,
            "km_inicio": round(km_min, 1),
            "km_fim": round(km_max, 1),
            "lat_centro": round(float(grp["latitude"].mean()), 6),
            "lon_centro": round(float(grp["longitude"].mean()), 6),
            "ocorrencias": n_occ,
            "mortos": mortos,
            "feridos_graves": graves,
            "acidentes_fatais": fatais,
            "acidentes_graves_fatais": gf_occ,
            "taxa_fatal_pct": round(fatais / n_occ * 100.0, 2),
            "taxa_grave_fatal_pct": round(gf_occ / n_occ * 100.0, 2),
            "pct_noturno": round(float(grp["madrugada_ou_noite"].mean() * 100.0), 1),
            "pct_fds": round(float(grp["fim_de_semana"].mean() * 100.0), 1),
            "pct_zona_rural": round(float(grp["zona_rural"].mean() * 100.0), 1),
            "tipo_pista_predom": str(pista_top),
            "tipo_acidente_predom": str(tipo_top),
            "causa_predom": str(causa_top),
            "score_prioridade": score_prioridade,
        })

    out = pd.DataFrame(rows).sort_values(["score_prioridade", "mortos", "ocorrencias"], ascending=False)
    return out.reset_index(drop=True)


def save_fig(fig: plt.Figure, name: str) -> None:
    for d in (FIG_DIR, SD_FIG_DIR):
        fig.savefig(d / f"{name}.png", dpi=300, bbox_inches="tight")
        fig.savefig(d / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig07_blackspots_alagoas(al_df: pd.DataFrame, al_labels: np.ndarray, al_prof: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 6.0), gridspec_kw={"width_ratios": [1.15, 1.0]})

    noise = al_df[al_labels == -1]
    cl_pts = al_df[al_labels != -1]
    ax1.scatter(noise["longitude"], noise["latitude"], c="#cbd5e1", s=14, alpha=0.6, label=f"Ocorrências isoladas (n={len(noise)})")
    ax1.scatter(cl_pts["longitude"], cl_pts["latitude"], c="#fb923c", s=18, alpha=0.55, label=f"Em blackspots (n={len(cl_pts)})")

    if not al_prof.empty:
        top8 = al_prof.head(8)
        sc = ax1.scatter(
            top8["lon_centro"], top8["lat_centro"],
            s=top8["ocorrencias"] * 7 + 45,
            c=top8["mortos"], cmap="Reds", edgecolors="#111827", linewidths=1.0, zorder=5,
            label="Centroides Top 8 Blackspots (cor = óbitos)",
        )
        cbar = fig.colorbar(sc, ax=ax1, fraction=0.04, pad=0.02)
        cbar.set_label("Nº Óbitos no Blackspot")

        offsets_pts = [
            (-55, -42),   # #1 Satuba (área livre ao sul/oeste do centroide)
            (18, -4),     # #2 Rio Largo (oceano livre à direita)
            (-128, 12),   # #3 Uniao dos Palmares
            (-45, 22),    # #4 Santana do Ipanema
            (-95, -24),   # #5 Palmeira dos Indios
            (-125, 10),   # #6 Messias
            (-142, 18),   # #7 Joaquim Gomes
            (-35, -24),   # #8 Junqueiro
        ]
        for rank, r in top8.iterrows():
            tag = f"#{rank+1} BR-{r['br']} ({r['municipio'][:11]})"
            ox, oy = offsets_pts[rank] if rank < len(offsets_pts) else (15, 10)
            ax1.annotate(
                tag,
                xy=(r["lon_centro"], r["lat_centro"]),
                xytext=(ox, oy),
                textcoords="offset points",
                fontsize=7.3, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#475569", alpha=0.92),
                arrowprops=dict(arrowstyle="->", lw=0.8, color="#334155"),
                zorder=6,
            )

    ax1.set_xlim(-38.35, -34.65)
    ax1.set_ylim(-10.35, -8.75)
    ax1.set_xlabel("Longitude (°)")
    ax1.set_ylabel("Latitude (°)")
    ax1.set_title("(a) Mapa Espacial DBSCAN Haversine — Alagoas (eps=1,5 km, min=5)")
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, markerscale=0.45)
    ax1.grid(alpha=0.25)

    # Painel (b): Top 10 Blackspots AL por score de severidade e ocorrências
    top_bar = al_prof.head(10).iloc[::-1]
    labels = [
        f"BR-{r['br']} km {r['km_inicio']:.0f}–{r['km_fim']:.0f} ({r['municipio'][:13]})"
        for _, r in top_bar.iterrows()
    ]
    y = np.arange(len(top_bar))
    ax2.barh(y, top_bar["ocorrencias"], color="#334155", height=0.62, label="Total Ocorrências")
    ax2.barh(y, top_bar["acidentes_graves_fatais"], color="#dc2626", height=0.62, label="Graves ou Fatais")
    for idx, (_, r) in enumerate(top_bar.iterrows()):
        ax2.text(
            r["ocorrencias"] + 0.6, idx,
            f"n={r['ocorrencias']} | {r['mortos']}† | {r['taxa_grave_fatal_pct']:.0f}% G/F",
            va="center", fontsize=7.6, fontweight="bold",
        )
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=7.8)
    ax2.set_xlim(0, top_bar["ocorrencias"].max() + 26)
    ax2.set_xlabel("Número de Ocorrências no Trecho Crítico (2025)")
    ax2.set_title("(b) Top 10 Blackspots Prioritários em Alagoas")
    ax2.legend(loc="lower right", frameon=True)
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "fig07_dbscan_blackspots_alagoas")


def build_interactive_map(df: pd.DataFrame, br_prof: pd.DataFrame, al_prof: pd.DataFrame) -> None:
    m = folium.Map(location=[-9.65, -36.5], zoom_start=8, tiles=None)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri &mdash; World Street Map",
        name="Esri Rodovias & Ruas (Padrão)",
        max_zoom=18,
        show=True,
    ).add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri &mdash; Light Gray Canvas",
        name="Esri Cinza Claro (Minimalista)",
        max_zoom=16,
        show=False,
    ).add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri &mdash; World Imagery",
        name="Esri Satélite (Imagens)",
        max_zoom=18,
        show=False,
    ).add_to(m)
    folium.TileLayer(
        tiles="https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png",
        attr="Map data: &copy; OpenStreetMap contributors | Style: &copy; OpenTopoMap",
        name="OpenTopoMap (Relevo & Rodovias)",
        max_zoom=17,
        show=False,
    ).add_to(m)

    fg_br = folium.FeatureGroup(name="Top 60 Blackspots Brasil (DBSCAN 1.5km)").add_to(m)
    for rank, r in br_prof.head(60).iterrows():
        color = "#991b1b" if r["taxa_fatal_pct"] >= 10 else "#2563eb"
        popup_html = (
            f"<b>#{rank+1} Blackspot Nacional — {r['uf']} / BR-{r['br']}</b><br>"
            f"Município: {r['municipio']} (km {r['km_inicio']}–{r['km_fim']})<br>"
            f"Ocorrências: <b>{r['ocorrencias']}</b> | Mortos: <b>{r['mortos']}</b> | Feridos graves: {r['feridos_graves']}<br>"
            f"Letalidade: {r['taxa_fatal_pct']}% | Grave/Fatal: {r['taxa_grave_fatal_pct']}%<br>"
            f"Pista: {r['tipo_pista_predom']} | Predomínio: {r['tipo_acidente_predom']}"
        )
        folium.CircleMarker(
            location=[r["lat_centro"], r["lon_centro"]],
            radius=min(max(6, np.sqrt(r["ocorrencias"]) * 1.1), 22),
            color=color, fill=True, fill_color=color, fill_opacity=0.65,
            popup=folium.Popup(popup_html, max_width=320),
            tooltip=f"#{rank+1} {r['uf']} BR-{r['br']} ({r['ocorrencias']} ocorr., {r['mortos']} mortos)",
        ).add_to(fg_br)

    fg_al = folium.FeatureGroup(name="Alagoas — Todos os Blackspots (DBSCAN 1.5km)").add_to(m)
    for rank, r in al_prof.iterrows():
        popup_html = (
            f"<b>AL #{rank+1} — BR-{r['br']} (km {r['km_inicio']}–{r['km_fim']})</b><br>"
            f"Município: {r['municipio']}<br>"
            f"Ocorrências: <b>{r['ocorrencias']}</b> | Óbitos: <b>{r['mortos']}</b> | Graves/Fatais: {r['acidentes_graves_fatais']}<br>"
            f"Noturno/Madrugada: {r['pct_noturno']}% | FDS: {r['pct_fds']}% | Rural: {r['pct_zona_rural']}%<br>"
            f"Principal causa: {r['causa_predom']}"
        )
        folium.CircleMarker(
            location=[r["lat_centro"], r["lon_centro"]],
            radius=min(max(7, r["ocorrencias"] * 0.45), 24),
            color="#b91c1c", fill=True, fill_color="#f97316", fill_opacity=0.78, weight=2,
            popup=folium.Popup(popup_html, max_width=320),
            tooltip=f"AL #{rank+1}: BR-{r['br']} {r['municipio']} ({r['ocorrencias']} oc., {r['mortos']} mortos)",
        ).add_to(fg_al)

    fg_al_fatais = MarkerCluster(name="Alagoas — Ocorrências Fatais (2025)").add_to(m)
    for _, row in df[(df["uf"] == "AL") & (df["alvo_fatal"] == 1)].iterrows():
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=4, color="#7f1d1d", fill=True, fill_color="#dc2626", fill_opacity=0.9,
            popup=(
                f"<b>ID {int(row['id'])} — {row['data_inversa']} {row['horario']}</b><br>"
                f"BR-{int(row['br'])} km {row['km']} ({row['municipio']})<br>"
                f"{row['tipo_acidente']} — {row['causa_acidente']}<br>"
                f"Mortos: {int(row['mortos'])} | Pista: {row['tipo_pista']}"
            ),
        ).add_to(fg_al_fatais)

    folium.LayerControl(collapsed=False).add_to(m)
    out_html = RES_DIR / "mapa_blackspots_prf2025.html"
    m.save(str(out_html))

    # Injeta listener de invalidateSize (corrige aba oculta/resize) e detecção de modo offline
    helper_js = """<script>
(function() {
  function getLeafletMap() {
    if (typeof L === 'undefined') return null;
    var keys = Object.keys(window);
    for (var i = 0; i < keys.length; i++) {
      try {
        if (window[keys[i]] instanceof L.Map) return window[keys[i]];
      } catch (e) {}
    }
    return null;
  }
  function fixMapSize() {
    var m = getLeafletMap();
    if (m) {
      m.invalidateSize(true);
      return true;
    }
    return false;
  }
  function notifyParent(type) {
    try {
      if (window.parent && window.parent !== window) {
        window.parent.postMessage({ type: type }, '*');
      }
    } catch (e) {}
  }
  function showOfflineNotice() {
    if (document.getElementById('folium-offline-msg')) return;
    var div = document.createElement('div');
    div.id = 'folium-offline-msg';
    div.style.cssText = 'position:fixed;inset:0;display:flex;align-items:center;justify-content:center;background:#0f172a;color:#f1f5f9;font-family:system-ui,sans-serif;padding:24px;text-align:center;z-index:9999;';
    div.innerHTML = '<div><h3 style="margin:0 0 8px;color:#fbbf24">Mapa Folium indispon\\u00edvel offline</h3><p style="margin:0;color:#cbd5e1;font-size:14px">N\\u00e3o foi poss\\u00edvel carregar a biblioteca Leaflet/tiles via CDN. Use o <b>Mapa Vetorial Offline</b> no painel principal.</p></div>';
    document.body.appendChild(div);
  }
  window.addEventListener('message', function(ev) {
    if (ev.data && ev.data.type === 'invalidate-map') {
      fixMapSize();
    }
  });
  window.addEventListener('resize', fixMapSize);
  function checkReady() {
    if (typeof L === 'undefined') {
      showOfflineNotice();
      notifyParent('folium-offline');
      return;
    }
    if (fixMapSize()) {
      setTimeout(fixMapSize, 150);
      setTimeout(fixMapSize, 500);
      notifyParent('folium-ready');
    }
  }
  if (document.readyState === 'complete') {
    checkReady();
  } else {
    window.addEventListener('load', checkReady);
  }
})();
</script>"""
    raw_html = out_html.read_text(encoding="utf-8")
    if "</html>" in raw_html:
        raw_html = raw_html.replace("</html>", helper_js + "\n</html>")
    else:
        raw_html += "\n" + helper_js
    out_html.write_text(raw_html, encoding="utf-8")

    if Path(out_html).resolve() != Path(SD_RES_DIR / "mapa_blackspots_prf2025.html").resolve(): shutil.copy2(out_html, SD_RES_DIR / "mapa_blackspots_prf2025.html")
    sd_extras = RES_DIR
    if sd_extras.exists():
        if Path(out_html).resolve() != Path(sd_extras / "mapa_blackspots_prf2025.html").resolve(): shutil.copy2(out_html, sd_extras / "mapa_blackspots_prf2025.html")


def run_dbscan_analysis() -> dict:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    SD_FIG_DIR.mkdir(parents=True, exist_ok=True)
    SD_RES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEAN_CSV, sep=";", encoding="utf-8", low_memory=False)

    # Estudo de sensibilidade Nacional (Brasil)
    br_sens = []
    for eps_km, ms in [(0.8, 15), (1.5, 15), (1.5, 20), (2.5, 20), (2.5, 30)]:
        _, met = run_haversine_dbscan(df, eps_km=eps_km, min_samples=ms)
        br_sens.append(met)

    # Configuração escolhida Brasil: eps=1.5 km, min_samples=20
    br_labels, br_best_met = run_haversine_dbscan(df, eps_km=1.5, min_samples=20)
    br_prof = profile_clusters(df, br_labels)

    # Estudo de sensibilidade Estadual (Alagoas)
    al_df = df[df["uf"] == "AL"].copy()
    al_sens = []
    for eps_km, ms in [(1.0, 5), (1.5, 5), (1.5, 8), (2.0, 5), (2.0, 8)]:
        _, met = run_haversine_dbscan(al_df, eps_km=eps_km, min_samples=ms)
        al_sens.append(met)

    # Configuração escolhida Alagoas: eps=1.5 km, min_samples=5
    al_labels, al_best_met = run_haversine_dbscan(al_df, eps_km=1.5, min_samples=5)
    al_prof = profile_clusters(al_df, al_labels)

    # Salva CSVs de blackspots
    br_csv = RES_DIR / "blackspots_brasil_top100.csv"
    al_csv = RES_DIR / "blackspots_alagoas.csv"
    br_prof.head(100).to_csv(br_csv, sep=";", index=False, encoding="utf-8")
    al_prof.to_csv(al_csv, sep=";", index=False, encoding="utf-8")
    if Path(br_csv).resolve() != Path(SD_RES_DIR / "blackspots_brasil_top100.csv").resolve(): shutil.copy2(br_csv, SD_RES_DIR / "blackspots_brasil_top100.csv")
    if Path(al_csv).resolve() != Path(SD_RES_DIR / "blackspots_alagoas.csv").resolve(): shutil.copy2(al_csv, SD_RES_DIR / "blackspots_alagoas.csv")

    plot_fig07_blackspots_alagoas(al_df, al_labels, al_prof)
    build_interactive_map(df, br_prof, al_prof)

    report = {
        "sensibilidade_brasil": br_sens,
        "brasil_selecionado": br_best_met,
        "top_20_blackspots_brasil": br_prof.head(20).to_dict("records"),
        "sensibilidade_alagoas": al_sens,
        "alagoas_selecionado": al_best_met,
        "blackspots_alagoas": al_prof.to_dict("records"),
    }

    out_json = RES_DIR / "dbscan_blackspots.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if Path(out_json).resolve() != Path(SD_RES_DIR / "dbscan_blackspots.json").resolve(): shutil.copy2(out_json, SD_RES_DIR / "dbscan_blackspots.json")

    print("=== DBSCAN BRASIL (eps=1.5 km, min=20) ===")
    print(json.dumps(br_best_met, indent=2, ensure_ascii=False))
    print("\n=== DBSCAN ALAGOAS (eps=1.5 km, min=5) ===")
    print(json.dumps(al_best_met, indent=2, ensure_ascii=False))
    print("\nTop 8 Blackspots Alagoas:")
    if not al_prof.empty:
        print(al_prof.head(8)[["uf", "municipio", "br", "km_inicio", "km_fim", "ocorrencias", "mortos", "acidentes_graves_fatais", "taxa_fatal_pct", "tipo_pista_predom"]].to_string(index=False))
    return report


if __name__ == "__main__":
    run_dbscan_analysis()
