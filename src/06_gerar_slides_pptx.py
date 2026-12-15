#!/usr/bin/env python3
"""
Módulo 06: Gerador da Apresentação Completa Editável em PPTX (19 Slides, 16:9)
Projeto Final de Ciência de Dados — UFAL / IC (Semestre 2026.1)
Saída principal: presentation/Slides_Apresentacao_PRF2025.pptx
"""

from __future__ import annotations

from pathlib import Path
import shutil

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# Caminhos canônicos
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
LOGO_UFAL = Path(__file__).resolve().parent.parent / "assets" / "ufal_brasao_clean.png"
OUT_PPTX = Path(__file__).resolve().parent.parent / "presentation" / "Slides_Apresentacao_PRF2025.pptx"
LOCAL_COPY_PPTX = OUT_PPTX

# Paleta UFAL (fundo claro alto contraste para projetor)
UFAL_BLUE = RGBColor(24, 54, 128)      # #183680
HERO_DARK = RGBColor(15, 23, 42)       # #0F172A
BLUE_BRAND = RGBColor(29, 78, 216)     # #1D4ED8
BLUE_BG = RGBColor(239, 246, 255)      # #EFF6FF
SKY_ACCENT = RGBColor(56, 189, 248)    # #38BDF8
HERO_LIGHT = RGBColor(219, 234, 254)   # #DBEAFE
RED_BRAND = RGBColor(185, 28, 28)      # #B91C1C
RED_BG = RGBColor(254, 242, 242)       # #FEF2F2
GREEN_BRAND = RGBColor(4, 120, 87)     # #047857
GREEN_BG = RGBColor(236, 253, 245)     # #ECFDF5
AMBER_BRAND = RGBColor(180, 83, 9)     # #B45309
AMBER_BG = RGBColor(255, 251, 235)     # #FFFBEB
SLATE_BG = RGBColor(248, 250, 252)     # #F8FAFC
SLATE_LINE = RGBColor(203, 213, 225)   # #CBD5E1
TEXT_DARK = RGBColor(30, 41, 59)       # #1E293B
MUTED_TEXT = RGBColor(71, 85, 105)     # #475569
WHITE = RGBColor(255, 255, 255)

FONT_FAMILY = "Calibri"
TOTAL_SLIDES = 19


def add_rect(slide, x, y, w, h, fill_color, border_color=None, border_pt=1.0, rounded=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded and len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.04
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    return shp


def add_header_footer(slide, slide_num: int, section: str, title: str, subtitle: str, accent=SKY_ACCENT):
    # Top slim bar
    top_bar = add_rect(slide, 0, 0, 13.333, 0.27, HERO_DARK)
    tf = top_bar.text_frame
    tf.word_wrap = False
    tf.margin_left = Inches(0.35)
    tf.margin_right = Inches(0.35)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r1 = p.add_run()
    r1.text = "UFAL — IC • Ciência de Dados (2026.1)   |   Segurança Viária PRF 2025"
    r1.font.name = FONT_FAMILY
    r1.font.size = Pt(9.5)
    r1.font.bold = True
    r1.font.color.rgb = WHITE
    r2 = p.add_run()
    r2.text = f"        [{section}]"
    r2.font.name = FONT_FAMILY
    r2.font.size = Pt(9.5)
    r2.font.bold = True
    r2.font.color.rgb = HERO_LIGHT

    # Title banner
    banner = add_rect(slide, 0, 0.27, 13.333, 0.74, UFAL_BLUE)
    tfb = banner.text_frame
    tfb.word_wrap = True
    tfb.margin_left = Inches(0.38)
    tfb.margin_right = Inches(0.38)
    tfb.margin_top = Inches(0.05)
    tfb.margin_bottom = Inches(0.04)
    p1 = tfb.paragraphs[0]
    p1.alignment = PP_ALIGN.LEFT
    r_t = p1.add_run()
    r_t.text = title
    r_t.font.name = FONT_FAMILY
    r_t.font.size = Pt(17.5)
    r_t.font.bold = True
    r_t.font.color.rgb = WHITE

    p2 = tfb.add_paragraph()
    p2.alignment = PP_ALIGN.LEFT
    p2.space_before = Pt(1)
    r_s = p2.add_run()
    r_s.text = subtitle
    r_s.font.name = FONT_FAMILY
    r_s.font.size = Pt(10)
    r_s.font.color.rgb = HERO_LIGHT

    # Accent stripe
    add_rect(slide, 0, 1.01, 13.333, 0.04, accent)

    # Footer bar
    foot = add_rect(slide, 0, 7.21, 13.333, 0.29, HERO_DARK)
    tff = foot.text_frame
    tff.margin_left = Inches(0.38)
    tff.margin_right = Inches(0.38)
    tff.margin_top = Inches(0.03)
    tff.margin_bottom = Inches(0.02)
    pf = tff.paragraphs[0]
    pf.alignment = PP_ALIGN.LEFT
    rf1 = pf.add_run()
    rf1.text = "Autor: Robert Rodrigo Oliveira Costa"
    rf1.font.name = FONT_FAMILY
    rf1.font.size = Pt(9.5)
    rf1.font.color.rgb = HERO_LIGHT

    # Right page number textbox
    tb_pg = slide.shapes.add_textbox(Inches(11.1), Inches(7.21), Inches(1.88), Inches(0.28))
    tfp = tb_pg.text_frame
    tfp.margin_top = Inches(0.03)
    pp = tfp.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    rp = pp.add_run()
    rp.text = f"Slide {slide_num} / {TOTAL_SLIDES}"
    rp.font.name = FONT_FAMILY
    rp.font.size = Pt(9.5)
    rp.font.bold = True
    rp.font.color.rgb = SKY_ACCENT


def add_card(
    slide,
    x,
    y,
    w,
    h,
    title: str,
    items: list[str] | None = None,
    body_text: str | None = None,
    border_color=UFAL_BLUE,
    bg_color=BLUE_BG,
    title_color=None,
    title_size=12.0,
    body_size=10.5,
    highlight_metric: str | None = None,
    highlight_sub: str | None = None,
):
    shp = add_rect(slide, x, y, w, h, bg_color, border_color=border_color, border_pt=1.1, rounded=True)
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Inches(0.14)
    tf.margin_right = Inches(0.14)
    tf.margin_top = Inches(0.10)
    tf.margin_bottom = Inches(0.08)

    p0 = tf.paragraphs[0]
    p0.alignment = PP_ALIGN.LEFT
    p0.space_after = Pt(3)
    rt = p0.add_run()
    rt.text = title
    rt.font.name = FONT_FAMILY
    rt.font.size = Pt(title_size)
    rt.font.bold = True
    rt.font.color.rgb = title_color if title_color else border_color

    if highlight_metric:
        pm = tf.add_paragraph()
        pm.alignment = PP_ALIGN.CENTER
        pm.space_before = Pt(2)
        pm.space_after = Pt(1)
        rm = pm.add_run()
        rm.text = highlight_metric
        rm.font.name = FONT_FAMILY
        rm.font.size = Pt(20)
        rm.font.bold = True
        rm.font.color.rgb = border_color

        if highlight_sub:
            ps = tf.add_paragraph()
            ps.alignment = PP_ALIGN.CENTER
            ps.space_after = Pt(4)
            rs = ps.add_run()
            rs.text = highlight_sub
            rs.font.name = FONT_FAMILY
            rs.font.size = Pt(9.0)
            rs.font.color.rgb = MUTED_TEXT

    if body_text:
        pb = tf.add_paragraph()
        pb.alignment = PP_ALIGN.LEFT
        pb.space_before = Pt(1)
        pb.space_after = Pt(2)
        rb = pb.add_run()
        rb.text = body_text
        rb.font.name = FONT_FAMILY
        rb.font.size = Pt(body_size)
        rb.font.color.rgb = TEXT_DARK

    if items:
        for it in items:
            pi = tf.add_paragraph()
            pi.alignment = PP_ALIGN.LEFT
            pi.space_before = Pt(2)
            pi.space_after = Pt(2)
            pi.line_spacing = 1.08
            ri = pi.add_run()
            ri.text = f"▸ {it}"
            ri.font.name = FONT_FAMILY
            ri.font.size = Pt(body_size)
            ri.font.color.rgb = TEXT_DARK
    return shp


def add_kpi(slide, x, y, w, h, value: str, label: str, accent=UFAL_BLUE, bg=BLUE_BG):
    shp = add_rect(slide, x, y, w, h, bg, border_color=accent, border_pt=1.2, rounded=True)
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.10)
    tf.margin_right = Inches(0.10)
    tf.margin_top = Inches(0.06)
    tf.margin_bottom = Inches(0.06)

    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    p1.space_after = Pt(2)
    r1 = p1.add_run()
    r1.text = value
    r1.font.name = FONT_FAMILY
    r1.font.size = Pt(22)
    r1.font.bold = True
    r1.font.color.rgb = accent

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run()
    r2.text = label
    r2.font.name = FONT_FAMILY
    r2.font.size = Pt(10.0)
    r2.font.color.rgb = TEXT_DARK


def add_image_fit(slide, img_path: Path, box_x, box_y, box_w, box_h):
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    box_ratio = box_w / box_h
    if ratio > box_ratio:
        w = box_w
        h = box_w / ratio
    else:
        h = box_h
        w = box_h * ratio
    x = box_x + (box_w - w) / 2.0
    y = box_y + (box_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def style_table(table, col_widths, headers, rows, header_bg=UFAL_BLUE, font_pt=9.5, highlight_row=None):
    for i, cw in enumerate(col_widths):
        table.columns[i].width = Inches(cw)
    # Header
    for c, htext in enumerate(headers):
        cell = table.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_bg
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.06)
        cell.margin_right = Inches(0.06)
        cell.margin_top = Inches(0.04)
        cell.margin_bottom = Inches(0.04)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = htext
        r.font.name = FONT_FAMILY
        r.font.size = Pt(font_pt)
        r.font.bold = True
        r.font.color.rgb = WHITE

    # Data rows
    for r_idx, row_vals in enumerate(rows, start=1):
        is_hl = highlight_row is not None and r_idx == highlight_row
        bg = GREEN_BG if is_hl else (SLATE_BG if r_idx % 2 == 0 else WHITE)
        for c, val in enumerate(row_vals):
            cell = table.cell(r_idx, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT_FAMILY
            r.font.size = Pt(font_pt)
            r.font.bold = is_hl or (c == 0)
            r.font.color.rgb = GREEN_BRAND if is_hl else TEXT_DARK


def build_presentation():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ==========================================================================
    # S1: CAPA INSTITUCIONAL
    # ==========================================================================
    s1 = prs.slides.add_slide(blank)
    add_rect(s1, 0.42, 0.38, 12.49, 3.32, SLATE_BG, border_color=UFAL_BLUE, border_pt=1.5, rounded=True)
    add_image_fit(s1, LOGO_UFAL, 0.65, 0.62, 1.65, 2.75)

    tb = s1.shapes.add_textbox(Inches(2.48), Inches(0.55), Inches(10.15), Inches(3.0))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = "UNIVERSIDADE FEDERAL DE ALAGOAS (UFAL) • INSTITUTO DE COMPUTAÇÃO (IC)"
    r0.font.name = FONT_FAMILY
    r0.font.size = Pt(12)
    r0.font.bold = True
    r0.font.color.rgb = UFAL_BLUE

    p1 = tf.add_paragraph()
    p1.space_before = Pt(2)
    r1 = p1.add_run()
    r1.text = "Disciplina: Ciência de Dados   |   Semestre: 2026.1"
    r1.font.name = FONT_FAMILY
    r1.font.size = Pt(10.5)
    r1.font.color.rgb = MUTED_TEXT

    p2 = tf.add_paragraph()
    p2.space_before = Pt(12)
    r2 = p2.add_run()
    r2.text = "Segurança Viária em Rodovias Federais (PRF 2025):"
    r2.font.name = FONT_FAMILY
    r2.font.size = Pt(22)
    r2.font.bold = True
    r2.font.color.rgb = HERO_DARK

    p3 = tf.add_paragraph()
    p3.space_before = Pt(3)
    r3 = p3.add_run()
    r3.text = "Predição de Letalidade, Explicabilidade TreeSHAP e Blackspots DBSCAN em Alagoas"
    r3.font.name = FONT_FAMILY
    r3.font.size = Pt(16.5)
    r3.font.bold = True
    r3.font.color.rgb = UFAL_BLUE

    # Badges Pitch + Técnica
    b1 = add_rect(s1, 2.48, 3.05, 3.95, 0.42, BLUE_BG, border_color=UFAL_BLUE, border_pt=1.0, rounded=True)
    p_b1 = b1.text_frame.paragraphs[0]
    p_b1.alignment = PP_ALIGN.CENTER
    rb1 = p_b1.add_run()
    rb1.text = "PITCH EXECUTIVO: 5 min (Slides 2–6)"
    rb1.font.name = FONT_FAMILY
    rb1.font.size = Pt(10.5)
    rb1.font.bold = True
    rb1.font.color.rgb = UFAL_BLUE

    b2 = add_rect(s1, 6.65, 3.05, 4.35, 0.42, GREEN_BG, border_color=GREEN_BRAND, border_pt=1.0, rounded=True)
    p_b2 = b2.text_frame.paragraphs[0]
    p_b2.alignment = PP_ALIGN.CENTER
    rb2 = p_b2.add_run()
    rb2.text = "APRESENTAÇÃO TÉCNICA: 15 min (Slides 7–19)"
    rb2.font.name = FONT_FAMILY
    rb2.font.size = Pt(10.5)
    rb2.font.bold = True
    rb2.font.color.rgb = GREEN_BRAND

    add_card(
        s1, 0.42, 3.98, 6.08, 2.55,
        "Autoria e Escopo",
        items=[
            "Autor: Robert Rodrigo Oliveira Costa",
            "Base oficial: Boletim PRF datatran2025.csv (72.529 sinistros)",
            "Foco: Apoio à decisão tática para PRF, DNIT e concessionárias",
        ],
        border_color=UFAL_BLUE, bg_color=BLUE_BG, title_size=13, body_size=11.5,
    )
    add_card(
        s1, 6.82, 3.98, 6.09, 2.55,
        "Solução Entregue (Ponta a Ponta)",
        items=[
            "Estatística + ML: Holm-Bonferroni + XGBoost (Cenários A e B)",
            "Espacial + XAI: DBSCAN Haversine (29 blackspots AL) + TreeSHAP",
            "Extra (+1 a +2 pts): Dashboard HTML5, Folium, Simulador e LLM",
        ],
        border_color=GREEN_BRAND, bg_color=GREEN_BG, title_size=13, body_size=11.5,
    )

    tb_f = s1.shapes.add_textbox(Inches(0.42), Inches(6.85), Inches(12.49), Inches(0.35))
    pf = tb_f.text_frame.paragraphs[0]
    pf.alignment = PP_ALIGN.CENTER
    rf = pf.add_run()
    rf.text = "Maceió – AL – Brasil • Projeto Final de Ciência de Dados • Semestre 2026.1"
    rf.font.name = FONT_FAMILY
    rf.font.size = Pt(10.5)
    rf.font.color.rgb = MUTED_TEXT

    # ==========================================================================
    # S2: PITCH — O PROBLEMA & URGÊNCIA
    # ==========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header_footer(
        s2, 2, "Pitch Executivo (5 min)",
        "O Problema & Urgência: Alagoas tem quase 2x a Letalidade Nacional",
        "Bloco 1: Pitch Executivo (5 min) • Diagnóstico de Impacto Social e Operacional",
        accent=RED_BRAND,
    )
    add_kpi(s2, 0.42, 1.25, 2.95, 1.38, "72.529", "Ocorrências PRF no Brasil (2025)", UFAL_BLUE, BLUE_BG)
    add_kpi(s2, 3.58, 1.25, 2.95, 1.38, "6.043", "Mortos no Brasil (7,18% fatais)", RED_BRAND, RED_BG)
    add_kpi(s2, 6.74, 1.25, 3.00, 1.38, "13,67%", "Letalidade em Alagoas (96 óbitos / 629)", RED_BRAND, RED_BG)
    add_kpi(s2, 9.95, 1.25, 2.96, 1.38, "40,54%", "Graves ou Fatais em AL (vs. 28,25% BR)", AMBER_BRAND, AMBER_BG)

    add_card(
        s2, 0.42, 2.86, 6.72, 4.05,
        "Por que agir agora em Alagoas?",
        items=[
            "Risco estadual dobrado: Alagoas registra 13,67% de sinistros fatais frente a 7,18% no Brasil (OR = 2,06; p_Holm = 9,78e-10).",
            "Concentração em 3 eixos: BR-101 (254 ocorr., 31 óbitos), BR-316 (177 ocorr., 27 óbitos) e BR-104 (130 ocorr., 16 óbitos).",
            "Pressão hospitalar: 20.018 feridos graves no país (231 em AL) sobrecarregam equipes SAMU/PRF e leitos de trauma.",
        ],
        border_color=RED_BRAND, bg_color=RED_BG, title_size=13.5, body_size=11.5,
    )
    add_card(
        s2, 7.36, 2.86, 5.55, 4.05,
        "A Dor do Gestor Viário",
        items=[
            "Viaturas, radares e ambulâncias possuem orçamento e efetivo limitados.",
            "Escalas fixas em horário comercial ignoram janelas de pico letal na madrugada.",
            "Pergunta central: Onde, quando e como alocar patrulha, engenharia e resgate para salvar mais vidas com o mesmo efetivo?",
        ],
        border_color=UFAL_BLUE, bg_color=BLUE_BG, title_size=13.5, body_size=11.5,
    )

    # ==========================================================================
    # S3: PITCH — OPORTUNIDADE & EVIDÊNCIAS
    # ==========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header_footer(
        s3, 3, "Pitch Executivo (5 min)",
        "Oportunidade & Evidências: O Risco Não é Aleatório",
        "Bloco 1: Pitch Executivo (5 min) • Três Alavancas Estruturais Validadas com p_Holm < 0,001",
        accent=AMBER_BRAND,
    )
    add_card(
        s3, 0.42, 1.24, 4.02, 4.15,
        "1. Infraestrutura: Pista Simples",
        highlight_metric="OR = 2,21",
        highlight_sub="IC 95% [2,08; 2,34] • p_Holm = 1,94e-156",
        items=[
            "Letalidade de 9,86% em pista simples vs. 4,73% em dupla/múltipla.",
            "Em AL, 61,84% dos sinistros ocorrem em pista simples (vs. 47,77% BR).",
            "Curvas/declives elevam o risco para 8,79% (OR = 1,40).",
        ],
        border_color=RED_BRAND, bg_color=RED_BG, title_size=13, body_size=11,
    )
    add_card(
        s3, 4.65, 1.24, 4.02, 4.15,
        "2. Tempo: Noite & Madrugada",
        highlight_metric="OR = 2,10",
        highlight_sub="IC 95% [1,98; 2,22] • p_Holm = 1,55e-147",
        items=[
            "Plena Noite + Amanhecer: 10,30% fatais vs. 5,20% dia/anoitecer.",
            "Madrugada (00h–05h) tem menor volume, mas o pico absoluto de letalidade.",
            "Fins de semana sobem mortalidade para 8,56% vs. 6,54% (OR = 1,34).",
        ],
        border_color=AMBER_BRAND, bg_color=AMBER_BG, title_size=13, body_size=11,
    )
    add_card(
        s3, 8.88, 1.24, 4.03, 4.15,
        "3. Rural, Frontal & Pedestre",
        highlight_metric="OR = 8,87",
        highlight_sub="IC 95% [8,35; 9,43] • p_Holm ≈ 0",
        items=[
            "Colisão frontal + atropelamento: 29,48% fatais vs. 4,50% demais tipos.",
            "Zona rural: 9,11% vs. 4,62% urbana (OR = 2,07); neblina 10,85%.",
            "Clima 'Ignorado': 9,90% fatais (OR = 1,43) — omissão não aleatória.",
        ],
        border_color=UFAL_BLUE, bg_color=BLUE_BG, title_size=13, body_size=11,
    )
    add_card(
        s3, 0.42, 5.58, 12.49, 1.38,
        "Conclusão Executiva da Oportunidade",
        body_text=(
            "A combinação de pista simples + madrugada/noite + zona rural explica a disparidade de Alagoas e "
            "viabiliza intervenções cirúrgicas tanto na prevenção (Cenário A) quanto na triagem imediata pós-chamado (Cenário B)."
        ),
        border_color=GREEN_BRAND, bg_color=GREEN_BG, title_size=12.5, body_size=11.5,
    )

    # ==========================================================================
    # S4: PITCH — SOLUÇÃO INTEGRADA
    # ==========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header_footer(
        s4, 4, "Pitch Executivo (5 min)",
        "Solução Integrada: Do Boletim PRF à Decisão em Tempo Real",
        "Bloco 1: Pitch Executivo (5 min) • Arquitetura Analítica e Produto Operacional",
        accent=UFAL_BLUE,
    )
    add_card(
        s4, 0.42, 1.25, 6.10, 2.85,
        "1. Motor Preditivo Dual (XGBoost Cenários A e B)",
        items=[
            "Cenário A (Pré-Sinistro, 143 atrib.): estima risco grave/fatal apenas com via, local, clima e hora (ROC Q4 = 0,6224; fatal = 0,7259).",
            "Cenário B (Pós-Chamado, 206 atrib.): inclui veículos, tipo e causa para despacho emergencial (ROC Q4 = 0,7088; fatal = 0,8362).",
        ],
        border_color=UFAL_BLUE, bg_color=BLUE_BG, title_size=13, body_size=11,
    )
    add_card(
        s4, 0.42, 4.30, 6.10, 2.65,
        "2. Explicabilidade TreeSHAP (Confiança do Gestor)",
        items=[
            "Traduz cada alerta em contribuições aditivas reais (log-odds), eliminando a 'caixa-preta'.",
            "Permite auditar por que um trecho ou chamado foi priorizado antes de despachar recursos.",
        ],
        border_color=GREEN_BRAND, bg_color=GREEN_BG, title_size=13, body_size=11,
    )
    add_card(
        s4, 6.80, 1.25, 6.11, 2.85,
        "3. Mapeamento Espacial DBSCAN Haversine",
        items=[
            "Detecta 330 blackspots no Brasil (Silhouette = 0,5304) e 29 blackspots em Alagoas (Silhouette = 0,6554).",
            "Os 29 trechos alagoanos capturam 51,04% dos óbitos estaduais (49 de 96) e 64,39% das ocorrências.",
        ],
        border_color=RED_BRAND, bg_color=RED_BG, title_size=13, body_size=11,
    )
    add_card(
        s4, 6.80, 4.30, 6.11, 2.65,
        "4. Produto Extra: Dashboard HTML5 + Simulador + LLM",
        items=[
            "Mapa Folium + /api/simular: risco calibrado por trecho/horário e barras TreeSHAP ao vivo.",
            "Briefing LLM (/api/resumo_llm): gera plano tático em 4 tópicos via llama.cpp offline.",
        ],
        border_color=AMBER_BRAND, bg_color=AMBER_BG, title_size=13, body_size=11,
    )

    # ==========================================================================
    # S5: PITCH — DECISÕES RECOMENDADAS (4 INSIGHTS ACIONÁVEIS)
    # ==========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header_footer(
        s5, 5, "Pitch Executivo (5 min)",
        "Decisões Recomendadas: 4 Insights Acionáveis para PRF, DNIT e SAMU",
        "Bloco 1: Pitch Executivo (5 min) • Padrão → Interpretação → Ação Prática → Sustentação",
        accent=GREEN_BRAND,
    )
    add_card(
        s5, 0.42, 1.25, 6.10, 2.78,
        "Insight 01: Engenharia em Pista Simples (Foco AL)",
        items=[
            "Ação: Instalar tachões reflexivos, sonorizadores, radares fixos e fiscalizar ultrapassagens nos 29 blackspots de AL — começando por #1 BR-316 km 255–272 (Satuba, 48 ocorr., 9 óbitos).",
            "Base: OR = 2,21 (pista simples), DBSCAN (Silh. = 0,6554) e TreeSHAP.",
        ],
        border_color=RED_BRAND, bg_color=RED_BG, title_size=12.5, body_size=10.5,
    )
    add_card(
        s5, 6.80, 1.25, 6.11, 2.78,
        "Insight 02: Realocação de Patrulhamento Noturno / FDS",
        items=[
            "Ação: Transferir >= 25% das horas de patrulhamento móvel e posicionamento SAMU/PRF para a janela 22h–05h e sextas à noite até domingo, guiados pelo Cenário A + briefing LLM.",
            "Base: OR = 2,10 (noite), Heatmap 00h–05h e Recall Q4 = 79,8%.",
        ],
        border_color=AMBER_BRAND, bg_color=AMBER_BG, title_size=12.5, body_size=10.5,
    )
    add_card(
        s5, 0.42, 4.22, 6.10, 2.78,
        "Insight 03: Triagem Rural & Travessias de Pedestres",
        items=[
            "Ação: Acionar UTI móvel/aeromédico via XGBoost Cenário B em chamados rurais de atropelamento ou colisão frontal; iluminar travessias em Messias, Junqueiro e Santana do Ipanema.",
            "Base: OR = 8,87 (frontal/pedestre) e Cenário B PR-AUC = 0,5285.",
        ],
        border_color=UFAL_BLUE, bg_color=BLUE_BG, title_size=12.5, body_size=10.5,
    )
    add_card(
        s5, 6.80, 4.22, 6.11, 2.78,
        "Insight 04: Qualidade do Boletim Eletrônico PRF",
        items=[
            "Ação: Manter clima 'Ignorado' como categoria explícita (9,90% fatal, OR = 1,43); bloquear categorias espúrias (Neve), exigir classe com mortos > 0 e preencher clima via API geo.",
            "Base: Auditoria (id=652519, 3.823 somas) e H4a/H4b Holm-Bonferroni.",
        ],
        border_color=GREEN_BRAND, bg_color=GREEN_BG, title_size=12.5, body_size=10.5,
    )

    # ==========================================================================
    # S6: PITCH — IMPACTO ESPERADO & KPIs
    # ==========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header_footer(
        s6, 6, "Pitch Executivo (5 min)",
        "Impacto Esperado & Metas (KPIs) Auditáveis",
        "Bloco 1: Pitch Executivo (5 min) • Como o Gestor Medirá o Sucesso de Cada Decisão",
        accent=GREEN_BRAND,
    )
    tbl_s6 = s6.shapes.add_table(5, 4, Inches(0.42), Inches(1.25), Inches(12.49), Inches(3.85)).table
    style_table(
        tbl_s6,
        [2.65, 1.85, 4.00, 3.99],
        ["Frente / Insight", "Horizonte", "Indicadores Acompanhados", "Critério Objetivo de Sucesso"],
        [
            ["01. Blackspots AL (29 trechos)", "6 meses (antes/depois)", "Taxa de graves/fatais e frontais por km; velocidade média e autuações.", "-15% graves/fatais e -20% óbitos nos 29 blackspots (sem migração adjacente)."],
            ["02. Escala 22h–05h & FDS", "90 dias (trimestral)", "Letalidade 22h–05h/FDS; tempo-resposta da viatura; testes de etilômetro.", "-12% proporção de fatais noturnos/FDS; hora-homem extra <= 10%."],
            ["03. Triagem Cenário B & Rural", "6 meses", "Sobrevida em graves/fatais; sensibilidade da triagem; atropelamentos rurais.", ">= 75% cobertura prioritária em casos reais G/F e -18% óbitos em travessias."],
            ["04. Boletim Eletrônico PRF", "120 dias", "% clima 'Ignorado' e erros de soma; concordância com API meteorológica.", "-50% campos 'Ignorado' em graves/fatais e zero óbitos sem classificação."],
        ],
        font_pt=10.5,
    )
    add_card(
        s6, 0.42, 5.32, 12.49, 1.65,
        "Valor Prático da Solução (Fechamento do Pitch)",
        body_text=(
            "Em Alagoas, atuar nos 29 blackspots (64,39% dos sinistros) atinge mais da metade dos óbitos estaduais (51,04%). "
            "Na malha rural dispersa, onde não há concentração espacial suficiente para o DBSCAN, o motor XGBoost + TreeSHAP + LLM "
            "garante triagem imediata de alta sensibilidade para o despacho pré-hospitalar."
        ),
        border_color=UFAL_BLUE, bg_color=BLUE_BG, title_size=12.5, body_size=11.0,
    )

    # ==========================================================================
    # S7: DIVISÓRIA / AGENDA TÉCNICA
    # ==========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header_footer(
        s7, 7, "Agenda Técnica",
        "Bloco 2: Apresentação Técnica (15 min) — Roteiro Metodológico",
        "Transição do Pitch Executivo para o Aprofundamento Científico e Experimental",
        accent=UFAL_BLUE,
    )
    add_card(
        s7, 0.42, 1.28, 6.10, 2.75,
        "1. Base de Dados & Preparação (Slides 8–9)",
        items=[
            "Auditoria do datatran2025.csv (72.529 × 30 -> 72.529 × 71).",
            "Tratamento de anomalias (id=652519, Neve, br=0, Ignorado).",
            "Engenharia de atributos e protocolo anti-leakage (Cenários A e B).",
        ],
        border_color=UFAL_BLUE, bg_color=BLUE_BG, title_size=13, body_size=11,
    )
    add_card(
        s7, 0.42, 4.22, 6.10, 2.75,
        "2. EDA & Inferência Estatística (Slides 10–12)",
        items=[
            "Contraste Brasil vs. Alagoas (Fig. 1).",
            "Testes Qui-quadrado, OR (IC 95%), Mann-Whitney e Holm-Bonferroni (Fig. 2).",
            "Padrão temporal Dia x Hora — descompasso volume vs. letalidade (Fig. 3).",
        ],
        border_color=AMBER_BRAND, bg_color=AMBER_BG, title_size=13, body_size=11,
    )
    add_card(
        s7, 6.80, 1.28, 6.11, 2.75,
        "3. Modelagem, Validação & XAI (Slides 13–15)",
        items=[
            "6 modelos com 5-Fold CV (Q1–Q3) + Teste Temporal cego (Q4).",
            "Por que PR-AUC é crítica e comparação em Q4 (Fig. 4).",
            "Explicabilidade global e local TreeSHAP + caso real AL (Figs. 5–6).",
        ],
        border_color=GREEN_BRAND, bg_color=GREEN_BG, title_size=13, body_size=11,
    )
    add_card(
        s7, 6.80, 4.22, 6.11, 2.75,
        "4. DBSCAN, Extras & Limitações (Slides 16–19)",
        items=[
            "DBSCAN Haversine BR (330) vs. AL (29 clusters, Fig. 7).",
            "Recursos extras (+1 a +2 pts): Dashboard, Folium, API e LLM.",
            "Limitações críticas (chaining, VDM) e justificativa da decisão final.",
        ],
        border_color=RED_BRAND, bg_color=RED_BG, title_size=13, body_size=11,
    )

    # ==========================================================================
    # S8: BASE PRF 2025 & AUDITORIA
    # ==========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header_footer(
        s8, 8, "Base e Auditoria",
        "Base PRF 2025: Expansão (72.529 x 30 -> 72.529 x 71) & Auditoria",
        "Bloco 2: Apresentação Técnica • Diagnóstico de Qualidade e Saneamento Determinístico",
        accent=UFAL_BLUE,
    )
    add_card(
        s8, 0.42, 1.25, 6.55, 5.72,
        "Achados de Auditoria em datatran2025.csv (latin1, ';')",
        items=[
            "Integridade: 0 IDs duplicados; 0 coordenadas fora da bbox BR/AL; vírgula decimal convertida sem NaNs em km, latitude e longitude.",
            "Alvo ausente (id=652519): Penaforte/CE (BR-116 km 546,2) com mortos=1, feridos=1 e classificação nula -> imputado para Com Vítimas Fatais.",
            "Categoria espúria 'Neve': 1 registro em Frutal/MG -> reclassificado para Outros/Raro.",
            "br=0 (167 casos): 100% com km=0 e sentido_via='Não Informado' -> flag rodovia_nao_identificada e BR-000 (Não Id.).",
            "Clima 'Ignorado' (1.000 casos): mantido como categoria explícita + flag clima_ignorado.",
        ],
        border_color=UFAL_BLUE, bg_color=BLUE_BG, title_size=13, body_size=11,
    )
    add_card(
        s8, 7.18, 1.25, 5.73, 5.72,
        "Consistência & Decomposição de Atributos",
        items=[
            "Contagem de vítimas: feridos = feridos_leves + feridos_graves com 0 divergências; porém 3.823 divergências entre pessoas e soma dos desfechos.",
            "Nulos administrativos: regional (2), delegacia (22), uop (38) preenchidos com 'Não Informado' + flag uop_ausente (0 nulos finais).",
            "tracado_via (605 combinações): decomposto via regex entre delimitadores ';' em 12 flags binárias (reta, curva, declive, aclive, ponte, interseção, etc.) + n_elementos_tracado.",
        ],
        border_color=AMBER_BRAND, bg_color=AMBER_BG, title_size=13, body_size=11,
    )

    # ==========================================================================
    # S9: ENGENHARIA DE ATRIBUTOS & ANTI-LEAKAGE
    # ==========================================================================
    s9 = prs.slides.add_slide(blank)
    add_header_footer(
        s9, 9, "Base e Auditoria",
        "Engenharia de Atributos & Protocolo Anti-Leakage",
        "Bloco 2: Apresentação Técnica • Separação Operacional entre Pré-Sinistro e Pós-Chamado",
        accent=UFAL_BLUE,
    )
    add_card(
        s9, 0.42, 1.25, 6.08, 5.72,
        "Atributos Derivados sem Vazamento",
        items=[
            "Ciclicidade horária: hora_sin = sin(2*pi*h/24) e hora_cos = cos(2*pi*h/24) preservam continuidade entre 23h e 00h.",
            "Janelas operacionais: fim_de_semana, periodo_estendido_fds (sexta >= 18h + sáb/dom) e madrugada_ou_noite.",
            "Espaciais e viários: regiao, zona_rural (uso_solo='Não'), pista_simples e possui_curva_ou_inclinacao.",
            "Alvos binários: alvo_grave_fatal (28,25%) e alvo_fatal (7,18%), além de severidade_ord (0 a 3) para testes não paramétricos.",
        ],
        border_color=UFAL_BLUE, bg_color=BLUE_BG, title_size=13, body_size=11,
    )
    add_card(
        s9, 6.76, 1.25, 6.15, 2.30,
        "Barreira Estrita Anti-Leakage (Colunas Proibidas)",
        body_text=(
            "Removidas integralmente da matriz X: classificacao_acidente, mortos, feridos, feridos_graves, "
            "feridos_leves, ilesos, ignorados, pessoas, severidade_ord e total_vitimas_graves_fatais."
        ),
        border_color=RED_BRAND, bg_color=RED_BG, title_size=13, body_size=11,
    )
    add_card(
        s9, 6.76, 3.75, 6.15, 3.22,
        "Dois Cenários Operacionais Realistas",
        items=[
            "Cenário A (Pré-Sinistro — 143 colunas OHE): apenas hora, local, rodovia, clima e geometria. Uso: escala preventiva de viaturas.",
            "Cenário B (Pós-Chamado — 206 colunas OHE): adiciona veiculos, tipo_acidente e causa_acidente. Uso: despacho SAMU/aeromédico.",
        ],
        border_color=GREEN_BRAND, bg_color=GREEN_BG, title_size=13, body_size=11,
    )

    # ==========================================================================
    # S10: ESTATÍSTICA DESCRITIVA & BR VS AL
    # ==========================================================================
    s10 = prs.slides.add_slide(blank)
    add_header_footer(
        s10, 10, "EDA e Inferência",
        "Estatística Descritiva: Brasil vs. Alagoas",
        "Bloco 2: Apresentação Técnica • Contrastes Regionais e Composição de Risco",
        accent=AMBER_BRAND,
    )
    add_image_fit(s10, FIG_DIR / "fig01_eda_letalidade_ufs_br_al.png", 0.42, 1.15, 12.49, 4.15)
    add_card(
        s10, 0.42, 5.42, 6.10, 1.60,
        "Métricas Descritivas Brasil (n = 72.529)",
        body_text="Média (DP) / Mediana: veiculos = 2,00 (1,13) / 2,0; pessoas = 2,60 (2,26) / 2,0; km = 260,0 (227,9) / 192,5; mortos = 0,083; feridos_graves = 0,276.",
        border_color=UFAL_BLUE, bg_color=BLUE_BG, title_size=12, body_size=10.2,
    )
    add_card(
        s10, 6.80, 5.42, 6.11, 1.60,
        "Por que Alagoas tem 13,67% vs. 7,18% BR?",
        body_text="Exposição estrutural AL vs. BR: Pista simples 61,84% vs. 47,77%; Zona rural 73,61% vs. 57,00%; Pedestres 5,72% vs. 4,20%. Letalidade AL em pista simples chega a 15,42%.",
        border_color=RED_BRAND, bg_color=RED_BG, title_size=12, body_size=10.2,
    )

    # ==========================================================================
    # S11: INFERÊNCIA ESTATÍSTICA H1-H4 + AL
    # ==========================================================================
    s11 = prs.slides.add_slide(blank)
    add_header_footer(
        s11, 11, "EDA e Inferência",
        "Inferência Estatística (H1–H4 + Alagoas) com Correção Holm-Bonferroni",
        "Bloco 2: Apresentação Técnica • Qui-quadrado, Odds Ratio (IC 95%) e Mann-Whitney",
        accent=AMBER_BRAND,
    )
    tbl_s11 = s11.shapes.add_table(10, 5, Inches(0.42), Inches(1.20), Inches(6.65), Inches(4.05)).table
    style_table(
        tbl_s11,
        [1.55, 1.50, 1.65, 0.75, 1.20],
        ["Hipótese", "Exp. vs Ref.", "OR [IC 95%]", "V", "p_Holm"],
        [
            ["H1a Simples", "9,86% vs 4,73%", "2,21 [2,08;2,34]", "0,099", "1,9e-156"],
            ["H1b Curva", "8,79% vs 6,45%", "1,40 [1,32;1,48]", "0,042", "7,1e-29"],
            ["H2a Noite", "10,30% vs 5,20%", "2,10 [1,98;2,22]", "0,096", "1,5e-147"],
            ["H2b FDS", "8,56% vs 6,54%", "1,34 [1,26;1,42]", "0,036", "1,1e-21"],
            ["H3a Rural", "9,11% vs 4,62%", "2,07 [1,94;2,20]", "0,086", "1,3e-117"],
            ["H3b Neblina", "10,85% vs 7,16%", "1,58 [1,21;2,07]", "0,012", "1,6e-03"],
            ["H3c Front/Ped", "29,48% vs 4,50%", "8,87 [8,35;9,43]", "0,300", "~ 0"],
            ["H4a Ignorado", "9,90% vs 7,15%", "1,43 [1,16;1,76]", "0,012", "1,6e-03"],
            ["H(AL) AL vs BR", "13,67% vs 7,13%", "2,06 [1,64;2,60]", "0,024", "9,8e-10"],
        ],
        font_pt=9.2,
    )
    add_card(
        s11, 0.42, 5.40, 6.65, 1.62,
        "Validação de H4b (Quebra de MCAR) & Multigrupo",
        body_text="Clima 'Ignorado' ocorre 62,80% em zona rural vs. 57,06% informado (OR=1,27, p_Holm=8,14e-04). Kruskal-Wallis: tipo_pista (H=580,2) e regiao (H=452,3), p<1e-95.",
        border_color=GREEN_BRAND, bg_color=GREEN_BG, title_size=11.5, body_size=9.8,
    )
    add_image_fit(s11, FIG_DIR / "fig02_eda_fatores_hipoteses.png", 7.22, 1.20, 5.70, 5.82)

    # ==========================================================================
    # S12: PADRÃO TEMPORAL CRÍTICO — HEATMAP DIA x HORA
    # ==========================================================================
    s12 = prs.slides.add_slide(blank)
    add_header_footer(
        s12, 12, "EDA e Inferência",
        "Padrão Temporal Crítico: Descompasso entre Volume e Letalidade",
        "Bloco 2: Apresentação Técnica • Heatmap Dia da Semana x Hora do Dia (00h–23h)",
        accent=AMBER_BRAND,
    )
    add_image_fit(s12, FIG_DIR / "fig03_eda_heatmap_dia_hora.png", 0.42, 1.15, 12.49, 4.45)
    add_card(
        s12, 0.42, 5.72, 12.49, 1.32,
        "Implicação Operacional Direta (Sustentação do Insight 02)",
        body_text=(
            "Painel (a) Volume: concentra-se nos picos diurnos de deslocamento (07h–08h e 17h–19h, sobretudo sexta e domingo). "
            "Painel (b) Letalidade: inverte-se radicalmente na madrugada (00h–05h), atingindo taxas >16–18% por fadiga, excesso de velocidade e menor prontidão de socorro."
        ),
        border_color=AMBER_BRAND, bg_color=AMBER_BG, title_size=12, body_size=10.5,
    )

    # ==========================================================================
    # S13: ESTRATÉGIA DE MODELAGEM & DUPLA VALIDAÇÃO
    # ==========================================================================
    s13 = prs.slides.add_slide(blank)
    add_header_footer(
        s13, 13, "Modelagem e SHAP",
        "Estratégia de Modelagem & Protocolo de Dupla Validação",
        "Bloco 2: Apresentação Técnica • 6 Famílias de Modelos, Desbalanceamento e Por que PR-AUC",
        accent=GREEN_BRAND,
    )
    add_card(
        s13, 0.42, 1.25, 6.08, 5.72,
        "6 Modelos Supervisionados Comparados",
        items=[
            "Baseline: DummyClassifier (classe majoritária).",
            "Lineares / Árvore: Regressão Logística (class_weight='balanced') e Árvore de Decisão (max_depth=8).",
            "Ensembles: Random Forest (140 árvores), XGBoost (hist, scale_pos_weight, eval_metric='aucpr') e LightGBM (balanced).",
            "Pré-processamento fitado apenas no treino: StandardScaler + OneHotEncoder(min_frequency=80) evitando vazamento.",
        ],
        border_color=UFAL_BLUE, bg_color=BLUE_BG, title_size=13, body_size=11,
    )
    add_card(
        s13, 6.76, 1.25, 6.15, 3.15,
        "Dupla Validação (Zero Vazamento Temporal)",
        items=[
            "1. 5-Fold Stratified CV em Q1–Q3 (n=53.280, Jan–Set 2025): avalia variância e estabilidade.",
            "2. Validação Temporal Prospectiva cega em Q4 (n=19.249, Out–Dez 2025): simula produção futura.",
            "3. Calibração de limiar F1: otimizado apenas na janela Ago–Set, aplicado fixo no teste Q4.",
        ],
        border_color=GREEN_BRAND, bg_color=GREEN_BG, title_size=13, body_size=10.8,
    )
    add_card(
        s13, 6.76, 4.58, 6.15, 2.39,
        "Por que PR-AUC é Crítica no Desbalanceamento?",
        body_text=(
            "Com 28,25% graves/fatais e 7,18% fatais (Q4: 6,99%), o Dummy atinge 93,01% de acurácia com Recall = 0%. "
            "A PR-AUC isola o ganho real de precisão e revocação sobre a classe minoritária frente à prevalência base."
        ),
        border_color=RED_BRAND, bg_color=RED_BG, title_size=13, body_size=10.8,
    )

    # ==========================================================================
    # S14: COMPARAÇÃO DE MODELOS EM Q4 — CENÁRIOS A E B
    # ==========================================================================
    s14 = prs.slides.add_slide(blank)
    add_header_footer(
        s14, 14, "Modelagem e SHAP",
        "Comparação de Modelos em Teste Prospectivo Q4 (n = 19.249)",
        "Bloco 2: Apresentação Técnica • XGBoost (Cenários A e B) Supera Baselines em ROC-AUC, PR-AUC e F1",
        accent=GREEN_BRAND,
    )
    tbl_s14 = s14.shapes.add_table(7, 7, Inches(0.42), Inches(1.22), Inches(6.65), Inches(2.85)).table
    style_table(
        tbl_s14,
        [1.85, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80],
        ["Modelo (Q4 G/F)", "A ROC", "A PR", "A F1*", "B ROC", "B PR", "B F1*"],
        [
            ["Dummy (Base)", "0,500", "0,283", "0,000", "0,500", "0,283", "0,000"],
            ["Reg. Logística", "0,615", "0,383", "0,458", "0,703", "0,517", "0,503"],
            ["Árvore Decisão", "0,598", "0,367", "0,448", "0,681", "0,484", "0,483"],
            ["Random Forest", "0,616", "0,388", "0,459", "0,695", "0,509", "0,493"],
            ["XGBoost (Campeão)", "0,622", "0,395", "0,460", "0,709", "0,529", "0,507"],
            ["LightGBM", "0,621", "0,395", "0,459", "0,708", "0,526", "0,507"],
        ],
        font_pt=9.2,
        highlight_row=5,
    )
    add_card(
        s14, 0.42, 4.24, 6.65, 2.75,
        "Destaques Quantitativos (XGBoost em Q4)",
        items=[
            "Cenário A (G/F): ROC 0,6224, PR 0,3949 (+40% vs. base 0,2825), Recall 79,77% (limiar 0,4157).",
            "Cenário B (G/F): ROC 0,7088, PR 0,5285 (+87% vs. base), Precisão 42,40%, Recall 63,09%, Brier 0,2096.",
            "Alvo Fatal (alvo_fatal, base 0,0699): ROC 0,7259 / PR 0,1877 (Cen. A) e ROC 0,8362 / PR 0,3527 (Cen. B — 5,0x baseline).",
        ],
        border_color=UFAL_BLUE, bg_color=BLUE_BG, title_size=12, body_size=10.2,
    )
    add_image_fit(s14, FIG_DIR / "fig04_modelagem_roc_pr_comparacao.png", 7.20, 1.22, 5.72, 5.77)

    # ==========================================================================
    # S15: EXPLICABILIDADE GLOBAL & LOCAL TREESHAP
    # ==========================================================================
    s15 = prs.slides.add_slide(blank)
    add_header_footer(
        s15, 15, "Modelagem e SHAP",
        "Explicabilidade Global & Local TreeSHAP (+ Caso Real em Alagoas)",
        "Bloco 2: Apresentação Técnica • Fatores Estruturais vs. Triagem e Auditoria do Caso ID 726670",
        accent=GREEN_BRAND,
    )
    add_image_fit(s15, FIG_DIR / "fig05_shap_importancia_cenario_a_b.png", 0.42, 1.15, 6.15, 3.05)
    add_image_fit(s15, FIG_DIR / "fig06_matriz_confusao_e_caso_alagoas.png", 6.75, 1.15, 6.16, 3.05)

    add_card(
        s15, 0.42, 4.35, 6.15, 2.65,
        "Importância Global TreeSHAP (Mean |SHAP|)",
        items=[
            "Cenário A: latitude (0,179), pista_simples (0,142), hora_cos (0,104), km (0,069), longitude (0,065).",
            "Cenário B: latitude (0,174), Colisão frontal (0,155), Atropelamento de Pedestre (0,140), Incêndio (0,135, protetor), veiculos (0,134).",
        ],
        border_color=UFAL_BLUE, bg_color=BLUE_BG, title_size=12, body_size=10.3,
    )
    add_card(
        s15, 6.75, 4.35, 6.16, 2.65,
        "Caso Real Q4 Alagoas (ID 726670 — Junqueiro)",
        items=[
            "Contexto: 22/10/2025, 05h20, BR-101 km 187,9, Pista Simples, Atropelamento de Pedestre (Real: Com Vítimas Fatais).",
            "Predição Cenário B: 92,12% • Drivers SHAP: Atropelamento (+1,481), veiculos (+0,315), latitude (+0,195), Pedestre na pista (+0,161).",
        ],
        border_color=RED_BRAND, bg_color=RED_BG, title_size=12, body_size=10.3,
    )

    # ==========================================================================
    # S16: DBSCAN HAVERSINE — BR VS AL
    # ==========================================================================
    s16 = prs.slides.add_slide(blank)
    add_header_footer(
        s16, 16, "DBSCAN e Extras",
        "DBSCAN Haversine: Brasil (330 Clusters) vs. Alagoas (29 Clusters)",
        "Bloco 2: Apresentação Técnica • 51,04% dos Óbitos Alagoanos Concentrados em 29 Trechos Críticos",
        accent=RED_BRAND,
    )
    add_image_fit(s16, FIG_DIR / "fig07_dbscan_blackspots_alagoas.png", 0.42, 1.15, 12.49, 3.30)
    add_card(
        s16, 0.42, 4.58, 4.60, 2.42,
        "Escala Nacional vs. Estadual",
        items=[
            "BR (eps=1,5 km, min=20): 330 clusters; 47,40% sinistros; 21,63% óbitos (Silhouette = 0,5304).",
            "AL (eps=1,5 km, min=5): 29 clusters; 64,39% sinistros (405); 51,04% óbitos (49/96); Silhouette = 0,6554.",
        ],
        border_color=UFAL_BLUE, bg_color=BLUE_BG, title_size=12, body_size=10.2,
    )
    tbl_s16 = s16.shapes.add_table(4, 6, Inches(5.22), Inches(4.58), Inches(7.69), Inches(1.88)).table
    style_table(
        tbl_s16,
        [0.55, 3.44, 0.90, 0.90, 0.95, 0.95],
        ["#", "Trecho / Município (AL)", "Ocorr.", "Mortos", "G/F", "Score"],
        [
            ["#1", "BR-316 km 255–271,9 (Satuba)", "48", "9", "33,33%", "93,0"],
            ["#2", "BR-104 km 73–93,5 (Rio Largo)", "57", "4", "35,09%", "92,5"],
            ["#3", "BR-104 km 33–37,2 (União dos Palm.)", "20", "2", "55,00%", "44,0"],
        ],
        header_bg=RED_BRAND, font_pt=9.5,
    )
    tb_note16 = s16.shapes.add_textbox(Inches(5.22), Inches(6.52), Inches(7.69), Inches(0.50))
    tf16 = tb_note16.text_frame
    tf16.word_wrap = True
    p16 = tf16.paragraphs[0]
    r16 = p16.add_run()
    r16.text = "Score = 5*mortos + 2*feridos_graves + 0,5*ocorrências • #1 Satuba: Pista Simples, 68,8% rural, Frontal. #3 União: 60% noturno, 45% FDS."
    r16.font.name = FONT_FAMILY
    r16.font.size = Pt(9.2)
    r16.font.color.rgb = MUTED_TEXT

    # ==========================================================================
    # S17: RECURSOS EXTRAS (+1 A +2 PTS)
    # ==========================================================================
    s17 = prs.slides.add_slide(blank)
    add_header_footer(
        s17, 17, "DBSCAN e Extras",
        "Recursos Extras (+1,0 a +2,0 pts): Dashboard, Folium, API e LLM",
        "Bloco 2: Apresentação Técnica • Módulo 05_dashboard_e_llm.py em Produção Local",
        accent=AMBER_BRAND,
    )
    add_card(
        s17, 0.42, 1.25, 6.10, 2.80,
        "1. Dashboard HTML5 & Mapa Folium Interativo",
        items=[
            "Dashboard_Executivo_PRF2025.html: consolida KPIs BR vs. AL, ranking dos 29 blackspots de AL, comparativo Q4 e os 4 insights acionáveis.",
            "mapa_blackspots_prf2025.html: camadas Folium separadas para 330 clusters BR e 29 clusters AL com popups de severidade.",
        ],
        border_color=UFAL_BLUE, bg_color=BLUE_BG, title_size=12.5, body_size=10.5,
    )
    add_card(
        s17, 0.42, 4.25, 6.10, 2.72,
        "2. Simulador ao Vivo (POST /api/simular)",
        items=[
            "Recebe UF, BR, km, pista, horário, clima, traçado e tipologia; geolocaliza via km_geo_lookup.json.",
            "Aplica calibração prior-shift e retorna probabilidade (Cenários A, B e Fatal) + barras TreeSHAP em tempo real.",
        ],
        border_color=GREEN_BRAND, bg_color=GREEN_BG, title_size=12.5, body_size=10.5,
    )
    add_card(
        s17, 6.80, 1.25, 6.11, 2.80,
        "3. Motor LLM Operacional (POST /api/resumo_llm)",
        items=[
            "Integrado ao llama.cpp offline (llama-3.2-3b-instruct Q4_K_M) com fallback estruturado auditado.",
            "Converte escore + drivers SHAP em Briefing Tático de 4 tópicos (<=110 palavras): Diagnóstico, Patrulhamento, Medida Viária e Meta 90 dias.",
        ],
        border_color=AMBER_BRAND, bg_color=AMBER_BG, title_size=12.5, body_size=10.5,
    )
    add_card(
        s17, 6.80, 4.25, 6.11, 2.72,
        "Exemplo Real Gerado (BR-316 km 260, Satuba/AL, 02h)",
        body_text=(
            "Saída: Risco Grave/Fatal 45,1% (Alerta ALTO) | Fatal 28,2% | Drivers SHAP: latitude (+0,270), "
            "hora_cos (+0,133), pista_simples (+0,128), BR-316 (+0,112) -> briefing tático gerado via llama.cpp offline."
        ),
        border_color=SLATE_LINE, bg_color=SLATE_BG, title_color=HERO_DARK, title_size=12.5, body_size=10.8,
    )

    # ==========================================================================
    # S18: LIMITAÇÕES CRÍTICAS
    # ==========================================================================
    s18 = prs.slides.add_slide(blank)
    add_header_footer(
        s18, 18, "Limitações e Decisão",
        "Limitações Críticas & Transparência Metodológica",
        "Bloco 2: Apresentação Técnica • Fronteiras da Análise e Cuidados na Implantação",
        accent=RED_BRAND,
    )
    add_card(
        s18, 0.42, 1.25, 6.10, 2.78,
        "1. Efeito Chaining do DBSCAN em Eixos Densos",
        items=[
            "Em rodovias metropolitanas contínuas (ex.: BR-101/SC em São José km 0,6–226,9 e Itajaí km 4,0–170,0), eps=1,5 km encadeia pontos sequenciais em megaclusters.",
            "Mitigação futura: usar HDBSCAN ou particionamento por extensão máxima em km.",
        ],
        border_color=RED_BRAND, bg_color=RED_BG, title_size=12.5, body_size=10.8,
    )
    add_card(
        s18, 0.42, 4.22, 6.10, 2.75,
        "2. Ausência de VDM (Volume Diário Médio)",
        items=[
            "A base PRF não informa fluxo veicular por trecho; logo, estimamos letalidade condicional por sinistro, não taxa de exposição por veículo-km.",
        ],
        border_color=AMBER_BRAND, bg_color=AMBER_BG, title_size=12.5, body_size=10.8,
    )
    add_card(
        s18, 6.80, 1.25, 6.11, 2.78,
        "3. Desbalanceamento & Teto Cenário A vs. B",
        items=[
            "No Cenário A (PR-AUC 0,3949), fatores humanos dinâmicos (velocidade, álcool, manobra) não estão disponíveis antes do sinistro.",
            "Exige calibração de limiar (Ago–Set) e recalibração periódica contra deriva temporal.",
        ],
        border_color=UFAL_BLUE, bg_color=BLUE_BG, title_size=12.5, body_size=10.8,
    )
    add_card(
        s18, 6.80, 4.22, 6.11, 2.75,
        "4. Subnotificação Rural & Omissão de Registro",
        items=[
            "Possível sub-registro de sinistros leves em trechos rurais distantes de postos PRF, além de 1.000 casos com clima 'Ignorado' (MNAR) e 3.823 divergências em pessoas.",
        ],
        border_color=SLATE_LINE, bg_color=SLATE_BG, title_color=HERO_DARK, title_size=12.5, body_size=10.8,
    )

    # ==========================================================================
    # S19: FECHAMENTO & JUSTIFICATIVA DA DECISÃO FINAL
    # ==========================================================================
    s19 = prs.slides.add_slide(blank)
    add_header_footer(
        s19, 19, "Limitações e Decisão",
        "Fechamento & Justificativa da Decisão Final",
        "Bloco 2: Apresentação Técnica • Evidência -> Decisão Integrada -> Impacto Mensurável",
        accent=UFAL_BLUE,
    )
    add_card(
        s19, 0.42, 1.25, 3.98, 4.05,
        "Evidência Consolidada",
        items=[
            "Alagoas tem 13,67% de letalidade vs. 7,18% BR (OR = 2,06).",
            "Pista simples (OR = 2,21), noite/madrugada (OR = 2,10) e frontal/pedestre (OR = 8,87).",
            "29 blackspots em AL retêm 51,04% dos óbitos; demais mortes são rurais dispersas.",
        ],
        border_color=RED_BRAND, bg_color=RED_BG, title_size=13, body_size=10.8,
    )
    add_card(
        s19, 4.62, 1.25, 4.08, 4.05,
        "Decisão Recomendada",
        items=[
            "Engenharia viária prioritária nos 29 blackspots AL (Satuba, Rio Largo, União dos Palmares).",
            "Escala móvel (>= 25%) para 22h–05h/FDS via Cenário A.",
            "Triagem SAMU/PRF via XGBoost Cenário B + TreeSHAP + LLM + validação no boletim.",
        ],
        border_color=UFAL_BLUE, bg_color=BLUE_BG, title_size=13, body_size=10.8,
    )
    add_card(
        s19, 8.92, 1.25, 3.99, 4.05,
        "Impacto & KPIs Alvo",
        items=[
            "-15% graves/fatais e -20% óbitos em 6 meses nos 29 blackspots.",
            "-12% sinistros fatais noturnos/FDS em 90 dias.",
            ">= 75% cobertura prioritária na triagem pós-chamado.",
            "-50% campos 'Ignorado' em 120 dias.",
        ],
        border_color=GREEN_BRAND, bg_color=GREEN_BG, title_size=13, body_size=10.8,
    )
    thanks = add_rect(s19, 0.42, 5.52, 12.49, 1.40, BLUE_BG, border_color=UFAL_BLUE, border_pt=1.4, rounded=True)
    tf_t = thanks.text_frame
    tf_t.vertical_anchor = MSO_ANCHOR.MIDDLE
    pt1 = tf_t.paragraphs[0]
    pt1.alignment = PP_ALIGN.CENTER
    rt1 = pt1.add_run()
    rt1.text = "Obrigado! Perguntas & Demonstração do Dashboard / Simulador"
    rt1.font.name = FONT_FAMILY
    rt1.font.size = Pt(16.5)
    rt1.font.bold = True
    rt1.font.color.rgb = UFAL_BLUE

    pt2 = tf_t.add_paragraph()
    pt2.alignment = PP_ALIGN.CENTER
    pt2.space_before = Pt(4)
    rt2 = pt2.add_run()
    rt2.text = "Robert Rodrigo Oliveira Costa • Instituto de Computação – UFAL • Semestre 2026.1"
    rt2.font.name = FONT_FAMILY
    rt2.font.size = Pt(11)
    rt2.font.color.rgb = TEXT_DARK

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    LOCAL_COPY_PPTX.parent.mkdir(parents=True, exist_ok=True)
    if Path(OUT_PPTX).resolve() != Path(LOCAL_COPY_PPTX).resolve(): shutil.copy2(OUT_PPTX, LOCAL_COPY_PPTX)
    print(f"PPTX gerado com sucesso: {OUT_PPTX} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build_presentation()
