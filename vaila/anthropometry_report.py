"""
================================================================================
Script: anthropometry_report.py
================================================================================

vailá - Multimodal Toolbox
© Paulo Santiago, Guilherme Cesar, Ligia Mochida, Bruno Bedo
https://github.com/vaila-multimodaltoolbox/vaila
Please see AUTHORS for contributors.

================================================================================
Author: Paulo Santiago
Version: 0.4.19
Created: 27 November 2026
Update Date: 09 December 2026

================================================================================
Description
================================================================================

Teaching outputs of the photo anthropometry module (``anthropometry_photos.py``),
built only from the files a run leaves in its ``processed_anthropometry_*``
folder (no neural network, so they can be rebuilt at any time with
``--rebuild-report DIR``):

* ``body_3d.html``: an interactive 3D mannequin (the fused, height-scaled MHR
  body) with every girth drawn as a tape band and every length / breadth /
  height as a bar, coloured by confidence and numbered like the tables.
  Plain WebGL written inline: no internet, no external library.
* ``body_3d_views.png``: front, left side, back and three-quarter renders of the
  same mannequin with the numbered tape paths (numpy + OpenCV painter's
  renderer, for print).
* ``relatorio_pt.html`` / ``report_en.html``: a self-contained teaching report
  (Portuguese / English): results in plain language, reference ranges (WHO,
  NICE, Gallagher 2000) with the uncertainty drawn on them, the 3D viewer, every
  measurement with how it was taken, every body-composition equation, the photo
  quality checks with how to improve the next capture, how the method works,
  limitations, glossary and references. Prints to PDF from any browser.

================================================================================
License
================================================================================

GNU Affero General Public License v3.0 - https://www.gnu.org/licenses/agpl-3.0.html
"""

from __future__ import annotations

import base64
import datetime
import html
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

LANGS = ("pt", "en")
REPORT_NAMES = {"pt": "relatorio_pt.html", "en": "report_en.html"}
VIEWER_NAME = "body_3d.html"
VIEWS_PNG_NAME = "body_3d_views.png"

#: Confidence -> colour (status palette: good / warning / serious), RGB hex.
CONF_COLORS = {"high": "#0aac23", "medium": "#fbb315", "low": "#f18a59"}
BODY_RGB = (0.80, 0.77, 0.73)  # neutral clay
POS_SCALE = 0.01  # int16 position quantum, cm (0.1 mm)

#: Static renders: (name, yaw deg, pitch deg). Yaw 0 looks at the front, +90 at the left side.
RENDER_VIEWS = (
    ("front", 0.0, 8.0),
    ("left", 90.0, 8.0),
    ("back", 180.0, 8.0),
    ("three_quarter", 35.0, 12.0),
)


# ---------------------------------------------------------------------------
# Text (Portuguese / English)
# ---------------------------------------------------------------------------

S: dict[str, dict[str, str]] = {
    "title": {
        "pt": "Relatório de antropometria e composição corporal",
        "en": "Anthropometry and body composition report",
    },
    "subtitle": {
        "pt": "Estimado a partir de fotos com o <i>vailá</i>",
        "en": "Estimated from photos with <i>vailá</i>",
    },
    "other_lang": {"pt": "English version", "en": "Versão em português"},
    "disclaimer": {
        "pt": "Estimativa para pesquisa, ensino e triagem. Não é diagnóstico clínico: "
        "confirme decisões de saúde com medidas diretas (fita, DXA, BIA, dobras) e com um "
        "profissional.",
        "en": "Estimate for research, teaching and screening. Not a clinical diagnosis: "
        "confirm health decisions with direct measures (tape, DXA, BIA, skinfolds) and a "
        "professional.",
    },
    "subject": {"pt": "Avaliado", "en": "Subject"},
    "date": {"pt": "Data", "en": "Date"},
    "sex": {"pt": "Sexo", "en": "Sex"},
    "male": {"pt": "masculino", "en": "male"},
    "female": {"pt": "feminino", "en": "female"},
    "age": {"pt": "Idade", "en": "Age"},
    "years": {"pt": "anos", "en": "years"},
    "stature": {"pt": "Estatura", "en": "Stature"},
    "mass": {"pt": "Massa", "en": "Mass"},
    "entered": {"pt": "informada", "en": "entered"},
    "toc": {"pt": "Nesta página", "en": "On this page"},
    # sections
    "sec_summary": {"pt": "1. Resumo", "en": "1. Summary"},
    "sec_ranges": {
        "pt": "2. Onde os valores caem nas faixas de referência",
        "en": "2. Where the values fall on reference ranges",
    },
    "sec_body": {"pt": "3. O boneco 3D", "en": "3. The 3D mannequin"},
    "sec_measures": {"pt": "4. Medidas", "en": "4. Measurements"},
    "sec_comp": {"pt": "5. Composição corporal", "en": "5. Body composition"},
    "sec_indices": {"pt": "7. Índices", "en": "7. Indices"},
    "sec_posture": {
        "pt": "8. Alinhamento Postural (Triagem Fotogramétrica)",
        "en": "8. Postural Alignment (Photogrammetric Screening)",
    },
    "sec_quality": {"pt": "9. Qualidade das fotos", "en": "9. Photo quality"},
    "sec_scale": {
        "pt": "10. A régua: conferindo a escala",
        "en": "10. The ruler: checking the scale",
    },
    "sec_method": {"pt": "11. Como o cálculo funciona", "en": "11. How the calculation works"},
    "sec_limits": {"pt": "12. Limitações", "en": "12. Limitations"},
    "sec_glossary": {"pt": "13. Glossário", "en": "13. Glossary"},
    "sec_refs": {"pt": "14. Referências", "en": "14. References"},
    "sec_files": {"pt": "15. Arquivos e reprodução", "en": "15. Files and reproduction"},
    # summary tiles
    "sec_regions": {
        "pt": "6. Composição por região (estilo DEXA)",
        "en": "6. Composition by region (DEXA style)",
    },
    "regions_intro": {
        "pt": "O DEXA (absorciometria de raios X de dupla energia) mede, região por região, quanto "
        "há de gordura, de tecido magro e de osso. Aqui o corpo 3D é dividido nas mesmas regiões "
        "de um laudo Hologic: braços, pernas, tronco, cabeça, e as faixas androide (A, abdome) e "
        "ginoide (G, quadris e coxas). O volume de cada região é medido no seu boneco; a divisão "
        "entre gordura e massa magra é estimada por um modelo. Clique numa região do boneco 3D (ou "
        "numa linha da tabela) para ver os números dela.",
        "en": "DEXA (dual-energy X-ray absorptiometry) measures, region by region, how much fat, "
        "lean tissue and bone there is. Here the 3D body is split into the regions of a Hologic "
        "report: arms, legs, trunk, head, and the android (A, abdomen) and gynoid (G, hips and "
        "thighs) bands. Each region's volume is measured on your mannequin; the split between fat "
        "and lean mass is estimated by a model. Click a region on the 3D mannequin (or a table "
        "row) to see its numbers.",
    },
    "regions_caveat": {
        "pt": "<b>Isto não é um DEXA.</b> Os volumes vêm do seu corpo 3D, mas o %gordura de cada "
        "região segue o padrão médio de {n} adultos do NHANES 2011–2018 (DEXA Hologic) com o mesmo "
        "sexo, faixa etária e %GC total, ajustado para somar a sua massa gorda. Duas pessoas com o "
        "mesmo %GC e o mesmo volume de braço recebem a mesma gordura no braço. Serve para ensinar "
        "e para acompanhar mudanças de volume, não para diagnóstico. A incerteza (±) soma o erro do "
        "modelo NHANES e o do %GC total.",
        "en": "<b>This is not a DEXA scan.</b> The volumes come from your 3D body, but each "
        "region's %fat follows the average pattern of {n} NHANES 2011–2018 adults (Hologic DEXA) "
        "of the same sex, age band and whole-body %fat, adjusted to add up to your fat mass. Two "
        "people with the same %fat and the same arm volume get the same arm fat. Use it for "
        "teaching and for tracking volume changes, not for diagnosis. The uncertainty (±) combines "
        "the NHANES model error and the whole-body %fat error.",
    },
    "col_region": {"pt": "Região", "en": "Region"},
    "col_fat_g": {"pt": "Gordura (g)", "en": "Fat (g)"},
    "col_lean_g": {"pt": "Magra + osso (g)", "en": "Lean + bone (g)"},
    "col_total_g": {"pt": "Total (g)", "en": "Total (g)"},
    "col_fat_pct": {"pt": "% gordura", "en": "% fat"},
    "col_volume": {"pt": "Volume (L)", "en": "Volume (L)"},
    "col_percentile": {"pt": "Percentil NHANES", "en": "NHANES percentile"},
    "dexa_views": {"pt": "Mapa de gordura por região", "en": "Fat map by region"},
    "dexa_legend": {
        "pt": "Cor = % de gordura estimada da região (claro = menos gordura, escuro = mais). Caixa "
        "azul = região androide; caixa roxa = região ginoide.",
        "en": "Colour = estimated % fat of the region (light = less fat, dark = more). Blue box = "
        "android region; purple box = gynoid region.",
    },
    "indices_dexa": {"pt": "Índices do laudo", "en": "Report indices"},
    "percentile_note": {
        "pt": "Percentil = posição entre adultos do NHANES 2011–2018 do mesmo sexo e faixa etária "
        "({band} anos): 50 = mediana. Os seus valores são estimativas por modelo; os do NHANES, "
        "medidas DEXA.",
        "en": "Percentile = rank among NHANES 2011–2018 adults of the same sex and age band "
        "({band} y): 50 = median. Your values are model estimates; NHANES values are DEXA "
        "measurements.",
    },
    "no_regions": {
        "pt": "A composição por região precisa da malha 3D (SAM 3D Body). Esta execução não tem.",
        "en": "Regional composition needs the 3D mesh (SAM 3D Body). This run has none.",
    },
    "personal_title": {
        "pt": "Como o boneco foi personalizado",
        "en": "How the mannequin was personalised",
    },
    "pers_refine_ok": {
        "pt": "Forma ajustada às {n} silhuetas: sobreposição média (IoU) {a} → {b}.",
        "en": "Shape fitted to the {n} silhouettes: mean overlap (IoU) {a} → {b}.",
    },
    "pers_refine_no": {
        "pt": "O ajuste fino às silhuetas foi testado e não usado: {reason}. A forma é a do SAM 3D "
        "Body (IoU médio {a}).",
        "en": "The fine fit to the silhouettes was tried and not used: {reason}. The shape is SAM 3D "
        "Body's (mean IoU {a}).",
    },
    "pers_refine_off": {
        "pt": "Ajuste fino às silhuetas desligado (--no-refine-shape).",
        "en": "Fine fit to the silhouettes switched off (--no-refine-shape).",
    },
    "pers_profile": {
        "pt": "Esticado para o seu perfil medido (malha → relatório): {items}.",
        "en": "Stretched to your measured profile (mesh → report): {items}.",
    },
    "pers_texture": {
        "pt": "Pintado com as suas fotos: {c} % da superfície foi vista por alguma foto; o resto "
        "(solas, topo da cabeça, axilas) foi preenchido pelas áreas vizinhas.",
        "en": "Painted with your photos: {c} % of the surface was seen by a photo; the rest "
        "(soles, top of the head, armpits) was filled from the neighbouring areas.",
    },
    "bmi": {"pt": "IMC", "en": "BMI"},
    "body_fat": {"pt": "Gordura corporal", "en": "Body fat"},
    "fat_mass": {"pt": "Massa gorda", "en": "Fat mass"},
    "ffm": {"pt": "Massa livre de gordura", "en": "Fat-free mass"},
    "waist_who": {"pt": "Cintura (OMS)", "en": "Waist (WHO)"},
    "whtr": {"pt": "Cintura / estatura", "en": "Waist / height"},
    "ci95": {"pt": "IC 95 %", "en": "95 % CI"},
    "confidence": {"pt": "Confiança", "en": "Confidence"},
    "conf_high": {"pt": "alta", "en": "high"},
    "conf_medium": {"pt": "média", "en": "medium"},
    "conf_low": {"pt": "baixa", "en": "low"},
    "in_short": {"pt": "Em poucas palavras", "en": "In a few words"},
    "how_to_read": {
        "pt": "Como ler: cada número vem com uma incerteza (±) e uma confiança (alta, média, "
        "baixa). A incerteza é um desvio-padrão: o valor verdadeiro fica em ±2× esse número "
        "em cerca de 95 % dos casos. As cores seguem a confiança em todo o relatório e no "
        "boneco 3D.",
        "en": "How to read: every number has an uncertainty (±) and a confidence (high, "
        "medium, low). The uncertainty is one standard deviation: the true value lies within "
        "±2× that number about 95 % of the time. Colours follow the confidence throughout the "
        "report and on the 3D mannequin.",
    },
    # ranges
    "ranges_intro": {
        "pt": "Cada barra é uma régua com as faixas de uma referência publicada. O triângulo é o "
        "valor estimado; quando há incerteza, a linha com traços nas pontas mostra o intervalo de "
        "95 %. Se esse intervalo atravessa mais de uma faixa, a foto sozinha não basta para "
        "classificar com segurança.",
        "en": "Each bar is a ruler with the bands of a published reference. The triangle is the "
        "estimate; when there is uncertainty, the capped line shows the 95 % interval. If that "
        "interval crosses more than one band, the photos alone cannot classify you reliably.",
    },
    "band_source": {"pt": "Fonte", "en": "Source"},
    # body
    "body_intro": {
        "pt": "Este boneco é o seu corpo reconstruído: o modelo 3D MHR (SAM 3D Body) foi ajustado "
        "a cada foto, as formas foram combinadas e o resultado foi escalado para a sua estatura. "
        "Ele está na <b>pose A</b> (braços afastados, pés na largura do quadril), a pose padrão "
        "em que as fitas são passadas. Cada faixa colorida é o caminho de uma fita métrica; cada "
        "barra é um comprimento, largura ou altura. Os números são os mesmos das tabelas abaixo e "
        "a cor é a confiança da medida. Passe o mouse sobre uma linha da tabela para acendê-la no "
        "boneco.",
        "en": "This mannequin is your reconstructed body: the MHR 3D model (SAM 3D Body) was fitted "
        "to every photo, the shapes were combined and the result was scaled to your stature. It "
        "stands in the <b>A-pose</b> (arms away from the body, feet hip-width apart), the standard "
        "pose for tape measures. Each coloured band is the path of a tape measure; each bar is a "
        "length, breadth or height. Numbers match the tables below and the colour is the "
        "measurement's confidence. Hover a table row to light it up on the mannequin.",
    },
    "body_none": {
        "pt": "Esta execução não tem malha 3D (SAM 3D Body indisponível ou desligado), então não há "
        "boneco. As medidas vieram só das silhuetas, com confiança menor. Instale com "
        "<code>bash bin/setup_fifa_sam3d.sh</code> e rode de novo.",
        "en": "This run has no 3D mesh (SAM 3D Body missing or switched off), so there is no "
        "mannequin. Measurements come from the silhouettes alone, with lower confidence. Install "
        "it with <code>bash bin/setup_fifa_sam3d.sh</code> and run again.",
    },
    "static_views": {"pt": "Vistas para impressão", "en": "Views for print"},
    "view_front": {"pt": "Frente", "en": "Front"},
    "view_left": {"pt": "Lado esquerdo", "en": "Left side"},
    "view_back": {"pt": "Costas", "en": "Back"},
    "view_three_quarter": {"pt": "Três quartos", "en": "Three-quarter"},
    "legend_conf": {"pt": "Cor = confiança da medida", "en": "Colour = measurement confidence"},
    "hidden_dashed": {
        "pt": "Trecho fino = a fita passa por trás do corpo.",
        "en": "Thin stretch = the tape runs behind the body.",
    },
    # measurements
    "measures_intro": {
        "pt": "Perímetros são caminhos de fita: o corpo 3D é cortado por um plano e a fita "
        "abraça o corte por fora (como uma fita real, ela não entra nas reentrâncias). Quando as "
        "fotos permitem, a largura e a profundidade do corte são corrigidas pela silhueta da foto "
        "de frente e da foto lateral. Comprimentos ligam centros articulares do modelo.",
        "en": "Girths are tape paths: the 3D body is cut by a plane and the tape wraps the cut "
        "from outside (like a real tape, it bridges the hollows). When the photos allow, the cut's "
        "width and depth are corrected by the front and side silhouettes. Lengths join the "
        "model's joint centres.",
    },
    "col_num": {"pt": "Nº", "en": "No."},
    "col_measure": {"pt": "Medida", "en": "Measurement"},
    "col_value": {"pt": "Valor", "en": "Value"},
    "col_conf": {"pt": "Confiança", "en": "Confidence"},
    "col_how": {"pt": "Como foi medida", "en": "How it was measured"},
    "col_notes": {"pt": "Observações", "en": "Notes"},
    "g_circumference": {"pt": "Perímetros (circunferências)", "en": "Girths (circumferences)"},
    "g_breadth": {"pt": "Larguras e profundidades", "en": "Breadths and depths"},
    "g_length": {"pt": "Comprimentos e alturas", "en": "Lengths and heights"},
    "g_volume": {"pt": "Volume e superfície", "en": "Volume and surface"},
    "source_mesh": {"pt": "malha", "en": "mesh"},
    "source_photo": {"pt": "foto", "en": "photo"},
    # composition
    "comp_intro": {
        "pt": "O corpo é dividido em dois compartimentos: <b>massa gorda</b> (MG, a gordura) e "
        "<b>massa livre de gordura</b> (MLG: músculos, ossos, órgãos, água). O percentual de "
        "gordura (%GC) é MG / massa × 100. Nenhuma foto mede gordura diretamente: o %GC é "
        "previsto por equações que relacionam perímetros, estatura, idade e sexo ao %GC medido "
        "por métodos de referência (pesagem hidrostática, DXA) em grandes grupos de pessoas.",
        "en": "The body is split into two compartments: <b>fat mass</b> (FM) and <b>fat-free "
        "mass</b> (FFM: muscle, bone, organs, water). Body fat percentage (%BF) is FM / mass × "
        "100. No photo measures fat directly: %BF is predicted by equations that relate girths, "
        "stature, age and sex to %BF measured by reference methods (underwater weighing, DXA) in "
        "large groups of people.",
    },
    "comp_split": {
        "pt": "Sua massa dividida em dois compartimentos",
        "en": "Your mass split into two compartments",
    },
    "comp_forest": {"pt": "Cada equação e o conjunto", "en": "Each equation and the ensemble"},
    "comp_forest_note": {
        "pt": "Ponto = %GC de cada equação; linha = intervalo de 95 % (erro da equação + erro das "
        "medidas). Losango = conjunto (média ponderada). Equações em cinza não entram no conjunto.",
        "en": "Dot = %BF of each equation; line = 95 % interval (equation error + measurement "
        "error). Diamond = ensemble (weighted mean). Grey equations are not in the ensemble.",
    },
    "ensemble_expl": {
        "pt": "Por que várias equações? Cada uma foi criada em uma população e tem um erro típico "
        "(EPE, o erro-padrão da estimativa, de 3,5 a 4,5 pontos de %GC). O conjunto faz uma média "
        "ponderada: quem erra menos pesa mais. O desvio-padrão final soma o erro de cada equação, "
        "o erro das medidas (propagado por simulação de Monte Carlo) e a discordância entre as "
        "equações. Por isso o intervalo de 95 % é largo: é o tamanho honesto da incerteza de "
        "qualquer equação de perímetros, mesmo com fita.",
        "en": "Why several equations? Each was built in one population and has a typical error "
        "(SEE, the standard error of estimate, 3.5 to 4.5 %BF points). The ensemble is a weighted "
        "mean: the more precise, the more weight. The final standard deviation adds each "
        "equation's error, the measurement error (propagated by Monte Carlo simulation) and the "
        "disagreement between equations. That is why the 95 % interval is wide: it is the honest "
        "size of the uncertainty of any girth equation, even with a tape.",
    },
    "col_equation": {"pt": "Equação", "en": "Equation"},
    "col_bf": {"pt": "%GC", "en": "%BF"},
    "col_inputs": {"pt": "Entradas usadas", "en": "Inputs used"},
    "col_population": {"pt": "População de origem", "en": "Source population"},
    "col_status": {"pt": "Situação", "en": "Status"},
    "in_ensemble": {"pt": "no conjunto", "en": "in the ensemble"},
    "reference_only": {"pt": "só referência", "en": "reference only"},
    "experimental": {
        "pt": "experimental, fora do conjunto",
        "en": "experimental, not in the ensemble",
    },
    "invalid": {"pt": "não usada", "en": "not used"},
    "fallback_note": {
        "pt": "Nenhuma equação de perímetros foi válida (medidas com confiança baixa), então o "
        "resultado usa só IMC, idade e sexo (Deurenberg 1991). Refaça as fotos seguindo a seção 7.",
        "en": "No girth equation was valid (low-confidence measures), so the result uses BMI, "
        "age and sex only (Deurenberg 1991). Retake the photos following section 7.",
    },
    "volume_note": {
        "pt": "Método do volume (densitometria virtual): densidade = massa / (volume da malha − "
        "volume residual dos pulmões − 0,1 L de gases), e %GC pela equação de Siri. Na teoria é o "
        "método mais direto, mas é muito sensível: para a sua massa, cada 1 L de erro no volume "
        "muda o %GC em cerca de {k} pontos, e roupa, cabelo e a estimativa do pulmão facilmente "
        "erram 1 a 2 L. Por isso ele é mostrado, mas não entra no conjunto.",
        "en": "Volume method (virtual densitometry): density = mass / (mesh volume − residual "
        "lung volume − 0.1 L of gas), and %BF by the Siri equation. In theory it is the most "
        "direct method, but it is very sensitive: at your mass every 1 L of volume error moves "
        "%BF by about {k} points, and clothing, hair and the lung estimate easily miss by 1 to "
        "2 L. So it is shown but kept out of the ensemble.",
    },
    # indices
    "indices_intro": {
        "pt": "Índices combinam medidas para resumir tamanho e forma do corpo. Os que têm ponto de "
        "corte publicado aparecem na seção 2; os outros servem para acompanhar mudanças ao longo "
        "do tempo na mesma pessoa.",
        "en": "Indices combine measures to summarise body size and shape. Those with published "
        "cut-offs are in section 2; the others are for tracking changes over time in the same "
        "person.",
    },
    "col_index": {"pt": "Índice", "en": "Index"},
    "col_formula": {"pt": "Fórmula", "en": "Formula"},
    "col_meaning": {"pt": "O que significa", "en": "What it means"},
    # quality
    "quality_intro": {
        "pt": "Antes de medir, cada foto passa por verificações automáticas. "
        "<b>OK</b> = sem problema; <b>Atenção</b> = a medida sai, mas com mais incerteza; "
        "<b>Falhou</b> = aquela foto (ou o cálculo inteiro, se for a frontal) não é usada. "
        "As imagens mostram a silhueta encontrada, as articulações e os níveis medidos; a "
        "segunda imagem mostra o modelo 3D (verde) sobre a silhueta (vermelho).",
        "en": "Before measuring, every photo goes through automatic checks. <b>OK</b> = no "
        "problem; <b>Warning</b> = the measure is made, with more uncertainty; <b>Failed</b> = "
        "that photo (or the whole run, if it is the front one) is not used. The images show the "
        "silhouette found, the joints and the measured levels; the second image shows the 3D "
        "model (green) over the silhouette (red).",
    },
    "status_pass": {"pt": "OK", "en": "OK"},
    "status_warn": {"pt": "Atenção", "en": "Warning"},
    "status_fail": {"pt": "Falhou", "en": "Failed"},
    "overall_quality": {"pt": "Qualidade geral", "en": "Overall quality"},
    "tips_title": {
        "pt": "Como melhorar a próxima captura",
        "en": "How to improve the next capture",
    },
    "no_tips": {
        "pt": "Nada a corrigir: as fotos passaram em todas as verificações.",
        "en": "Nothing to fix: the photos passed every check.",
    },
    "col_check": {"pt": "Verificação", "en": "Check"},
    "col_result": {"pt": "Resultado", "en": "Result"},
    "photo_overlay": {"pt": "Silhueta e níveis", "en": "Silhouette and levels"},
    "photo_fit": {"pt": "Modelo 3D × silhueta", "en": "3D model vs silhouette"},
    # scale
    "scale_intro": {
        "pt": "Uma foto não tem régua: sem uma medida conhecida, uma pessoa de 1,50 m perto da "
        "câmera e uma de 1,90 m longe dela parecem iguais. A régua aqui é a sua estatura: o corpo 3D "
        "é escalado para ela. As outras estimativas de estatura abaixo não são usadas no cálculo; "
        "elas conferem se a escala faz sentido.",
        "en": "A photo has no ruler: without a known measure, a 1.50 m person near the camera and "
        "a 1.90 m person far from it look the same. The ruler here is your stature: the 3D body is "
        "scaled to it. The other stature estimates below are not used in the calculation; they "
        "check that the scale makes sense.",
    },
    "col_source": {"pt": "Fonte", "en": "Source"},
    "col_stature": {"pt": "Estatura", "en": "Stature"},
    "col_diff": {"pt": "Diferença", "en": "Difference"},
    "col_meaning2": {"pt": "Interpretação", "en": "Interpretation"},
    "st_input": {"pt": "Informada (régua)", "en": "Entered (the ruler)"},
    "st_mesh_native": {"pt": "Malha 3D antes da escala", "en": "3D mesh before scaling"},
    "st_silhouette_hair_shoes": {
        "pt": "Silhueta da foto de frente",
        "en": "Front-photo silhouette",
    },
    "st_depth_metric": {"pt": "Profundidade YOLO26 + focal", "en": "YOLO26 depth + focal length"},
    "st_reference_object": {"pt": "Objeto de referência", "en": "Reference object"},
    "stm_input": {"pt": "O valor que define a escala.", "en": "The value that sets the scale."},
    "stm_mesh_native": {
        "pt": "O modelo estimou sua altura sozinho, só pela forma do corpo. Diferença pequena = "
        "forma coerente com a estatura.",
        "en": "The model guessed your height on its own, from body shape only. A small "
        "difference = shape consistent with the stature.",
    },
    "stm_silhouette_hair_shoes": {
        "pt": "Inclui cabelo e calçado, por isso costuma ser alguns centímetros maior.",
        "en": "Includes hair and shoes, so it is usually a few centimetres taller.",
    },
    "stm_depth_metric": {
        "pt": "Distância da câmera × altura em pixels ÷ focal. Depende da focal da câmera, "
        "que não está nas fotos: um erro grande aqui quase sempre é a focal. Só informativo.",
        "en": "Camera distance × height in pixels ÷ focal length. It depends on the camera's focal "
        "length, which the photos do not carry: a large error here is almost always the focal "
        "length. Informative only.",
    },
    "stm_reference_object": {
        "pt": "Objeto de tamanho conhecido marcado na foto (--scale-reference).",
        "en": "Object of known size marked on the photo (--scale-reference).",
    },
    "focal_tip": {
        "pt": "Dica: a focal que faria a profundidade concordar com a sua estatura é "
        "≈ {f} px (a usada foi {f0} px, {src}). Informe a focal real com <code>--focal-px</code> "
        "ou <code>--fov-deg</code> para conferir a profundidade.",
        "en": "Tip: the focal length that would make depth agree with your stature is ≈ {f} px "
        "(the one used was {f0} px, {src}). Give the real focal length with "
        "<code>--focal-px</code> or <code>--fov-deg</code> to check the depth.",
    },
    # method
    "method_steps": {
        "pt": "<li><b>Fotos.</b> Frente, lado(s) e costas, girando 90° entre elas.</li>"
        "<li><b>Silhueta.</b> A rede YOLO26-seg recorta a pessoa do fundo; o GrabCut refina a "
        "borda.</li>"
        "<li><b>Articulações.</b> A rede YOLO26-pose encontra 17 pontos (ombros, quadris, "
        "joelhos...).</li>"
        "<li><b>Profundidade.</b> A rede YOLO26-depth estima a distância de cada pixel; serve "
        "para conferir o ângulo de cada vista e a escala.</li>"
        "<li><b>Controle de qualidade.</b> Corpo inteiro, nitidez, pose, braços, ângulo da vista "
        "(seção 7).</li>"
        "<li><b>Corpo 3D.</b> O SAM 3D Body ajusta o modelo de corpo MHR a cada foto. As formas "
        "das fotos que encaixam bem (IoU alto, ângulo certo) são combinadas em um corpo só.</li>"
        "<li><b>Escala.</b> O corpo é multiplicado por estatura informada ÷ estatura do modelo.</li>"
        "<li><b>Fatias.</b> Planos cortam o corpo nos níveis anatômicos; a fita é o contorno "
        "convexo de cada corte (método de Škorvánková et al., 2021).</li>"
        "<li><b>Correção pela foto.</b> A largura (frente/costas) e a profundidade (lateral) do "
        "corte são comparadas com a silhueta; o corte é esticado ou encolhido (até ±15 %) e os "
        "dois valores são combinados pela incerteza de cada um.</li>"
        "<li><b>Composição.</b> As medidas entram nas equações da seção 5, e o conjunto dá o %GC "
        "com intervalo de 95 %.</li>",
        "en": "<li><b>Photos.</b> Front, side(s) and back, turning 90° between them.</li>"
        "<li><b>Silhouette.</b> The YOLO26-seg network cuts the person out of the background; "
        "GrabCut refines the edge.</li>"
        "<li><b>Joints.</b> The YOLO26-pose network finds 17 points (shoulders, hips, "
        "knees...).</li>"
        "<li><b>Depth.</b> The YOLO26-depth network estimates each pixel's distance; it checks "
        "the angle of each view and the scale.</li>"
        "<li><b>Quality control.</b> Whole body, sharpness, posture, arms, view angle "
        "(section 7).</li>"
        "<li><b>3D body.</b> SAM 3D Body fits the MHR body model to every photo. The shapes of "
        "the photos that fit well (high IoU, right angle) are combined into a single body.</li>"
        "<li><b>Scale.</b> The body is multiplied by entered stature ÷ model stature.</li>"
        "<li><b>Slices.</b> Planes cut the body at the anatomical levels; the tape is the convex "
        "outline of each cut (method of Škorvánková et al., 2021).</li>"
        "<li><b>Photo correction.</b> The cut's width (front/back) and depth (side) are compared "
        "with the silhouette; the cut is stretched or shrunk (up to ±15 %) and both values are "
        "combined by their uncertainty.</li>"
        "<li><b>Composition.</b> The measures enter the equations of section 5, and the ensemble "
        "gives %BF with a 95 % interval.</li>",
    },
    "method_tape": {
        "pt": "Por que o contorno convexo? Uma fita esticada não entra nas reentrâncias (entre as "
        "nádegas, na coluna): ela passa reta por cima. O contorno convexo do corte faz o mesmo.",
        "en": "Why the convex outline? A taut tape does not follow hollows (between the buttocks, "
        "along the spine): it bridges them. The convex outline of the cut does the same.",
    },
    "limits": {
        "pt": "<li><b>Roupa.</b> Tudo que está na silhueta conta como corpo: roupa larga, short "
        "folgado e regata aumentam cintura, quadril e coxa. Use roupa justa.</li>"
        "<li><b>Postura.</b> Braços colados, mão no quadril, pé levantado ou joelho dobrado mudam "
        "as medidas; o controle de qualidade avisa, mas não corrige tudo.</li>"
        "<li><b>Cabelo e calçado.</b> Aumentam a altura em pixels; a malha 3D (sem cabelo) e a "
        "escala pelas articulações reduzem esse efeito.</li>"
        "<li><b>Câmera única.</b> Cada foto é 2D; a profundidade de uma rede neural tem erro "
        "relativo de 8 a 9 % e não mede larguras absolutas no corpo.</li>"
        "<li><b>Níveis anatômicos.</b> Costela, crista ilíaca e acrômio não são palpados: os "
        "níveis vêm de proporções do tronco do modelo.</li>"
        "<li><b>Equações de população.</b> Valem para adultos parecidos com os grupos em que foram "
        "criadas. Atletas, idosos, crianças, gestantes e algumas etnias podem ter erro maior.</li>"
        "<li><b>Validação.</b> Compare com fita (arquivo <code>reference.toml</code>) antes de "
        "confiar nos números de uma pessoa.</li>",
        "en": "<li><b>Clothing.</b> Everything inside the silhouette counts as body: loose "
        "clothes, baggy shorts and tank tops inflate waist, hip and thigh. Wear tight "
        "clothes.</li>"
        "<li><b>Posture.</b> Arms against the body, a hand on the hip, a lifted foot or a bent "
        "knee change the measures; quality control warns but cannot fix everything.</li>"
        "<li><b>Hair and shoes.</b> They add height in pixels; the (hairless) 3D mesh and the "
        "joint-based scale reduce the effect.</li>"
        "<li><b>Single camera.</b> Each photo is 2D; neural-network depth has 8 to 9 % relative "
        "error and does not measure absolute widths on the body.</li>"
        "<li><b>Anatomical levels.</b> Rib, iliac crest and acromion are not palpated: levels come "
        "from trunk proportions of the model.</li>"
        "<li><b>Population equations.</b> They hold for adults similar to the groups they were "
        "built on. Athletes, older adults, children, pregnant women and some ethnic groups may "
        "see larger errors.</li>"
        "<li><b>Validation.</b> Compare with a tape (<code>reference.toml</code> file) before "
        "trusting one person's numbers.</li>",
    },
    "files_intro": {
        "pt": "Todos os arquivos estão nesta pasta. Para refazer o cálculo com as mesmas opções:",
        "en": "Every file is in this folder. To repeat the calculation with the same options:",
    },
    "rebuild": {
        "pt": "Para refazer só este relatório e o boneco (sem rodar as redes):",
        "en": "To rebuild only this report and the mannequin (no network runs):",
    },
    "generated": {"pt": "Gerado em", "en": "Generated on"},
    "validation": {"pt": "Validação contra fita", "en": "Validation against tape"},
    "validation_mae": {"pt": "Erro médio absoluto", "en": "Mean absolute error"},
    "col_tape": {"pt": "Fita", "en": "Tape"},
    "col_error": {"pt": "Erro", "en": "Error"},
    "no_validation_ref": {
        "pt": "O arquivo de referência não traz medidas de fita (<code>[tape_cm]</code> vazio); "
        "a comparação de composição está na seção 5.",
        "en": "The reference file has no tape measures (empty <code>[tape_cm]</code>); the "
        "composition comparison is in section 5.",
    },
    "ref_title": {
        "pt": "Comparação com a referência externa",
        "en": "Comparison with the external reference",
    },
    "ref_intro": {
        "pt": "O arquivo de referência traz valores medidos por outro método ({method}{date}). "
        "A tabela compara a estimativa por fotos com eles. A referência também tem erro próprio, "
        "mas aqui ela é tratada como o valor mais confiável.",
        "en": "The reference file holds values measured by another method ({method}{date}). The "
        "table compares the photo estimate with them. The reference has its own error too, but "
        "here it is taken as the most trustworthy value.",
    },
    "ref_col_photo": {"pt": "Fotos", "en": "Photos"},
    "photos_tag": {"pt": " (fotos)", "en": " (photos)"},
    "pp": {"pt": "p.p.", "en": "points"},
    "ref_col_ref": {"pt": "Referência", "en": "Reference"},
    "ref_col_diff": {"pt": "Diferença", "en": "Difference"},
    "ref_col_implied": {"pt": "O que daria a referência", "en": "What would match the reference"},
    "ref_eq_title": {
        "pt": "Cada equação contra a referência",
        "en": "Each equation against the reference",
    },
    "ref_eq_implied": {
        "pt": "{measure}: {m} cm nas fotos; {i} cm daria o valor da referência",
        "en": "{measure}: {m} cm on the photos; {i} cm would give the reference value",
    },
    "ref_eq_note": {
        "pt": "A última coluna inverte a equação: que circunferência faria a equação acertar a "
        "referência. A própria equação erra ±3,5 a 4,5 p.p., então é uma ordem de grandeza, não "
        "uma medida.",
        "en": "The last column inverts the equation: which girth would make it match the "
        "reference. The equation itself errs by ±3.5 to 4.5 points, so this is an order of "
        "magnitude, not a measurement.",
    },
    "ref_volume_bad": {
        "pt": "<b>Volume do corpo 3D: {v} L.</b> Com {mass} kg e os {bf} % de gordura da "
        "referência, o corpo deveria ter cerca de {x} L (tecido a 0,9007 e 1,100 kg/L, mais "
        "{air} L de ar nos pulmões e no intestino). O boneco está {pct} maior. Para esse volume "
        "caber nessa massa, a gordura teria de ser {impl} %. O excesso, portanto, não é gordura: "
        "vem da roupa folgada, do cabelo e do formato estimado com roupa. Ele infla também as "
        "circunferências, e é por isso que as equações de circunferência dão mais gordura que a "
        "referência.",
        "en": "<b>3D body volume: {v} L.</b> At {mass} kg and the reference {bf} % fat the body "
        "should hold about {x} L (tissue at 0.9007 and 1.100 kg/L, plus {air} L of air in the "
        "lungs and gut). The mannequin is {pct} larger. For that volume to fit that mass, fat "
        "would have to be {impl} %. So the excess is not fat: it comes from loose clothing, hair "
        "and the shape estimated over the clothes. It inflates the girths too, which is why the "
        "girth equations give more fat than the reference.",
    },
    "ref_volume_ok": {
        "pt": "<b>Volume do corpo 3D: {v} L</b>, coerente com os {x} L que {mass} kg e os {bf} % "
        "de gordura da referência implicam ({pct}).",
        "en": "<b>3D body volume: {v} L</b>, consistent with the {x} L that {mass} kg and the "
        "reference {bf} % fat imply ({pct}).",
    },
    "ref_subject_warn": {
        "pt": "<b>Dados do sujeito diferentes da referência:</b> {items}. Confira o que foi "
        "digitado: a referência foi medida.",
        "en": "<b>Subject data differ from the reference:</b> {items}. Check what was entered: "
        "the reference was measured.",
    },
    "ref_subject_ok": {
        "pt": "Sexo, idade, massa e estatura usados conferem com a referência.",
        "en": "The sex, age, mass and height used match the reference.",
    },
    "ref_checks_warn": {
        "pt": "<b>Valores da referência que não fecham entre si:</b> {items}.",
        "en": "<b>Reference values that do not add up:</b> {items}.",
    },
    "ref_checks_ok": {
        "pt": "Os valores da referência fecham entre si: {items}.",
        "en": "The reference values add up: {items}.",
    },
    "ref_ci": {
        "pt": "Diferença no %GC: <b>{d} p.p.</b> A referência fica {where} do intervalo de 95 % "
        "das fotos ({lo}–{hi} %).",
        "en": "Body-fat difference: <b>{d} points.</b> The reference lies {where} the photo "
        "95 % interval ({lo}–{hi} %).",
    },
    "ref_inside": {"pt": "dentro", "en": "inside"},
    "ref_outside": {"pt": "fora", "en": "outside"},
    "ref_n1": {
        "pt": "Uma pessoa não calibra o método: as equações e o conjunto não foram mudados por "
        "esta comparação. Para corrigir as circunferências, meça pescoço, cintura e quadril com "
        "fita e coloque em <code>[tape_cm]</code>, ou refaça as fotos com roupa justa.",
        "en": "One person does not calibrate the method: the equations and the ensemble were not "
        "changed by this comparison. To fix the girths, tape-measure the neck, waist and hip and "
        "put them in <code>[tape_cm]</code>, or retake the photos in tight clothing.",
    },
    "ref_tile": {"pt": "Gordura (referência)", "en": "Body fat (reference)"},
    "ref_bullet": {
        "pt": "Referência externa ({method}): {ref} % de gordura → <b>{band}</b>; fotos {bf} % "
        "({d} p.p.). As regiões estilo DEXA usam a referência.",
        "en": "External reference ({method}): {ref} % fat → <b>{band}</b>; photos {bf} % ({d} "
        "points). The DEXA-style regions use the reference.",
    },
    "ref_bullet_noanchor": {
        "pt": "Referência externa ({method}): {ref} % de gordura → <b>{band}</b>; fotos {bf} % "
        "({d} p.p.).",
        "en": "External reference ({method}): {ref} % fat → <b>{band}</b>; photos {bf} % ({d} "
        "points).",
    },
    "anchor_ref": {
        "pt": "<b>Âncora:</b> o %GC total destas regiões é o da referência ({method}, {bf} %), "
        "não a estimativa por fotos ({photo} %). Os volumes continuam sendo os do seu boneco.",
        "en": "<b>Anchor:</b> the whole-body %fat of these regions is the reference "
        "({method}, {bf} %), not the photo estimate ({photo} %). The volumes are still those of "
        "your mannequin.",
    },
    "anchor_photo": {
        "pt": "<b>Âncora:</b> o %GC total destas regiões é a estimativa por fotos ({bf} %). Com "
        "um arquivo de referência que traga o %GC medido (BIA ou DXA), as regiões passam a usar "
        "esse valor.",
        "en": "<b>Anchor:</b> the whole-body %fat of these regions is the photo estimate "
        "({bf} %). With a reference file holding a measured %fat (BIA or DXA) the regions use "
        "that value instead.",
    },
    "no_validation": {
        "pt": "Ainda não há medidas de fita para comparar. Gere o modelo com "
        "<code>--write-reference-template reference.toml</code>, preencha e rode com "
        "<code>--reference reference.toml</code>.",
        "en": "No tape measures to compare yet. Create the template with "
        "<code>--write-reference-template reference.toml</code>, fill it in and run with "
        "<code>--reference reference.toml</code>.",
    },
    "near_limit": {"pt": "perto do limite da faixa", "en": "near the band limit"},
    "ci_spans": {
        "pt": "o intervalo de 95 % vai de {a} a {b} e cobre as faixas {bands}: a foto sozinha não "
        "classifica com segurança",
        "en": "the 95 % interval runs from {a} to {b} and covers the {bands} bands: the photos "
        "alone cannot classify reliably",
    },
    "and": {"pt": "e", "en": "and"},
    "none_value": {"pt": "não calculado", "en": "not computed"},
    # posture screening
    "posture_intro": {
        "pt": "Triagem fotogramétrica do alinhamento estático usando exclusivamente os pontos "
        "anatômicos 2D (COCO-17), as silhuetas e, quando disponível, a projeção estática do "
        "centro de massa (CoM) da malha 3D em pé sobre o polígono da base de suporte dos pés (BoS).",
        "en": "Photogrammetric screening of static alignment reusing exclusively the 2D keypoints "
        "(COCO-17), silhouettes and, when available, the Static 3D CoM-to-BoS Projection (static "
        "balance proxy) from the standing 3D mesh.",
    },
    "posture_none": {
        "pt": "Esta execução não possui bloco de triagem postural.",
        "en": "This run does not include a postural screening block.",
    },
    "posture_plane_frontal": {
        "pt": "Plano Frontal / Posterior",
        "en": "Frontal / Posterior Plane",
    },
    "posture_plane_sagittal": {
        "pt": "Plano Sagital",
        "en": "Sagittal Plane",
    },
    "posture_plane_3d": {
        "pt": "Projeção Estática 3D CoM-BoS (proxy estático de equilíbrio)",
        "en": "Static 3D CoM-to-BoS Projection (static balance proxy)",
    },
    "posture_overlay_frontal": {
        "pt": "Alinhamento postural — vista frontal",
        "en": "Postural alignment — frontal view",
    },
    "posture_overlay_lateral": {
        "pt": "Alinhamento postural — vista(s) lateral(is)",
        "en": "Postural alignment — lateral view(s)",
    },
    "posture_com_note": {
        "pt": "Diagrama superior dos pés no chão: o contorno sombreado é a Base de Suporte (BoS) "
        "e o ponto vermelho é a projeção vertical do CoM volumétrico 3D.",
        "en": "Top-down plantar diagram: the shaded polygon is the Base of Support (BoS) and the "
        "red dot is the vertical projection of the 3D volumetric CoM.",
    },
    "col_posture_metric": {"pt": "Métrica postural", "en": "Postural metric"},
    "col_posture_notes": {"pt": "Método e alertas", "en": "Method & flags"},
}


def t(key: str, lang: str) -> str:
    entry = S.get(key)
    if entry is None:
        return key
    return entry.get(lang, entry["en"])


VIEW_LABELS = {
    "frontal": {"pt": "Frente", "en": "Front"},
    "lateral_left": {"pt": "Lado esquerdo", "en": "Left side"},
    "lateral_right": {"pt": "Lado direito", "en": "Right side"},
    "posterior": {"pt": "Costas", "en": "Back"},
}

#: How each measurement is taken (base id, the _l/_r suffix stripped).
MEASURE_HELP: dict[str, dict[str, str]] = {
    "stature": {
        "pt": "Do chão ao topo da cabeça, em pé. Informada por você: é a régua de todo o cálculo.",
        "en": "Floor to top of the head, standing. Entered by you: the ruler of the whole calculation.",
    },
    "neck_circ": {
        "pt": "Em volta do pescoço, num plano perpendicular ao eixo do pescoço, a um terço do "
        "caminho da base do pescoço às orelhas (onde a fita passa logo abaixo da laringe).",
        "en": "Around the neck, in a plane perpendicular to the neck axis, a third of the way "
        "from the neck base to the ears (where the tape goes just below the larynx).",
    },
    "chest_circ": {
        "pt": "Em volta do tórax, horizontal, a 27 % do caminho da linha dos ombros à do quadril "
        "(altura das axilas), com os braços fora da fita.",
        "en": "Around the chest, horizontal, 27 % of the way from the shoulder line to the hip "
        "line (armpit level), arms outside the tape.",
    },
    "waist_circ_narrowest": {
        "pt": "O menor contorno do tronco entre as costelas e a crista ilíaca (definição ISAK); o "
        "programa procura o nível mais estreito.",
        "en": "The smallest trunk girth between the ribs and the iliac crest (ISAK definition); "
        "the program searches for the narrowest level.",
    },
    "waist_circ_who": {
        "pt": "No ponto médio entre a última costela e a crista ilíaca (protocolo OMS), estimado a "
        "70 % do tronco. É a cintura dos índices de risco (RCQ, RCEst) e da equação de Lean.",
        "en": "At the midpoint between the lowest rib and the iliac crest (WHO protocol), "
        "estimated at 70 % of the trunk. The waist of the risk indices (WHR, WHtR) and of the Lean "
        "equation.",
    },
    "waist_circ_iliac": {
        "pt": "Logo acima da crista ilíaca (perto do umbigo), a 80 % do tronco. É a cintura da "
        "equação da Marinha dos EUA para homens e do RFM.",
        "en": "Just above the iliac crest (near the navel), at 80 % of the trunk. The waist of the "
        "US Navy equation for men and of RFM.",
    },
    "hip_circ": {
        "pt": "O maior contorno em volta das nádegas, procurado abaixo da linha do quadril.",
        "en": "The largest girth around the buttocks, searched below the hip line.",
    },
    "thigh_mid_circ": {
        "pt": "Em volta da coxa, no meio entre quadril e joelho, perpendicular ao fêmur.",
        "en": "Around the thigh, halfway between hip and knee, perpendicular to the femur.",
    },
    "calf_max_circ": {
        "pt": "O maior contorno da panturrilha, procurado entre 15 % e 55 % do caminho do joelho "
        "ao tornozelo.",
        "en": "The largest calf girth, searched between 15 % and 55 % of the way from knee to "
        "ankle.",
    },
    "arm_relaxed_circ": {
        "pt": "Braço relaxado, no meio entre ombro e cotovelo, perpendicular ao úmero.",
        "en": "Relaxed arm, halfway between shoulder and elbow, perpendicular to the humerus.",
    },
    "forearm_max_circ": {
        "pt": "O maior contorno do antebraço, logo abaixo do cotovelo.",
        "en": "The largest forearm girth, just below the elbow.",
    },
    "wrist_circ": {
        "pt": "Em volta do punho, logo acima da mão. Pequeno demais para a foto: vem só da malha.",
        "en": "Around the wrist, just above the hand. Too small for the photo: mesh only.",
    },
    "bideltoid_breadth": {
        "pt": "A maior largura de um deltoide ao outro (ombros), de frente, na pose da foto.",
        "en": "The largest width from one deltoid to the other (shoulders), from the front, in "
        "the photo pose.",
    },
    "biacromial_breadth": {
        "pt": "Distância entre os acrômios (pontas ósseas dos ombros), entre os pontos acromiais "
        "do modelo.",
        "en": "Distance between the acromions (bony tips of the shoulders), between the model's "
        "acromion points.",
    },
    "chest_breadth": {
        "pt": "Largura do tórax (lado a lado) no nível do perímetro do tórax.",
        "en": "Chest width (side to side) at the chest-girth level.",
    },
    "waist_breadth": {
        "pt": "Largura da cintura (lado a lado) no nível da cintura OMS.",
        "en": "Waist width (side to side) at the WHO waist level.",
    },
    "hip_breadth": {
        "pt": "Largura do quadril (lado a lado) no nível do perímetro do quadril.",
        "en": "Hip width (side to side) at the hip-girth level.",
    },
    "chest_depth": {
        "pt": "Espessura do tórax (frente-costas) no nível do perímetro do tórax.",
        "en": "Chest thickness (front to back) at the chest-girth level.",
    },
    "waist_depth": {
        "pt": "Espessura da cintura (frente-costas) no nível da cintura OMS.",
        "en": "Waist thickness (front to back) at the WHO waist level.",
    },
    "hip_depth": {
        "pt": "Espessura do quadril (frente-costas) no nível do perímetro do quadril.",
        "en": "Hip thickness (front to back) at the hip-girth level.",
    },
    "upper_arm_length": {
        "pt": "Do centro do ombro ao centro do cotovelo.",
        "en": "Shoulder centre to elbow centre.",
    },
    "forearm_length": {"pt": "Do cotovelo ao punho.", "en": "Elbow to wrist."},
    "thigh_length": {
        "pt": "Do centro do quadril ao centro do joelho.",
        "en": "Hip centre to knee centre.",
    },
    "shank_length": {"pt": "Do joelho ao tornozelo.", "en": "Knee to ankle."},
    "trunk_length": {
        "pt": "Da base do pescoço ao ponto médio entre os quadris.",
        "en": "Neck base to the midpoint between the hips.",
    },
    "hip_height": {
        "pt": "Altura do centro do quadril em relação ao chão, em pé.",
        "en": "Height of the hip centre above the floor, standing.",
    },
    "crotch_height": {
        "pt": "Altura do entrepernas (onde as pernas se separam) em relação ao chão.",
        "en": "Height of the crotch (where the legs separate) above the floor.",
    },
    "arm_span_est": {
        "pt": "Envergadura estimada: ombro a ombro + os dois braços + as mãos, como se os braços "
        "estivessem abertos na horizontal. Em adultos costuma ficar perto da estatura.",
        "en": "Estimated arm span: shoulder to shoulder + both arms + hands, as if the arms were "
        "spread horizontally. In adults it is usually close to stature.",
    },
    "body_volume": {
        "pt": "Volume do corpo 3D fechado, em litros (sem cabelo e sem roupa). O corpo tem "
        "densidade perto de 1 kg/L, então o volume em litros fica perto da massa em kg.",
        "en": "Volume of the closed 3D body, in litres (no hair, no clothes). The body's density "
        "is close to 1 kg/L, so the volume in litres is close to the mass in kg.",
    },
    "body_surface_area": {
        "pt": "Área da pele do modelo 3D, em metros quadrados.",
        "en": "Skin area of the 3D model, in square metres.",
    },
}

FLAG_TEXT: dict[str, dict[str, str]] = {
    "arm_loop_excluded": {
        "pt": "o braço cruzava o corte e ficou fora da fita",
        "en": "the arm crossed the cut and was kept out of the tape",
    },
    "silhouette_width_not_used": {
        "pt": "largura da foto de frente/costas não usada (braço ou mão no caminho)",
        "en": "front/back photo width not used (arm or hand in the way)",
    },
    "silhouette_depth_not_used": {
        "pt": "profundidade da foto lateral não usada",
        "en": "side photo depth not used",
    },
    "correction_clamped": {
        "pt": "foto e malha discordam muito; a correção parou no limite de ±15 %",
        "en": "photo and mesh disagree strongly; the correction stopped at ±15 %",
    },
    "hand_near_level": {
        "pt": "a mão estava perto deste nível na foto",
        "en": "a hand was near this level in the photo",
    },
    "method_disagreement": {
        "pt": "malha e foto diferem mais de 8 %",
        "en": "mesh and photo differ by more than 8 %",
    },
    "hair_may_cover_neck": {
        "pt": "o cabelo pode cobrir o pescoço na foto",
        "en": "hair may cover the neck in the photo",
    },
    "mesh_only_detail": {
        "pt": "detalhe pequeno para a foto: valor só da malha",
        "en": "too small for the photo: mesh value only",
    },
    "joint_centre_model": {
        "pt": "entre centros articulares do modelo, não pontos ósseos palpados",
        "en": "between model joint centres, not palpated bony landmarks",
    },
    "arms_touching_trunk": {
        "pt": "braços encostados no tronco na foto",
        "en": "arms touching the trunk in the photo",
    },
    "touches_image_border": {
        "pt": "a silhueta toca a borda da foto",
        "en": "the silhouette touches the photo border",
    },
    "limbs_merged": {
        "pt": "as duas pernas aparecem juntas na foto",
        "en": "both legs merge in the photo",
    },
    "silhouette_only_shape_prior": {
        "pt": "sem malha 3D: formato da seção suposto",
        "en": "no 3D mesh: cross-section shape assumed",
    },
    "view_dropped_arms": {
        "pt": "uma vista foi descartada por braços encostados",
        "en": "one view was dropped because of touching arms",
    },
    "hair_shoes_in_scale": {
        "pt": "a escala inclui cabelo e calçado",
        "en": "the scale includes hair and shoes",
    },
    "scale_from_touching_silhouette": {
        "pt": "escala tirada de uma silhueta que toca a borda",
        "en": "scale taken from a silhouette touching the border",
    },
    "depth_assumed": {
        "pt": "profundidade suposta (sem foto lateral útil)",
        "en": "depth assumed (no usable side photo)",
    },
    "2d_keypoints": {
        "pt": "só pelos pontos 2D da foto",
        "en": "from the photo's 2D points only",
    },
    "no_trunk_run": {
        "pt": "tronco não encontrado na linha da foto",
        "en": "trunk not found on the photo row",
    },
    "no_limb_run": {
        "pt": "membro não encontrado na linha da foto",
        "en": "limb not found on the photo row",
    },
    "vertical_uncalibrated": {
        "pt": "vertical da câmera não calibrada (use ângulos relativos como ombros vs pelve)",
        "en": "camera vertical not calibrated (prefer relative angles such as shoulder vs pelvis)",
    },
    "a_pose_abduction": {
        "pt": "braços abduzidos (pose A ≥ 20° eleva os ombros; use --frontal-relaxed se desejar)",
        "en": "arms abducted (A-pose ≥ 20° elevates shoulders; pass --frontal-relaxed if available)",
    },
    "eyes_fallback": {
        "pt": "usando olhos como fallback (orelhas ocultas)",
        "en": "using eyes fallback (ears occluded)",
    },
    "contralateral_kp_fallback": {
        "pt": "ponto contralateral usado como fallback lateral",
        "en": "contralateral keypoint used as lateral fallback",
    },
    "loose_clothing_or_hair_dorsum": {
        "pt": "roupa larga ou cabelo solto no dorso (confiança reduzida)",
        "en": "loose clothing or hair over the dorsum (reduced confidence)",
    },
    "arm_occludes_dorsum": {
        "pt": "braço/cotovelo próximo à borda dorsal",
        "en": "arm/elbow overlaps posterior dorsal contour",
    },
    "near_bos_boundary": {
        "pt": "projeção do CoM próxima da borda da base de suporte (< 1,5 cm)",
        "en": "CoM projection close to the BoS boundary (< 1.5 cm)",
    },
}

METHOD_TEXT: dict[str, dict[str, str]] = {
    "input_anchor": {"pt": "informada", "en": "entered"},
    "mesh_slice": {"pt": "fatia da malha 3D", "en": "3D mesh slice"},
    "silhouette_correction": {"pt": "corrigida pelas fotos", "en": "corrected by the photos"},
    "mesh": {"pt": "malha 3D", "en": "3D mesh"},
    "profile": {"pt": "esticada às circunferências", "en": "stretched to the girths"},
    "silhouette": {"pt": "silhueta", "en": "silhouette"},
    "silhouette_superellipse": {"pt": "silhueta (superelipse)", "en": "silhouette (superellipse)"},
    "2d_keypoints": {"pt": "pontos 2D", "en": "2D points"},
    "2d_keypoints_vertical_cal": {
        "pt": "pontos 2D (vertical calibrada)",
        "en": "2D points (vertical calibrated)",
    },
    "2d_keypoints_roll_invariant": {
        "pt": "pontos 2D (invariante ao roll)",
        "en": "2D points (roll-invariant)",
    },
    "silhouette+mesh_3d_midline": {
        "pt": "silhueta + linha espinhal 3D",
        "en": "silhouette + 3D spinal midline",
    },
    "silhouette_dorsal_contour": {
        "pt": "contorno dorsal da silhueta",
        "en": "dorsal silhouette contour",
    },
    "mesh_3d_midline": {"pt": "linha espinhal 3D", "en": "3D spinal midline"},
    "mesh_3d_volumetric_com": {
        "pt": "CoM volumétrico 3D sobre BoS plantar",
        "en": "3D volumetric CoM on plantar BoS",
    },
}

CHECK_TEXT: dict[str, dict[str, dict[str, str]]] = {
    "single_person": {
        "name": {"pt": "Uma pessoa só", "en": "Single person"},
        "tip": {
            "pt": "Fotografe só a pessoa avaliada, com fundo livre (sem cartazes ou telas com "
            "pessoas).",
            "en": "Photograph only the subject, against a clear background (no posters or "
            "screens showing people).",
        },
    },
    "full_body_visible": {
        "name": {"pt": "Corpo inteiro na foto", "en": "Whole body in frame"},
        "tip": {
            "pt": "Enquadre o corpo inteiro com folga: cerca de 10 % de espaço acima da cabeça e "
            "abaixo dos pés.",
            "en": "Frame the whole body with room to spare: about 10 % of space above the head "
            "and below the feet.",
        },
    },
    "person_scale": {
        "name": {"pt": "Tamanho na foto", "en": "Size in frame"},
        "tip": {
            "pt": "Aproxime a câmera para a pessoa ocupar 60 a 90 % da altura da foto.",
            "en": "Move the camera closer so the person fills 60 to 90 % of the photo height.",
        },
    },
    "sharpness": {
        "name": {"pt": "Nitidez", "en": "Sharpness"},
        "tip": {
            "pt": "Boa luz e câmera firme (tripé); evite quadros de vídeo em movimento.",
            "en": "Good light and a steady camera (tripod); avoid moving video frames.",
        },
    },
    "keypoint_confidence": {
        "name": {"pt": "Articulações visíveis", "en": "Joints visible"},
        "tip": {
            "pt": "Roupa justa que contraste com o fundo; nada cobrindo ombros, quadris, joelhos e "
            "tornozelos.",
            "en": "Tight clothing that contrasts with the background; nothing covering shoulders, "
            "hips, knees and ankles.",
        },
    },
    "knee_extension": {
        "name": {"pt": "Joelhos estendidos", "en": "Knees straight"},
        "tip": {
            "pt": "Fique ereto, com os joelhos estendidos.",
            "en": "Stand tall with straight knees.",
        },
    },
    "feet_planted": {
        "name": {"pt": "Pés apoiados", "en": "Feet planted"},
        "tip": {
            "pt": "Os dois pés no chão, peso distribuído; use uma foto parada, não um quadro do "
            "meio de um passo.",
            "en": "Both feet on the floor, weight even; use a still photo, not a frame from the "
            "middle of a step.",
        },
    },
    "arms_separation": {
        "name": {"pt": "Braços afastados", "en": "Arms away from trunk"},
        "tip": {
            "pt": "Afaste os braços do tronco, a cerca de 30 a 45°, nas fotos de frente e de "
            "costas, para a cintura e o quadril aparecerem na silhueta.",
            "en": "Hold the arms away from the trunk, about 30 to 45°, in the front and back "
            "photos so waist and hips show in the silhouette.",
        },
    },
    "view_yaw": {
        "name": {"pt": "Ângulo da vista", "en": "View angle"},
        "tip": {
            "pt": "Gire exatamente 90° entre as fotos; marque a posição dos pés no chão.",
            "en": "Turn exactly 90° between photos; mark the foot position on the floor.",
        },
    },
    "depth_stature_consistency": {
        "name": {"pt": "Escala da profundidade", "en": "Depth scale"},
        "tip": {
            "pt": "Só informativo: informe a focal da câmera (--focal-px ou --fov-deg) ou a "
            "distância medida até a pessoa (--subject-distance-m).",
            "en": "Informative only: give the camera focal length (--focal-px or --fov-deg) or the "
            "measured distance to the person (--subject-distance-m).",
        },
    },
    "mesh_fit_iou": {
        "name": {"pt": "Encaixe do modelo 3D", "en": "3D model fit"},
        "tip": {
            "pt": "Roupa justa, cabelo preso e a pose padrão ajudam o modelo 3D a encaixar na "
            "silhueta.",
            "en": "Tight clothes, tied hair and the standard pose help the 3D model fit the "
            "silhouette.",
        },
    },
}

EQUATION_SHORT: dict[str, dict[str, str]] = {
    "navy_dod_hodgdon_beckett_1984": {"pt": "Marinha EUA (1984)", "en": "US Navy (1984)"},
    "rfm_woolcott_bergman_2018": {"pt": "RFM (2018)", "en": "RFM (2018)"},
    "lean_han_deurenberg_1996": {"pt": "Lean et al. (1996)", "en": "Lean et al. (1996)"},
    "deurenberg_1991_bmi": {"pt": "Deurenberg, IMC (1991)", "en": "Deurenberg, BMI (1991)"},
    "volume_siri_experimental": {"pt": "Volume → Siri (exp.)", "en": "Volume → Siri (exp.)"},
}

EQUATION_POPULATION_PT: dict[str, str] = {
    "navy_dod_hodgdon_beckett_1984": "Militares da Marinha dos EUA, adultos; referência: pesagem "
    "hidrostática",
    "rfm_woolcott_bergman_2018": "Adultos do NHANES 1999-2006 (20 anos ou mais); referência: DXA",
    "lean_han_deurenberg_1996": "63 homens e 84 mulheres de 18 a 83 anos (Glasgow); referência: "
    "pesagem hidrostática",
    "deurenberg_1991_bmi": "1229 pessoas (adultos acima de 15 anos nesta fórmula); referência: "
    "densitometria",
    "volume_siri_experimental": "Não validado para malhas obtidas de fotos",
}

FOCAL_SOURCE = {
    "focal_px": {"pt": "informada", "en": "entered"},
    "fov_deg": {
        "pt": "calculada do campo de visão informado",
        "en": "from the entered field of view",
    },
    "default_diagonal_guess": {
        "pt": "palpite padrão pela diagonal da imagem",
        "en": "default guess from the image diagonal",
    },
}

EQUATION_TEXT: dict[str, dict[str, str]] = {
    "navy_dod_hodgdon_beckett_1984": {
        "pt": "Marinha dos EUA (Hodgdon e Beckett, 1984). Usa o logaritmo de cintura − pescoço "
        "(homens) ou cintura + quadril − pescoço (mulheres) e o da estatura. Calibrada contra "
        "pesagem hidrostática em militares; usada nas forças armadas americanas.",
        "en": "US Navy (Hodgdon and Beckett, 1984). Uses the logarithm of waist − neck (men) or "
        "waist + hip − neck (women) and of stature. Calibrated against underwater weighing in "
        "military personnel; used by the US armed forces.",
    },
    "rfm_woolcott_bergman_2018": {
        "pt": "Massa Gorda Relativa, RFM (Woolcott e Bergman, 2018): 64 − 20 × estatura/cintura "
        "nos homens (76 nas mulheres). Calibrada contra DXA em adultos do NHANES.",
        "en": "Relative Fat Mass, RFM (Woolcott and Bergman, 2018): 64 − 20 × height/waist in men "
        "(76 in women). Calibrated against DXA in NHANES adults.",
    },
    "lean_han_deurenberg_1996": {
        "pt": "Lean, Han e Deurenberg (1996): cintura e idade, por sexo. Calibrada contra "
        "densitometria em adultos holandeses.",
        "en": "Lean, Han and Deurenberg (1996): waist and age, by sex. Calibrated against "
        "densitometry in Dutch adults.",
    },
    "deurenberg_1991_bmi": {
        "pt": "Deurenberg (1991): só IMC, idade e sexo, sem nenhuma medida da foto. Fica como "
        "referência e como plano B quando os perímetros não são confiáveis.",
        "en": "Deurenberg (1991): BMI, age and sex only, no photo measure at all. Kept as a "
        "reference and as the fallback when the girths are not reliable.",
    },
    "volume_siri_experimental": {
        "pt": "Densitometria virtual: volume da malha 3D → densidade → equação de Siri (1961). "
        "Experimental.",
        "en": "Virtual densitometry: 3D mesh volume → density → Siri equation (1961). "
        "Experimental.",
    },
}

INDEX_TEXT: dict[str, dict[str, str]] = {
    "bmi": {
        "name_pt": "IMC (índice de massa corporal)",
        "name_en": "BMI (body mass index)",
        "formula_pt": "massa / estatura² (kg/m²)",
        "formula_en": "mass / height² (kg/m²)",
        "pt": "Massa ÷ estatura². Simples e muito usado, mas não separa gordura de músculo: "
        "pessoas musculosas podem ter IMC alto sem excesso de gordura.",
        "en": "Mass ÷ stature². Simple and widely used, but it cannot tell fat from muscle: "
        "muscular people may have a high BMI without excess fat.",
    },
    "whr": {
        "name_pt": "RCQ (relação cintura-quadril)",
        "name_en": "WHR (waist-to-hip ratio)",
        "formula_pt": "cintura OMS / quadril",
        "formula_en": "WHO waist / hip",
        "pt": "Distribuição da gordura: valores altos indicam mais gordura no abdômen, ligada a "
        "risco cardiometabólico (OMS: ≥ 0,90 nos homens, ≥ 0,85 nas mulheres).",
        "en": "Fat distribution: high values mean more abdominal fat, linked to cardiometabolic "
        "risk (WHO: ≥ 0.90 in men, ≥ 0.85 in women).",
    },
    "whtr": {
        "name_pt": "RCEst (relação cintura-estatura)",
        "name_en": "WHtR (waist-to-height ratio)",
        "formula_pt": "cintura OMS / estatura",
        "formula_en": "WHO waist / height",
        "pt": "A mensagem-chave: manter a cintura menor que metade da altura (NICE: 0,40 a 0,49 "
        "saudável; 0,50 a 0,59 aumentado; ≥ 0,60 alto).",
        "en": "The key message: keep your waist to less than half your height (NICE: 0.40 to "
        "0.49 healthy; 0.50 to 0.59 increased; ≥ 0.60 high).",
    },
    "absi": {
        "name_pt": "ABSI (índice de forma corporal)",
        "name_en": "ABSI (a body shape index)",
        "formula_pt": "cintura / (IMC^(2/3) · estatura^(1/2)), em m",
        "formula_en": "waist / (BMI^(2/3) · height^(1/2)), in m",
        "pt": "Quanto a cintura é maior do que o esperado para o IMC e a altura (Krakauer e "
        "Krakauer, 2012). Interpretado com tabelas por idade e sexo; sem ponto de corte "
        "universal. Típico em adultos: 0,07 a 0,09.",
        "en": "How much larger the waist is than expected for BMI and height (Krakauer and "
        "Krakauer, 2012). Read against age- and sex-specific tables; no universal cut-off. "
        "Typical adult range: 0.07 to 0.09.",
    },
    "bri": {
        "name_pt": "BRI (índice de arredondamento corporal)",
        "name_en": "BRI (body roundness index)",
        "formula_pt": "364,2 − 365,5 · √(1 − (C/2π)² / (0,5·E)²), C = cintura, E = estatura (m)",
        "formula_en": "364.2 − 365.5 · √(1 − (W/2π)² / (0.5·H)²), W = waist, H = height (m)",
        "pt": "Modela o corpo como uma elipse a partir da cintura e da estatura: quanto maior, "
        "mais 'redondo' (Thomas et al., 2013). Varia de cerca de 1 a 16; sem ponto de corte "
        "universal.",
        "en": "Models the body as an ellipse from waist and stature: the larger, the 'rounder' "
        "(Thomas et al., 2013). Ranges about 1 to 16; no universal cut-off.",
    },
    "conicity": {
        "name_pt": "Índice de conicidade",
        "name_en": "Conicity index",
        "formula_pt": "cintura / (0,109 · √(massa / estatura)), em m e kg",
        "formula_en": "waist / (0.109 · √(mass / height)), in m and kg",
        "pt": "Compara o corpo a um cilindro (1,0) e a um duplo cone (1,73): valores maiores "
        "indicam mais gordura no abdômen (Valdez, 1991). Sem ponto de corte universal.",
        "en": "Compares the body with a cylinder (1.0) and a double cone (1.73): larger values "
        "mean more abdominal fat (Valdez, 1991). No universal cut-off.",
    },
}

GLOSSARY: list[dict[str, str]] = [
    {
        "pt": "<b>%GC</b>: percentual de gordura corporal, massa gorda ÷ massa × 100.",
        "en": "<b>%BF</b>: body fat percentage, fat mass ÷ mass × 100.",
    },
    {
        "pt": "<b>MG / MLG</b>: massa gorda / massa livre de gordura (músculo, osso, órgãos, água).",
        "en": "<b>FM / FFM</b>: fat mass / fat-free mass (muscle, bone, organs, water).",
    },
    {
        "pt": "<b>Desvio-padrão (DP, ±)</b>: tamanho típico do erro; cerca de 95 % dos valores "
        "ficam a até 2 DP.",
        "en": "<b>Standard deviation (SD, ±)</b>: the typical size of the error; about 95 % of "
        "values fall within 2 SD.",
    },
    {
        "pt": "<b>IC 95 %</b>: intervalo que contém o valor verdadeiro com 95 % de confiança, se o "
        "modelo vale para você.",
        "en": "<b>95 % CI</b>: interval that contains the true value with 95 % confidence, if the "
        "model holds for you.",
    },
    {
        "pt": "<b>EPE</b>: erro-padrão da estimativa de uma equação, medido no estudo que a criou.",
        "en": "<b>SEE</b>: standard error of estimate of an equation, measured in the study that "
        "built it.",
    },
    {
        "pt": "<b>Silhueta</b>: a máscara da pessoa recortada do fundo da foto.",
        "en": "<b>Silhouette</b>: the person's mask cut out of the photo background.",
    },
    {
        "pt": "<b>Malha 3D</b>: superfície do corpo feita de triângulos (aqui, 36 874 triângulos).",
        "en": "<b>3D mesh</b>: body surface made of triangles (here, 36,874 triangles).",
    },
    {
        "pt": "<b>MHR</b>: Momentum Human Rig, o modelo paramétrico de corpo usado pelo SAM 3D Body.",
        "en": "<b>MHR</b>: Momentum Human Rig, the parametric body model used by SAM 3D Body.",
    },
    {
        "pt": "<b>IoU</b>: sobreposição entre a silhueta do modelo 3D e a da foto (1 = perfeita).",
        "en": "<b>IoU</b>: overlap between the 3D model's silhouette and the photo's (1 = perfect).",
    },
    {
        "pt": "<b>Ângulo da vista (yaw)</b>: quanto o corpo está girado em relação à câmera.",
        "en": "<b>View angle (yaw)</b>: how much the body is turned relative to the camera.",
    },
    {
        "pt": "<b>Pose A</b>: em pé, braços afastados do corpo, pés na largura do quadril.",
        "en": "<b>A-pose</b>: standing, arms away from the body, feet hip-width apart.",
    },
    {
        "pt": "<b>ISAK</b>: Sociedade Internacional para o Avanço da Cineantropometria, que "
        "padroniza os locais de medida.",
        "en": "<b>ISAK</b>: International Society for the Advancement of Kinanthropometry, which "
        "standardises measurement sites.",
    },
    {
        "pt": "<b>FPPA (joelho frontal)</b>: ângulo de projeção no plano frontal (quadril–joelho–"
        "tornozelo); valores positivos indicam deslocamento medial (tendência em valgo).",
        "en": "<b>FPPA (frontal knee)</b>: Frontal Plane Projection Angle (hip–knee–ankle); "
        "positive values denote medial knee displacement (valgus tendency).",
    },
    {
        "pt": "<b>Proxy estático CoM–BoS</b>: projeção vertical do centro de massa volumétrico da "
        "malha 3D em pé sobre o polígono de contato dos pés (BoS); não substitui estabilometria em plataforma de força.",
        "en": "<b>Static 3D CoM-to-BoS Projection (static balance proxy)</b>: vertical projection of "
        "the standing mesh volumetric centre of mass onto the plantar base-of-support convex hull; "
        "not force-plate stabilometry.",
    },
]

REFERENCES: list[tuple[str, str | None]] = [
    (
        "Škorvánková D, Riečický A, Madaras M (2021). Automatic estimation of anthropometric "
        "human body measurements. arXiv:2112.11992.",
        "https://arxiv.org/abs/2112.11992",
    ),
    (
        "Hodgdon JA, Beckett MB (1984). Prediction of percent body fat for U.S. Navy men and "
        "women from body circumferences and height. NHRC Reports 84-11 and 84-29.",
        None,
    ),
    (
        "Woolcott OO, Bergman RN (2018). Relative fat mass (RFM) as a new estimator of "
        "whole-body fat percentage. Sci Rep 8:10980.",
        "https://doi.org/10.1038/s41598-018-29362-1",
    ),
    (
        "Lean MEJ, Han TS, Deurenberg P (1996). Predicting body composition by densitometry "
        "from simple anthropometric measurements. Am J Clin Nutr 63:4-14.",
        "https://doi.org/10.1093/ajcn/63.1.4",
    ),
    (
        "Deurenberg P, Weststrate JA, Seidell JC (1991). Body mass index as a measure of body "
        "fatness: age- and sex-specific prediction formulas. Br J Nutr 65:105-114.",
        "https://doi.org/10.1079/BJN19910073",
    ),
    (
        "Siri WE (1961). Body composition from fluid spaces and density: analysis of methods. "
        "In: Techniques for Measuring Body Composition, 223-244.",
        None,
    ),
    (
        "Gallagher D, Heymsfield SB, Heo M, et al. (2000). Healthy percentage body fat ranges: "
        "an approach for developing guidelines based on body mass index. Am J Clin Nutr "
        "72:694-701.",
        "https://doi.org/10.1093/ajcn/72.3.694",
    ),
    (
        "World Health Organization (2000). Obesity: preventing and managing the global "
        "epidemic. WHO Technical Report Series 894 (BMI classes).",
        None,
    ),
    (
        "World Health Organization (2011). Waist circumference and waist-hip ratio: report of a "
        "WHO expert consultation, Geneva, 8-11 December 2008.",
        None,
    ),
    (
        "NICE (2025). Overweight and obesity management, guideline NG246: identifying and "
        "assessing central adiposity (waist-to-height ratio).",
        "https://www.nice.org.uk/guidance/ng246",
    ),
    (
        "CDC/NCHS. National Health and Nutrition Examination Survey 2011-2018: dual-energy X-ray "
        "absorptiometry whole body (DXX) and android/gynoid (DXXAG) data; regional model and "
        "percentiles computed by bin/nhanes_regional_fat_model.py.",
        "https://wwwn.cdc.gov/nchs/nhanes/",
    ),
    (
        "Krakauer NY, Krakauer JC (2012). A new body shape index predicts mortality hazard "
        "independently of body mass index. PLoS One 7:e39504.",
        "https://doi.org/10.1371/journal.pone.0039504",
    ),
    (
        "Thomas DM, Bredlau C, Bosy-Westphal A, et al. (2013). Relationships between body "
        "roundness with body fat and visceral adipose tissue emerging from a new geometrical "
        "model. Obesity 21:2264-2271.",
        "https://doi.org/10.1002/oby.20408",
    ),
    (
        "Valdez R (1991). A simple model-based index of abdominal adiposity. J Clin Epidemiol "
        "44:955-956.",
        "https://doi.org/10.1016/0895-4356(91)90059-I",
    ),
    (
        "Yang X, et al. (2025). SAM 3D Body: robust full-body human mesh recovery. Meta AI "
        "(MHR body model).",
        "https://github.com/facebookresearch/sam-3d-body",
    ),
    (
        "Ultralytics (2026). YOLO26: segmentation, pose and depth models.",
        "https://docs.ultralytics.com",
    ),
    (
        "Kendall FP, McCreary EK, Provance PG, Rodgers MM, Romani WA (2005). Muscles: Testing "
        "and Function, with Posture and Pain (5th ed.). Lippincott Williams & Wilkins.",
        None,
    ),
    (
        "Fortin C, Ehrmann Feldman D, Cheriet F, Labelle H (2011). Clinical methods for "
        "quantifying body segment posture: a literature review. Disabil Rehabil 33(5):367-383.",
        "https://doi.org/10.3109/09638288.2010.492066",
    ),
]


# ---------------------------------------------------------------------------
# Reference ranges (pure, testable)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Band:
    lo: float
    hi: float
    key: str  # tone: low | good | warn | high | vhigh
    pt: str
    en: str

    def label(self, lang: str) -> str:
        return self.pt if lang == "pt" else self.en


@dataclass
class RangeScale:
    id: str
    name_pt: str
    name_en: str
    unit: str
    axis: tuple[float, float]
    bands: list[Band]
    source: str
    decimals: int = 1
    note_pt: str = ""
    note_en: str = ""

    def name(self, lang: str) -> str:
        return self.name_pt if lang == "pt" else self.name_en

    def note(self, lang: str) -> str:
        return self.note_pt if lang == "pt" else self.note_en

    def band_of(self, value: float) -> Band:
        for b in self.bands:
            if b.lo <= value < b.hi:
                return b
        return self.bands[0] if value < self.bands[0].lo else self.bands[-1]


INF = math.inf


def bmi_scale() -> RangeScale:
    return RangeScale(
        "bmi",
        "IMC",
        "BMI",
        "kg/m²",
        (15.0, 40.0),
        [
            Band(-INF, 18.5, "low", "Baixo peso", "Underweight"),
            Band(18.5, 25.0, "good", "Adequado", "Healthy weight"),
            Band(25.0, 30.0, "warn", "Sobrepeso", "Overweight"),
            Band(30.0, INF, "high", "Obesidade", "Obesity"),
        ],
        "WHO (2000)",
    )


#: Gallagher et al. 2000 (white adults, DXA): (age lo, age hi, (healthy lo, overweight lo, obese lo)).
GALLAGHER_2000: dict[str, list[tuple[int, int, tuple[float, float, float]]]] = {
    "male": [
        (20, 39, (8.0, 20.0, 25.0)),
        (40, 59, (11.0, 22.0, 28.0)),
        (60, 79, (13.0, 25.0, 30.0)),
    ],
    "female": [
        (20, 39, (21.0, 33.0, 39.0)),
        (40, 59, (23.0, 34.0, 40.0)),
        (60, 79, (24.0, 36.0, 42.0)),
    ],
}


def body_fat_scale(sex: str, age: float) -> RangeScale:
    rows = GALLAGHER_2000.get(sex, GALLAGHER_2000["male"])
    chosen = rows[0]
    for row in rows:
        if row[0] <= age <= row[1] + 0.999:
            chosen = row
    if age > rows[-1][1]:
        chosen = rows[-1]
    lo_age, hi_age, (a, b, c) = chosen
    outside = age < 20 or age >= 80
    note_pt = f"Faixas para {lo_age}–{hi_age} anos" + (
        " (sua idade está fora das faixas do estudo; use com cautela)." if outside else "."
    )
    note_en = f"Bands for ages {lo_age}–{hi_age}" + (
        " (your age is outside the study's bands; use with caution)." if outside else "."
    )
    return RangeScale(
        "body_fat",
        "Gordura corporal",
        "Body fat",
        "%",
        (0.0, 50.0),
        [
            Band(-INF, a, "low", "Baixo", "Low"),
            Band(a, b, "good", "Saudável", "Healthy"),
            Band(b, c, "warn", "Sobrepeso", "Overweight"),
            Band(c, INF, "high", "Obesidade", "Obesity"),
        ],
        "Gallagher et al. (2000)",
        note_pt=note_pt,
        note_en=note_en,
    )


def waist_scale(sex: str) -> RangeScale:
    a, b = (94.0, 102.0) if sex == "male" else (80.0, 88.0)
    return RangeScale(
        "waist",
        "Cintura (OMS)",
        "Waist (WHO)",
        "cm",
        (60.0, 130.0),
        [
            Band(-INF, a, "good", "Sem risco aumentado", "Not increased"),
            Band(a, b, "warn", "Aumentado", "Increased"),
            Band(b, INF, "high", "Muito aumentado", "Substantially increased"),
        ],
        "WHO (2011)",
    )


def whtr_scale() -> RangeScale:
    return RangeScale(
        "whtr",
        "Cintura / estatura (RCEst)",
        "Waist / height (WHtR)",
        "",
        (0.30, 0.75),
        [
            Band(-INF, 0.40, "low", "< 0,40", "< 0.40"),
            Band(0.40, 0.50, "good", "Saudável", "Healthy"),
            Band(0.50, 0.60, "warn", "Aumentado", "Increased"),
            Band(0.60, INF, "high", "Alto", "High"),
        ],
        "NICE NG246 (2025)",
        decimals=2,
    )


def whr_scale(sex: str) -> RangeScale:
    a = 0.90 if sex == "male" else 0.85
    return RangeScale(
        "whr",
        "Cintura / quadril (RCQ)",
        "Waist / hip (WHR)",
        "",
        (0.65, 1.15),
        [
            Band(-INF, a, "good", "Sem risco aumentado", "Not increased"),
            Band(a, INF, "high", "Muito aumentado", "Substantially increased"),
        ],
        "WHO (2011)",
        decimals=2,
    )


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def e(text: Any) -> str:
    return html.escape(str(text), quote=True)


def num(x: Any, nd: int = 1, lang: str = "pt") -> str:
    if x is None:
        return "—"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(v):
        return "—"
    s = f"{v:.{nd}f}"
    return s.replace(".", ",") if lang == "pt" else s


def conf_label(conf: str, lang: str) -> str:
    return t(f"conf_{conf}", lang) if conf in ("high", "medium", "low") else conf


def conf_badge(conf: str, lang: str) -> str:
    icon = {"high": "●", "medium": "◐", "low": "○"}.get(conf, "·")
    return f'<span class="badge conf-{e(conf)}"><span aria-hidden="true">{icon}</span> {e(conf_label(conf, lang))}</span>'


def status_badge(status: str, lang: str) -> str:
    icon = {"pass": "✓", "warn": "!", "fail": "✕"}.get(status, "·")
    return f'<span class="badge st-{e(status)}"><span aria-hidden="true">{icon}</span> {e(t("status_" + status, lang))}</span>'


def base_id(mid: str) -> str:
    return mid[:-2] if mid.endswith(("_l", "_r")) else mid


def measure_help(mid: str, lang: str) -> str:
    entry = MEASURE_HELP.get(base_id(mid)) or MEASURE_HELP.get(mid)
    return entry[lang] if entry else ""


def method_text(method: str, lang: str) -> str:
    if method in METHOD_TEXT:
        return METHOD_TEXT[method][lang]
    parts = [METHOD_TEXT.get(p, {}).get(lang, p) for p in method.split("+")]
    return " + ".join(parts)


def flag_text(flag: str, lang: str) -> str:
    entry = FLAG_TEXT.get(flag)
    return entry[lang] if entry else flag.replace("_", " ")


# ---------------------------------------------------------------------------
# Run data
# ---------------------------------------------------------------------------


@dataclass
class RunData:
    out_dir: Path
    result: dict[str, Any]
    faces: np.ndarray | None = None
    neutral: np.ndarray | None = None
    standing: np.ndarray | None = None
    geometry: dict[str, Any] | None = None
    numbering: dict[str, int] = field(default_factory=dict)
    texcoords: np.ndarray | None = None  # (T, 2), v up
    texcoord_faces: np.ndarray | None = None  # (F, 3)
    texture: np.ndarray | None = None  # RGB uint8
    vertex_rgb: np.ndarray | None = None  # RGB uint8 per vertex
    subject: bool = False  # the subject's own mannequin (not the bare fused mesh)

    @property
    def has_body(self) -> bool:
        return self.faces is not None and self.neutral is not None

    def measurements(self) -> list[dict[str, Any]]:
        return list(self.result.get("measurements", []))

    def by_id(self) -> dict[str, dict[str, Any]]:
        return {m["id"]: m for m in self.measurements()}


def _read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    V, F, _T, _TF, _C = read_obj_full(path)
    return V, F


def read_obj_full(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Vertices, faces, texcoords, per-face texcoord indices and vertex colours of an OBJ."""
    verts, cols, uvs, faces, tfaces = [], [], [], [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            vals = line.split()[1:]
            verts.append([float(v) for v in vals[:3]])
            if len(vals) >= 6:
                cols.append([float(v) for v in vals[3:6]])
        elif line.startswith("vt "):
            uvs.append([float(v) for v in line.split()[1:3]])
        elif line.startswith("f "):
            corners = [c.split("/") for c in line.split()[1:4]]
            faces.append([int(c[0]) - 1 for c in corners])
            if all(len(c) > 1 and c[1] for c in corners):
                tfaces.append([int(c[1]) - 1 for c in corners])
    V = np.asarray(verts, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    T = np.asarray(uvs, dtype=np.float64) if uvs and len(tfaces) == len(faces) else None
    TF = np.asarray(tfaces, dtype=np.int64) if T is not None else None
    C = None
    if cols and len(cols) == len(verts):
        C = np.clip(np.round(np.asarray(cols) * 255.0), 0, 255).astype(np.uint8)
    return V, F, T, TF, C


def load_run(out_dir: Path | str) -> RunData:
    out_dir = Path(out_dir)
    result_path = out_dir / "anthropometry_result.json"
    if not result_path.is_file():
        raise FileNotFoundError(
            f"{result_path} not found: point to a processed_anthropometry_* folder."
        )
    run = RunData(out_dir, json.loads(result_path.read_text(encoding="utf-8")))
    mesh_dir = out_dir / "mesh"
    if (mesh_dir / "subject_neutral.obj").is_file():
        V, F, T, TF, C = read_obj_full(mesh_dir / "subject_neutral.obj")
        run.neutral, run.faces, run.texcoords, run.texcoord_faces, run.vertex_rgb = V, F, T, TF, C
        run.subject = True
        tex = mesh_dir / "subject_texture.jpg"
        if T is not None and tex.is_file():
            img = cv2.imread(str(tex), cv2.IMREAD_COLOR)
            if img is not None:
                run.texture = img[:, :, ::-1].copy()
        if (mesh_dir / "subject_standing.obj").is_file():
            run.standing = read_obj_full(mesh_dir / "subject_standing.obj")[0]
    elif (mesh_dir / "fused_neutral.obj").is_file():
        run.neutral, run.faces = _read_obj(mesh_dir / "fused_neutral.obj")
        if (mesh_dir / "fused_standing.obj").is_file():
            run.standing, _ = _read_obj(mesh_dir / "fused_standing.obj")
    geo_path = mesh_dir / "measurement_geometry.json"
    if geo_path.is_file():
        run.geometry = json.loads(geo_path.read_text(encoding="utf-8"))
    run.numbering = drawable_numbering(run)
    return run


def drawable_numbering(run: RunData) -> dict[str, int]:
    """Number every measurement that can be drawn on the mannequin, in table order."""
    if run.geometry is None:
        return {}
    drawable = set(run.geometry.get("loops", {})) | set(run.geometry.get("segments", {}))
    out: dict[str, int] = {}
    for m in ordered_measurements(run):
        if m["id"] in drawable:
            out[m["id"]] = len(out) + 1
    return out


GROUPS = (
    ("g_circumference", ("circumference",)),
    ("g_breadth", ("breadth", "depth")),
    ("g_length", ("stature", "length")),
    ("g_volume", ("volume", "area")),
)


def ordered_measurements(run: RunData) -> list[dict[str, Any]]:
    ms = run.measurements()
    out: list[dict[str, Any]] = []
    for _key, kinds in GROUPS:
        out += [m for m in ms if m.get("kind") in kinds]
    out += [m for m in ms if m not in out]
    return out


# ---------------------------------------------------------------------------
# Static renderer (numpy + OpenCV painter's algorithm)
# ---------------------------------------------------------------------------


def view_axes(yaw_deg: float, pitch_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(toward-camera, image-right, image-up) unit vectors in the body frame."""
    yw, pt = math.radians(yaw_deg), math.radians(pitch_deg)
    d = np.array([math.sin(yw) * math.cos(pt), math.sin(pt), math.cos(yw) * math.cos(pt)])
    right = np.cross(np.array([0.0, 1.0, 0.0]), d)
    right /= np.linalg.norm(right)
    up = np.cross(d, right)
    return d, right, up


def _hex_bgr(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


@dataclass
class RingStyle:
    points: np.ndarray  # (k, 3) closed loop
    color: str
    number: int | None = None


def render_body(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    yaw: float = 0.0,
    pitch: float = 0.0,
    size: tuple[int, int] = (620, 860),
    px_per_cm: float | None = None,
    center: Sequence[float] | np.ndarray | None = None,
    rings: Sequence[RingStyle] = (),
    supersample: int = 2,
    face_rgb: np.ndarray | None = None,
    boxes: Sequence[tuple[np.ndarray, str]] = (),
    shading: float = 0.70,
) -> np.ndarray:
    """Orthographic shaded render (BGR, white background) with tape paths drawn on it.

    ``face_rgb`` colours each face (photo texture or DEXA region); ``boxes`` are
    ``(8 corners, hex colour)`` outlines (android / gynoid).
    """
    W, H = size
    ss = max(1, int(supersample))
    Wr, Hr = W * ss, H * ss
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    d, right, up = view_axes(yaw, pitch)
    if center is None:
        center = 0.5 * (V.min(axis=0) + V.max(axis=0))
    c = np.asarray(center, dtype=np.float64)
    if px_per_cm is None:
        px_per_cm = 0.9 * H / float(np.ptp(V[:, 1]))
    s = px_per_cm * ss

    def to_px(P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Q = P - c
        return Wr / 2 + (Q @ right) * s, Hr / 2 - (Q @ up) * s, Q @ d

    x, y, z = to_px(V)
    a, b, cc = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, cc - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    centroid = (a + b + cc) / 3.0
    if np.mean(np.einsum("ij,ij->i", n, centroid - V.mean(axis=0))) < 0:
        n = -n  # faces wound inward
    facing = n @ d > 0.0
    light = d + 0.45 * up + 0.25 * right
    light /= np.linalg.norm(light)
    shade = (1.0 - shading) + shading * np.clip(n @ light, 0.0, 1.0)
    zf = z[F].mean(axis=1)
    order = np.flatnonzero(facing)[np.argsort(zf[facing])]
    if face_rgb is None:
        base_f = np.broadcast_to(np.array(_hex_bgr("#cfc4ba"), dtype=np.float64), (len(F), 3))
    else:
        base_f = np.asarray(face_rgb, dtype=np.float64)[:, ::-1]
    img = np.full((Hr, Wr, 3), 255, np.uint8)
    zbuf = np.full((Hr, Wr), -1e9, np.float32)
    pts = np.round(np.stack([x, y], axis=1) * 16).astype(np.int32)
    for i in order:
        poly = pts[F[i]]
        col = tuple(int(v) for v in np.clip(base_f[i] * shade[i], 0, 255))
        cv2.fillConvexPoly(img, poly, col, lineType=cv2.LINE_8, shift=4)
        cv2.fillConvexPoly(zbuf, poly, float(zf[i]), lineType=cv2.LINE_8, shift=4)

    for corners, hex_color in boxes:
        bx, by, _bz = to_px(np.asarray(corners, dtype=np.float64))
        for a_, b_ in _BOX_EDGES:
            cv2.line(
                img,
                (int(bx[a_] * 16), int(by[a_] * 16)),
                (int(bx[b_] * 16), int(by[b_] * 16)),
                _hex_bgr(hex_color),
                2 * ss,
                cv2.LINE_AA,
                shift=4,
            )
    labels: list[tuple[int, int, int, str]] = []
    for ring in rings:
        P = np.asarray(ring.points, dtype=np.float64)
        if len(P) < 3:
            continue
        cen = P.mean(axis=0)
        P = P + 0.3 * (P - cen) / (np.linalg.norm(P - cen, axis=1, keepdims=True) + 1e-9)
        rx, ry, rz = to_px(P)
        ix = np.clip(np.round(rx).astype(int), 0, Wr - 1)
        iy = np.clip(np.round(ry).astype(int), 0, Hr - 1)
        visible = rz >= zbuf[iy, ix] - 1.5
        color = _hex_bgr(ring.color)
        dark = tuple(int(v * 0.55) for v in color)
        k = len(P)
        pix = np.round(np.stack([rx, ry], axis=1) * 16).astype(np.int32)
        nxt = (np.arange(k) + 1) % k
        front = visible & visible[nxt]
        # Hidden stretches thin; visible ones as one outlined stroke (outline pass first).
        for j in np.flatnonzero(~front):
            cv2.line(
                img, tuple(pix[j]), tuple(pix[nxt[j]]), color, max(1, ss), cv2.LINE_AA, shift=4
            )
        for width, col in ((5 * ss, dark), (3 * ss, color)):
            for j in np.flatnonzero(front):
                cv2.line(img, tuple(pix[j]), tuple(pix[nxt[j]]), col, width, cv2.LINE_AA, shift=4)
        if ring.number is not None and np.any(visible):
            j = int(np.flatnonzero(visible)[np.argmax(rx[visible])])
            labels.append((int(rx[j]), int(ry[j]), ring.number, ring.color))
    for lx, ly, number, color in labels:
        r = 10 * ss
        cx_, cy_ = lx + r + 2 * ss, ly
        cv2.circle(img, (cx_, cy_), r, _hex_bgr(color), -1, cv2.LINE_AA)
        cv2.circle(img, (cx_, cy_), r, (40, 40, 40), max(1, ss), cv2.LINE_AA)
        text = str(number)
        scale = 0.42 * ss
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, ss))
        cv2.putText(
            img,
            text,
            (cx_ - tw // 2, cy_ + th // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (25, 25, 25),
            max(1, ss),
            cv2.LINE_AA,
        )
    if ss > 1:
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    return img


_BOX_EDGES = (
    (0, 1),
    (1, 3),
    (3, 2),
    (2, 0),
    (4, 5),
    (5, 7),
    (7, 6),
    (6, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)
#: Sequential ramp for regional %fat (DEXA view): light = lean, dark = fat.
FAT_RAMP = ("#fde7cf", "#fbbf8a", "#f47230", "#c2410c", "#7c2d12")
FAT_RAMP_RANGE = (10.0, 40.0)


def fat_color(pct: float | None) -> tuple[float, float, float]:
    """RGB 0-1 of a %fat on the sequential ramp (grey when unknown)."""
    if pct is None or not math.isfinite(pct):
        return (0.7, 0.7, 0.7)
    lo, hi = FAT_RAMP_RANGE
    t = min(max((pct - lo) / (hi - lo), 0.0), 1.0) * (len(FAT_RAMP) - 1)
    i = min(int(t), len(FAT_RAMP) - 2)
    f = t - i
    a = np.array([int(FAT_RAMP[i][k : k + 2], 16) for k in (1, 3, 5)], dtype=float)
    b = np.array([int(FAT_RAMP[i + 1][k : k + 2], 16) for k in (1, 3, 5)], dtype=float)
    c = (a * (1 - f) + b * f) / 255.0
    return (float(c[0]), float(c[1]), float(c[2]))


def vertex_parts(run: RunData) -> np.ndarray | None:
    labels = (run.geometry or {}).get("vertex_parts")
    if labels is None or run.neutral is None or len(labels) != len(run.neutral):
        return None
    return np.asarray(labels, dtype=np.int64)


def region_rows(run: RunData) -> dict[str, dict[str, Any]]:
    return ((run.result.get("regional_composition") or {}).get("rows")) or {}


def face_colors_photo(run: RunData) -> np.ndarray | None:
    """RGB per face from the photo texture (at the UV centroid) or the vertex colours."""
    if run.faces is None:
        return None
    if run.texture is not None and run.texcoords is not None and run.texcoord_faces is not None:
        uv = run.texcoords[run.texcoord_faces].mean(axis=1)
        h, w = run.texture.shape[:2]
        x = np.clip(uv[:, 0] * w, 0, w - 1).astype(int)
        y = np.clip((1.0 - uv[:, 1]) * h, 0, h - 1).astype(int)
        return run.texture[y, x].astype(np.uint8)
    if run.vertex_rgb is not None:
        return run.vertex_rgb[run.faces].mean(axis=1).astype(np.uint8)
    return None


def dexa_vertex_colors(run: RunData) -> np.ndarray | None:
    """RGB per vertex from its region's %fat; vertices on a region boundary are darkened."""
    parts = vertex_parts(run)
    rows = region_rows(run)
    if parts is None or not rows or run.faces is None:
        return None
    names = (run.geometry or {}).get("parts") or list(_PARTS)
    lut = np.array([[255 * c for c in fat_color(rows.get(n, {}).get("fat_pct"))] for n in names])
    col = lut[parts].astype(np.float64)
    F = run.faces
    fl = parts[F]
    mixed = ~((fl[:, 0] == fl[:, 1]) & (fl[:, 1] == fl[:, 2]))
    boundary = np.zeros(len(parts), bool)
    boundary[np.unique(F[mixed])] = True
    col[boundary] *= 0.45
    return np.clip(np.round(col), 0, 255).astype(np.uint8)


def face_colors_dexa(run: RunData) -> np.ndarray | None:
    """RGB per face (mean of its vertices) for the static DEXA renders."""
    vc = dexa_vertex_colors(run)
    if vc is None or run.faces is None:
        return None
    return vc[run.faces].mean(axis=1).astype(np.uint8)


_PARTS = ("head", "trunk", "arm_l", "arm_r", "leg_l", "leg_r")


def ag_boxes(run: RunData) -> list[tuple[np.ndarray, str, str]]:
    """Android and gynoid boxes (8 corners each) around the trunk / hips of the mannequin."""
    levels = (run.geometry or {}).get("region_levels")
    parts = vertex_parts(run)
    if not levels or parts is None or run.neutral is None:
        return []
    V = run.neutral
    out = []
    for name, lo, hi, allowed, color in (
        ("android", levels["pelvic_y"], levels["android_top"], (1,), "#257de0"),
        ("gynoid", levels["gynoid_bottom"], levels["gynoid_top"], (1, 4, 5), "#6a4ce2"),
    ):
        sel = (V[:, 1] >= lo) & (V[:, 1] <= hi) & np.isin(parts, allowed)
        if sel.sum() < 4:
            continue
        x0, x1 = V[sel, 0].min(), V[sel, 0].max()
        z0, z1 = V[sel, 2].min() - 0.5, V[sel, 2].max() + 0.5
        corners = np.array([[x, y, z] for x in (x0, x1) for y in (lo, hi) for z in (z0, z1)])
        out.append((corners, color, name))
    return out


def ring_styles(run: RunData) -> list[RingStyle]:
    if run.geometry is None:
        return []
    by_id = run.by_id()
    out = []
    for mid, loop in run.geometry.get("loops", {}).items():
        conf = by_id.get(mid, {}).get("confidence", "medium")
        out.append(
            RingStyle(
                np.asarray(loop, float), CONF_COLORS.get(conf, "#888888"), run.numbering.get(mid)
            )
        )
    return out


def render_views(run: RunData, *, mode: str = "photo") -> dict[str, np.ndarray]:
    """Print renders of the neutral mannequin, same scale for all.

    ``mode="photo"``: the four views with the photo colours and the tapes;
    ``mode="dexa"``: front and back coloured by regional %fat with the A / G boxes.
    """
    if not run.has_body or run.neutral is None or run.faces is None:
        return {}
    V = run.neutral
    height = float(np.ptp(V[:, 1]))
    px = 0.90 * 860 / height
    center = np.array([0.0, float(V[:, 1].min()) + height / 2, float(np.mean(V[:, 2]))])
    if mode == "dexa":
        colors = face_colors_dexa(run)
        if colors is None:
            return {}
        boxes = [(c, col) for c, col, _n in ag_boxes(run)]
        return {
            name: render_body(
                V,
                run.faces,
                yaw=yaw,
                pitch=0.0,
                px_per_cm=px,
                center=center,
                face_rgb=colors,
                boxes=boxes,
                shading=0.45,
            )
            for name, yaw in (("front", 0.0), ("back", 180.0))
        }
    rings = ring_styles(run)
    colors = face_colors_photo(run)
    return {
        name: render_body(
            V,
            run.faces,
            yaw=yaw,
            pitch=pitch,
            px_per_cm=px,
            center=center,
            rings=rings,
            face_rgb=colors,
            shading=0.45 if colors is not None else 0.70,
        )
        for name, yaw, pitch in RENDER_VIEWS
    }


def write_views_png(path: Path, run: RunData, renders: dict[str, np.ndarray]) -> Path | None:
    """One figure with the four renders and bilingual captions (matplotlib)."""
    if not renders:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1, len(renders), figsize=(4.2 * len(renders), 6.6), dpi=150)
    for ax, (name, img) in zip(np.atleast_1d(axes), renders.items(), strict=True):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{t('view_' + name, 'pt')} | {t('view_' + name, 'en')}", fontsize=11)
        ax.axis("off")
    handles = [
        Patch(color=CONF_COLORS[c], label=f"{t('conf_' + c, 'pt')} / {t('conf_' + c, 'en')}")
        for c in ("high", "medium", "low")
    ]
    subj = run.result.get("subject", {})
    fig.suptitle(
        f"vailá - {subj.get('id', '')}  {subj.get('height_cm', '')} cm  "
        f"{subj.get('mass_kg', '')} kg   (confiança / confidence)",
        fontsize=12,
    )
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Interactive viewer (inline WebGL, no external code)
# ---------------------------------------------------------------------------


def _b64(arr: np.ndarray) -> str:
    return base64.b64encode(
        np.ascontiguousarray(arr).astype(arr.dtype.newbyteorder("<")).tobytes()
    ).decode("ascii")


def _quantize(V: np.ndarray) -> np.ndarray:
    q = np.round(np.asarray(V, dtype=np.float64) / POS_SCALE)
    if np.abs(q).max() > 32767:
        raise ValueError("mesh too large for int16 quantisation (|coordinate| > 327 cm)")
    return q.astype(np.int16)


def ribbon_triangles(loop: np.ndarray, width: float = 0.9, lift: float = 0.3) -> np.ndarray:
    """A tape band (non-indexed triangles, ``(6k, 3)``) along a closed loop."""
    P = np.asarray(loop, dtype=np.float64)
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c)
    n = vt[2]
    R = P - c
    R -= np.outer(R @ n, n)
    R /= np.linalg.norm(R, axis=1, keepdims=True) + 1e-9
    Q = P + lift * R
    A, B = Q + 0.5 * width * n, Q - 0.5 * width * n
    k = len(P)
    j = (np.arange(k) + 1) % k
    tris = np.stack([A, B, A[j], A[j], B, B[j]], axis=1)  # (k, 6, 3)
    return tris.reshape(-1, 3)


def tube_triangles(
    p: Sequence[float], q: Sequence[float], radius: float = 0.4, sides: int = 8
) -> np.ndarray:
    """A bar from ``p`` to ``q`` with small end blocks (non-indexed triangles)."""
    p0, p1 = np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64)
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        return np.zeros((0, 3))
    a = axis / length
    helper = np.array([0.0, 1.0, 0.0]) if abs(a[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(a, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    ang = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    ring = np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2
    out = []
    for i in range(sides):
        j = (i + 1) % sides
        a0, a1 = p0 + radius * ring[i], p0 + radius * ring[j]
        b0, b1 = p1 + radius * ring[i], p1 + radius * ring[j]
        out += [a0, b0, a1, a1, b0, b1]
    for end in (p0, p1):  # end blocks: octahedra
        r = 2.5 * radius
        tips = [end + r * v for v in (a, -a, e1, -e1, e2, -e2)]
        for u, w in ((2, 4), (4, 3), (3, 5), (5, 2)):
            out += [tips[0], tips[u], tips[w], tips[1], tips[w], tips[u]]
    return np.asarray(out)


VIEWER_UI = {
    "pt": {
        "front": "Frente",
        "left": "Lado esq.",
        "right": "Lado dir.",
        "back": "Costas",
        "q3": "3/4",
        "spin": "Girar",
        "pose_neutral": "Pose A (medidas)",
        "pose_standing": "Pose da foto",
        "tapes": "Fitas",
        "bars": "Barras",
        "numbers": "Números",
        "reset": "Recentralizar",
        "mode_photo": "Foto",
        "mode_dexa": "DEXA",
        "mode_clay": "Neutro",
        "hint": "Arraste para girar · role (ou +/−) para aproximar · clique numa parte do corpo "
        "para ver a composição dela · passe o mouse num número",
        "nogl": "Seu navegador não abriu o WebGL; veja as vistas estáticas abaixo.",
        "conf": "confiança",
        "standing_note": "As alturas são medidas na pose da foto.",
        "volume": "Volume",
        "mass": "Massa",
        "fat": "Gordura",
        "lean": "Massa magra + osso",
        "fat_pct": "% gordura",
        "measures_here": "Medidas nesta região",
        "model_note": "Estimativa por modelo (volumes do seu corpo 3D + padrão NHANES); não é DEXA.",
        "legend": "% de gordura da região",
    },
    "en": {
        "front": "Front",
        "left": "Left",
        "right": "Right",
        "back": "Back",
        "q3": "3/4",
        "spin": "Spin",
        "pose_neutral": "A-pose (measures)",
        "pose_standing": "Photo pose",
        "tapes": "Tapes",
        "bars": "Bars",
        "numbers": "Numbers",
        "reset": "Reset",
        "mode_photo": "Photo",
        "mode_dexa": "DEXA",
        "mode_clay": "Plain",
        "hint": "Drag to rotate · scroll (or +/−) to zoom · click a body part to see its "
        "composition · hover a number",
        "nogl": "Your browser could not start WebGL; see the static views below.",
        "conf": "confidence",
        "standing_note": "Heights are measured in the photo pose.",
        "volume": "Volume",
        "mass": "Mass",
        "fat": "Fat",
        "lean": "Lean + bone mass",
        "fat_pct": "% fat",
        "measures_here": "Measures in this region",
        "model_note": "Model estimate (your 3D body's volumes + NHANES pattern); not a DEXA scan.",
        "legend": "region % fat",
    },
}

REGION_HELP: dict[str, dict[str, str]] = {
    "head": {"pt": "Acima do queixo.", "en": "Above the chin."},
    "trunk": {
        "pt": "Do queixo até o corte das pernas: pescoço, tórax, abdome e pelve, sem os braços.",
        "en": "From the chin to the leg cuts: neck, chest, abdomen and pelvis, without the arms.",
    },
    "arm": {
        "pt": "Da articulação do ombro até a ponta dos dedos.",
        "en": "From the shoulder joint to the fingertips.",
    },
    "leg": {
        "pt": "Abaixo da linha oblíqua que sai do entrepernas e passa pela articulação do quadril "
        "(corte do DEXA Hologic).",
        "en": "Below the oblique line from the crotch through the hip joint (Hologic DEXA cut).",
    },
    "android": {
        "pt": "Faixa do tronco logo acima da pelve, com 20 % da distância pelve-queixo: a gordura "
        "abdominal ('maçã').",
        "en": "Trunk band just above the pelvis, 20 % of the pelvis-to-chin distance tall: "
        "abdominal ('apple') fat.",
    },
    "gynoid": {
        "pt": "Faixa de quadris e coxas: começa 1,5 x a altura androide abaixo da pelve e tem o "
        "dobro dessa altura: a gordura dos quadris ('pera').",
        "en": "Hips-and-thighs band: starts 1.5 x the android height below the pelvis and is "
        "twice that height: hip ('pear') fat.",
    },
}


def region_help(name: str, lang: str) -> str:
    key = name.split("_")[0] if name.startswith(("arm", "leg")) else name
    return REGION_HELP.get(key, {}).get(lang, "")


def region_label(name: str, lang: str) -> str:
    labels = {
        "arm_l": ("Braço esquerdo", "Left arm"),
        "arm_r": ("Braço direito", "Right arm"),
        "trunk": ("Tronco", "Trunk"),
        "leg_l": ("Perna esquerda", "Left leg"),
        "leg_r": ("Perna direita", "Right leg"),
        "subtotal": ("Subtotal (sem cabeça)", "Subtotal (no head)"),
        "head": ("Cabeça", "Head"),
        "total": ("Total", "Total"),
        "android": ("Androide (A)", "Android (A)"),
        "gynoid": ("Ginoide (G)", "Gynoid (G)"),
    }
    pt, en = labels.get(name, (name, name))
    return pt if lang == "pt" else en


def _box_triangles(corners: np.ndarray, radius: float = 0.35) -> np.ndarray:
    return np.vstack(
        [tube_triangles(corners[a], corners[b], radius=radius, sides=6) for a, b in _BOX_EDGES]
    )


def _display_topology(run: RunData) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Vertices split along the UV seams: (display -> mesh vertex map, display faces, UV)."""
    F = np.asarray(run.faces, dtype=np.int64)
    if run.texcoords is None or run.texcoord_faces is None or run.texture is None:
        n = 0 if run.neutral is None else len(run.neutral)
        return np.arange(n), F, None
    pairs = np.stack([F.reshape(-1), run.texcoord_faces.reshape(-1)], 1)
    uniq, inverse = np.unique(pairs, axis=0, return_inverse=True)
    return uniq[:, 0], inverse.reshape(-1, 3), run.texcoords[uniq[:, 1]]


def viewer_payload(run: RunData, lang: str) -> dict[str, Any]:
    """Everything the inline viewer needs, JSON-ready (meshes as base64 int16/uint16)."""
    if not run.has_body or run.neutral is None or run.faces is None:
        raise ValueError("this run has no 3D mesh")
    vmap, dfaces, uv = _display_topology(run)
    index_type = "u16" if len(vmap) <= 65535 else "u32"
    itype = np.uint16 if index_type == "u16" else np.uint32
    poses = {"neutral": _b64(_quantize(run.neutral).reshape(-1))}
    if run.standing is not None and len(run.standing) == len(run.neutral):
        poses["standing"] = _b64(_quantize(run.standing).reshape(-1))
    by_id = run.by_id()
    parts = vertex_parts(run)
    rows = region_rows(run)
    part_names = list((run.geometry or {}).get("parts") or _PARTS)
    chunks: list[np.ndarray] = []
    items: list[dict[str, Any]] = []
    start = 0
    geom = run.geometry or {}
    entries: list[tuple[str, str, list[Any], str]] = [
        (mid, "ring", loop, "neutral") for mid, loop in geom.get("loops", {}).items()
    ] + [
        (mid, "bar", s["points"], s.get("frame", "neutral"))
        for mid, s in geom.get("segments", {}).items()
    ]
    tree = None
    if parts is not None:
        from scipy.spatial import KDTree

        tree = KDTree(run.neutral)
    for mid, kind, pts, frame in entries:
        m = by_id.get(mid)
        if m is None:
            continue
        P = np.asarray(pts, dtype=np.float64)
        tris = ribbon_triangles(P) if kind == "ring" else tube_triangles(P[0], P[1])
        if not len(tris):
            continue
        conf = m.get("confidence", "medium")
        if kind == "ring":
            anchors = P
        elif m.get("kind") in ("breadth", "depth"):
            anchors = np.vstack([P[1:2], P.mean(axis=0, keepdims=True), P[0:1]])
        else:
            anchors = np.vstack([P.mean(axis=0, keepdims=True), P])
        if len(anchors) > 24:
            anchors = anchors[np.linspace(0, len(anchors) - 1, 24).astype(int)]
        region = None
        if tree is not None and parts is not None and frame == "neutral":
            region = part_names[int(parts[int(tree.query(P.mean(axis=0))[1])])]
        unc = m.get("uncertainty")
        value = f"{num(m.get('value'), 1, lang)}" + (
            f" ± {num(unc, 1, lang)}" if unc not in (None, 0, 0.0) else ""
        )
        items.append(
            {
                "id": mid,
                "num": run.numbering.get(mid),
                "kind": kind,
                "frame": frame if frame in poses else "neutral",
                "start": start,
                "count": len(tris),
                "color": CONF_COLORS.get(conf, "#888888"),
                "conf": conf_label(conf, lang),
                "anchors": [[round(float(c), 2) for c in a] for a in anchors],
                "centroid": [round(float(c), 2) for c in P.mean(axis=0)],
                "name": m.get("label_pt" if lang == "pt" else "label_en", mid),
                "value": f"{value} {m.get('unit', '')}".strip(),
                "help": measure_help(mid, lang),
                "region": region,
            }
        )
        chunks.append(tris.astype(np.float32))
        start += len(tris)
    for corners, color, name in ag_boxes(run):
        tris = _box_triangles(corners)
        items.append(
            {
                "id": f"box_{name}",
                "num": None,
                "kind": "box",
                "frame": "neutral",
                "start": start,
                "count": len(tris),
                "color": color,
                "anchors": [[round(float(c), 2) for c in corners[3]]],
                "centroid": [round(float(c), 2) for c in corners.mean(axis=0)],
                "name": region_label(name, lang),
                "value": "",
                "help": region_help(name, lang),
                "region": name,
                "conf": "",
            }
        )
        chunks.append(tris.astype(np.float32))
        start += len(tris)
    overlay = np.vstack(chunks).astype(np.float32) if chunks else np.zeros((0, 3), np.float32)

    regions: dict[str, Any] = {}
    for name in [*part_names, "android", "gynoid"]:
        r = rows.get(name)
        if not r:
            continue
        regions[name] = {
            "label": region_label(name, lang),
            "help": region_help(name, lang),
            "volume": f"{num(r.get('volume_l'), 2, lang)} L",
            "mass": f"{num(r.get('mass_kg'), 2, lang)} kg",
            "fat": f"{num(r.get('fat_kg'), 2, lang)}"
            + (f" ± {num(r.get('fat_kg_sd'), 2, lang)}" if r.get("fat_kg_sd") else "")
            + " kg",
            "lean": f"{num(r.get('lean_kg'), 2, lang)} kg",
            "fat_pct": f"{num(r.get('fat_pct'), 1, lang)}"
            + (f" ± {num(r.get('fat_pct_sd'), 1, lang)}" if r.get("fat_pct_sd") else "")
            + " %",
            "rgb": list(fat_color(r.get("fat_pct"))),
        }
    payload: dict[str, Any] = {
        "pos_scale": POS_SCALE,
        "index_type": index_type,
        "faces": _b64(dfaces.astype(itype).reshape(-1)),
        "vmap": _b64(vmap.astype(itype)),
        "poses": poses,
        "overlay": _b64(overlay.reshape(-1)),
        "items": items,
        "body_color": list(BODY_RGB),
        "parts": part_names,
        "region": _b64(parts.astype(np.uint8)) if parts is not None else None,
        "dexa_rgb": None
        if dexa_vertex_colors(run) is None
        else _b64(np.asarray(dexa_vertex_colors(run), np.uint8).reshape(-1)),
        "regions": regions,
        "fat_ramp": list(FAT_RAMP),
        "fat_range": list(FAT_RAMP_RANGE),
        "uv": None,
        "texture": None,
        "vcolors": None,
        "mode": "clay",
    }
    if uv is not None and run.texture is not None:
        payload["uv"] = _b64(np.round(np.clip(uv, 0, 1) * 65535).astype(np.uint16).reshape(-1))
        payload["texture"] = _array_b64(run.texture[:, :, ::-1], max_w=2048, quality=85)
        payload["mode"] = "photo"
    elif run.vertex_rgb is not None:
        payload["vcolors"] = _b64(run.vertex_rgb.astype(np.uint8).reshape(-1))
        payload["mode"] = "photo"
    V = run.neutral
    height = float(np.ptp(V[:, 1]))
    payload["target"] = [0.0, float(V[:, 1].min()) + height / 2, float(np.mean(V[:, 2]))]
    payload["view"] = {"yaw": 0.45, "pitch": 0.12, "dist": 1.75 * height}
    payload["ui"] = VIEWER_UI[lang]
    payload["has_regions"] = bool(regions) and parts is not None
    return payload


_VIEWER_CSS = """
.vb{position:relative;border:1px solid var(--line);border-radius:12px;background:var(--viewer-bg);overflow:hidden}
.vb canvas{display:block;width:100%;height:620px;touch-action:none;cursor:grab;outline:none}
.vb canvas:active{cursor:grabbing}
.vb-bar{display:flex;flex-wrap:wrap;gap:6px;padding:8px;border-bottom:1px solid var(--line);background:var(--surface-2)}
.vb-bar button{font:inherit;font-size:13px;padding:4px 10px;border-radius:8px;border:1px solid var(--line);background:var(--surface-1);color:var(--text-1);cursor:pointer}
.vb-bar button[aria-pressed="true"]{background:var(--accent);border-color:var(--accent);color:#fff}
.vb-bar button:disabled{opacity:.4;cursor:default}
.vb-bar .grp{display:inline-flex;gap:0}
.vb-bar .grp button{border-radius:0;margin-left:-1px}
.vb-bar .grp button:first-child{border-radius:8px 0 0 8px;margin-left:0}
.vb-bar .grp button:last-child{border-radius:0 8px 8px 0}
.vb-bar .sep{flex:1}
.vb-labels{position:absolute;inset:0;pointer-events:none}
.vb-tag{position:absolute;transform:translate(6px,-50%);min-width:20px;height:20px;padding:0 4px;border-radius:10px;font:600 11px/20px system-ui,sans-serif;text-align:center;color:#191919;border:1px solid rgba(0,0,0,.55);pointer-events:auto;cursor:default;transition:opacity .15s}
.vb-tag.left{transform:translate(calc(-100% - 6px),-50%)}
.vb-tag.far{opacity:.35}
.vb-tag.hl{outline:2px solid var(--text-1);z-index:2}
.vb-info{min-height:52px;padding:8px 12px;border-top:1px solid var(--line);font-size:14px;background:var(--surface-2)}
.vb-info small{color:var(--text-2)}
.vb-info table{width:auto;margin:4px 0;font-size:13px}
.vb-info td{padding:2px 12px 2px 0;border:0}
.vb-info .mlist{display:flex;flex-wrap:wrap;gap:4px 12px;font-size:13px}
.vb-info .mlist span{cursor:default}
.vb-legend{position:absolute;right:12px;top:64px;background:var(--surface-1);border:1px solid var(--line);border-radius:8px;padding:6px 8px;font-size:12px;display:none}
.vb.dexa .vb-legend{display:block}
.vb-legend .ramp{width:160px;height:10px;border-radius:3px;margin:4px 0}
.vb-legend .ends{display:flex;justify-content:space-between;color:var(--text-2)}
.vb-fallback{display:none;padding:24px;color:var(--text-2)}
.vb.vb-nogl canvas,.vb.vb-nogl .vb-labels{display:none}
.vb.vb-nogl .vb-fallback{display:block}
"""

_VIEWER_JS = r"""
(function () {
  "use strict";
  var root = document.getElementById("vb");
  if (!root) return;
  var D = JSON.parse(document.getElementById("vb-data").textContent);
  var UI = D.ui;
  var canvas = root.querySelector("canvas");
  var info = root.querySelector(".vb-info");
  var tagsBox = root.querySelector(".vb-labels");
  var gl = null;
  try { gl = canvas.getContext("webgl", {antialias: true, preserveDrawingBuffer: true, alpha: true}); } catch (err) { gl = null; }
  if (!gl) { root.classList.add("vb-nogl"); return; }
  var u32 = D.index_type === "u32";
  if (u32 && !gl.getExtension("OES_element_index_uint")) { root.classList.add("vb-nogl"); return; }

  function bytes(s) { var b = atob(s), u = new Uint8Array(b.length); for (var i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u.buffer; }
  function positions(s) { var q = new Int16Array(bytes(s)), f = new Float32Array(q.length); for (var i = 0; i < q.length; i++) f[i] = q[i] * D.pos_scale; return f; }
  var faces = u32 ? new Uint32Array(bytes(D.faces)) : new Uint16Array(bytes(D.faces));
  var vmap = u32 ? new Uint32Array(bytes(D.vmap)) : new Uint16Array(bytes(D.vmap));
  var nd = vmap.length;
  function expand(src, k) { var out = new Float32Array(nd * k); for (var i = 0; i < nd; i++) for (var c = 0; c < k; c++) out[i * k + c] = src[vmap[i] * k + c]; return out; }
  function normalsFor(p) {
    var acc = new Float32Array(p.length);
    for (var t = 0; t < faces.length; t += 3) {
      var a = faces[t] * 3, b = faces[t + 1] * 3, c = faces[t + 2] * 3;
      var ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
      var vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
      var nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      [a, b, c].forEach(function (k) { acc[k] += nx; acc[k + 1] += ny; acc[k + 2] += nz; });
    }
    var maxV = 0; for (var i = 0; i < nd; i++) if (vmap[i] > maxV) maxV = vmap[i];
    var sum = new Float32Array((maxV + 1) * 3);
    for (i = 0; i < nd; i++) { var o = vmap[i] * 3; sum[o] += acc[i * 3]; sum[o + 1] += acc[i * 3 + 1]; sum[o + 2] += acc[i * 3 + 2]; }
    var out = new Float32Array(nd * 3);
    for (i = 0; i < nd; i++) {
      o = vmap[i] * 3; var x = sum[o], y = sum[o + 1], z = sum[o + 2], l = Math.hypot(x, y, z) || 1;
      out[i * 3] = x / l; out[i * 3 + 1] = y / l; out[i * 3 + 2] = z / l;
    }
    return out;
  }
  function flatNormals(p) {
    var n = new Float32Array(p.length);
    for (var t = 0; t < p.length; t += 9) {
      var ux = p[t + 3] - p[t], uy = p[t + 4] - p[t + 1], uz = p[t + 5] - p[t + 2];
      var vx = p[t + 6] - p[t], vy = p[t + 7] - p[t + 1], vz = p[t + 8] - p[t + 2];
      var nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx, l = Math.hypot(nx, ny, nz) || 1;
      for (var k = 0; k < 9; k += 3) { n[t + k] = nx / l; n[t + k + 1] = ny / l; n[t + k + 2] = nz / l; }
    }
    return n;
  }

  function shader(type, src) { var s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; }
  function program(vs, fs) {
    var p = gl.createProgram(); gl.attachShader(p, shader(gl.VERTEX_SHADER, vs)); gl.attachShader(p, shader(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p); return gl.getProgramParameter(p, gl.LINK_STATUS) ? p : null;
  }
  var prog = program(
    "attribute vec3 aPos;attribute vec3 aNor;attribute vec2 aUV;attribute vec3 aCol;attribute float aReg;uniform mat4 uMVP;" +
    "varying vec3 vN;varying vec3 vP;varying vec2 vUV;varying vec3 vCol;varying float vReg;" +
    "void main(){vN=aNor;vP=aPos;vUV=aUV;vCol=aCol;vReg=aReg;gl_Position=uMVP*vec4(aPos,1.0);}",
    "precision mediump float;varying vec3 vN;varying vec3 vP;varying vec2 vUV;varying vec3 vCol;varying float vReg;" +
    "uniform vec3 uColor;uniform vec3 uEye;uniform float uLit;uniform float uAlpha;uniform float uUseTex;uniform float uUseCol;uniform float uSel;uniform sampler2D uTex;" +
    "void main(){vec3 base=uColor;if(uUseCol>0.5)base=vCol;if(uUseTex>0.5)base=texture2D(uTex,vUV).rgb;" +
    "vec3 n=normalize(vN);vec3 v=normalize(uEye-vP);vec3 l=normalize(v+vec3(0.25,0.55,0.15));" +
    "float d=abs(dot(n,l));float rim=pow(1.0-abs(dot(n,v)),2.5);vec3 c=base*(0.34+0.66*d)+0.12*rim;c=mix(base,c,uLit);" +
    "if(uSel>-0.5&&abs(vReg-uSel)>0.5)c=mix(c,vec3(0.62),0.7);gl_FragColor=vec4(c,uAlpha);}");
  if (!prog) { root.classList.add("vb-nogl"); return; }
  var L = {};
  ["aPos", "aNor", "aUV", "aCol", "aReg"].forEach(function (n) { L[n] = gl.getAttribLocation(prog, n); });
  ["uMVP", "uEye", "uColor", "uLit", "uAlpha", "uUseTex", "uUseCol", "uSel", "uTex"].forEach(function (n) { L[n] = gl.getUniformLocation(prog, n); });

  var occl = false, dprog = null, iprog = null, DL = {}, IL = {};
  var hp = gl.getShaderPrecisionFormat(gl.FRAGMENT_SHADER, gl.HIGH_FLOAT);
  if (hp && hp.precision > 0) {
    dprog = program("attribute vec3 aPos;uniform mat4 uMVP;varying vec3 vP;void main(){vP=aPos;gl_Position=uMVP*vec4(aPos,1.0);}",
      "precision highp float;varying vec3 vP;uniform vec3 uEye;uniform vec2 uRange;" +
      "void main(){float t=clamp((distance(vP,uEye)-uRange.x)/(uRange.y-uRange.x),0.0,1.0)*255.0;gl_FragColor=vec4(floor(t)/255.0,fract(t),0.0,1.0);}");
    occl = !!dprog;
    if (occl) { DL = {pos: gl.getAttribLocation(dprog, "aPos"), mvp: gl.getUniformLocation(dprog, "uMVP"), eye: gl.getUniformLocation(dprog, "uEye"), range: gl.getUniformLocation(dprog, "uRange")}; }
  }
  iprog = program("attribute vec3 aPos;attribute float aReg;uniform mat4 uMVP;varying float vReg;void main(){vReg=aReg;gl_Position=uMVP*vec4(aPos,1.0);}",
    "precision mediump float;varying float vReg;void main(){gl_FragColor=vec4((vReg+1.0)/255.0,0.0,0.0,1.0);}");
  if (iprog) IL = {pos: gl.getAttribLocation(iprog, "aPos"), reg: gl.getAttribLocation(iprog, "aReg"), mvp: gl.getUniformLocation(iprog, "uMVP")};

  function buffer(data, target) { var b = gl.createBuffer(); gl.bindBuffer(target, b); gl.bufferData(target, data, gl.STATIC_DRAW); return b; }
  var ibo = buffer(faces, gl.ELEMENT_ARRAY_BUFFER);
  var bodies = {};
  Object.keys(D.poses).forEach(function (k) { var p = expand(positions(D.poses[k]), 3); bodies[k] = {p: buffer(p, gl.ARRAY_BUFFER), n: buffer(normalsFor(p), gl.ARRAY_BUFFER)}; });
  var uvBuf = null, texObj = null, texReady = false;
  if (D.uv) {
    var q = new Uint16Array(bytes(D.uv)), f = new Float32Array(q.length);
    for (var i = 0; i < q.length; i++) f[i] = q[i] / 65535;
    uvBuf = buffer(f, gl.ARRAY_BUFFER);
  }
  if (D.texture) {
    var img = new Image();
    img.onload = function () {
      texObj = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, texObj);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, img);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      texReady = true; draw();
    };
    img.src = D.texture;
  }
  var regOrig = D.region ? new Uint8Array(bytes(D.region)) : null;
  var dexaOrig = D.dexa_rgb ? new Uint8Array(bytes(D.dexa_rgb)) : null;
  var regDisp = new Float32Array(nd), dexaCol = new Float32Array(nd * 3);
  for (i = 0; i < nd; i++) {
    var r = regOrig ? regOrig[vmap[i]] : -1; regDisp[i] = r;
    for (var c3 = 0; c3 < 3; c3++) dexaCol[i * 3 + c3] = dexaOrig ? dexaOrig[vmap[i] * 3 + c3] / 255 : 0.7;
  }
  var regBuf = buffer(regDisp, gl.ARRAY_BUFFER), dexaBuf = buffer(dexaCol, gl.ARRAY_BUFFER), vcolBuf = null;
  if (D.vcolors) {
    var vc = new Uint8Array(bytes(D.vcolors)), vf = new Float32Array(vc.length);
    for (i = 0; i < vc.length; i++) vf[i] = vc[i] / 255;
    vcolBuf = buffer(expand(vf, 3), gl.ARRAY_BUFFER);
  }
  var ov = new Float32Array(bytes(D.overlay));
  var ovP = buffer(ov, gl.ARRAY_BUFFER), ovN = buffer(flatNormals(ov), gl.ARRAY_BUFFER);
  function rgb(hex) { return [parseInt(hex.substr(1, 2), 16) / 255, parseInt(hex.substr(3, 2), 16) / 255, parseInt(hex.substr(5, 2), 16) / 255]; }
  D.items.forEach(function (it) { it.rgb = rgb(it.color); });

  var S = {pose: "neutral", yaw: D.view.yaw, pitch: D.view.pitch, dist: D.view.dist, tapes: true, bars: false, nums: true, spin: false, hl: null, mode: D.mode, sel: -1};
  if (!D.has_regions && S.mode === "dexa") S.mode = "clay";
  var M = null, EYE = null;
  function shown(it) {
    if (it.frame !== S.pose) return false;
    if (it.kind === "box") return S.mode === "dexa" && S.pose === "neutral";
    if (S.hl === it.id) return true;
    return it.kind === "ring" ? S.tapes : (S.bars || S.pose === "standing");
  }
  function persp(fy, a, n, f) { var t = 1 / Math.tan(fy / 2), nf = 1 / (n - f); return [t / a, 0, 0, 0, 0, t, 0, 0, 0, 0, (f + n) * nf, -1, 0, 0, 2 * f * n * nf, 0]; }
  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function norm(a) { var l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function lookAt(e, c, up) { var z = norm(sub(e, c)), x = norm(cross(up, z)), y = cross(z, x); return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, e), -dot(y, e), -dot(z, e), 1]; }
  function mul(a, b) { var o = new Array(16); for (var i = 0; i < 4; i++) for (var j = 0; j < 4; j++) { var s = 0; for (var k = 0; k < 4; k++) s += a[k * 4 + j] * b[i * 4 + k]; o[i * 4 + j] = s; } return o; }
  function eyePos() { var cp = Math.cos(S.pitch); return [D.target[0] + S.dist * Math.sin(S.yaw) * cp, D.target[1] + S.dist * Math.sin(S.pitch), D.target[2] + S.dist * Math.cos(S.yaw) * cp]; }
  function project(p, w, h) { var x = M[0] * p[0] + M[4] * p[1] + M[8] * p[2] + M[12], y = M[1] * p[0] + M[5] * p[1] + M[9] * p[2] + M[13], ww = M[3] * p[0] + M[7] * p[1] + M[11] * p[2] + M[15]; return [(x / ww * 0.5 + 0.5) * w, (0.5 - y / ww * 0.5) * h, ww]; }

  var fbo = null, ftex = null, frb = null, fw = 0, fh = 0, dpix = null, drange = [0, 1];
  function ensureFbo(w, h) {
    if (fbo && fw === w && fh === h) return;
    if (!fbo) { fbo = gl.createFramebuffer(); ftex = gl.createTexture(); frb = gl.createRenderbuffer(); }
    fw = w; fh = h; dpix = new Uint8Array(w * h * 4);
    gl.bindTexture(gl.TEXTURE_2D, ftex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.bindRenderbuffer(gl.RENDERBUFFER, frb); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, w, h);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, ftex, 0);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, frb);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) occl = false;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }
  function offscreen(w, h, fn) {
    var dw = Math.max(1, Math.round(w / 2)), dh = Math.max(1, Math.round(h / 2));
    ensureFbo(dw, dh);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); gl.viewport(0, 0, dw, dh);
    gl.clearColor(1, 1, 1, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST);
    fn();
    gl.readPixels(0, 0, dw, dh, gl.RGBA, gl.UNSIGNED_BYTE, dpix);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }
  function disableAll() { [L.aPos, L.aNor, L.aUV, L.aCol, L.aReg, DL.pos, IL.pos, IL.reg].forEach(function (l) { if (l !== undefined && l >= 0) gl.disableVertexAttribArray(l); }); }
  function attrib(loc, buf, size) { if (loc < 0) return; gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0); }
  function drawElems() { gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo); gl.drawElements(gl.TRIANGLES, faces.length, u32 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT, 0); }
  function depthPass(w, h, b) {
    if (!occl) return;
    drange = [S.dist - 200, S.dist + 200];
    offscreen(w, h, function () {
      gl.useProgram(dprog); disableAll();
      gl.uniformMatrix4fv(DL.mvp, false, new Float32Array(M)); gl.uniform3fv(DL.eye, EYE); gl.uniform2fv(DL.range, drange);
      attrib(DL.pos, b.p, 3); drawElems();
    });
  }
  function surfaceDist(px, py) {
    var x = Math.round(px / 2), y = fh - 1 - Math.round(py / 2);
    if (x < 0 || y < 0 || x >= fw || y >= fh) return Infinity;
    var i = (y * fw + x) * 4;
    if (dpix[i + 1] === 255 && dpix[i] === 255) return Infinity;
    return drange[0] + (dpix[i] + dpix[i + 1] / 255) / 255 * (drange[1] - drange[0]);
  }
  function pickRegion(px, py) {
    if (!iprog || !regOrig) return -1;
    var w = canvas.clientWidth, h = canvas.clientHeight, b = bodies[S.pose] || bodies.neutral, out = -1;
    offscreen(w, h, function () {
      gl.useProgram(iprog); disableAll();
      gl.uniformMatrix4fv(IL.mvp, false, new Float32Array(M));
      attrib(IL.pos, b.p, 3); attrib(IL.reg, regBuf, 1); drawElems();
    });
    var x = Math.round(px / 2), y = fh - 1 - Math.round(py / 2);
    if (x >= 0 && y >= 0 && x < fw && y < fh) { var v = dpix[(y * fw + x) * 4]; if (v > 0 && v < 255) out = v - 1; }
    draw();
    return out;
  }

  var tags = {};
  D.items.forEach(function (it) {
    if (it.kind === "box") return;
    var el = document.createElement("span");
    el.className = "vb-tag"; el.textContent = it.num == null ? "•" : String(it.num);
    el.style.background = it.color; el.title = it.name + ": " + it.value;
    el.addEventListener("mouseenter", function () { highlight(it.id); });
    el.addEventListener("mouseleave", function () { highlight(null); });
    tagsBox.appendChild(el); tags[it.id] = el;
  });

  function draw() {
    var dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    EYE = eyePos();
    M = mul(persp(0.62, w / Math.max(h, 1), 5, 2000), lookAt(EYE, D.target, [0, 1, 0]));
    gl.useProgram(prog); disableAll();
    gl.uniformMatrix4fv(L.uMVP, false, new Float32Array(M)); gl.uniform3fv(L.uEye, EYE);
    var b = bodies[S.pose] || bodies.neutral;
    var xray = D.items.some(function (it) { return it.kind === "bar" && shown(it); });
    function bodySetup() {
      disableAll();
      attrib(L.aPos, b.p, 3); attrib(L.aNor, b.n, 3); attrib(L.aReg, regBuf, 1);
      var useTex = S.mode === "photo" && texReady && uvBuf;
      if (useTex) { attrib(L.aUV, uvBuf, 2); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, texObj); gl.uniform1i(L.uTex, 0); } else gl.vertexAttrib2f(L.aUV, 0, 0);
      var colBuf = S.mode === "dexa" ? dexaBuf : (S.mode === "photo" && !useTex ? vcolBuf : null);
      if (colBuf) attrib(L.aCol, colBuf, 3); else gl.vertexAttrib3f(L.aCol, 0.7, 0.7, 0.7);
      gl.uniform1f(L.uUseTex, useTex ? 1 : 0); gl.uniform1f(L.uUseCol, colBuf ? 1 : 0);
      gl.uniform3fv(L.uColor, D.body_color); gl.uniform1f(L.uLit, S.mode === "photo" && (useTex || colBuf) ? 0.45 : 1.0);
      gl.uniform1f(L.uSel, S.sel);
    }
    function drawBody() { gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1.0, 1.0); drawElems(); gl.disable(gl.POLYGON_OFFSET_FILL); }
    function drawOverlays() {
      if (!ov.length) return;
      disableAll();
      attrib(L.aPos, ovP, 3); attrib(L.aNor, ovN, 3);
      gl.vertexAttrib2f(L.aUV, 0, 0); gl.vertexAttrib3f(L.aCol, 0, 0, 0); gl.vertexAttrib1f(L.aReg, -5);
      gl.uniform1f(L.uUseTex, 0); gl.uniform1f(L.uUseCol, 0); gl.uniform1f(L.uSel, -1);
      gl.uniform1f(L.uLit, 0.55); gl.uniform1f(L.uAlpha, 1.0);
      D.items.forEach(function (it) {
        if (!shown(it)) return;
        var c = it.rgb;
        if (S.hl && S.hl !== it.id && it.kind !== "box") c = [0.35 * c[0] + 0.45, 0.35 * c[1] + 0.45, 0.35 * c[2] + 0.45];
        gl.uniform3fv(L.uColor, c);
        gl.drawArrays(gl.TRIANGLES, it.start, it.count);
      });
    }
    if (!xray) {
      bodySetup(); gl.uniform1f(L.uAlpha, 1.0); drawBody(); drawOverlays();
    } else {
      drawOverlays();
      bodySetup();
      gl.colorMask(false, false, false, false); drawBody(); gl.colorMask(true, true, true, true);
      gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthFunc(gl.LEQUAL); gl.uniform1f(L.uAlpha, 0.4); drawBody(); gl.depthFunc(gl.LESS); gl.disable(gl.BLEND);
    }
    S.xray = xray;
    if (S.nums || S.hl) depthPass(w, h, b);
    gl.viewport(0, 0, canvas.width, canvas.height);
    placeTags(w, h);
  }

  function placeTags(w, h) {
    var off = canvas.offsetTop, cx = w / 2, toCam = norm([EYE[0] - D.target[0], 0, EYE[2] - D.target[2]]);
    D.items.forEach(function (it) {
      var el = tags[it.id];
      if (!el) return;
      if (!shown(it) || (!S.nums && S.hl !== it.id)) { el.style.display = "none"; return; }
      var vis = [], all = [];
      it.anchors.forEach(function (a) {
        var p = project(a, w, h);
        if (p[2] <= 0) return;
        all.push(p);
        if (!occl || (it.kind === "bar" && S.xray)) { vis.push(p); return; }
        var de = Math.hypot(a[0] - EYE[0], a[1] - EYE[1], a[2] - EYE[2]);
        if (de <= surfaceDist(p[0], p[1]) + 1.5) vis.push(p);
      });
      var hidden = !vis.length || (!occl && dot([it.centroid[0] - D.target[0], 0, it.centroid[2] - D.target[2]], toCam) < -20);
      var pool = !hidden ? vis : S.hl === it.id ? all : [];
      if (!pool.length) { el.style.display = "none"; return; }
      var right = project(it.centroid, w, h)[0] >= cx, best = pool[0];
      if (it.kind === "ring") pool.forEach(function (p) { if (right ? p[0] > best[0] : p[0] < best[0]) best = p; });
      el.style.display = "block"; el.style.left = best[0] + "px"; el.style.top = (best[1] + off) + "px";
      el.classList.toggle("left", !right); el.classList.toggle("far", hidden); el.classList.toggle("hl", S.hl === it.id);
    });
  }

  function esc(t) { return String(t).replace(/[&<>"]/g, function (c) { return {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]; }); }
  function describe(it) {
    if (S.sel >= 0) return describeRegion(D.parts[S.sel]);
    if (!it) { info.innerHTML = "<small>" + esc(UI.hint) + "</small>"; return; }
    var head = (it.num == null ? "" : it.num + " · ") + esc(it.name) + (it.value ? ": <b>" + esc(it.value) + "</b>" : "") + (it.conf ? " · " + esc(UI.conf) + " " + esc(it.conf) : "");
    var note = it.frame === "standing" ? " <small>(" + esc(UI.standing_note) + ")</small>" : "";
    info.innerHTML = head + note + (it.help ? "<br><small>" + esc(it.help) + "</small>" : "");
  }
  function describeRegion(name) {
    var r = D.regions[name];
    if (!r) { info.innerHTML = ""; return; }
    var rows = [[UI.volume, r.volume], [UI.mass, r.mass], [UI.fat, r.fat], [UI.lean, r.lean], [UI.fat_pct, r.fat_pct]];
    var html = "<b>" + esc(r.label) + "</b> <small>" + esc(r.help) + "</small><table>" +
      rows.map(function (x) { return "<tr><td>" + esc(x[0]) + "</td><td><b>" + esc(x[1]) + "</b></td></tr>"; }).join("") + "</table>";
    var ms = D.items.filter(function (it) { return it.region === name && it.kind !== "box"; });
    if (ms.length) html += "<small>" + esc(UI.measures_here) + ":</small><div class='mlist'>" + ms.map(function (it) {
      return "<span data-item='" + esc(it.id) + "'>" + (it.num == null ? "" : it.num + " · ") + esc(it.name) + ": <b>" + esc(it.value) + "</b></span>"; }).join("") + "</div>";
    html += "<small>" + esc(UI.model_note) + "</small>";
    info.innerHTML = html;
    info.querySelectorAll("[data-item]").forEach(function (el) {
      el.addEventListener("mouseenter", function () { S.hl = el.getAttribute("data-item"); draw(); });
      el.addEventListener("mouseleave", function () { S.hl = null; draw(); });
    });
  }
  function find(id) { for (var i = 0; i < D.items.length; i++) if (D.items[i].id === id) return D.items[i]; return null; }
  function highlight(id, show) {
    var it = id ? find(id) : null;
    if (it && show && it.frame !== S.pose) setPose(it.frame);
    S.hl = it && it.frame === S.pose ? id : null;
    if (it) S.sel = -1;
    describe(it); draw();
  }
  function selectRegion(idx) {
    S.sel = idx; S.hl = null;
    if (idx >= 0) describeRegion(D.parts[idx]); else describe(null);
    draw();
  }
  function setPose(p) {
    if (!bodies[p]) return;
    S.pose = p;
    root.querySelectorAll("[data-act=pose]").forEach(function (b) { b.textContent = p === "neutral" ? UI.pose_neutral : UI.pose_standing; b.setAttribute("aria-pressed", p === "standing" ? "true" : "false"); });
  }
  function setMode(m) {
    S.mode = m; root.classList.toggle("dexa", m === "dexa");
    root.querySelectorAll("[data-mode]").forEach(function (b) { b.setAttribute("aria-pressed", b.getAttribute("data-mode") === m ? "true" : "false"); });
  }

  var drag = null, moved = 0;
  canvas.addEventListener("pointerdown", function (ev) { drag = [ev.clientX, ev.clientY]; moved = 0; canvas.setPointerCapture(ev.pointerId); });
  canvas.addEventListener("pointermove", function (ev) {
    if (!drag) return;
    var dx = ev.clientX - drag[0], dy = ev.clientY - drag[1]; moved += Math.abs(dx) + Math.abs(dy);
    S.yaw -= dx * 0.01; S.pitch = Math.max(-1.3, Math.min(1.3, S.pitch + dy * 0.01));
    drag = [ev.clientX, ev.clientY]; draw();
  });
  canvas.addEventListener("pointerup", function (ev) {
    if (drag && moved < 4) {
      var rect = canvas.getBoundingClientRect();
      selectRegion(pickRegion(ev.clientX - rect.left, ev.clientY - rect.top));
    }
    drag = null;
  });
  canvas.addEventListener("pointercancel", function () { drag = null; });
  canvas.addEventListener("wheel", function (ev) { ev.preventDefault(); zoom(Math.exp(ev.deltaY * 0.001)); }, {passive: false});
  canvas.addEventListener("keydown", function (ev) {
    var k = ev.key;
    if (k === "ArrowLeft") S.yaw += 0.15; else if (k === "ArrowRight") S.yaw -= 0.15;
    else if (k === "ArrowUp") S.pitch = Math.min(1.3, S.pitch + 0.1); else if (k === "ArrowDown") S.pitch = Math.max(-1.3, S.pitch - 0.1);
    else if (k === "+" || k === "=") { zoom(0.9); return; } else if (k === "-") { zoom(1.1); return; } else if (k === "Escape") { selectRegion(-1); return; } else return;
    ev.preventDefault(); draw();
  });
  function zoom(f) { S.dist = Math.max(0.25 * D.view.dist, Math.min(2.5 * D.view.dist, S.dist * f)); draw(); }
  var VIEWS = {front: 0, left: Math.PI / 2, back: Math.PI, right: -Math.PI / 2, q3: 0.6};
  function spinLoop() { if (!S.spin) return; S.yaw += 0.012; draw(); requestAnimationFrame(spinLoop); }
  root.querySelectorAll("[data-act]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var a = btn.getAttribute("data-act");
      if (a in VIEWS) { S.yaw = VIEWS[a]; S.pitch = a === "q3" ? 0.18 : 0.0; }
      else if (a === "spin") { S.spin = !S.spin; btn.setAttribute("aria-pressed", S.spin ? "true" : "false"); if (S.spin) spinLoop(); }
      else if (a === "pose") setPose(S.pose === "neutral" ? "standing" : "neutral");
      else if (a === "tapes") { S.tapes = !S.tapes; btn.setAttribute("aria-pressed", S.tapes ? "true" : "false"); }
      else if (a === "bars") { S.bars = !S.bars; btn.setAttribute("aria-pressed", S.bars ? "true" : "false"); }
      else if (a === "nums") { S.nums = !S.nums; btn.setAttribute("aria-pressed", S.nums ? "true" : "false"); }
      else if (a === "zin") { zoom(0.85); return; } else if (a === "zout") { zoom(1.18); return; }
      else if (a === "reset") { S.yaw = D.view.yaw; S.pitch = D.view.pitch; S.dist = D.view.dist; selectRegion(-1); return; }
      draw();
    });
  });
  root.querySelectorAll("[data-mode]").forEach(function (btn) {
    var m = btn.getAttribute("data-mode");
    if ((m === "dexa" && !D.has_regions) || (m === "photo" && !D.texture && !D.vcolors)) btn.disabled = true;
    btn.addEventListener("click", function () { setMode(m); draw(); });
  });
  document.querySelectorAll("[data-mid]").forEach(function (row) {
    var id = row.getAttribute("data-mid");
    if (!find(id)) return;
    row.classList.add("linked");
    row.addEventListener("mouseenter", function () { highlight(id, false); });
    row.addEventListener("mouseleave", function () { highlight(null); });
    row.addEventListener("click", function () { highlight(id, true); root.scrollIntoView({behavior: "smooth", block: "nearest"}); });
  });
  document.querySelectorAll("[data-region]").forEach(function (row) {
    var idx = D.parts.indexOf(row.getAttribute("data-region"));
    if (idx < 0 || !D.has_regions) return;
    row.classList.add("linked");
    row.addEventListener("click", function () { setMode("dexa"); selectRegion(idx); root.scrollIntoView({behavior: "smooth", block: "nearest"}); });
  });
  if (!bodies.standing) root.querySelectorAll("[data-act=pose]").forEach(function (b) { b.disabled = true; });
  var legend = root.querySelector(".vb-legend .ramp");
  if (legend) legend.style.background = "linear-gradient(90deg," + D.fat_ramp.join(",") + ")";
  window.vailaBody = {mode: function (m) { setMode(m); draw(); }, region: function (n) { selectRegion(D.parts.indexOf(n)); }, view: function (v) { S.yaw = VIEWS[v]; S.pitch = 0; draw(); }};
  window.addEventListener("resize", draw);
  setMode(S.mode); describe(null); setPose("neutral"); draw();
})();
"""


def viewer_html(run: RunData, lang: str) -> str:
    """The viewer block (markup + data + script) to embed in a page."""
    ui = VIEWER_UI[lang]
    payload = viewer_payload(run, lang)
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    data = data.replace("</", "<\\/")
    modes = "".join(
        f'<button type="button" data-mode="{m}" aria-pressed="false">{e(ui["mode_" + m])}</button>'
        for m in ("photo", "dexa", "clay")
    )
    buttons = [
        ("front", ui["front"], None),
        ("left", ui["left"], None),
        ("right", ui["right"], None),
        ("back", ui["back"], None),
        ("q3", ui["q3"], None),
        ("spin", ui["spin"], "false"),
        ("pose", ui["pose_neutral"], "false"),
        ("tapes", ui["tapes"], "true"),
        ("bars", ui["bars"], "false"),
        ("nums", ui["numbers"], "true"),
    ]
    bar = f'<span class="grp">{modes}</span>' + "".join(
        f'<button type="button" data-act="{a}"'
        + (f' aria-pressed="{p}"' if p is not None else "")
        + f">{e(label)}</button>"
        for a, label, p in buttons
    )
    bar += (
        '<span class="sep"></span><button type="button" data-act="zout" aria-label="zoom out">−</button>'
        '<button type="button" data-act="zin" aria-label="zoom in">+</button>'
        f'<button type="button" data-act="reset">{e(ui["reset"])}</button>'
    )
    lo, hi = FAT_RAMP_RANGE
    legend = (
        f'<div class="vb-legend">{e(ui["legend"])}<div class="ramp"></div>'
        f'<div class="ends"><span>≤ {num(lo, 0, lang)} %</span><span>≥ {num(hi, 0, lang)} %</span></div></div>'
    )
    return (
        f'<div class="vb" id="vb"><div class="vb-bar">{bar}</div>'
        '<canvas tabindex="0" aria-label="3D body"></canvas><div class="vb-labels"></div>'
        f'{legend}<div class="vb-fallback">{e(ui["nogl"])}</div><div class="vb-info"></div></div>'
        f'<script type="application/json" id="vb-data">{data}</script>'
        f"<script>{_VIEWER_JS}</script>"
    )


# ---------------------------------------------------------------------------
# Charts (inline SVG)
# ---------------------------------------------------------------------------


def range_svg(
    scale: RangeScale, value: float | None, lang: str, ci: tuple[float, float] | None = None
) -> str:
    """Reference bands as a ruler, the estimate as a marker and its 95 % interval above it."""
    W, H, x0, x1 = 640, 104, 12, 628
    lo, hi = scale.axis
    ty, th = 44, 24  # track

    def xpos(v: float) -> float:
        v = min(max(v, lo), hi)
        return x0 + (v - lo) / (hi - lo) * (x1 - x0)

    parts = [
        f'<svg class="range" viewBox="0 0 {W} {H}" role="img" '
        f'aria-label="{e(scale.name(lang))}: {e(num(value, scale.decimals, lang))}">'
    ]
    for b in scale.bands:
        a_, b_ = xpos(max(b.lo, lo)), xpos(min(b.hi, hi))
        if b_ - a_ < 1:
            continue
        rng = (
            f"< {num(b.hi, scale.decimals, lang)}"
            if b.lo == -INF
            else f"≥ {num(b.lo, scale.decimals, lang)}"
            if b.hi == INF
            else f"{num(b.lo, scale.decimals, lang)}–{num(b.hi, scale.decimals, lang)}"
        )
        parts.append(
            f'<rect x="{a_ + 1:.1f}" y="{ty}" width="{max(b_ - a_ - 2, 1):.1f}" height="{th}" rx="4" '
            f'class="band-{b.key}"><title>{e(b.label(lang))}: {e(rng)} {e(scale.unit)}</title></rect>'
        )
        label = b.label(lang)
        fits = b_ - a_ > 7.0 * len(label) + 8
        parts.append(
            f'<text x="{(a_ + b_) / 2:.1f}" y="{ty + 16 if fits else ty + th + 32}" '
            f'text-anchor="middle" class="band-text{"" if fits else " out"}">{e(label)}</text>'
        )
    for b in scale.bands[1:]:
        if lo < b.lo < hi:
            parts.append(
                f'<text x="{xpos(b.lo):.1f}" y="{ty + th + 14}" text-anchor="middle" class="tick">'
                f"{e(num(b.lo, scale.decimals, lang))}</text>"
            )
    if value is not None and math.isfinite(value):
        vx = xpos(value)
        if ci is not None:
            ca, cb = xpos(ci[0]), xpos(ci[1])
            parts.append(
                f'<g class="ci"><line x1="{ca:.1f}" x2="{cb:.1f}" y1="{ty - 16}" y2="{ty - 16}"/>'
                f'<line x1="{ca:.1f}" x2="{ca:.1f}" y1="{ty - 21}" y2="{ty - 11}"/>'
                f'<line x1="{cb:.1f}" x2="{cb:.1f}" y1="{ty - 21}" y2="{ty - 11}"/>'
                f"<title>{e(t('ci95', lang))}: {e(num(ci[0], scale.decimals, lang))}–"
                f"{e(num(ci[1], scale.decimals, lang))}</title></g>"
            )
        anchor = "start" if vx < 70 else "end" if vx > W - 70 else "middle"
        parts.append(
            f'<path class="marker" d="M{vx:.1f},{ty + 2} l-7,-11 h14 z"/>'
            f'<line class="marker-line" x1="{vx:.1f}" x2="{vx:.1f}" y1="{ty}" y2="{ty + th}"/>'
            f'<text x="{vx:.1f}" y="{ty - 27}" text-anchor="{anchor}" class="value">'
            f"{e(num(value, scale.decimals, lang))} {e(scale.unit)}</text>"
        )
    parts.append("</svg>")
    return "".join(parts)


def forest_svg(
    estimates: list[dict[str, Any]],
    ensemble: dict[str, Any],
    lang: str,
    eq_names: dict[str, str],
    reference: tuple[float, str] | None = None,
) -> str:
    """Forest plot of the equations; ``reference`` = (%fat, label) draws a dashed line."""
    rows = [x for x in estimates if x.get("body_fat_pct") is not None]
    if not rows:
        return ""
    vals = [r["body_fat_pct"] for r in rows]
    sds = [r.get("sd_total_pct") or 0.0 for r in rows]
    lo = min([v - 1.96 * s for v, s in zip(vals, sds, strict=True)] + [0.0])
    hi = max([v + 1.96 * s for v, s in zip(vals, sds, strict=True)] + [40.0])
    lo, hi = max(0.0, math.floor(lo / 5) * 5), min(70.0, math.ceil(hi / 5) * 5)
    W, row_h, left, right = 680, 30, 190, 660
    H = (len(rows) + 2) * row_h + 40

    def xpos(v: float) -> float:
        return left + (min(max(v, lo), hi) - lo) / (hi - lo) * (right - left)

    out = [
        f'<svg class="forest" viewBox="0 0 {W} {H}" role="img" aria-label="{e(t("comp_forest", lang))}">'
    ]
    for tick in range(int(lo), int(hi) + 1, 5):
        out.append(
            f'<line class="grid" x1="{xpos(tick):.1f}" x2="{xpos(tick):.1f}" y1="10" y2="{H - 38}"/>'
            f'<text class="tick" x="{xpos(tick):.1f}" y="{H - 24}" text-anchor="middle">{tick}</text>'
        )
    y = 10 + row_h // 2
    for r in rows:
        v, s = r["body_fat_pct"], r.get("sd_total_pct") or 0.0
        cls = "in" if r.get("in_ensemble") and r.get("valid") else "out"
        name = eq_names.get(r["equation"], r["equation"])
        out.append(
            f'<g class="row {cls}"><text class="lab" x="{left - 10}" y="{y + 4}" text-anchor="end">{e(name)}</text>'
            f'<line x1="{xpos(v - 1.96 * s):.1f}" x2="{xpos(v + 1.96 * s):.1f}" y1="{y}" y2="{y}"/>'
            f'<circle cx="{xpos(v):.1f}" cy="{y}" r="5"/>'
            f"<title>{e(name)}: {e(num(v, 1, lang))} % ± {e(num(1.96 * s, 1, lang))}</title></g>"
        )
        y += row_h
    bf, sd = ensemble.get("body_fat_pct"), ensemble.get("sd_pct")
    if bf is not None:
        y += 4
        ci = ensemble.get("ci95_pct") or [bf, bf]
        lab = "Conjunto" if lang == "pt" else "Ensemble"
        out.append(
            f'<g class="row ens"><text class="lab" x="{left - 10}" y="{y + 4}" text-anchor="end">{lab}</text>'
            f'<line x1="{xpos(ci[0]):.1f}" x2="{xpos(ci[1]):.1f}" y1="{y}" y2="{y}"/>'
            f'<path d="M{xpos(bf):.1f},{y - 8} l8,8 l-8,8 l-8,-8 z"/>'
            f"<title>{lab}: {e(num(bf, 1, lang))} % (DP {e(num(sd, 1, lang))})</title></g>"
        )
    if reference is not None:
        rv, rlab = reference
        x = xpos(rv)
        out.append(
            f'<g class="refline"><line x1="{x:.1f}" x2="{x:.1f}" y1="6" y2="{H - 38}" '
            'stroke="currentColor" stroke-width="2" stroke-dasharray="5 4"/>'
            f'<text class="tick" x="{x + 4:.1f}" y="14">{e(rlab)} {e(num(rv, 1, lang))} %</text>'
            f"<title>{e(rlab)}: {e(num(rv, 1, lang))} %</title></g>"
        )
    axis = t("col_bf", lang) + " (%)"
    out.append(
        f'<text class="tick" x="{(left + right) / 2:.1f}" y="{H - 4}" text-anchor="middle">'
        f"{e(axis)}</text></svg>"
    )
    return "".join(out)


def split_bar_svg(mass: float, fm: float | None, lang: str) -> str:
    if fm is None or mass <= 0:
        return ""
    ffm = mass - fm
    W, left, right = 680, 10, 670
    w_fm = (right - left) * fm / mass
    fm_lab = f"{t('fat_mass', lang)} {num(fm, 1, lang)} kg ({num(100 * fm / mass, 1, lang)} %)"
    ffm_lab = f"{t('ffm', lang)} {num(ffm, 1, lang)} kg"
    return (
        f'<svg class="split" viewBox="0 0 {W} 74" role="img" aria-label="{e(fm_lab)}; {e(ffm_lab)}">'
        f'<rect class="fm" x="{left}" y="8" width="{max(w_fm - 1, 1):.1f}" height="30" rx="4"><title>{e(fm_lab)}</title></rect>'
        f'<rect class="ffm" x="{left + w_fm + 1:.1f}" y="8" width="{max(right - left - w_fm - 1, 1):.1f}" height="30" rx="4"><title>{e(ffm_lab)}</title></rect>'
        f'<text class="lab" x="{left}" y="58">{e(fm_lab)}</text>'
        f'<text class="lab" x="{right}" y="58" text-anchor="end">{e(ffm_lab)}</text></svg>'
    )


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _img_b64(path: Path, max_w: int = 560, quality: int = 82) -> str | None:
    if not path.is_file():
        return None
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    return _array_b64(img, max_w, quality)


def _array_b64(img: np.ndarray, max_w: int = 560, quality: int = 85) -> str:
    h, w = img.shape[:2]
    if w > max_w:
        img = cv2.resize(img, (max_w, round(h * max_w / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def classify_sentence(
    scale: RangeScale, value: float | None, lang: str, ci: tuple[float, float] | None = None
) -> str:
    if value is None:
        return t("none_value", lang)
    band = scale.band_of(value)
    txt = (
        f"{num(value, scale.decimals, lang)} {scale.unit}".strip()
        + f" → <b>{e(band.label(lang))}</b>"
    )
    edges = [b.lo for b in scale.bands[1:]]
    tol = 0.5 if scale.decimals <= 1 else 0.01
    if any(abs(value - x) <= tol for x in edges):
        txt += f" ({t('near_limit', lang)})"
    if ci is not None:
        bands = []
        for b in scale.bands:
            if ci[0] < b.hi and ci[1] >= b.lo and b.label(lang) not in bands:
                bands.append(b.label(lang))
        if len(bands) > 1:
            names = ", ".join(bands[:-1]) + f" {t('and', lang)} " + bands[-1]
            txt += "; " + t("ci_spans", lang).format(
                a=num(ci[0], scale.decimals, lang), b=num(ci[1], scale.decimals, lang), bands=names
            )
    return txt


_CSS = """
:root{--surface-1:#ffffff;--surface-2:#f6f5f3;--text-1:#191919;--text-2:#5f5f5f;--line:#dedbd6;--accent:#257de0;
--viewer-bg:#fbfaf8;--band-low:#cce3fd;--band-good:#bfe8c6;--band-warn:#fde4a6;--band-high:#f9c9b0;--band-vhigh:#f2a7a0;
--fm:#f47230;--ffm:#257de0;--conf-high:#0aac23;--conf-medium:#fbb315;--conf-low:#f18a59;--st-pass:#0aac23;--st-warn:#fbb315;--st-fail:#dc3c3d}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--surface-1:#191919;--surface-2:#222120;--text-1:#efefef;--text-2:#a3a3a3;--line:#3a3836;
--accent:#338ced;--viewer-bg:#1e1d1c;--band-low:#1d3f66;--band-good:#1f4d29;--band-warn:#5c4a12;--band-high:#653620;--band-vhigh:#6b2624;--fm:#e76624;--ffm:#338ced}}
:root[data-theme="dark"]{--surface-1:#191919;--surface-2:#222120;--text-1:#efefef;--text-2:#a3a3a3;--line:#3a3836;
--accent:#338ced;--viewer-bg:#1e1d1c;--band-low:#1d3f66;--band-good:#1f4d29;--band-warn:#5c4a12;--band-high:#653620;--band-vhigh:#6b2624;--fm:#e76624;--ffm:#338ced}
*{box-sizing:border-box}
body{margin:0;background:var(--surface-1);color:var(--text-1);font:16px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1040px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:28px;line-height:1.2;margin:0 0 4px}
h2{font-size:21px;margin:40px 0 10px;padding-top:12px;border-top:1px solid var(--line)}
h3{font-size:17px;margin:22px 0 8px}
a{color:var(--accent)}
code{font:13px ui-monospace,SFMono-Regular,Menlo,monospace;background:var(--surface-2);padding:1px 4px;border-radius:4px}
pre{white-space:pre-wrap;word-break:break-all;background:var(--surface-2);padding:10px 12px;border-radius:8px;font:13px ui-monospace,Menlo,monospace}
.muted{color:var(--text-2)}
.top{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;flex-wrap:wrap}
.disclaimer{border-left:4px solid var(--st-warn);background:var(--surface-2);padding:10px 14px;border-radius:6px;margin:16px 0}
.facts{display:flex;flex-wrap:wrap;gap:6px 18px;margin:10px 0;color:var(--text-2)}
.facts b{color:var(--text-1)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:14px 0}
.tile{border:1px solid var(--line);border-radius:12px;padding:12px 14px;background:var(--surface-1)}
.tile .k{font-size:13px;color:var(--text-2)}
.tile .v{font-size:26px;font-weight:650;line-height:1.2;margin:2px 0}
.tile .v small{font-size:14px;font-weight:500;color:var(--text-2)}
.tile .s{font-size:13px;color:var(--text-2)}
.short{background:var(--surface-2);border-radius:10px;padding:12px 16px}
.short li{margin:4px 0}
nav.toc{font-size:14px;columns:2;column-gap:24px;background:var(--surface-2);padding:10px 16px;border-radius:10px}
nav.toc a{display:block;padding:2px 0;text-decoration:none}
table{width:100%;border-collapse:collapse;font-size:14px;margin:8px 0 4px}
th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-weight:600;color:var(--text-2);font-size:13px}
td.num{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
tr.linked{cursor:pointer}
tr.linked:hover{background:var(--surface-2)}
.n{display:inline-block;min-width:22px;height:22px;border-radius:11px;text-align:center;font:600 12px/22px system-ui,sans-serif;color:#191919;border:1px solid rgba(0,0,0,.5)}
.badge{display:inline-block;white-space:nowrap;font-size:12px;padding:1px 8px;border-radius:10px;border:1px solid var(--line)}
.badge.conf-high span,.badge.st-pass span{color:var(--conf-high)}
.badge.conf-medium span,.badge.st-warn span{color:#b98200}
.badge.conf-low span{color:#c9602f}
.badge.st-fail span{color:var(--st-fail)}
.flags{font-size:12px;color:var(--text-2)}
.range,.forest,.split{width:100%;height:auto;display:block;font-family:system-ui,sans-serif;max-width:820px}
.range .band-low{fill:var(--band-low)}.range .band-good{fill:var(--band-good)}.range .band-warn{fill:var(--band-warn)}
.range .band-high{fill:var(--band-high)}.range .band-vhigh{fill:var(--band-vhigh)}
.range .band-text{font-size:12px;fill:var(--text-1)}.range .band-text.out{fill:var(--text-2);font-size:11px}
.range .tick,.forest .tick{font-size:11px;fill:var(--text-2)}
.range .value{font-size:13px;font-weight:650;fill:var(--text-1)}
.range .marker{fill:var(--text-1)}.range .marker-line{stroke:var(--text-1);stroke-width:2}
.range .ci line{stroke:var(--text-1);stroke-width:2;stroke-linecap:round}
.rangebox{border:1px solid var(--line);border-radius:12px;padding:10px 14px;margin:10px 0}
.rangebox h3{margin:0 0 2px;font-size:15px}
.rangebox p{margin:2px 0;font-size:14px}
.forest .grid{stroke:var(--line);stroke-width:1}
.forest .lab{font-size:13px;fill:var(--text-1)}
.forest .row line{stroke:var(--text-1);stroke-width:2;stroke-linecap:round}
.forest .row circle{fill:var(--accent);stroke:var(--surface-1);stroke-width:2}
.forest .row.out line{stroke:var(--text-2);stroke-dasharray:4 3}.forest .row.out circle{fill:var(--text-2)}.forest .row.out .lab{fill:var(--text-2)}
.forest .row.ens path{fill:var(--fm);stroke:var(--surface-1);stroke-width:2}.forest .row.ens .lab{font-weight:650}
.split .fm{fill:var(--fm)}.split .ffm{fill:var(--ffm)}.split .lab{font-size:13px;fill:var(--text-1)}
.renders{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}
.renders figure,.photos figure{margin:0;text-align:center}
.renders img,.photos img{width:100%;height:auto;border-radius:8px;border:1px solid var(--line);background:#fff}
figcaption{font-size:13px;color:var(--text-2)}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:13px;color:var(--text-2);margin:6px 0}
.legend i{display:inline-block;width:14px;height:14px;border-radius:7px;vertical-align:-2px;margin-right:4px;border:1px solid rgba(0,0,0,.4)}
.view{border:1px solid var(--line);border-radius:12px;padding:12px;margin:12px 0}
.view h3{margin:0 0 8px}
.photos{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:8px}
.tips li{margin:4px 0}
ol.steps li{margin:6px 0}
.refs li{margin:4px 0;font-size:14px}
footer{margin-top:40px;font-size:13px;color:var(--text-2)}
@media (max-width:720px){.renders{grid-template-columns:repeat(2,1fr)}nav.toc{columns:1}.photos{grid-template-columns:1fr}
td.how,th.how{display:none}}
@media print{.vb,nav.toc,.noprint{display:none!important}body{font-size:12px}h2{break-before:auto}
.view,.rangebox,table{break-inside:avoid}main{max-width:none;padding:0}}
"""


DEXA_INDEX_TEXT: dict[str, dict[str, str]] = {
    "total_fat_pct": {
        "pt": "% de gordura do corpo todo usado como âncora (a referência medida, quando há; "
        "senão o conjunto de equações da seção 5).",
        "en": "Whole-body % fat used as the anchor (the measured reference when given; otherwise "
        "the equation ensemble of section 5).",
        "name_pt": "% gordura total",
        "name_en": "Total body % fat",
    },
    "fmi": {
        "pt": "Massa gorda ÷ estatura² (kg/m²): a gordura corrigida pelo tamanho do corpo.",
        "en": "Fat mass ÷ height² (kg/m²): fat corrected for body size.",
        "name_pt": "Massa gorda / estatura²",
        "name_en": "Fat mass / height²",
    },
    "ffmi": {
        "pt": "Massa livre de gordura ÷ estatura²: músculo, osso e órgãos corrigidos pelo tamanho.",
        "en": "Fat-free mass ÷ height²: muscle, bone and organs corrected for size.",
        "name_pt": "Massa livre de gordura / estatura²",
        "name_en": "Fat-free mass / height²",
    },
    "almi": {
        "pt": "Massa magra (com osso) de braços e pernas ÷ estatura²: massa muscular dos membros. "
        "O critério de sarcopenia do DEXA usa a massa magra sem osso, por isso não é comparado aqui.",
        "en": "Lean mass (with bone) of arms and legs ÷ height²: limb muscle mass. The DEXA "
        "sarcopenia criterion uses lean mass without bone, so it is not compared here.",
        "name_pt": "Massa magra apendicular / estatura²",
        "name_en": "Appendicular lean / height²",
    },
    "ag_ratio": {
        "pt": "% gordura androide ÷ % gordura ginoide: acima de 1 = mais gordura no abdome que nos "
        "quadris ('maçã'); abaixo de 1 = mais nos quadris ('pera').",
        "en": "Android % fat ÷ gynoid % fat: above 1 = more fat on the abdomen than the hips "
        "('apple'); below 1 = more on the hips ('pear').",
        "name_pt": "Androide / ginoide",
        "name_en": "Android / gynoid",
    },
    "trunk_legs_pf": {
        "pt": "% gordura do tronco ÷ % gordura das pernas.",
        "en": "Trunk % fat ÷ legs % fat.",
        "name_pt": "% gordura tronco / pernas",
        "name_en": "% fat trunk / legs",
    },
    "trunk_limb_fm": {
        "pt": "Gordura do tronco ÷ gordura de braços + pernas.",
        "en": "Trunk fat ÷ arms + legs fat.",
        "name_pt": "Gordura tronco / membros",
        "name_en": "Trunk / limb fat mass",
    },
}


def _com_bos_svg(com_bos: dict[str, Any], lang: str) -> str:
    """Top-down SVG diagram of the plantar Base of Support convex hull & 3D CoM projection."""
    hull_ml = list(com_bos.get("hull_ml_cm") or [])
    hull_ap = list(com_bos.get("hull_ap_cm") or [])
    if len(hull_ml) < 3 or len(hull_ml) != len(hull_ap):
        return ""
    com_ml = float(com_bos.get("com_ml_cm") or 0.0)
    com_ap = float(com_bos.get("com_ap_cm") or 0.0)
    bos_ml = float(com_bos.get("bos_centroid_ml_cm") or 0.0)
    bos_ap = float(com_bos.get("bos_centroid_ap_cm") or 0.0)

    all_ml = hull_ml + [com_ml, bos_ml]
    all_ap = hull_ap + [com_ap, bos_ap]
    min_ml, max_ml = min(all_ml) - 4.0, max(all_ml) + 4.0
    min_ap, max_ap = min(all_ap) - 4.0, max(all_ap) + 4.0
    span = max(max_ml - min_ml, max_ap - min_ap, 10.0)
    mid_ml = 0.5 * (min_ml + max_ml)
    mid_ap = 0.5 * (min_ap + max_ap)

    W, H, pad = 280.0, 260.0, 34.0
    usable = min(W, H) - 2.0 * pad

    def sx(ml: float) -> float:
        return W / 2.0 + ((ml - mid_ml) / span) * usable

    def sy(ap: float) -> float:
        return H / 2.0 - ((ap - mid_ap) / span) * usable

    pts_attr = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(hull_ml, hull_ap, strict=True))
    cx_bos, cy_bos = sx(bos_ml), sy(bos_ap)
    cx_com, cy_com = sx(com_ml), sy(com_ap)
    inside = bool(com_bos.get("within_bos", True))
    dot_col = "#16a34a" if inside else "#dc2626"
    lbl_ant = "Anterior"
    lbl_post = "Posterior"
    lbl_l = "Left" if lang == "en" else "Esq."
    lbl_r = "Right" if lang == "en" else "Dir."
    return (
        f'<figure style="max-width:300px"><svg viewBox="0 0 {W:.0f} {H:.0f}" '
        f'style="background:#fafafa;border:1px solid #ddd;border-radius:6px;width:100%">'
        f'<polygon points="{pts_attr}" fill="#dbeafe" stroke="#2563eb" stroke-width="2"/>'
        f'<line x1="{cx_bos:.1f}" y1="{cy_bos:.1f}" x2="{cx_com:.1f}" y2="{cy_com:.1f}" '
        f'stroke="#64748b" stroke-width="1.5" stroke-dasharray="3,2"/>'
        f'<circle cx="{cx_bos:.1f}" cy="{cy_bos:.1f}" r="4" fill="#2563eb"/>'
        f'<circle cx="{cx_com:.1f}" cy="{cy_com:.1f}" r="5.5" fill="{dot_col}" stroke="#fff" stroke-width="1.5"/>'
        f'<text x="{W / 2:.0f}" y="15" text-anchor="middle" font-size="11" fill="#475569">{lbl_ant} (+AP)</text>'
        f'<text x="{W / 2:.0f}" y="{H - 8:.0f}" text-anchor="middle" font-size="11" fill="#475569">{lbl_post} (-AP)</text>'
        f'<text x="8" y="{H / 2:.0f}" text-anchor="start" font-size="10" fill="#475569">{lbl_r}</text>'
        f'<text x="{W - 8:.0f}" y="{H / 2:.0f}" text-anchor="end" font-size="10" fill="#475569">{lbl_l}</text>'
        f"</svg><figcaption>{e(t('posture_com_note', lang))}</figcaption></figure>"
    )


def posture_section(run: RunData, lang: str) -> str:
    """Render the Photogrammetric Postural Alignment Screening & Static 3D CoM-to-BoS section."""
    post = run.result.get("posture")
    if not post or not post.get("metrics"):
        return f"<p>{t('posture_none', lang)}</p>"

    disc = post.get("disclaimer_pt" if lang == "pt" else "disclaimer_en") or ""
    html_ = f"<p>{t('posture_intro', lang)}</p>"
    if disc:
        html_ += f'<div class="disclaimer">{e(disc)}</div>'

    prot_bits = []
    if post.get("frontal_source"):
        prot_bits.append(
            f"{'Fonte frontal' if lang == 'pt' else 'Frontal source'}: <code>{e(post['frontal_source'])}</code>"
        )
    if post.get("a_pose_detected"):
        prot_bits.append(e(flag_text("a_pose_abduction", lang)))
    if not post.get("vertical_calibrated"):
        prot_bits.append(e(flag_text("vertical_uncalibrated", lang)))
    if prot_bits:
        html_ += f'<p class="muted">{" · ".join(prot_bits)}</p>'

    imgs = ""
    for fname, cap_key in (
        ("overlay_posture_frontal.png", "posture_overlay_frontal"),
        ("overlay_posture_lateral.png", "posture_overlay_lateral"),
    ):
        cand = run.out_dir / fname
        if not cand.is_file():
            cand = run.out_dir / "views" / fname
        b64 = _img_b64(cand)
        if b64:
            imgs += f'<figure><img alt="{e(t(cap_key, lang))}" src="{b64}"><figcaption>{e(t(cap_key, lang))}</figcaption></figure>'
    com_bos = post.get("com_bos")
    svg_bos = _com_bos_svg(com_bos, lang) if isinstance(com_bos, dict) else ""
    if imgs or svg_bos:
        html_ += f'<div class="photos">{imgs}{svg_bos}</div>'

    by_plane = post.get("by_plane") or {}
    plane_titles = (
        ("frontal", "posture_plane_frontal"),
        ("sagittal", "posture_plane_sagittal"),
        ("3d_static", "posture_plane_3d"),
    )
    for pkey, title_key in plane_titles:
        rows = by_plane.get(pkey) or []
        if not rows:
            continue
        trs = []
        for m in rows:
            label = m.get("label_pt" if lang == "pt" else "label_en", m["id"])
            if m.get("unit") == "bool":
                val_str = (
                    ("Sim" if m.get("value") else "Não")
                    if lang == "pt"
                    else ("Yes" if m.get("value") else "No")
                )
            else:
                v_s = num(m.get("value"), 1, lang)
                if (
                    isinstance(m.get("value"), int | float)
                    and float(m["value"]) > 0
                    and not str(v_s).startswith("+")
                ):
                    v_s = "+" + v_s
                sd_s = num(m.get("sd"), 1, lang)
                val_str = f"{v_s} ± {sd_s} {e(m.get('unit', ''))}"
            note_parts = [flag_text(fl, lang) for fl in (m.get("flags") or [])]
            if (m.get("sources") or {}).get("cva_disclaimer") and pkey == "sagittal":
                note_parts.append(
                    "proxy orelha-ombro (não substitui CVA palpado em C7)"
                    if lang == "pt"
                    else "ear-shoulder proxy (does not replace palpated C7 CVA)"
                )
            notes = "; ".join(note_parts)
            trs.append(
                f"<tr><td><b>{e(label)}</b>"
                + (f'<div class="flags">{e(notes)}</div>' if notes else "")
                + f'</td><td class="num">{val_str}</td>'
                + f"<td>{conf_badge(m.get('confidence', ''), lang)}</td>"
                + f'<td class="muted">{e(method_text(m.get("method", ""), lang))}</td></tr>'
            )
        html_ += (
            f"<h3>{t(title_key, lang)}</h3>"
            f"<table><thead><tr><th>{t('col_posture_metric', lang)}</th>"
            f'<th class="num">{t("col_value", lang)}</th><th>{t("col_conf", lang)}</th>'
            f"<th>{t('col_posture_notes', lang)}</th></tr></thead>"
            f"<tbody>{''.join(trs)}</tbody></table>"
        )
    return html_


def refine_reason(ref: dict[str, Any], lang: str) -> str:
    """Why the silhouette fit was not used, in the report language."""
    parts = []
    vol = ref.get("volume_change_pct")
    if vol is not None and abs(vol) > 5:
        parts.append(
            f"o volume do corpo mudaria {num(vol, 0, lang)} % na mesma estatura (o ajuste estava "
            "preenchendo a roupa folgada; fotografe com roupa justa)"
            if lang == "pt"
            else f"the body volume would change by {num(vol, 0, lang)} % at the same stature (the "
            "fit was filling loose clothing; photograph in tight clothes)"
        )
    a, b = ref.get("mean_iou_before"), ref.get("mean_iou_after")
    if a is not None and b is not None and not b > a:
        parts.append(
            "a sobreposição com as silhuetas não melhorou"
            if lang == "pt"
            else "the overlap with the silhouettes did not improve"
        )
    if not parts:
        return e(ref.get("reason", ""))
    return "; ".join(parts)


def personalization_html(run: RunData, lang: str) -> str:
    mesh = run.result.get("mesh") or {}
    items = []
    ref = mesh.get("refinement")
    if run.result.get("config", {}).get("refine_shape") is False:
        items.append(t("pers_refine_off", lang))
    elif ref:
        n = len([v for v in (ref.get("views") or {}).values() if "iou_before" in v])
        a, b = ref.get("mean_iou_before"), ref.get("mean_iou_after")
        if ref.get("accepted"):
            items.append(
                t("pers_refine_ok", lang).format(n=n, a=num(a, 3, lang), b=num(b, 3, lang))
            )
        else:
            items.append(
                t("pers_refine_no", lang).format(reason=refine_reason(ref, lang), a=num(a, 3, lang))
            )
    prof = (mesh.get("profile") or {}).get("targets") or {}
    by_id = run.by_id()
    changed = [
        f"{e(by_id.get(mid, {}).get('label_pt' if lang == 'pt' else 'label_en', mid))} "
        f"{num(v['mesh_cm'], 1, lang)} → {num(v['target_cm'], 1, lang)} cm"
        for mid, v in prof.items()
        if abs(v["target_cm"] - v["mesh_cm"]) >= 0.3
    ]
    if changed:
        items.append(t("pers_profile", lang).format(items="; ".join(changed)))
    tex = mesh.get("texture")
    if tex:
        items.append(
            t("pers_texture", lang).format(c=num(100 * tex.get("photo_coverage", 0), 0, lang))
        )
    if not items:
        return ""
    return (
        f'<div class="short"><b>{t("personal_title", lang)}</b><ul>'
        + "".join(f"<li>{x}</li>" for x in items)
        + "</ul></div>"
    )


_REF_ROW_LABEL = {
    "bmi": ("bmi", None),
    "body_fat_pct": ("body_fat", None),
    "fat_mass_kg": ("fat_mass", None),
    "fat_free_mass_kg": ("ffm", None),
    "fmi": (None, "fmi"),
    "ffmi": (None, "ffmi"),
}
_REF_SUBJECT_LABEL = {
    "sex": {"pt": "sexo", "en": "sex"},
    "age_years": {"pt": "idade", "en": "age"},
    "mass_kg": {"pt": "massa", "en": "mass"},
    "height_cm": {"pt": "estatura", "en": "height"},
}
_REF_CHECK_LABEL = {
    "fat_mass_kg": {"pt": "massa gorda × %GC", "en": "fat mass × %fat"},
    "fat_plus_fat_free_kg": {
        "pt": "massa gorda + massa livre de gordura = massa",
        "en": "fat mass + fat-free mass = mass",
    },
    "fat_free_mass_kg": {"pt": "massa livre de gordura × %GC", "en": "fat-free mass × %fat"},
    "bmi": {"pt": "IMC", "en": "BMI"},
    "ffmi": {"pt": "IMLG", "en": "FFMI"},
}


def _signed(value: Any, nd: int, lang: str) -> str:
    if value is None:
        return "—"
    v = round(float(value), nd)
    if v == 0:
        return num(0.0, nd, lang)
    return ("+" if v > 0 else "") + num(v, nd, lang)


def _decimals(value: Any, most: int = 2) -> int:
    """Fewest decimals (1..most) that show ``value`` as entered (72.35 -> 2, 178.0 -> 1)."""
    if value is None:
        return 1
    for nd in range(1, most):
        if abs(float(value) * 10**nd - round(float(value) * 10**nd)) < 1e-6:
            return nd
    return most


def _subject_value(value: Any, lang: str) -> str:
    if isinstance(value, int | float) and not isinstance(value, bool):
        return num(value, 0 if float(value).is_integer() else 2, lang)
    return t(str(value), lang) if str(value) in ("male", "female") else e(str(value))


def reference_label(ref: dict[str, Any]) -> str:
    return " ".join(x for x in (ref.get("method"), ref.get("date")) if x)


def reference_html(run: RunData, lang: str, eq_names: dict[str, str]) -> str:
    """Section-5 block: photos vs the external reference (BIA/DXA) and what disagrees."""
    val = run.result.get("validation") or {}
    ref = val.get("reference_composition")
    if not ref:
        return ""
    by_id = run.by_id()
    method = reference_label(ref)
    html_ = (
        f"<h3>{t('ref_title', lang)}</h3><p>"
        + t("ref_intro", lang).format(
            method=e(ref.get("method") or "?"),
            date=e(", " + ref["date"]) if ref.get("date") else "",
        )
        + "</p>"
    )
    trs = []
    for row in val.get("composition_rows", []):
        key, dex = _REF_ROW_LABEL.get(row["id"], (None, None))
        label = t(key, lang) if key else DEXA_INDEX_TEXT[dex]["name_" + lang] if dex else row["id"]
        unit = row["unit"].replace("kg/m2", "kg/m²")
        is_pct = row["id"] == "body_fat_pct"
        nd = 1 if is_pct else 2
        diff_unit = t("pp", lang) if is_pct else unit
        trs.append(
            f'<tr><td>{e(label)}</td><td class="num">{num(row["estimated"], nd, lang)} {e(unit)}</td>'
            f'<td class="num">{num(row["reference"], 2, lang)} {e(unit)}</td>'
            f'<td class="num">{_signed(row["error"], nd, lang)} {e(diff_unit)}</td></tr>'
        )
    html_ += (
        f'<table><thead><tr><th>{t("col_measure", lang)}</th><th class="num">{t("ref_col_photo", lang)}</th>'
        f'<th class="num">{t("ref_col_ref", lang)} ({e(method)})</th><th class="num">{t("ref_col_diff", lang)}</th></tr></thead>'
        f"<tbody>{''.join(trs)}</tbody></table>"
    )
    bf = val.get("body_fat") or {}
    ens = (run.result.get("body_composition") or {}).get("ensemble") or {}
    ci = ens.get("ci95_pct")
    if bf and ci:
        html_ += (
            "<p>"
            + t("ref_ci", lang).format(
                d=_signed(bf.get("error_pct_points"), 1, lang),
                where=t("ref_inside" if val.get("reference_in_ci95") else "ref_outside", lang),
                lo=num(ci[0], 1, lang),
                hi=num(ci[1], 1, lang),
            )
            + "</p>"
        )
    # Subject data and internal checks of the reference.
    bad = [c for c in val.get("subject_checks", []) if c["status"] == "warn"]
    if bad:
        items = "; ".join(
            f"{_REF_SUBJECT_LABEL.get(c['id'], {}).get(lang, c['id'])} {_subject_value(c['entered'], lang)} ≠ {_subject_value(c['reference'], lang)}"
            for c in bad
        )
        html_ += f'<p class="disclaimer">{t("ref_subject_warn", lang).format(items=items)}</p>'
    elif val.get("subject_checks"):
        html_ += f"<p>{t('ref_subject_ok', lang)}</p>"
    checks = ref.get("checks", [])
    if checks:
        wrong = [c for c in checks if c["status"] == "warn"]
        if wrong:
            items = "; ".join(
                f"{_REF_CHECK_LABEL.get(c['id'], {}).get(lang, c['id'])}: {num(c['given'], 2, lang)} ≠ {num(c['computed'], 2, lang)} {e(c['unit'])}"
                for c in wrong
            )
            html_ += f'<p class="disclaimer">{t("ref_checks_warn", lang).format(items=items)}</p>'
        else:
            items = "; ".join(
                f"{_REF_CHECK_LABEL.get(c['id'], {}).get(lang, c['id'])} ({_signed(c['difference'], 2, lang)} {e(c['unit'].replace('kg/m2', 'kg/m²'))})"
                for c in checks
            )
            html_ += f'<p class="muted">{t("ref_checks_ok", lang).format(items=items)}</p>'
    # Equations against the reference.
    eq_rows = []
    for row in val.get("equations", []):
        imp = row.get("implied") or {}
        imp_txt = (
            t("ref_eq_implied", lang).format(
                measure=e(
                    by_id.get(imp["id"], {}).get("label_pt" if lang == "pt" else "label_en")
                    or imp["id"]
                ),
                m=num(imp["measured_cm"], 1, lang),
                i=num(imp["implied_cm"], 1, lang),
            )
            if imp
            else "—"
        )
        status = (
            t("in_ensemble", lang)
            if row.get("in_ensemble")
            else t("experimental", lang)
            if row["equation"].startswith("volume")
            else t("reference_only", lang)
        )
        eq_rows.append(
            f'<tr><td><b>{e(eq_names.get(row["equation"], row["equation"]))}</b> <span class="muted">{e(status)}</span></td>'
            f'<td class="num">{num(row["estimated_pct"], 1, lang)} %</td>'
            f'<td class="num">{_signed(row["error_pct_points"], 1, lang)}</td><td>{imp_txt}</td></tr>'
        )
    if eq_rows:
        html_ += (
            f"<h3>{t('ref_eq_title', lang)}</h3><table><thead><tr><th>{t('col_equation', lang)}</th>"
            f'<th class="num">{t("col_bf", lang)}</th><th class="num">{t("ref_col_diff", lang)} (p.p.)</th>'
            f"<th>{t('ref_col_implied', lang)}</th></tr></thead><tbody>{''.join(eq_rows)}</tbody></table>"
            f'<p class="muted">{t("ref_eq_note", lang)}</p>'
        )
    vol = val.get("volume")
    if vol:
        key = "ref_volume_bad" if vol["excess_pct"] > 5.0 else "ref_volume_ok"
        mass = (run.result.get("subject") or {}).get("mass_kg")
        html_ += (
            "<p>"
            + t(key, lang).format(
                v=num(vol["mesh_l"], 1, lang),
                mass=num(mass, 2, lang),
                bf=num(ref["body_fat_pct"], 2, lang),
                x=num(vol["expected_l"], 1, lang),
                air=num(vol["air_l"], 1, lang),
                pct=_signed(vol["excess_pct"], 1, lang) + " %",
                impl=num(vol.get("implied_body_fat_pct"), 0, lang),
            )
            + "</p>"
        )
    html_ += f'<p class="muted">{t("ref_n1", lang)}</p>'
    return html_


def regions_section(run: RunData, lang: str) -> str:
    rc = run.result.get("regional_composition")
    if not rc or not run.has_body:
        return f"<p>{t('no_regions', lang)}</p>"
    html_ = f"<p>{t('regions_intro', lang)}</p>"
    html_ += f'<div class="disclaimer">{t("regions_caveat", lang).format(n="12 946" if lang == "pt" else "12,946")}</div>'
    anchor = rc.get("anchor") or {}
    if anchor.get("source") == "reference":
        html_ += (
            "<p>"
            + t("anchor_ref", lang).format(
                method=e(" ".join(x for x in (anchor.get("method"), anchor.get("date")) if x)),
                bf=num(anchor.get("body_fat_pct"), 2, lang),
                photo=num(anchor.get("photo_estimate_pct"), 1, lang),
            )
            + "</p>"
        )
    elif anchor:
        html_ += (
            f"<p>{t('anchor_photo', lang).format(bf=num(anchor.get('body_fat_pct'), 1, lang))}</p>"
        )
    dexa = render_views(run, mode="dexa")
    photo = render_views(run)
    if dexa:
        figs = "".join(
            f'<figure><img alt="" src="{_array_b64(img, 420, 88)}"><figcaption>{e(t("view_" + name, lang))} · DEXA</figcaption></figure>'
            for name, img in dexa.items()
        ) + "".join(
            f'<figure><img alt="" src="{_array_b64(photo[name], 420, 88)}"><figcaption>{e(t("view_" + name, lang))} · {e(VIEWER_UI[lang]["mode_photo"])}</figcaption></figure>'
            for name in ("front", "back")
            if name in photo
        )
        lo, hi = FAT_RAMP_RANGE
        html_ += (
            f'<h3>{t("dexa_views", lang)}</h3><div class="renders">{figs}</div>'
            f'<div class="legend"><span>{num(lo, 0, lang)} %</span>'
            f'<span style="display:inline-block;width:160px;height:10px;border-radius:3px;'
            f'background:linear-gradient(90deg,{",".join(FAT_RAMP)})"></span>'
            f"<span>{num(hi, 0, lang)} %</span><span>{t('dexa_legend', lang)}</span></div>"
        )
    trs = []
    for name in (
        "arm_l",
        "arm_r",
        "trunk",
        "leg_l",
        "leg_r",
        "subtotal",
        "head",
        "total",
        "android",
        "gynoid",
    ):
        r = rc["rows"].get(name)
        if not r:
            continue
        bold = name in ("subtotal", "total")
        sd = f" ± {num(r['fat_pct_sd'], 1, lang)}" if r.get("fat_pct_sd") else ""
        attr = f' data-region="{name}"' if name not in ("subtotal", "total") else ""
        lab = region_label(name, lang)
        trs.append(
            f"<tr{attr}><td>{'<b>' + e(lab) + '</b>' if bold else e(lab)}"
            f'<div class="flags">{e(region_help(name, lang))}</div></td>'
            f'<td class="num">{num(1000 * r["fat_kg"], 0, lang)}</td>'
            f'<td class="num">{num(1000 * r["lean_kg"], 0, lang)}</td>'
            f'<td class="num">{num(1000 * r["mass_kg"], 0, lang)}</td>'
            f'<td class="num">{num(r["fat_pct"], 1, lang)}{sd}</td>'
            f'<td class="num">{num(r["volume_l"], 2, lang)}</td></tr>'
        )
    html_ += (
        f'<table><thead><tr><th>{t("col_region", lang)}</th><th class="num">{t("col_fat_g", lang)}</th>'
        f'<th class="num">{t("col_lean_g", lang)}</th><th class="num">{t("col_total_g", lang)}</th>'
        f'<th class="num">{t("col_fat_pct", lang)}</th><th class="num">{t("col_volume", lang)}</th></tr></thead>'
        f"<tbody>{''.join(trs)}</tbody></table>"
    )
    idx = rc.get("indices", {})
    pct = rc.get("percentiles", {})
    rows = []
    for key in (
        "total_fat_pct",
        "fmi",
        "ffmi",
        "almi",
        "ag_ratio",
        "trunk_legs_pf",
        "trunk_limb_fm",
    ):
        if key not in idx:
            continue
        nd = 1 if key in ("total_fat_pct",) else 2
        txt = DEXA_INDEX_TEXT[key]
        unit = (
            " %" if key == "total_fat_pct" else " kg/m²" if key in ("fmi", "ffmi", "almi") else ""
        )
        rows.append(
            f'<tr><td><b>{e(txt["name_" + lang])}</b></td><td class="num">{num(idx[key], nd, lang)}{unit}</td>'
            f'<td class="num">{e(pct.get(key) or "—")}</td><td>{e(txt[lang])}</td></tr>'
        )
    html_ += (
        f"<h3>{t('indices_dexa', lang)}</h3><table><thead><tr><th>{t('col_index', lang)}</th>"
        f'<th class="num">{t("col_value", lang)}</th><th class="num">{t("col_percentile", lang)}</th>'
        f"<th>{t('col_meaning', lang)}</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"
        f'<p class="muted">{t("percentile_note", lang).format(band=e(rc.get("age_band", "")))} '
        f"{e(rc.get('model_version', ''))}.</p>"
    )
    for w in rc.get("warnings", []):
        html_ += f'<p class="muted">{e(w)}</p>'
    return html_


def _section(sid: str, title: str, body: str) -> str:
    return f'<section id="{sid}"><h2>{title}</h2>{body}</section>'


def report_html(run: RunData, lang: str, renders: dict[str, np.ndarray] | None = None) -> str:
    """The full teaching report as one self-contained HTML string."""
    r = run.result
    subj = r.get("subject", {})
    sex = subj.get("sex", "male")
    age = float(subj.get("age_years") or 0)
    mass = float(subj.get("mass_kg") or 0)
    height = float(subj.get("height_cm") or 0)
    comp = r.get("body_composition", {})
    ens = comp.get("ensemble", {})
    idx = r.get("indices", {})
    by_id = run.by_id()
    waist = by_id.get("waist_circ_who", {}).get("value")
    other = "en" if lang == "pt" else "pt"
    created = str(r.get("created", ""))[:16].replace("T", " ")
    eq_rows = {q["id"]: q for q in comp.get("equations", [])}
    eq_names = {
        k: EQUATION_SHORT.get(k, {}).get(lang) or v.get("name", k) for k, v in eq_rows.items()
    }

    # --- header
    head = (
        f'<div class="top"><div><h1>{t("title", lang)}</h1><div class="muted">{t("subtitle", lang)}</div></div>'
        f'<div class="noprint"><a href="{REPORT_NAMES[other]}">{t("other_lang", lang)}</a> · '
        + (f'<a href="{VIEWER_NAME}">3D</a>' if run.has_body else "")
        + "</div></div>"
        f'<div class="facts"><span>{t("subject", lang)}: <b>{e(subj.get("id", "") or "—")}</b></span>'
        f"<span>{t('date', lang)}: <b>{e(created)}</b></span>"
        f"<span>{t('sex', lang)}: <b>{t(sex, lang)}</b></span>"
        f"<span>{t('age', lang)}: <b>{num(age, 0, lang)} {t('years', lang)}</b></span>"
        f"<span>{t('stature', lang)}: <b>{num(height, 1, lang)} cm</b> ({t('entered', lang)})</span>"
        f"<span>{t('mass', lang)}: <b>{num(mass, _decimals(mass), lang)} kg</b></span></div>"
        f'<div class="disclaimer">{t("disclaimer", lang)}</div>'
    )
    toc_keys = [
        ("summary", "sec_summary"),
        ("ranges", "sec_ranges"),
        ("body", "sec_body"),
        ("measures", "sec_measures"),
        ("composition", "sec_comp"),
        ("regions", "sec_regions"),
        ("indices", "sec_indices"),
        ("posture", "sec_posture"),
        ("quality", "sec_quality"),
        ("scale", "sec_scale"),
        ("method", "sec_method"),
        ("limits", "sec_limits"),
        ("glossary", "sec_glossary"),
        ("refs", "sec_refs"),
        ("files", "sec_files"),
    ]
    toc = (
        f'<nav class="toc" aria-label="{t("toc", lang)}">'
        + "".join(f'<a href="#{sid}">{t(k, lang)}</a>' for sid, k in toc_keys)
        + "</nav>"
    )

    # --- scales
    ref_comp = (r.get("validation") or {}).get("reference_composition") or {}
    photo_tag = t("photos_tag", lang) if ref_comp else ""
    bf = ens.get("body_fat_pct")
    ci = tuple(ens.get("ci95_pct") or ()) or None
    sc_bmi, sc_bf = bmi_scale(), body_fat_scale(sex, age)
    sc_waist, sc_whtr, sc_whr = waist_scale(sex), whtr_scale(), whr_scale(sex)

    # --- 1 summary
    conf = ens.get("confidence", "low")
    tiles = [
        (
            t("bmi", lang),
            f"{num(idx.get('bmi'), 1, lang)} <small>kg/m²</small>",
            sc_bmi.band_of(idx["bmi"]).label(lang) if idx.get("bmi") else "",
        ),
        (
            t("body_fat", lang) + photo_tag,
            f"{num(bf, 1, lang)} <small>%</small>",
            (f"{t('ci95', lang)} {num(ci[0], 1, lang)}–{num(ci[1], 1, lang)} % · " if ci else "")
            + f"{t('confidence', lang).lower()} {conf_label(conf, lang)}",
        ),
        (
            t("fat_mass", lang) + photo_tag,
            f"{num(ens.get('fat_mass_kg'), 1, lang)} <small>kg</small>",
            (
                f"{t('ci95', lang)} {num((ens.get('ci95_fat_mass_kg') or [None, None])[0], 1, lang)}–"
                f"{num((ens.get('ci95_fat_mass_kg') or [None, None])[1], 1, lang)} kg"
            )
            if ens.get("ci95_fat_mass_kg")
            else "",
        ),
        (
            t("ffm", lang) + photo_tag,
            f"{num(ens.get('fat_free_mass_kg'), 1, lang)} <small>kg</small>",
            "",
        ),
        *(
            [
                (
                    t("ref_tile", lang),
                    f"{num(ref_comp.get('body_fat_pct'), 2, lang)} <small>%</small>",
                    reference_label(ref_comp),
                )
            ]
            if ref_comp
            else []
        ),
        (
            t("waist_who", lang),
            f"{num(waist, 1, lang)} <small>cm</small>",
            sc_waist.band_of(waist).label(lang) if waist else "",
        ),
        (
            t("whtr", lang),
            f"{num(idx.get('whtr'), 2, lang)}",
            sc_whtr.band_of(idx["whtr"]).label(lang) if idx.get("whtr") else "",
        ),
    ]
    tiles_html = (
        '<div class="tiles">'
        + "".join(
            f'<div class="tile"><div class="k">{e(k)}</div><div class="v">{v}</div><div class="s">{e(s)}</div></div>'
            for k, v, s in tiles
        )
        + "</div>"
    )
    bullets = [
        f"{t('bmi', lang)}: {classify_sentence(sc_bmi, idx.get('bmi'), lang)}",
        f"{t('body_fat', lang)}: {classify_sentence(sc_bf, bf, lang, ci) if bf is not None else t('none_value', lang)}",
        f"{t('waist_who', lang)}: {classify_sentence(sc_waist, waist, lang)}",
        f"{t('whtr', lang)}: {classify_sentence(sc_whtr, idx.get('whtr'), lang)}",
    ]
    if ref_comp and bf is not None:
        anchored = ((r.get("regional_composition") or {}).get("anchor") or {}).get("source")
        bullets.append(
            t("ref_bullet" if anchored == "reference" else "ref_bullet_noanchor", lang).format(
                method=e(reference_label(ref_comp) or "?"),
                ref=num(ref_comp.get("body_fat_pct"), 2, lang),
                band=e(sc_bf.band_of(float(ref_comp["body_fat_pct"])).label(lang)),
                bf=num(bf, 1, lang),
                d=_signed(float(bf) - float(ref_comp["body_fat_pct"]), 1, lang),
            )
        )
    qual = r.get("quality", {}).get("overall", "warn")
    bullets.append(f"{t('overall_quality', lang)}: {status_badge(qual, lang)}")
    summary = (
        tiles_html
        + f'<div class="short"><b>{t("in_short", lang)}</b><ul>'
        + "".join(f"<li>{b}</li>" for b in bullets)
        + f'</ul></div><p class="muted">{t("how_to_read", lang)}</p>'
    )

    # --- 2 ranges
    def box(sc: RangeScale, value: Any, ci_: Any = None) -> str:
        v = float(value) if value is not None else None
        return (
            f'<div class="rangebox"><h3>{e(sc.name(lang))}</h3>'
            f"{range_svg(sc, v, lang, ci_)}"
            f"<p>{classify_sentence(sc, v, lang, ci_)}</p>"
            f'<p class="muted">{t("band_source", lang)}: {e(sc.source)}. {e(sc.note(lang))}</p></div>'
        )

    ranges = (
        f"<p>{t('ranges_intro', lang)}</p>"
        + box(sc_bmi, idx.get("bmi"))
        + box(sc_bf, bf, ci)
        + box(sc_waist, waist)
        + box(sc_whtr, idx.get("whtr"))
        + box(sc_whr, idx.get("whr"))
    )

    # --- 3 body
    if run.has_body:
        renders = renders if renders is not None else render_views(run)
        figs = "".join(
            f'<figure><img alt="{e(t("view_" + name, lang))}" src="{_array_b64(img, 520, 88)}">'
            f"<figcaption>{e(t('view_' + name, lang))}</figcaption></figure>"
            for name, img in renders.items()
        )
        legend = (
            f'<div class="legend"><span>{t("legend_conf", lang)}:</span>'
            + "".join(
                f'<span><i style="background:{CONF_COLORS[c]}"></i>{e(conf_label(c, lang))}</span>'
                for c in ("high", "medium", "low")
            )
            + f"<span>{t('hidden_dashed', lang)}</span></div>"
        )
        body = (
            f"<p>{t('body_intro', lang)}</p>"
            + personalization_html(run, lang)
            + viewer_html(run, lang)
            + legend
            + f'<h3>{t("static_views", lang)}</h3><div class="renders">{figs}</div>'
        )
    else:
        body = f"<p>{t('body_none', lang)}</p>"

    # --- 4 measurements
    ms = ordered_measurements(run)
    groups_html = ""
    for key, kinds in GROUPS:
        rows = [m for m in ms if m.get("kind") in kinds]
        if not rows:
            continue
        trs = []
        for m in rows:
            n_ = run.numbering.get(m["id"])
            badge = (
                f'<span class="n" style="background:{CONF_COLORS.get(m.get("confidence", ""), "#ccc")}">{n_}</span>'
                if n_
                else ""
            )
            unc = m.get("uncertainty")
            value = f"{num(m.get('value'), 1 if m.get('unit') != 'm2' else 2, lang)}" + (
                f" ± {num(unc, 1 if m.get('unit') != 'm2' else 2, lang)}" if unc else ""
            )
            unit = "m²" if m.get("unit") == "m2" else m.get("unit", "")
            src = m.get("sources", {})
            parts = []
            if src.get("mesh_cm") is not None and (
                src.get("silhouette_corrected_cm") is not None
                or src.get("silhouette_cm") is not None
            ):
                sil = src.get("silhouette_corrected_cm", src.get("silhouette_cm"))
                parts.append(
                    f"{t('source_mesh', lang)} {num(src['mesh_cm'], 1, lang)} · {t('source_photo', lang)} {num(sil, 1, lang)}"
                )
            parts += [flag_text(f, lang) for f in m.get("flags", [])]
            notes = "; ".join(parts)
            label = m.get("label_pt" if lang == "pt" else "label_en", m["id"])
            trs.append(
                f'<tr data-mid="{e(m["id"])}"><td>{badge}</td><td><b>{e(label)}</b><div class="flags">{e(notes)}</div></td>'
                f'<td class="num">{value} {e(unit)}</td><td>{conf_badge(m.get("confidence", ""), lang)}</td>'
                f'<td class="how">{e(measure_help(m["id"], lang))} <span class="muted">({e(method_text(m.get("method", ""), lang))})</span></td></tr>'
            )
        groups_html += (
            f"<h3>{t(key, lang)}</h3><table><thead><tr><th>{t('col_num', lang)}</th><th>{t('col_measure', lang)}</th>"
            f'<th class="num">{t("col_value", lang)}</th><th>{t("col_conf", lang)}</th><th class="how">{t("col_how", lang)}</th></tr></thead>'
            f"<tbody>{''.join(trs)}</tbody></table>"
        )
    validation = r.get("validation")
    if validation and validation.get("rows"):
        vr = "".join(
            f"<tr><td>{e((by_id.get(row['id'], {}).get('label_pt' if lang == 'pt' else 'label_en')) or row['id'])}</td>"
            f'<td class="num">{num(row.get("estimated"), 1, lang)}</td><td class="num">{num(row.get("reference"), 1, lang)}</td>'
            f'<td class="num">{num(row.get("error"), 1, lang)}</td></tr>'
            for row in validation["rows"]
        )
        groups_html += (
            f"<h3>{t('validation', lang)}</h3><table><thead><tr><th>{t('col_measure', lang)}</th>"
            f'<th class="num">{t("col_value", lang)}</th><th class="num">{t("col_tape", lang)}</th><th class="num">{t("col_error", lang)}</th></tr></thead>'
            f"<tbody>{vr}</tbody></table><p>{t('validation_mae', lang)}: <b>{num(validation.get('mae_cm'), 2, lang)} cm</b> (n = {validation.get('n')})</p>"
        )
    else:
        key_nv = "no_validation_ref" if validation else "no_validation"
        groups_html += f'<h3>{t("validation", lang)}</h3><p class="muted">{t(key_nv, lang)}</p>'
    measures = f"<p>{t('measures_intro', lang)}</p>{groups_html}"

    # --- 5 composition
    estimates = comp.get("estimates", [])
    eq_trs = []
    for est in estimates:
        eid = est["equation"]
        row = eq_rows.get(eid, {})
        if not est.get("valid"):
            status = f"{t('invalid', lang)}: {e(est.get('reason') or '')}"
        elif est.get("in_ensemble"):
            status = t("in_ensemble", lang)
        elif eid.startswith("volume"):
            status = t("experimental", lang)
        else:
            status = t("reference_only", lang)
        inputs = (
            ", ".join(
                f"{(by_id.get(k.removesuffix('_l') if k == 'body_volume_l' else k, {}).get('label_pt' if lang == 'pt' else 'label_en')) or k} {num(v, 1, lang)}"
                for k, v in (est.get("inputs") or {}).items()
            )
            or "—"
        )
        population = (
            EQUATION_POPULATION_PT.get(eid, row.get("population", ""))
            if lang == "pt"
            else row.get("population", "")
        )
        doi = row.get("doi")
        cite = e(row.get("citation", ""))
        if doi:
            cite += f' <a href="https://doi.org/{e(doi)}">doi:{e(doi)}</a>'
        eq_trs.append(
            f'<tr><td><b>{e(eq_names.get(eid, eid))}</b> <span class="muted">{e(row.get("name", ""))}</span><div class="flags">{e(EQUATION_TEXT.get(eid, {}).get(lang, ""))}</div>'
            f'<div class="flags">{cite}</div></td>'
            f'<td class="num">{num(est.get("body_fat_pct"), 1, lang)} ± {num(est.get("sd_total_pct"), 1, lang)}</td>'
            f"<td>{e(inputs)}</td><td>{e(population)}</td><td>{status}</td></tr>"
        )
    comp_html = (
        f"<p>{t('comp_intro', lang)}</p>"
        f"<h3>{t('comp_split', lang)}</h3>{split_bar_svg(mass, ens.get('fat_mass_kg'), lang)}"
        f"<h3>{t('comp_forest', lang)}</h3>"
        + forest_svg(
            estimates,
            ens,
            lang,
            eq_names,
            (float(ref_comp["body_fat_pct"]), ref_comp.get("method") or t("ref_col_ref", lang))
            if ref_comp
            else None,
        )
        + f'<p class="muted">{t("comp_forest_note", lang)}</p>'
        + (f'<p class="disclaimer">{t("fallback_note", lang)}</p>' if ens.get("fallback") else "")
        + f"<p>{t('ensemble_expl', lang)}</p>"
        f'<table><thead><tr><th>{t("col_equation", lang)}</th><th class="num">{t("col_bf", lang)}</th>'
        f"<th>{t('col_inputs', lang)}</th><th>{t('col_population', lang)}</th><th>{t('col_status', lang)}</th></tr></thead>"
        f"<tbody>{''.join(eq_trs)}</tbody></table>"
    )
    comp_html += reference_html(run, lang, eq_names)
    if any(x["equation"].startswith("volume") for x in estimates) and mass > 0:
        comp_html += f"<p>{t('volume_note', lang).format(k=num(495.0 / mass, 1, lang))}</p>"
    comp_html += f'<p class="muted">{e(comp.get("equations_version", ""))}</p>'

    # --- 6 indices
    idx_rows = "".join(
        f'<tr><td><b>{e(INDEX_TEXT[k]["name_" + lang])}</b></td><td class="num">{num(idx.get(k), 1 if k in ("bmi",) else 2 if k in ("whr", "whtr", "bri", "conicity") else 4, lang)}</td>'
        f"<td><code>{e(INDEX_TEXT[k]['formula_' + lang])}</code></td>"
        f"<td>{e(INDEX_TEXT[k][lang])}</td></tr>"
        for k in ("bmi", "whr", "whtr", "absi", "bri", "conicity")
        if k in INDEX_TEXT
    )
    indices = (
        f"<p>{t('indices_intro', lang)}</p><table><thead><tr><th>{t('col_index', lang)}</th>"
        f'<th class="num">{t("col_value", lang)}</th><th>{t("col_formula", lang)}</th><th>{t("col_meaning", lang)}</th></tr></thead>'
        f"<tbody>{idx_rows}</tbody></table>"
    )

    # --- 7 quality
    views_html = ""
    tips: list[str] = []
    for view, d in r.get("quality", {}).get("views", {}).items():
        ov = _img_b64(run.out_dir / "views" / f"{view}_overlay.jpg")
        fit = _img_b64(run.out_dir / "mesh" / f"{view}_fit_overlay.jpg")
        imgs = ""
        if ov:
            imgs += f'<figure><img alt="" src="{ov}"><figcaption>{t("photo_overlay", lang)}</figcaption></figure>'
        if fit:
            imgs += f'<figure><img alt="" src="{fit}"><figcaption>{t("photo_fit", lang)}</figcaption></figure>'
        rows_ = []
        for c in d.get("checks", []):
            cid = c.get("id", "")
            name = CHECK_TEXT.get(cid, {}).get("name", {}).get(lang, cid)
            msg = c.get("message_pt" if lang == "pt" else "message_en") or ""
            rows_.append(
                f"<tr><td>{e(name)}</td><td>{status_badge(c.get('status', ''), lang)}</td><td>{e(msg)}</td></tr>"
            )
            if c.get("status") in ("warn", "fail"):
                tip = CHECK_TEXT.get(cid, {}).get("tip", {}).get(lang)
                if tip and tip not in tips:
                    tips.append(tip)
        vname = VIEW_LABELS.get(view, {}).get(lang, view)
        extra = []
        if d.get("yaw_deg") is not None:
            extra.append(f"yaw {num(d['yaw_deg'], 1, lang)}°")
        mf = d.get("mesh_fit") or {}
        if mf.get("iou") is not None:
            extra.append(f"IoU {num(mf['iou'], 2, lang)}")
        views_html += (
            f'<div class="view"><h3>{e(vname)} {status_badge(d.get("status", ""), lang)} '
            f'<span class="muted" style="font-weight:400;font-size:13px">{e(" · ".join(extra))}</span></h3>'
            f'<div class="photos">{imgs}</div>'
            f"<table><thead><tr><th>{t('col_check', lang)}</th><th>{t('col_result', lang)}</th><th>{t('col_notes', lang)}</th></tr></thead>"
            f"<tbody>{''.join(rows_)}</tbody></table></div>"
        )
    tips_html = (
        '<ul class="tips">' + "".join(f"<li>{e(x)}</li>" for x in tips) + "</ul>"
        if tips
        else f"<p>{t('no_tips', lang)}</p>"
    )
    quality = (
        f"<p>{t('quality_intro', lang)}</p><h3>{t('tips_title', lang)}</h3>{tips_html}{views_html}"
    )

    # --- 8 scale
    sc = r.get("scale", {})
    est_st = sc.get("stature_estimates_cm", {})
    err_st = sc.get("scale_error_pct", {})
    st_rows = ""
    for k in ("input", "mesh_native", "silhouette_hair_shoes", "depth_metric", "reference_object"):
        v = est_st.get(k)
        if v is None and k != "input":
            continue
        diff = (
            ""
            if k == "input"
            else f"{'+' if (err_st.get(k) or 0) > 0 else ''}{num(err_st.get(k), 1, lang)} %"
        )
        st_rows += (
            f'<tr><td>{t("st_" + k, lang)}</td><td class="num">{num(v, 1, lang)} cm</td><td class="num">{diff}</td>'
            f"<td>{t('stm_' + k, lang)}</td></tr>"
        )
    scale_html = (
        f'<p>{t("scale_intro", lang)}</p><table><thead><tr><th>{t("col_source", lang)}</th><th class="num">{t("col_stature", lang)}</th>'
        f'<th class="num">{t("col_diff", lang)}</th><th>{t("col_meaning2", lang)}</th></tr></thead><tbody>{st_rows}</tbody></table>'
    )
    dm = est_st.get("depth_metric")
    f0 = r.get("config", {}).get("focal_px")
    sil_st = est_st.get("silhouette_hair_shoes") or height
    if dm and f0 and sil_st and abs((dm - sil_st) / sil_st) > 0.1:
        f_implied = float(f0) * float(dm) / float(sil_st)
        scale_html += (
            "<p>"
            + t("focal_tip", lang).format(
                f=num(f_implied, 0, lang),
                f0=num(f0, 0, lang),
                src=e(
                    FOCAL_SOURCE.get(r.get("config", {}).get("focal_source", ""), {}).get(
                        lang, r.get("config", {}).get("focal_source", "")
                    )
                ),
            )
            + "</p>"
        )
    if sc.get("mesh_scale_factor"):
        scale_html += (
            f'<p class="muted">{"Fator de escala da malha" if lang == "pt" else "Mesh scale factor"}: '
            f"{num(sc['mesh_scale_factor'], 4, lang)}</p>"
        )

    # --- 9-13
    method = f'<ol class="steps">{t("method_steps", lang)}</ol><p>{t("method_tape", lang)}</p>'
    limits = f"<ul>{t('limits', lang)}</ul>"
    glossary = "<ul>" + "".join(f"<li>{g[lang]}</li>" for g in GLOSSARY) + "</ul>"
    refs = (
        '<ol class="refs">'
        + "".join(
            f"<li>{e(txt)}" + (f' <a href="{e(url)}">{e(url)}</a>' if url else "") + "</li>"
            for txt, url in REFERENCES
        )
        + "</ol>"
    )
    cmd = f'uv run --no-sync vaila/anthropometry_photos.py --config "{run.out_dir / "run_config.toml"}"'
    cmd2 = f'uv run --no-sync vaila/anthropometry_photos.py --rebuild-report "{run.out_dir}"'
    files = (
        f"<p>{t('files_intro', lang)}</p><pre>{e(cmd)}</pre><p>{t('rebuild', lang)}</p><pre>{e(cmd2)}</pre>"
        "<ul><li><code>anthropometry_result.json</code>, <code>measurements.csv</code>, "
        "<code>body_composition.csv</code>, <code>posture.csv</code>, "
        "<code>quality_report.csv</code></li>"
        "<li><code>mesh/fused_neutral.obj</code>, <code>mesh/fused_standing.obj</code>, "
        "<code>mesh/measurement_loops.obj</code>, <code>mesh/measurement_geometry.json</code></li>"
        f"<li><code>{VIEWER_NAME}</code>, <code>{VIEWS_PNG_NAME}</code>, "
        "<code>overlay_posture_frontal.png</code>, <code>overlay_posture_lateral.png</code>, "
        "<code>summary.png</code></li>"
        + (
            "<li><code>reference_comparison.csv</code></li>"
            if (r.get("validation") or {}).get("reference_composition")
            else ""
        )
        + "</ul>"
    )

    sections = [
        _section("summary", t("sec_summary", lang), summary),
        _section("ranges", t("sec_ranges", lang), ranges),
        _section("body", t("sec_body", lang), body),
        _section("measures", t("sec_measures", lang), measures),
        _section("composition", t("sec_comp", lang), comp_html),
        _section("regions", t("sec_regions", lang), regions_section(run, lang)),
        _section("indices", t("sec_indices", lang), indices),
        _section("posture", t("sec_posture", lang), posture_section(run, lang)),
        _section("quality", t("sec_quality", lang), quality),
        _section("scale", t("sec_scale", lang), scale_html),
        _section("method", t("sec_method", lang), method),
        _section("limits", t("sec_limits", lang), limits),
        _section("glossary", t("sec_glossary", lang), glossary),
        _section("refs", t("sec_refs", lang), refs),
        _section("files", t("sec_files", lang), files),
    ]
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    title = f"{t('title', lang)} - {subj.get('id', '')}".strip(" -")
    return (
        f'<!doctype html><html lang="{"pt-BR" if lang == "pt" else "en"}"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{e(title)}</title><style>{_CSS}{_VIEWER_CSS}</style></head><body><main>"
        f"{head}{toc}{''.join(sections)}"
        f"<footer>{t('generated', lang)} {e(stamp)} · <i>vailá</i> {e(r.get('vaila_version', ''))} · "
        f"{e(r.get('schema', ''))}</footer></main></body></html>"
    )


def _region_rows_html(run: RunData, lang: str) -> str:
    rows = region_rows(run)
    if not rows:
        return ""
    trs = "".join(
        f'<tr data-region="{name}"><td>{e(region_label(name, lang))}</td>'
        f'<td class="num">{num(rows[name]["mass_kg"], 2, lang)} kg</td>'
        f'<td class="num">{num(rows[name]["fat_pct"], 1, lang)} %</td></tr>'
        for name in ("head", "trunk", "arm_l", "arm_r", "leg_l", "leg_r")
        if name in rows
    )
    return f"<h3>{t('sec_regions', lang)[3:]}</h3><table><tbody>{trs}</tbody></table>"


def standalone_viewer_html(run: RunData, lang: str = "pt") -> str:
    subj = run.result.get("subject", {})
    title = ("Boneco 3D" if lang == "pt" else "3D mannequin") + (
        f" - {subj.get('id')}" if subj.get("id") else ""
    )
    rows = "".join(
        f'<tr data-mid="{e(mid)}"><td><span class="n" style="background:{CONF_COLORS.get(run.by_id()[mid].get("confidence", ""), "#ccc")}">{n}</span></td>'
        f"<td>{e(run.by_id()[mid].get('label_pt' if lang == 'pt' else 'label_en', mid))}</td>"
        f'<td class="num">{num(run.by_id()[mid].get("value"), 1, lang)} {e(run.by_id()[mid].get("unit", ""))}</td></tr>'
        for mid, n in run.numbering.items()
        if mid in run.by_id()
    )
    other = "en" if lang == "pt" else "pt"
    return (
        f'<!doctype html><html lang="{"pt-BR" if lang == "pt" else "en"}"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{e(title)}</title><style>{_CSS}{_VIEWER_CSS}</style></head><body><main>"
        f'<div class="top"><h1>{e(title)}</h1><div><a href="{REPORT_NAMES[lang]}">'
        f'{"Relatório" if lang == "pt" else "Report"}</a> · <a href="{REPORT_NAMES[other]}">{t("other_lang", lang)}</a></div></div>'
        f"<p>{t('body_intro', lang)}</p>{viewer_html(run, lang)}"
        f"<table><tbody>{rows}</tbody></table>{_region_rows_html(run, lang)}</main></body></html>"
    )


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def write_loops_obj(path: Path, geometry: dict[str, Any]) -> Path:
    """Tape paths and bars as OBJ polylines (``l``), one object per measurement (Blender/MeshLab)."""
    lines = ["# vailá measurement geometry (cm, neutral A-pose; heights in the standing pose)"]
    k = 1
    for mid, loop in geometry.get("loops", {}).items():
        lines.append(f"o {mid}")
        lines += [f"v {x:.3f} {y:.3f} {z:.3f}" for x, y, z in loop]
        lines.append("l " + " ".join(str(k + i) for i in range(len(loop))) + f" {k}")
        k += len(loop)
    for mid, seg in geometry.get("segments", {}).items():
        lines.append(f"o {mid}_{seg.get('frame', 'neutral')}")
        lines += [f"v {x:.3f} {y:.3f} {z:.3f}" for x, y, z in seg["points"]]
        lines.append(f"l {k} {k + 1}")
        k += 2
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def build_reports(out_dir: Path | str, langs: Sequence[str] = LANGS) -> dict[str, Path]:
    """Write the reports, the 3D viewer and the print renders of a processed folder."""
    run = load_run(out_dir)
    written: dict[str, Path] = {}
    renders: dict[str, np.ndarray] = {}
    if run.has_body:
        renders = render_views(run)
        png = write_views_png(run.out_dir / VIEWS_PNG_NAME, run, renders)
        if png is not None:
            written["body_views_png"] = png
        viewer = run.out_dir / VIEWER_NAME
        viewer.write_text(
            standalone_viewer_html(run, langs[0] if langs else "pt"), encoding="utf-8"
        )
        written["body_3d_html"] = viewer
        if run.geometry is not None:
            written["loops_obj"] = write_loops_obj(
                run.out_dir / "mesh" / "measurement_loops.obj", run.geometry
            )
    for lang in langs:
        path = run.out_dir / REPORT_NAMES[lang]
        path.write_text(report_html(run, lang, renders), encoding="utf-8")
        written[f"report_{lang}"] = path
    return written
