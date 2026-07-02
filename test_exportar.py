# -*- coding: utf-8 -*-
"""
test_exportar.py — Tests de exportación (Excel, CSV, PDF y helpers).
Ejecutar:  pytest test_exportar.py -v

Cubre lo que el consejo pedía: aserciones reales sobre el contenido generado,
no solo "no peta". Verifica formateadores, SVGs bien formados, la estructura
del Excel, el ZIP de CSVs (3 archivos, formato decimal europeo) y el PDF.
"""

import io
import zipfile
import xml.dom.minidom as minidom

import numpy as np
import pytest

import exportar as ex
import run


# ──────────────────────────────────────────────────────────────────────────────
# Fixtures: un resultado realista calculado una sola vez con run.ejecutar_modelo
# ──────────────────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def params():
    return {
        "T": 12, "N": 1_500, "V0": 1_000_000.0,
        "inflacion": 0.02, "flujo_pct": 0.04, "flujo_monto": None,
        "tasa_desc": 0.025, "ciclo": 8, "rf": 0.03,
        "rec_retorno": 0.025, "rec_vol": 0.007,
        "subfondos_cdi": [
            {"nombre": "Monetario", "retorno": 0.018, "vol": 0.005, "proporcion": 1, "anios": [1], "a_termino": False},
            {"nombre": "Flujo 2", "retorno": 0.024, "vol": 0.009, "proporcion": 1, "anios": [2], "a_termino": True},
            {"nombre": "Flujo 3", "retorno": 0.030, "vol": 0.013, "proporcion": 1, "anios": [3], "a_termino": True},
        ],
        "subfondos_rv": [{"nombre": "RV 1", "retorno": 0.085, "vol": 0.16, "peso": 1.0}],
        "corr_rv": [[1.0]],
        "corr_cdi": [[1.0, 0.35, 0.35], [0.35, 1.0, 0.5], [0.35, 0.5, 1.0]],
        "corr_cdi_rv": [[0.16], [0.16], [0.16]],
        "rv_nu": 6, "vasicek_activo": False,
        "vasicek_kappa": 0.20, "vasicek_sigma": 0.015,
        "obj_tipo": "inflacion", "obj_monto": 0,
        "opt_N": 1_000, "opt_vol_max": 0.12, "opt_vol_cdi": 0.0021,
        "opt_lb_rv_prop": 0.0, "opt_ub_rv_prop": 1.0,
        "opt_umbral_ruina": 0.05, "umbral_flujo_max": 0.01,
        "prob_default": 0.0, "lgd": 0.40,
    }


@pytest.fixture(scope="module")
def salida(params):
    """Ejecuta el modelo una vez y arma el dict 'resultados' que consumen los export."""
    out = run.ejecutar_modelo(params, 0.5, [1.0], opt_activa=True, semilla=42)
    resultados = {
        "metricas_base": out["metricas_base"], "metricas_opt": out["metricas_opt"],
        "metricas_mk": out.get("metricas_mk"),
        "resultado_base": out["resultado_base"], "resultado_opt": out["resultado_opt"],
        "resultado_mk": out.get("resultado_mk"),
        "deficit_base": out["deficit_base"], "deficit_mk": out.get("deficit_mk"),
        "w_cdi_opt": out["w_cdi_opt"], "w_rv_prop_opt": out["w_rv_prop_opt"],
    }
    # los retornos para CSV los expone run en 'retornos_export'
    resultados.update(out["retornos_export"])
    fd = {"frontera": out["frontera"], "cart_mk": out.get("cart_mk"),
          "cart_tan": out.get("cart_tan"), "cart_minv": out.get("cart_minvar")}
    return {"resultados": resultados, "params": out["params"], "frontera_data": fd}


TEXTOS = {"col_base": "Base", "col_optimo": "Óptimo", "col_markowitz": "Markowitz"}


# ══════════════════════════════════════════════════════════════════════════════
# FORMATEADORES
# ══════════════════════════════════════════════════════════════════════════════
def test_money_none_y_negativo():
    assert ex._money(None, "EUR") == "—"
    assert ex._money(-5, "EUR") == "Patrimonio agotado"   # ruina


def test_money_escalas():
    assert ex._money(2_500_000_000, "CLP").endswith("B")   # billones (1e9)
    assert ex._money(3_400_000, "EUR").endswith("M")
    assert "," in ex._money(12_345, "EUR")                  # miles con separador


def test_money_simbolo_por_moneda():
    assert ex._money(1000, "EUR").startswith("€")
    assert ex._money(1000, "GBP").startswith("£")
    assert ex._money(1000, "CLP").startswith("$")


def test_pct_y_dec():
    assert ex._pct(0.1234) == "12.34%"
    assert ex._pct(None) == "—"
    assert ex._dec2(1.2) == "1.20"


def test_fmt_metric_tipos():
    assert ex._fmt_metric(0.05, "pct", "EUR") == "5.00%"
    assert ex._fmt_metric(2.5, "mult", "EUR") == "2.50×"
    assert ex._fmt_metric(None, "money", "EUR") == "—"


def test_best_worst_basico():
    # mayor es mejor por defecto
    best, worst = ex._best_worst([0.1, 0.3, 0.2])
    assert best == 1 and worst == 0
    # menor es mejor (p.ej. prob de ruina)
    best, worst = ex._best_worst([0.1, 0.3, 0.2], lower_better=True)
    assert best == 0 and worst == 1


def test_best_worst_insuficientes():
    assert ex._best_worst([0.5]) == (-1, -1)
    assert ex._best_worst([None, None]) == (-1, -1)


# ══════════════════════════════════════════════════════════════════════════════
# SVGs — bien formados y con la geometría correcta
# ══════════════════════════════════════════════════════════════════════════════
def _es_xml_valido(svg_str):
    minidom.parseString(svg_str)      # lanza si no es XML válido
    return True


def test_donut_svg_bien_formado():
    svg = ex._donut_svg(0.5, 0.3, 0.2)
    assert _es_xml_valido(svg)
    assert svg.startswith("<svg") and svg.rstrip().endswith("</svg>")
    assert "50%" in svg                # etiqueta CDI


def test_donut_svg_arco_rec_oculto_si_cero():
    svg_sin_rec = ex._donut_svg(0.6, 0.4, 0.0)
    svg_con_rec = ex._donut_svg(0.5, 0.3, 0.2)
    # el color del arco de recaudación (#854f0b) solo aparece si w_rec>0.005
    assert "#854f0b" not in svg_sin_rec
    assert "#854f0b" in svg_con_rec


def test_donut_svg_total_cero_no_rompe():
    svg = ex._donut_svg(0.0, 0.0, 0.0)
    assert _es_xml_valido(svg)


def test_frontera_svg_vacio_si_none():
    assert ex._frontera_svg(None, None, None, None, {}, {}, "EUR") == ""


def test_frontera_svg_bien_formado(salida):
    fd = salida["frontera_data"]
    if fd["frontera"] is None:
        pytest.skip("sin frontera en este escenario")
    svg = ex._frontera_svg(fd["frontera"], fd["cart_mk"], fd["cart_tan"],
                           fd["cart_minv"], salida["resultados"]["metricas_opt"],
                           salida["resultados"]["metricas_mk"], "EUR")
    assert _es_xml_valido(svg)


def test_chart_svg_bien_formado(salida):
    res = salida["resultados"]
    tb = res["resultado_base"]["V_trayect"].mean(axis=1)
    to = res["resultado_opt"]["V_trayect"].mean(axis=1)
    tm = (res["resultado_mk"]["V_trayect"].mean(axis=1)
          if res.get("resultado_mk") else None)
    T_v = salida["params"]["T"]
    obj = np.array([salida["params"]["V0"] * (1.02) ** t for t in range(T_v)])
    svg = ex._chart_svg(tb, to, tm, obj, T_v, salida["params"]["V0"], "EUR")
    assert _es_xml_valido(svg)
    assert "<polyline" in svg          # al menos una serie dibujada


# ══════════════════════════════════════════════════════════════════════════════
# EXCEL — workbook legible con las hojas esperadas
# ══════════════════════════════════════════════════════════════════════════════
def test_excel_devuelve_bytes_xlsx(salida):
    data = ex.exportar_excel(salida["resultados"], salida["params"], TEXTOS, "EUR")
    assert isinstance(data, (bytes, bytearray)) and len(data) > 0
    # firma ZIP de un .xlsx
    assert data[:2] == b"PK"


def test_excel_hojas_legibles(salida):
    import openpyxl
    data = ex.exportar_excel(salida["resultados"], salida["params"], TEXTOS, "EUR")
    wb = openpyxl.load_workbook(io.BytesIO(data))
    # debe existir alguna hoja y ser legible
    assert len(wb.sheetnames) >= 1
    # alguna celda no vacía en la primera hoja
    ws = wb[wb.sheetnames[0]]
    valores = [c.value for row in ws.iter_rows() for c in row if c.value is not None]
    assert len(valores) > 0


# ══════════════════════════════════════════════════════════════════════════════
# CSV (ZIP) — 3 archivos, formato europeo, filas por (periodo, simulación)
# ══════════════════════════════════════════════════════════════════════════════
def test_csv_zip_tres_archivos(salida):
    data = ex.exportar_simulaciones_csv(salida["resultados"], salida["params"])
    assert isinstance(data, (bytes, bytearray))
    zf = zipfile.ZipFile(io.BytesIO(data))
    nombres = set(zf.namelist())
    assert nombres == {"retornos_cdi.csv", "retornos_rv.csv", "patrimonio.csv"}


def test_csv_separador_y_decimal_europeo(salida):
    data = ex.exportar_simulaciones_csv(salida["resultados"], salida["params"])
    zf = zipfile.ZipFile(io.BytesIO(data))
    pat = zf.read("patrimonio.csv").decode("utf-8")
    lineas = pat.strip().split("\n")
    cabecera = lineas[0]
    assert ";" in cabecera                       # separador de columnas
    assert "Periodo" in cabecera and "Simulacion" in cabecera
    # alguna celda numérica usa coma decimal (formato europeo)
    cuerpo = "\n".join(lineas[1:200])
    assert "," in cuerpo


def test_csv_filas_periodo_simulacion(salida):
    data = ex.exportar_simulaciones_csv(salida["resultados"], salida["params"])
    zf = zipfile.ZipFile(io.BytesIO(data))
    pat = zf.read("patrimonio.csv").decode("utf-8")
    lineas = pat.strip().split("\n")
    T = salida["params"]["T"]
    N = salida["resultados"]["resultado_base"]["V_trayect"].shape[1]
    # una fila de cabecera + T*N filas de datos
    assert len(lineas) == 1 + T * N


def test_csv_sin_resultados_devuelve_none(params):
    assert ex.exportar_simulaciones_csv({}, params) is None


# ══════════════════════════════════════════════════════════════════════════════
# PDF — bytes válidos y número de páginas correcto
# ══════════════════════════════════════════════════════════════════════════════
def test_pdf_genera_bytes_validos(salida):
    pdf = ex.exportar_pdf(salida["resultados"], salida["params"], TEXTOS, "EUR",
                          {}, cliente="Test Cliente",
                          frontera_data=salida["frontera_data"])
    assert isinstance(pdf, (bytes, bytearray))
    assert pdf[:4] == b"%PDF"           # cabecera PDF


def test_pdf_cuatro_paginas(salida):
    pdf = ex.exportar_pdf(salida["resultados"], salida["params"], TEXTOS, "EUR",
                          {}, cliente="Test Cliente",
                          frontera_data=salida["frontera_data"])
    # contar páginas sin dependencias extra: cada página marca "/Type /Page"
    n_pages = pdf.count(b"/Type /Page") - pdf.count(b"/Type /Pages")
    assert n_pages == 4


# ══════════════════════════════════════════════════════════════════════════════
# Página de supuestos — refleja los parámetros del modelo
# ══════════════════════════════════════════════════════════════════════════════
def test_supuestos_refleja_impago_activado(salida):
    p = dict(salida["params"]); p["prob_default"] = 0.03; p["lgd"] = 0.40
    html = ex._html_supuestos(p, "EUR", "Cliente")
    assert "riesgo de crédito" in html
    assert "3.00%" in html or "3,00%" in html


def test_supuestos_convergencia_determinista_si_sin_impago(salida):
    p = dict(salida["params"]); p["prob_default"] = 0.0
    html = ex._html_supuestos(p, "EUR", "Cliente")
    assert "determinista" in html
    assert "SUPUESTO MÁS OPTIMISTA" in html


def test_supuestos_incluye_liquidacion_monetario(salida):
    """La nota de liquidación deliberada (consolidación → rescate mensual)."""
    html = ex._html_supuestos(salida["params"], "EUR", "Cliente")
    assert "monetario" in html
    assert "deliberada" in html
