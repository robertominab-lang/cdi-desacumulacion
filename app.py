### app.py — Interfaz Streamlit CDI Monte Carlo

import json
import io
import logging
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from logging_config import configurar_logging
configurar_logging()                      # nivel via env CDI_LOG_LEVEL (def. INFO)
logger = logging.getLogger("cdi.app")

from config  import DEFAULTS, MONEDAS, SIMBOLOS, TEXTOS

# ─────────────────────────────────────────────────────────────────────────────
# LSEG — obtención de datos de mercado (lógica extraída a lseg_data.py)
# ─────────────────────────────────────────────────────────────────────────────
from lseg_data import (LSEG_DISPONIBLE,
                       obtener_datos_lseg_cdi, obtener_datos_lseg_rv,
                       obtener_correlaciones_lseg_rv,
                       obtener_correlaciones_lseg_todas)

# ─────────────────────────────────────────────────────────────────────────────
# MEMORIA DE CLIENTES — cifrada en disco (Fernet)
# ─────────────────────────────────────────────────────────────────────────────
# Lógica extraída a persistencia.py (testeable de forma aislada). Aquí solo se
# importan los nombres que usan las pantallas, conservando los alias previos.
from persistencia import (CRYPTO_DISPONIBLE,
                          cargar_clientes  as _cargar_clientes_cdi,
                          guardar_cliente  as _guardar_cliente_cdi,
                          eliminar_cliente as _eliminar_cliente_cdi)

def _snapshot_cdi():
    """Captura todos los parámetros actuales de la sesión."""
    keys = [
        "cfg_V0","cfg_T","cfg_N","cfg_inflacion","cfg_flujo_tipo",
        "cfg_flujo_pct","cfg_flujo_monto","cfg_moneda","cfg_w_cdi",
        "cfg_obj_tipo","cfg_obj_monto","cfg_umbral_ruina","cfg_umbral_flujo_max",
        "cfg_opt_activa","cfg_opt_vol_max","cfg_opt_N","cfg_lb_rv","cfg_ub_rv",
        "cfg_rec_ret","cfg_rec_vol","cfg_rec_nombre","cfg_rec_ric","cfg_rv_nu","cfg_vasicek_activo",
        "cfg_vasicek_kappa","cfg_vasicek_sigma","cfg_usar_semilla","cfg_semilla_fija",
        "cfg_modo_experto","cfg_prob_default","cfg_lgd","cfg_tasa_desc","cfg_rating_sel",
    ]
    snap = {k: st.session_state.get(k) for k in keys if st.session_state.get(k) is not None}
    # Subfondos CDI
    n_cdi = int(st.session_state.get("cfg_n_cdi", len(DEFAULTS["subfondos_cdi"])))
    snap["cfg_n_cdi"] = n_cdi
    snap["subfondos_cdi"] = []
    for i in range(n_cdi):
        snap["subfondos_cdi"].append({
            "nombre":    st.session_state.get(f"cdi_nom_{i}"),
            "ric":       st.session_state.get(f"cdi_ric_{i}", ""),
            "retorno":   st.session_state.get(f"cdi_ret_{i}"),
            "vol":       st.session_state.get(f"cdi_vol_{i}"),
            "proporcion":st.session_state.get(f"cdi_prop_{i}"),
            "anios":     st.session_state.get(f"cdi_anios_parsed_{i}"),
            "a_termino": st.session_state.get(f"cdi_at_{i}", False),
        })
    # Subfondos RV
    n_rv = int(st.session_state.get("cfg_n_rv", len(DEFAULTS["subfondos_rv"])))
    snap["cfg_n_rv"] = n_rv
    snap["subfondos_rv"] = []
    for i in range(n_rv):
        snap["subfondos_rv"].append({
            "nombre":  st.session_state.get(f"rv_nom_{i}"),
            "ric":     st.session_state.get(f"rv_ric_{i}", ""),
            "retorno": st.session_state.get(f"rv_ret_{i}"),
            "vol":     st.session_state.get(f"rv_vol_{i}"),
            "peso":    st.session_state.get(f"rv_peso_{i}"),
        })
    return snap

def _cargar_snapshot_en_sesion(snap):
    """Restaura un snapshot en session_state."""
    for k, v in snap.items():
        if k not in ("subfondos_cdi", "subfondos_rv", "fecha_guardado"):
            st.session_state[k] = v
    # Subfondos CDI
    for i, s in enumerate(snap.get("subfondos_cdi", [])):
        if s.get("nombre"):  st.session_state[f"cdi_nom_{i}"]   = s["nombre"]
        if s.get("ric") is not None: st.session_state[f"cdi_ric_{i}"] = s["ric"]
        if s.get("retorno") is not None: st.session_state[f"cdi_ret_{i}"] = s["retorno"]
        if s.get("vol")     is not None: st.session_state[f"cdi_vol_{i}"] = s["vol"]
        if s.get("proporcion") is not None: st.session_state[f"cdi_prop_{i}"] = s["proporcion"]
        if s.get("anios"):   st.session_state[f"cdi_anios_{i}"]  = ",".join(str(a) for a in s["anios"])
        st.session_state[f"cdi_at_{i}"] = s.get("a_termino", False)
    # Subfondos RV
    for i, s in enumerate(snap.get("subfondos_rv", [])):
        if s.get("nombre"):  st.session_state[f"rv_nom_{i}"]  = s["nombre"]
        if s.get("ric") is not None: st.session_state[f"rv_ric_{i}"] = s["ric"]
        if s.get("retorno") is not None: st.session_state[f"rv_ret_{i}"] = s["retorno"]
        if s.get("vol")     is not None: st.session_state[f"rv_vol_{i}"] = s["vol"]
        if s.get("peso")    is not None: st.session_state[f"rv_peso_{i}"] = s["peso"]
    st.session_state["_widget_ver"] = st.session_state.get("_widget_ver", 0) + 1
from modelo  import (simular, simular_markowitz, generar_shocks, simular_markowitz_debug,
                      simular_optimo_debug, calcular_metricas, pesos_cdi,
                      construir_sigma_global, construir_flujos,
                      calcular_deficit_cdi, cholesky_rv, nearest_spd,
                      calcular_flujo_max)
from optimizacion import (optimizar_nivel1, optimizar_nivel2, optimizar_nivel3_cdi,
                            calcular_frontera, cartera_mismo_riesgo,
                            cartera_minima_varianza, cartera_tangente)
from exportar import exportar_excel, exportar_pdf, exportar_simulaciones_csv
import run   # [5.1] orquestación pura (simular -> optimizar -> markowitz -> flujo máx)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG PÁGINA
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Modelo CDI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=IBM+Plex+Mono:wght@400;500&family=Inter:wght@300;400;500;600&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0a0f1e;
    color: #e2e8f0;
}

/* ── Hide default streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem; max-width: 1400px; }

/* ── Typography ── */
h1 { font-family: 'Syne', sans-serif !important; font-weight: 800 !important;
     font-size: 1.9rem !important; letter-spacing: -1px; color: #f8fafc !important;
     line-height: 1.1 !important; }
h2, h3 { font-family: 'Syne', sans-serif !important; font-weight: 700 !important;
          color: #f1f5f9 !important; }
h4 { font-family: 'Inter', sans-serif !important; font-weight: 600 !important;
     color: #cbd5e1 !important; }

/* ── Global dark background propagation ── */
.stApp { background-color: #0a0f1e; }
section[data-testid="stSidebar"] { background-color: #0d1424; }
.stMain { background-color: #0a0f1e; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0; background: transparent;
    border-bottom: 1px solid #1e2d47;
    padding: 0; margin-bottom: 1.5rem;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 0; padding: 10px 22px 12px;
    font-family: 'Inter', sans-serif; font-weight: 500;
    font-size: 0.85rem; color: #64748b;
    border: none; border-bottom: 2px solid transparent;
    background: transparent; letter-spacing: 0.3px;
    margin-bottom: -1px;
}
.stTabs [aria-selected="true"] {
    background: transparent !important; color: #38bdf8 !important;
    border-bottom: 2px solid #38bdf8 !important;
}
.stTabs [data-baseweb="tab"]:hover { color: #94a3b8 !important; }

/* ── Metric cards ── */
.metric-card {
    background: linear-gradient(135deg, #111827 0%, #0f172a 100%);
    border: 1px solid #1e2d47;
    border-radius: 10px;
    padding: 14px 18px 16px;
    margin-bottom: 8px;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s;
}
.metric-card::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, #1e40af, #0ea5e9);
    opacity: 0.6;
}
.metric-card.green::before { background: linear-gradient(90deg, #065f46, #10b981); opacity: 0.8; }
.metric-card.red::before   { background: linear-gradient(90deg, #7f1d1d, #ef4444); opacity: 0.8; }
.metric-card.yellow::before{ background: linear-gradient(90deg, #78350f, #f59e0b); opacity: 0.8; }

.metric-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 9.5px; color: #475569; text-transform: uppercase;
    letter-spacing: 1.2px; font-weight: 500; margin-bottom: 6px;
}
.metric-value {
    font-family: 'Syne', sans-serif;
    font-size: 1.35rem; font-weight: 700; color: #e2e8f0;
    line-height: 1.2;
}
.metric-value.green  { color: #34d399; }
.metric-value.red    { color: #f87171; }
.metric-value.yellow { color: #fbbf24; }

/* ── Section headers ── */
.section-header {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px; font-weight: 500; color: #38bdf8;
    text-transform: uppercase; letter-spacing: 2px;
    border-bottom: 1px solid #1e2d47;
    padding-bottom: 8px; margin: 24px 0 14px 0;
}

/* ── Info box ── */
.info-box {
    background: rgba(14, 165, 233, 0.08);
    border: 1px solid rgba(14, 165, 233, 0.25);
    border-radius: 8px;
    padding: 12px 16px; font-size: 0.875rem;
    color: #7dd3fc; margin-bottom: 14px;
    font-family: 'Inter', sans-serif;
}

/* ── Buttons ── */
.stButton>button {
    background: linear-gradient(135deg, #1e40af, #1d4ed8);
    color: white; border: none; border-radius: 7px;
    font-family: 'Inter', sans-serif; font-weight: 600;
    font-size: 0.875rem; padding: 10px 28px;
    letter-spacing: 0.3px;
    box-shadow: 0 4px 15px rgba(29, 78, 216, 0.3);
    transition: all 0.2s;
}
.stButton>button:hover {
    background: linear-gradient(135deg, #1d4ed8, #2563eb);
    box-shadow: 0 6px 20px rgba(29, 78, 216, 0.45);
    transform: translateY(-1px);
}
.stButton>button:active { transform: translateY(0); }

/* ── Download buttons ── */
.stDownloadButton>button {
    background: #111827 !important;
    color: #94a3b8 !important; border: 1px solid #1e2d47 !important;
    border-radius: 7px !important; font-family: 'Inter', sans-serif !important;
    font-size: 0.8rem !important; font-weight: 500 !important;
}
.stDownloadButton>button:hover {
    border-color: #38bdf8 !important; color: #38bdf8 !important;
    background: rgba(56, 189, 248, 0.05) !important;
}

/* ── Inputs & controls ── */
.stNumberInput input, .stTextInput input, .stSelectbox > div > div {
    background-color: #111827 !important;
    border: 1px solid #1e2d47 !important;
    border-radius: 7px !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', sans-serif !important;
}
.stNumberInput input:focus, .stTextInput input:focus {
    border-color: #38bdf8 !important;
    box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.12) !important;
}
.stSlider [data-baseweb="slider"] { padding: 4px 0; }
.stSlider [data-testid="stThumbValue"] {
    font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem; color: #38bdf8;
}

/* ── Expanders ── */
.streamlit-expanderHeader {
    background: #111827 !important;
    border: 1px solid #1e2d47 !important;
    border-radius: 7px !important;
    color: #94a3b8 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.875rem !important;
}
.streamlit-expanderContent {
    background: #0d1424 !important;
    border: 1px solid #1e2d47 !important;
    border-top: none !important; border-radius: 0 0 7px 7px !important;
}

/* ── Dataframes ── */
.stDataFrame { border-radius: 8px; overflow: hidden; }
.stDataFrame table { background: #0d1424 !important; }
.stDataFrame th {
    background: #111827 !important; color: #38bdf8 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 10px !important; text-transform: uppercase !important;
    letter-spacing: 1px !important; border-bottom: 1px solid #1e2d47 !important;
}
.stDataFrame td {
    color: #cbd5e1 !important; background: #0d1424 !important;
    font-family: 'IBM Plex Mono', monospace !important; font-size: 12px !important;
    border-bottom: 1px solid #0f172a !important;
}

/* ── Select/Radio ── */
.stRadio label { color: #94a3b8 !important; font-size: 0.875rem !important; }
.stCheckbox label { color: #94a3b8 !important; font-size: 0.875rem !important; }
.stSelectbox label { color: #64748b !important; font-size: 0.8rem !important; }
label[data-testid="stWidgetLabel"] { color: #64748b !important; font-size: 0.8rem !important; }

/* ── Progress ── */
.stProgress > div > div { background: linear-gradient(90deg, #1d4ed8, #38bdf8) !important; }

/* ── Dividers ── */
hr { border-color: #1e2d47 !important; margin: 1.5rem 0 !important; }

/* ── Captions ── */
.stCaption { color: #475569 !important; font-size: 0.78rem !important; font-style: italic; }

/* ── Header stripe ── */
.page-header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 0 0 18px 0;
    border-bottom: 1px solid #1e2d47;
    margin-bottom: 0;
}
.page-title {
    font-family: 'Syne', sans-serif; font-size: 1.7rem; font-weight: 800;
    color: #f8fafc; letter-spacing: -0.5px; line-height: 1;
}
.page-subtitle {
    font-family: 'IBM Plex Mono', monospace; font-size: 10px;
    color: #38bdf8; letter-spacing: 2px; text-transform: uppercase;
    margin-top: 4px;
}

/* ── KPI bar on results ── */
.kpi-row { display: flex; gap: 12px; margin-bottom: 18px; flex-wrap: wrap; }
.kpi-pill {
    background: #111827; border: 1px solid #1e2d47; border-radius: 6px;
    padding: 6px 14px; display: flex; align-items: center; gap: 10px;
}
.kpi-pill .kp-label {
    font-family: 'IBM Plex Mono', monospace; font-size: 9px; color: #475569;
    text-transform: uppercase; letter-spacing: 1.2px;
}
.kpi-pill .kp-val {
    font-family: 'Syne', sans-serif; font-size: 1rem; font-weight: 700; color: #e2e8f0;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: #0a0f1e; }
::-webkit-scrollbar-thumb { background: #1e2d47; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #2d4264; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def fmt(val, moneda, pct=False):
    if val is None: return "—"
    if not pct and val < 0: return "Patrimonio agotado"
    if pct: return f"{val:.2%}"
    s = SIMBOLOS.get(moneda, "")
    if abs(val) >= 1e9: return f"{s}{val/1e9:.2f}B"
    if abs(val) >= 1e6: return f"{s}{val/1e6:.1f}M"
    return f"{s}{val:,.0f}"

def color_met(val, v_green, v_red, mayor_mejor=True):
    if val is None: return ""
    if mayor_mejor:
        return "green" if val >= v_green else ("red" if val <= v_red else "yellow")
    return "green" if val <= v_green else ("red" if val >= v_red else "yellow")

def tarjeta(label, valor, color=""):
    st.markdown(f"""
    <div class="metric-card {color}">
        <div class="metric-label">{label}</div>
        <div class="metric-value {color}">{valor}</div>
    </div>""", unsafe_allow_html=True)

def seccion(texto):
    st.markdown(f'<div class="section-header">{texto}</div>', unsafe_allow_html=True)

def _mostrar_tabla_debug(log, titulo, moneda):
    import pandas as pd
    df = pd.DataFrame(log)
    st.markdown(f"#### Trayectoria detallada — {titulo} (Promedio Simulaciones)")
    st.caption("Valores después de capitalizar. Filas con venta de RV resaltadas en amarillo.")

    num_cols = [c for c in df.columns if c != "Año"]

    def highlight_rv(row):
        styles = [""] * len(row)
        venta_emerg = row.get("Venta RV emergencia (ini)", 0)
        if venta_emerg > 0:
            for i in range(len(row)):
                styles[i] = "background-color: #fee2e2; color: #991b1b"
        return styles

    try:
        st.dataframe(
            df.style.apply(highlight_rv, axis=1)
                    .format({c: "{:,.0f}" for c in num_cols}),
            use_container_width=True
        )
    except Exception:
        st.dataframe(df, use_container_width=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        total_rv = (df["Venta RV emergencia (ini)"].sum() if "Venta RV emergencia (ini)" in df.columns else 0) + \
                   (df["Venta RV rebalanceo (fin)"].sum() if "Venta RV rebalanceo (fin)" in df.columns else 0)
        st.metric("Total vendido RV", fmt(total_rv, moneda))
    with col2:
        años_rv = int((df.get("Venta RV emergencia (ini)", 0) > 0).sum()) if "Venta RV emergencia (ini)" in df.columns else 0
        st.metric("Años con venta RV emergencia", f"{años_rv} de {len(df)}")
    with col3:
        total_rec = df["Venta Rec (ini)"].sum() if "Venta Rec (ini)" in df.columns else 0
        st.metric("Total usado de Rec", fmt(total_rec, moneda))

PLOT_COLORS = {
    "base":      "#38bdf8",
    "optimo":    "#34d399",
    "markowitz": "#f87171",
    "objetivo":  "#475569",
    "frontera":  "#818cf8",
    "mk_riesgo": "#fb923c",
    "tangente":  "#a78bfa",
    "minvar":    "#f472b6",
}

def layout_plot(titulo, x_label="", y_label=""):
    return dict(
        title         = dict(text=titulo, font=dict(family="Syne", size=13, color="#94a3b8")),
        paper_bgcolor = "#0a0f1e",
        plot_bgcolor  = "#0d1424",
        font          = dict(color="#64748b", family="Inter"),
        xaxis         = dict(gridcolor="#1e2d47", title=x_label,
                             zerolinecolor="#1e2d47", title_font_color="#64748b",
                             tickfont=dict(color="#64748b", family="IBM Plex Mono", size=10),
                             linecolor="#1e2d47"),
        yaxis         = dict(gridcolor="#1e2d47", title=y_label,
                             zerolinecolor="#1e2d47", title_font_color="#64748b",
                             tickfont=dict(color="#64748b", family="IBM Plex Mono", size=10),
                             linecolor="#1e2d47"),
        legend        = dict(bgcolor="#111827", bordercolor="#1e2d47",
                             borderwidth=1, font=dict(color="#94a3b8", size=11)),
        margin        = dict(l=50, r=20, t=50, b=40),
    )


# ─────────────────────────────────────────────────────────────────────────────
# ESTADO DE SESIÓN
# ─────────────────────────────────────────────────────────────────────────────

def init_state():
    for k, v in {
        "resultado_base": None, "resultado_opt":  None, "resultado_mk":   None,
        "metricas_base":  None, "metricas_opt":   None, "metricas_mk":    None,
        "deficit_base":   None, "deficit_mk":     None,
        "opt_n1":         None, "opt_n2":         None,
        "frontera":       None, "cart_mk":        None,
        "cart_tan":       None, "cart_minvar":    None,
        "Sigma_global":   None, "figuras":        {},
        "w_cdi_opt":      DEFAULTS["w_cdi_inicial"],
        "w_rv_prop_opt":  None, "params":         None,
        "moneda":         DEFAULTS["moneda"],
        "w_rv_init":      None,
        "_widget_ver":    0,
        "_page_cdi":      "clientes",
        "_cliente_cdi":   "",
        "_explicacion_cdi": "",
        "cfg_n_cdi":      len(DEFAULTS["subfondos_cdi"]),
        "cfg_n_rv":       len(DEFAULTS["subfondos_rv"]),
    }.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ─────────────────────────────────────────────────────────────────────────────
# PANTALLA CLIENTES
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state["_page_cdi"] == "clientes":
    col_title, col_lang = st.columns([5, 1])
    with col_title:
        st.markdown("""
        <div class="page-header">
            <div>
                <div class="page-title">Modelo CDI — Monte Carlo</div>
                <div class="page-subtitle">Seleccionar cliente</div>
            </div>
        </div>""", unsafe_allow_html=True)
    with col_lang:
        idioma = st.selectbox("Idioma", ["es", "en"],
                               format_func=lambda x: "🇪🇸 ES" if x=="es" else "🇬🇧 EN",
                               label_visibility="collapsed", key="idioma_sel")

    clientes = _cargar_clientes_cdi()
    if not CRYPTO_DISPONIBLE:
        st.warning("⚠️ Instala `cryptography` (pip install cryptography) para guardar "
                   "los datos de clientes cifrados en disco. Ahora se guardan en texto plano.")
    if clientes:
        st.markdown('<div class="section-header">Clientes guardados</div>', unsafe_allow_html=True)
        for nombre, datos in clientes.items():
            fecha = datos.get("fecha_guardado", "—")
            c1, c2, c3, c4 = st.columns([3, 2, 1, 1])
            c1.markdown(f"**{nombre}**")
            c2.caption(f"Guardado: {fecha}")
            if c3.button("📂 Cargar", key=f"load_{nombre}"):
                _cargar_snapshot_en_sesion(datos)
                st.session_state["_cliente_cdi"] = nombre
                st.session_state["_page_cdi"] = "app"
                st.rerun()
            if c4.button("🗑", key=f"del_{nombre}"):
                _eliminar_cliente_cdi(nombre)
                st.rerun()
        st.markdown("---")

    if st.button("➕ Nuevo cliente", use_container_width=False):
        st.session_state["_cliente_cdi"] = ""
        st.session_state["_page_cdi"] = "app"
        st.rerun()

    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# BARRA SUPERIOR (app principal)
# ─────────────────────────────────────────────────────────────────────────────
col_title, col_lang = st.columns([5, 1])
with col_title:
    _nombre_cli = st.session_state.get("_cliente_cdi", "")
    col_back, col_tit = st.columns([1, 5])
    if col_back.button("← Clientes"):
        st.session_state["_page_cdi"] = "clientes"
        st.rerun()
    _nuevo_nombre = col_tit.text_input(
        "Cliente", value=_nombre_cli,
        placeholder="Nombre del cliente",
        label_visibility="collapsed",
        key="_input_cliente_cdi"
    )
    if _nuevo_nombre != _nombre_cli:
        st.session_state["_cliente_cdi"] = _nuevo_nombre
    st.markdown("""
    <div class="page-header">
        <div>
            <div class="page-title">Modelo CDI — Monte Carlo</div>
            <div class="page-subtitle">Simulación y optimización de portafolios</div>
        </div>
    </div>""", unsafe_allow_html=True)
with col_lang:
    idioma = st.selectbox("Idioma", ["es", "en"],
                           format_func=lambda x: "🇪🇸 ES" if x=="es" else "🇬🇧 EN",
                           label_visibility="collapsed", key="idioma_sel")

T_ = TEXTOS[idioma]

tab_cfg, tab_res, tab_mk, tab_comp = st.tabs([
    T_["tab_config"], T_["tab_resultados"],
    T_["tab_markowitz"], T_["tab_comparativa"],
])


# ═════════════════════════════════════════════════════════════════════════════
# PESTAÑA 1 — CONFIGURACIÓN
# ═════════════════════════════════════════════════════════════════════════════

with tab_cfg:

    col_s, col_l, _ = st.columns([1, 1, 2])
    with col_s:
        if st.button("💾 Guardar cliente", key="btn_guardar"):
            _nom = st.session_state.get("_cliente_cdi", "").strip()
            if _nom:
                _guardar_cliente_cdi(_nom, _snapshot_cdi())
                st.success(f"✅ Cliente '{_nom}' guardado.")
            else:
                st.warning("Ingresa un nombre de cliente primero.")
    with col_l:
        st.caption(f"Cliente activo: **{st.session_state.get('_cliente_cdi', '—')}**")

    st.markdown("---")

    # ── [4.2] Modo simple / experto ───────────────────────────────────────
    # En modo simple se ocultan los parámetros avanzados (t-Student, Vasicek,
    # riesgo de crédito, matrices de correlación 8×8) y se usan presets
    # prudentes. El modo experto despliega todo el control fino.
    modo_experto = st.toggle(
        "🔧 Modo experto",
        value=bool(st.session_state.get("cfg_modo_experto", False)),
        key="cfg_modo_experto",
        help="Modo simple: presets prudentes y menos parámetros. "
             "Modo experto: control fino de t-Student, Vasicek, riesgo de "
             "crédito y correlaciones fondo a fondo.")
    if not modo_experto:
        st.caption("Modo simple activo: se usan supuestos prudentes por defecto "
                   "(colas de RV moderadas, sin reversión de tasas, sin impago). "
                   "Activa el modo experto para ajustarlos.")

    col_izq, col_der = st.columns(2)

    # ── Columna izquierda ─────────────────────────────────────────────
    with col_izq:
        seccion(T_["sec_general"])

        moneda = st.selectbox(T_["lbl_moneda"], MONEDAS,
                               index=MONEDAS.index(
                                   st.session_state.get("cfg_moneda", DEFAULTS["moneda"])),
                               key="cfg_moneda")

        V0 = st.number_input(T_["lbl_v0"],
                              min_value=1_000,
                              value=st.session_state.get("cfg_V0", DEFAULTS["V0"]),
                              step=1_000_000, format="%d", key="cfg_V0")

        T_val = st.slider(T_["lbl_T"], 5, 50,
                           st.session_state.get("cfg_T", DEFAULTS["T"]), key="cfg_T")

        _n_opciones = [1_000, 5_000, 10_000, 50_000, 100_000]
        _n_default  = st.session_state.get("cfg_N", DEFAULTS["N"])
        if _n_default not in _n_opciones:
            _n_default = DEFAULTS["N"]
        N_val = st.select_slider(T_["lbl_N"],
                                options=_n_opciones,
                                value=_n_default,
                                key="cfg_N")

        inflacion = st.number_input(T_["lbl_inflacion"],
                                     min_value=0.0, max_value=0.30,
                                     value=st.session_state.get("cfg_inflacion", DEFAULTS["inflacion"]),
                                     step=0.001, format="%.3f", key="cfg_inflacion")

        flujo_tipo = st.radio(T_["lbl_flujo"], ["pct", "monto"],
                               format_func=lambda x: T_["lbl_flujo_pct"] if x=="pct" else T_["lbl_flujo_monto"],
                               horizontal=True, key="cfg_flujo_tipo")

        if flujo_tipo == "pct":
            flujo_pct = st.number_input(T_["lbl_flujo_pct"],
                                         min_value=0.001, max_value=0.50,
                                         value=st.session_state.get("cfg_flujo_pct", DEFAULTS["flujo_pct"]),
                                         step=0.001, format="%.3f", key="cfg_flujo_pct")
            flujo_monto = None
        else:
            flujo_monto = st.number_input(T_["lbl_flujo_monto"],
                                           min_value=1.0,
                                           value=st.session_state.get("cfg_flujo_monto") or float(V0*0.06),
                                           step=1_000_000.0, format="%.0f", key="cfg_flujo_monto")
            flujo_pct = DEFAULTS["flujo_pct"]

        seccion(T_["sec_rec"])

        # Nombre y LP del fondo de recaudación
        c0, c0b = st.columns(2)
        with c0:
            rec_nombre = st.text_input(
                "Nombre",
                value=st.session_state.get("cfg_rec_nombre", "Fondo Recaudación"),
                key="cfg_rec_nombre"
            )
        with c0b:
            rec_ric = st.text_input(
                "LP (RIC)",
                value=st.session_state.get("cfg_rec_ric", ""),
                placeholder="LP...",
                key="cfg_rec_ric"
            )

        # Aplicar valores LSEG pendientes ANTES de crear los widgets
        if "_rec_ret_lseg" in st.session_state:
            st.session_state["cfg_rec_ret"] = st.session_state.pop("_rec_ret_lseg")
        if "_rec_vol_lseg" in st.session_state:
            st.session_state["cfg_rec_vol"] = st.session_state.pop("_rec_vol_lseg")

        c1, c2 = st.columns(2)
        with c1:
            rec_ret = st.number_input(T_["lbl_retorno"],
                                       value=st.session_state.get("cfg_rec_ret", DEFAULTS["rec_retorno"]),
                                       step=0.001, format="%.4f", key="cfg_rec_ret")
        with c2:
            rec_vol = st.number_input(T_["lbl_vol"],
                                       value=st.session_state.get("cfg_rec_vol", DEFAULTS["rec_vol"]),
                                       step=0.001, format="%.4f", key="cfg_rec_vol")

        # Botón LSEG para recaudación
        if LSEG_DISPONIBLE and st.session_state.get("cfg_rec_ric", "").strip():
            if st.button("🔄 Obtener datos desde LSEG", key="btn_lseg_rec"):
                with st.spinner("Obteniendo datos del fondo de recaudación..."):
                    _ric_rec = st.session_state["cfg_rec_ric"].strip()
                    _ret_rec, _vol_rec, _err_rec = obtener_datos_lseg_cdi(_ric_rec, a_termino=False)
                if _ret_rec is not None:
                    st.session_state["_rec_ret_lseg"] = _ret_rec / 100
                    st.session_state["_rec_vol_lseg"] = _vol_rec / 100
                    # Preservar número de fondos antes del rerun
                    st.session_state["cfg_n_cdi"] = int(st.session_state.get("cfg_n_cdi", len(DEFAULTS["subfondos_cdi"])))
                    st.session_state["cfg_n_rv"]  = int(st.session_state.get("cfg_n_rv",  len(DEFAULTS["subfondos_rv"])))
                    st.success(f"✅ Recaudación: Retorno {_ret_rec:.4f}% | Vol {_vol_rec:.4f}%")
                    st.rerun()
                else:
                    st.warning(f"⚠️ {_err_rec}")

        seccion(T_["sec_opt"])

        st.markdown(f"**{T_['lbl_obj_tipo']}**")
        # [4.3] Para patrimonios UHNW el legado suele ser un objetivo real, así
        # que el default pasa a "discrecional" cuando V0 es grande (y no hay un
        # valor de cliente ya guardado). El asesor puede cambiarlo libremente.
        _obj_opts = ["cero", "inflacion", "discrecional"]
        if "cfg_obj_tipo" in st.session_state:
            _obj_default = st.session_state["cfg_obj_tipo"]
        else:
            # umbral UHNW orientativo: 5 MM en moneda fuerte (o equivalente alto en CLP)
            _umbral_uhnw = 50_000_000_000 if moneda == "CLP" else 5_000_000
            _obj_default = "discrecional" if V0 >= _umbral_uhnw else "inflacion"
        obj_tipo = st.radio(
            T_["lbl_obj_tipo"],
            _obj_opts,
            index=_obj_opts.index(_obj_default),
            format_func=lambda x: {
                "cero":         T_["obj_cero"],
                "inflacion":    T_["obj_inflacion"],
                "discrecional": T_["obj_discrecional"],
            }[x],
            horizontal=True,
            label_visibility="collapsed",
            key="cfg_obj_tipo"
        )
        if _obj_default == "discrecional" and "cfg_obj_tipo" not in st.session_state:
            st.caption("💡 Patrimonio elevado: se sugiere un objetivo de legado "
                       "(discrecional). Ajústalo según las metas del cliente.")

        obj_monto = 0.0
        if obj_tipo == "discrecional":
            obj_monto = st.number_input(
                T_["lbl_obj_monto"], min_value=0.0,
                value=float(st.session_state.get("cfg_obj_monto", V0)),
                step=100_000.0, format="%.0f", key="cfg_obj_monto"
            )
        elif obj_tipo == "inflacion":
            V_obj_ref = V0 * (1 + inflacion) ** T_val
            st.caption(f"Objetivo referencial: {fmt(V_obj_ref, moneda)}")

        umbral_ruina = st.number_input(
            T_["lbl_umbral_ruina"],
            min_value=0.0, max_value=0.50,
            value=st.session_state.get("cfg_umbral_ruina",
                                        DEFAULTS.get("opt_umbral_ruina", 0.05)),
            step=0.01, format="%.2f", key="cfg_umbral_ruina"
        )

        umbral_flujo_max = st.number_input(
            T_["lbl_umbral_flujo_max"],
            min_value=0.0, max_value=0.20,
            value=st.session_state.get("cfg_umbral_flujo_max",
                                        DEFAULTS.get("umbral_flujo_max", 0.01)),
            step=0.005, format="%.3f", key="cfg_umbral_flujo_max"
        )

        # [4 — Producto] Presets por perfil de cliente: punto de partida que el
        # asesor aplica con un botón y luego puede ajustar libremente.
        from config import PERFILES_CLIENTE
        st.markdown("**Perfil de cliente (punto de partida)**")
        _cols_perfil = st.columns(len(PERFILES_CLIENTE))
        for _i, (_nombre, _cfg_p) in enumerate(PERFILES_CLIENTE.items()):
            with _cols_perfil[_i]:
                if st.button(_nombre, key=f"btn_perfil_{_nombre}",
                             use_container_width=True,
                             help=_cfg_p["descripcion"]):
                    st.session_state["cfg_w_cdi"]        = _cfg_p["w_cdi"]
                    st.session_state["cfg_rv_nu"]        = _cfg_p["rv_nu"]
                    st.session_state["cfg_umbral_ruina"] = _cfg_p["umbral_ruina"]
                    st.session_state["_perfil_aplicado"] = _nombre
                    st.rerun()
        if st.session_state.get("_perfil_aplicado"):
            st.caption(f"Perfil aplicado: **{st.session_state['_perfil_aplicado']}** — "
                       f"{PERFILES_CLIENTE[st.session_state['_perfil_aplicado']]['descripcion']} "
                       f"Ajusta los parámetros abajo si lo necesitas.")

        w_cdi_ini  = st.slider(T_["lbl_w_cdi"], 0.05, 0.95,
                                 st.session_state.get("cfg_w_cdi", DEFAULTS["w_cdi_inicial"]),
                                 step=0.01, key="cfg_w_cdi")
        opt_activa = st.checkbox(T_["lbl_opt_activa"],
                                   value=st.session_state.get("cfg_opt_activa", DEFAULTS["opt_activa"]),
                                   key="cfg_opt_activa")
        opt_vol_max = st.number_input(T_["lbl_vol_max"],
                                       min_value=0.01, max_value=0.50,
                                       value=st.session_state.get("cfg_opt_vol_max", DEFAULTS["opt_vol_max"]),
                                       step=0.01, format="%.2f", key="cfg_opt_vol_max")
        opt_N = st.select_slider(T_["lbl_opt_N"],
                                  options=[1_000, 2_000, 5_000, 10_000],
                                  value=st.session_state.get("cfg_opt_N", DEFAULTS["opt_N"]),
                                  key="cfg_opt_N")

        c3, c4 = st.columns(2)
        with c3:
            lb_rv = st.number_input(T_["lbl_lb_rv"], min_value=0.0, max_value=0.40,
                                     value=st.session_state.get("cfg_lb_rv", DEFAULTS["opt_lb_rv_prop"]),
                                     step=0.01, format="%.2f", key="cfg_lb_rv")
        with c4:
            ub_rv = st.number_input(T_["lbl_ub_rv"], min_value=0.10, max_value=1.0,
                                     value=st.session_state.get("cfg_ub_rv", DEFAULTS["opt_ub_rv_prop"]),
                                     step=0.01, format="%.2f", key="cfg_ub_rv")

        if modo_experto:
            seccion(T_.get("sec_modelos_estocasticos", "Modelos Estocásticos Avanzados"))

            rv_nu = st.slider(
                T_.get("lbl_rv_nu", "Colas RV — grados libertad t-Student"),
                min_value=3, max_value=100,
                value=st.session_state.get("cfg_rv_nu", DEFAULTS.get("rv_nu", 6)),
                step=1, key="cfg_rv_nu",
                help=T_.get("tip_rv_nu", "100=normal, 6=colas pesadas típicas de RV, 4=emergentes")
            )
            st.caption(f"{'Normal (sin cambio)' if rv_nu >= 100 else f'Kurtosis exceso ≈ {6/(rv_nu-4):.2f}' if rv_nu > 4 else 'Colas muy pesadas'}")

            # [3.1] Tasa de descuento del VP de necesidades de flujo (libre de
            # riesgo / curva). Editable en modo experto; el motor cae a 'rf' si
            # no se provee. No confundir con el retorno de los fondos.
            tasa_desc = st.number_input(
                T_.get("lbl_tasa_desc", "Tasa de descuento del VP de flujos (libre de riesgo)"),
                min_value=0.0, max_value=0.20,
                value=float(st.session_state.get("cfg_tasa_desc", DEFAULTS.get("tasa_desc", 0.0246))),
                step=0.001, format="%.4f", key="cfg_tasa_desc",
                help="Tasa a la que se descuenta el valor presente de las necesidades "
                     "de flujo en el rebalanceo. Debe ser una tasa libre de riesgo o de "
                     "curva: una obligación de pago casi cierta no se descuenta al "
                     "retorno (con riesgo) de los fondos. No afecta los retornos simulados."
            )

            vasicek_activo = st.checkbox(
                T_.get("lbl_vasicek", "Modelo Vasicek para tasas CDI"),
                value=st.session_state.get("cfg_vasicek_activo", DEFAULTS.get("vasicek_activo", False)),
                key="cfg_vasicek_activo",
                help=T_.get("tip_vasicek", "Activa tasas estocásticas con reversión a la media y MtM dinámico")
            )
            if vasicek_activo:
                cv1, cv2 = st.columns(2)
                with cv1:
                    vasicek_kappa = st.number_input(
                        T_.get("lbl_vasicek_kappa", "κ (reversión)"),
                        min_value=0.01, max_value=2.0,
                        value=st.session_state.get("cfg_vasicek_kappa", DEFAULTS.get("vasicek_kappa", 0.20)),
                        step=0.01, format="%.2f", key="cfg_vasicek_kappa"
                    )
                with cv2:
                    vasicek_sigma = st.number_input(
                        T_.get("lbl_vasicek_sigma", "σ_v (vol tasas)"),
                        min_value=0.001, max_value=0.10,
                        value=st.session_state.get("cfg_vasicek_sigma", DEFAULTS.get("vasicek_sigma", 0.015)),
                        step=0.001, format="%.3f", key="cfg_vasicek_sigma"
                    )
                st.caption(f"θ = μ_k de cada subfondo (reversión a su retorno propio)")
            else:
                vasicek_kappa = DEFAULTS.get("vasicek_kappa", 0.20)
                vasicek_sigma = DEFAULTS.get("vasicek_sigma", 0.015)

            # [3.2] Riesgo de crédito / impago en fondos a término
            # Guía orientativa rating → prob. impago anual (Consejero 3):
            # el asesor elige un rating y la app sugiere la probabilidad.
            from config import RATING_DEFAULT_ANUAL
            _ratings = ["— Manual —"] + list(RATING_DEFAULT_ANUAL.keys())
            _rating_sel = st.selectbox(
                "Calidad crediticia de referencia (orientativo)",
                _ratings,
                index=_ratings.index(st.session_state.get("cfg_rating_sel", "— Manual —"))
                      if st.session_state.get("cfg_rating_sel", "— Manual —") in _ratings else 0,
                key="cfg_rating_sel",
                help="Selecciona el rating del emisor para sugerir una probabilidad "
                     "de impago anual basada en las tasas históricas de S&P/Moody's "
                     "(1981–2024). Deja en «Manual» para fijar el valor tú mismo."
            )
            _pd_sugerido = RATING_DEFAULT_ANUAL.get(_rating_sel)
            if _pd_sugerido is not None:
                st.caption(f"Probabilidad histórica anual de impago para "
                           f"{_rating_sel.strip()}: **{_pd_sugerido*100:.2f}%**. "
                           f"Investment grade = BBB- o superior.")

            with st.expander("📋 Ver tabla rating → impago anual (referencia)"):
                import pandas as _pd_tabla
                _df_rt = _pd_tabla.DataFrame(
                    [(k, f"{v*100:.2f}%") for k, v in RATING_DEFAULT_ANUAL.items()],
                    columns=["Rating S&P (Moody's)", "Prob. impago anual"])
                st.dataframe(_df_rt, use_container_width=True, hide_index=True)
                st.caption("Fuente: tasas históricas de impago a 1 año, S&P Global "
                           "Ratings y Moody's (promedios 1981–2024). Cifras "
                           "orientativas; el impago real depende del emisor, el "
                           "sector y el momento del ciclo.")

            # Si el asesor cambió el rating, sembrar la probabilidad sugerida en
            # el estado ANTES de instanciar el widget (Streamlit ignora 'value'
            # cuando la key ya existe en session_state).
            if _rating_sel != st.session_state.get("_rating_sel_prev"):
                st.session_state["_rating_sel_prev"] = _rating_sel
                if _pd_sugerido is not None:
                    st.session_state["cfg_prob_default"] = float(_pd_sugerido)

            prob_default = st.number_input(
                "Prob. impago anual fondos a término",
                min_value=0.0, max_value=0.50,
                value=float(st.session_state.get("cfg_prob_default",
                                                 DEFAULTS.get("prob_default", 0.0))),
                step=0.01, format="%.4f", key="cfg_prob_default",
                help="0 = convergencia determinista (CDI clásico). >0 estresa la "
                     "tesis de flujos asegurados: con esta probabilidad anual el "
                     "fondo sufre el LGD en su vencimiento. Si eliges un rating "
                     "arriba, este valor se inicializa con la cifra histórica."
            )
            lgd = st.number_input(
                "LGD (pérdida en caso de impago)",
                min_value=0.0, max_value=1.0,
                value=float(st.session_state.get("cfg_lgd", DEFAULTS.get("lgd", 0.40))),
                step=0.05, format="%.2f", key="cfg_lgd",
                help="Fracción del valor de pago que se pierde si el emisor impaga. "
                     "Para deuda senior corporativa, el LGD histórico ronda 0,40 "
                     "(recuperación ~60%); para deuda subordinada es mayor."
            )
        else:
            # ── Modo simple: presets prudentes ────────────────────────────
            rv_nu          = DEFAULTS.get("rv_nu", 6)        # colas RV moderadas
            tasa_desc      = DEFAULTS.get("tasa_desc", 0.0246)  # descuento libre de riesgo
            vasicek_activo = False                            # sin reversión de tasas
            vasicek_kappa  = DEFAULTS.get("vasicek_kappa", 0.20)
            vasicek_sigma  = DEFAULTS.get("vasicek_sigma", 0.015)
            prob_default   = 0.0                              # convergencia determinista
            lgd            = DEFAULTS.get("lgd", 0.40)

    # ── Columna derecha: subfondos ────────────────────────────────────
    with col_der:
        seccion(T_["sec_cdi"])

        # Botón LSEG para CDI
        if LSEG_DISPONIBLE:
            col_lseg_cdi1, col_lseg_cdi2 = st.columns([3, 1])
            col_lseg_cdi1.caption("💡 Ingresa el LP de cada subfondo CDI para obtener datos desde LSEG")
            if col_lseg_cdi2.button("🔄 Actualizar CDI desde LSEG", key="btn_lseg_cdi", use_container_width=True):
                n_cdi_lseg = int(st.session_state.get("cfg_n_cdi", len(DEFAULTS["subfondos_cdi"])))
                for i in range(n_cdi_lseg):
                    ric_i = st.session_state.get(f"cdi_ric_{i}", "").strip()
                    at_i  = st.session_state.get(f"cdi_at_{i}", False)
                    if ric_i:
                        with st.spinner(f"Obteniendo datos CDI {i+1} desde LSEG..."):
                            ret_i, vol_i, err_i = obtener_datos_lseg_cdi(ric_i, at_i)
                        if ret_i is not None:
                            st.session_state[f"cdi_ret_{i}"] = ret_i / 100
                            st.session_state[f"cdi_vol_{i}"] = vol_i / 100
                            label = "YTM" if at_i else "Retorno"
                            st.success(f"✅ CDI {i+1}: {label} {ret_i:.4f}% | Vol {vol_i:.4f}%")
                        else:
                            st.warning(f"⚠️ CDI {i+1} ({ric_i}): {err_i}")
                st.session_state["cfg_n_cdi"] = int(st.session_state.get("cfg_n_cdi", len(DEFAULTS["subfondos_cdi"])))
                st.session_state["cfg_n_rv"]  = int(st.session_state.get("cfg_n_rv",  len(DEFAULTS["subfondos_rv"])))
                st.session_state["_widget_ver"] = st.session_state.get("_widget_ver", 0) + 1
                st.rerun()

        n_cdi = st.number_input(T_["lbl_n_cdi"], min_value=1, max_value=8,
                                  value=int(st.session_state.get("cfg_n_cdi", len(DEFAULTS["subfondos_cdi"]))),
                                  step=1, key="cfg_n_cdi")
        subfondos_cdi = []
        wv = st.session_state.get("_widget_ver", 0)
        for i in range(int(n_cdi)):
            d = (DEFAULTS["subfondos_cdi"][i]
                 if i < len(DEFAULTS["subfondos_cdi"])
                 else {"nombre": f"CDI {i+1}", "retorno": 0.05,
                        "vol": 0.03, "proporcion": 1, "anios": [i+1],
                        "a_termino": False})
            nom_def  = st.session_state.get(f"cdi_nom_{i}", d["nombre"])
            ret_def  = st.session_state.get(f"cdi_ret_{i}", d["retorno"])
            vol_def  = st.session_state.get(f"cdi_vol_{i}", d.get("vol", 0.03))
            prop_def = st.session_state.get(f"cdi_prop_{i}", float(d["proporcion"]))
            at_def   = st.session_state.get(f"cdi_at_{i}", d.get("a_termino", False))
            anios_def= st.session_state.get(f"cdi_anios_{i}", ",".join(str(a) for a in d["anios"]))
            ric_def  = st.session_state.get(f"cdi_ric_{i}", "")
            with st.expander(f"{nom_def}", expanded=(i==0)):
                c1, c2 = st.columns(2)
                with c1:
                    nom  = st.text_input(T_["lbl_nombre"], value=nom_def, key=f"cdi_nom_{i}_{wv}")
                    ret  = st.number_input(T_["lbl_retorno"], value=float(ret_def),
                                            step=0.001, format="%.4f", key=f"cdi_ret_{i}_{wv}")
                    prop = st.number_input(T_["lbl_prop"], min_value=0.1,
                                            value=float(prop_def),
                                            step=0.5, key=f"cdi_prop_{i}_{wv}")
                    ric  = st.text_input("LP (RIC)", value=ric_def,
                                          placeholder="LP...", key=f"cdi_ric_{i}_{wv}")
                with c2:
                    a_termino = st.checkbox(
                        T_.get("lbl_a_termino", "Fondo a término"),
                        value=at_def,
                        key=f"cdi_at_{i}_{wv}"
                    )
                    vol = st.number_input(T_["lbl_vol"], value=float(vol_def),
                                           min_value=0.0, step=0.001,
                                           format="%.4f", key=f"cdi_vol_{i}_{wv}")
                    if a_termino:
                        st.caption("Retorno fijo al vencimiento. Volatilidad = mark-to-market.")
                    anios_str = st.text_input(T_["lbl_anios"],
                                               value=anios_def,
                                               key=f"cdi_anios_{i}_{wv}")
                    try:
                        anios = [int(x.strip()) for x in anios_str.split(",") if x.strip()]
                    except ValueError:
                        anios = d["anios"]
                # Persistir valores en session_state con keys sin wv
                st.session_state[f"cdi_nom_{i}"]    = nom
                st.session_state[f"cdi_ret_{i}"]    = ret
                st.session_state[f"cdi_vol_{i}"]    = vol
                st.session_state[f"cdi_prop_{i}"]   = prop
                st.session_state[f"cdi_at_{i}"]     = a_termino
                st.session_state[f"cdi_ric_{i}"]    = ric
                st.session_state[f"cdi_anios_parsed_{i}"] = anios
                subfondos_cdi.append({
                    "nombre":     nom,
                    "retorno":    ret,
                    "vol":        vol,
                    "proporcion": prop,
                    "anios":      anios,
                    "a_termino":  a_termino,
                })

        seccion(T_["sec_rv"])

        # Botón LSEG para RV
        if LSEG_DISPONIBLE:
            col_lseg_rv1, col_lseg_rv2 = st.columns([3, 1])
            col_lseg_rv1.caption("💡 Ingresa el LP de cada subfondo RV para obtener datos desde LSEG")
            if col_lseg_rv2.button("🔄 Actualizar RV desde LSEG", key="btn_lseg_rv", use_container_width=True):
                n_rv_lseg  = int(st.session_state.get("cfg_n_rv",  len(DEFAULTS["subfondos_rv"])))
                n_cdi_lseg = int(st.session_state.get("cfg_n_cdi", len(DEFAULTS["subfondos_cdi"])))

                # Actualizar retorno y vol de cada subfondo RV
                for i in range(n_rv_lseg):
                    ric_i = st.session_state.get(f"rv_ric_{i}", "").strip()
                    if ric_i:
                        with st.spinner(f"Obteniendo RV {i+1} desde LSEG..."):
                            ret_i, vol_i, err_i = obtener_datos_lseg_rv(ric_i)
                        if ret_i is not None:
                            st.session_state[f"rv_ret_{i}"] = ret_i / 100
                            st.session_state[f"rv_vol_{i}"] = vol_i / 100
                            st.success(f"✅ RV {i+1}: Retorno {ret_i:.4f}% | Vol {vol_i:.4f}%")
                        else:
                            st.warning(f"⚠️ RV {i+1} ({ric_i}): {err_i}")

                # Calcular TODAS las correlaciones: CDI-CDI, CDI-RV, RV-RV
                # Solo CDI con vol > 0 y con RIC
                fondos_cdi_info = [
                    {"nombre": st.session_state.get(f"cdi_nom_{i}", f"CDI {i+1}"),
                     "ric":    st.session_state.get(f"cdi_ric_{i}", "").strip(),
                     "idx":    i}
                    for i in range(n_cdi_lseg)
                    if st.session_state.get(f"cdi_ric_{i}", "").strip()
                    and float(st.session_state.get(f"cdi_vol_{i}", 0)) > 0
                ]
                fondos_rv_info = [
                    {"nombre": st.session_state.get(f"rv_nom_{i}", f"RV {i+1}"),
                     "ric":    st.session_state.get(f"rv_ric_{i}", "").strip(),
                     "idx":    i}
                    for i in range(n_rv_lseg)
                    if st.session_state.get(f"rv_ric_{i}", "").strip()
                ]

                if len(fondos_cdi_info) + len(fondos_rv_info) >= 2:
                    with st.spinner("Calculando correlaciones CDI-CDI, CDI-RV y RV-RV desde LSEG..."):
                        corr_df, err_corr = obtener_correlaciones_lseg_todas(fondos_cdi_info, fondos_rv_info)

                    if corr_df is not None:
                        # Correlaciones RV-RV → corr_{i}_{j}
                        for fi in fondos_rv_info:
                            for fj in fondos_rv_info:
                                if fi["idx"] < fj["idx"]:
                                    if fi["nombre"] in corr_df.columns and fj["nombre"] in corr_df.columns:
                                        st.session_state[f"corr_{fi['idx']}_{fj['idx']}"] = round(float(corr_df.loc[fi["nombre"], fj["nombre"]]), 2)

                        # Correlaciones CDI-CDI → corr_cdi_{i}_{j}
                        for fi in fondos_cdi_info:
                            for fj in fondos_cdi_info:
                                if fi["idx"] < fj["idx"]:
                                    if fi["nombre"] in corr_df.columns and fj["nombre"] in corr_df.columns:
                                        st.session_state[f"corr_cdi_{fi['idx']}_{fj['idx']}"] = round(float(corr_df.loc[fi["nombre"], fj["nombre"]]), 2)

                        # Correlaciones CDI-RV → corr_cdi_rv_{i}_{j}
                        for fi in fondos_cdi_info:
                            for fj in fondos_rv_info:
                                if fi["nombre"] in corr_df.columns and fj["nombre"] in corr_df.columns:
                                    st.session_state[f"corr_cdi_rv_{fi['idx']}_{fj['idx']}"] = round(float(corr_df.loc[fi["nombre"], fj["nombre"]]), 2)

                        st.success(f"✅ Correlaciones actualizadas ({len(corr_df)} fondos)")
                    else:
                        st.warning(f"⚠️ Correlaciones: {err_corr}")
                st.session_state["cfg_n_rv"]  = int(st.session_state.get("cfg_n_rv",  len(DEFAULTS["subfondos_rv"])))
                st.session_state["cfg_n_cdi"] = int(st.session_state.get("cfg_n_cdi", len(DEFAULTS["subfondos_cdi"])))
                st.session_state["_widget_ver"] = st.session_state.get("_widget_ver", 0) + 1
                st.rerun()

        n_rv = st.number_input(T_["lbl_n_rv"], min_value=1, max_value=8,
                                 value=int(st.session_state.get("cfg_n_rv", len(DEFAULTS["subfondos_rv"]))),
                                 step=1, key="cfg_n_rv")

        subfondos_rv = []
        for i in range(int(n_rv)):
            d = (DEFAULTS["subfondos_rv"][i]
                 if i < len(DEFAULTS["subfondos_rv"])
                 else {"nombre": f"RV {i+1}", "retorno": 0.12, "vol": 0.18, "peso": 1/int(n_rv)})
            nom_def = st.session_state.get(f"rv_nom_{i}", d["nombre"])
            ret_def = st.session_state.get(f"rv_ret_{i}", d["retorno"])
            vol_def = st.session_state.get(f"rv_vol_{i}", d["vol"])
            pes_def = st.session_state.get(f"rv_peso_{i}", float(d["peso"]))
            ric_def = st.session_state.get(f"rv_ric_{i}", "")
            with st.expander(f"{nom_def}", expanded=(i==0)):
                c1, c2, c3 = st.columns(3)
                with c1:
                    nom = st.text_input(T_["lbl_nombre"], value=nom_def, key=f"rv_nom_{i}_{wv}")
                with c2:
                    ret = st.number_input(T_["lbl_retorno"], value=float(ret_def),
                                           step=0.001, format="%.4f", key=f"rv_ret_{i}_{wv}")
                with c3:
                    vol = st.number_input(T_["lbl_vol"], value=float(vol_def),
                                           step=0.001, format="%.4f", key=f"rv_vol_{i}_{wv}")
                c4, c5 = st.columns(2)
                with c4:
                    peso = st.slider(T_["lbl_peso"], 0.0, 1.0,
                                      value=float(pes_def), step=0.01, key=f"rv_peso_{i}_{wv}")
                with c5:
                    ric = st.text_input("LP (RIC)", value=ric_def,
                                         placeholder="LP...", key=f"rv_ric_{i}_{wv}")
                # Persistir
                st.session_state[f"rv_nom_{i}"]  = nom
                st.session_state[f"rv_ret_{i}"]  = ret
                st.session_state[f"rv_vol_{i}"]  = vol
                st.session_state[f"rv_peso_{i}"] = peso
                st.session_state[f"rv_ric_{i}"]  = ric
                subfondos_rv.append({"nombre": nom, "retorno": ret, "vol": vol, "peso": peso})

        suma_rv = sum(s["peso"] for s in subfondos_rv)
        if suma_rv > 0:
            for s in subfondos_rv:
                s["peso"] = s["peso"] / suma_rv

        seccion(T_["sec_corr"])

        # [4.1] Botón dedicado para estimar TODAS las correlaciones (CDI-CDI,
        # CDI-RV y RV-RV) desde LSEG. Antes esta función estaba escondida bajo
        # el botón "Actualizar RV"; ahora es explícita y descubrible.
        if LSEG_DISPONIBLE and modo_experto:
            if st.button("🔗 Estimar correlaciones desde LSEG (CDI + RV)",
                         key="btn_lseg_corr", use_container_width=True,
                         help="Calcula la matriz completa de correlaciones a partir "
                              "de las series históricas de los LP/RIC configurados. "
                              "Evita editar a mano la matriz 8×8."):
                n_rv_c  = int(st.session_state.get("cfg_n_rv",  len(DEFAULTS["subfondos_rv"])))
                n_cdi_c = int(st.session_state.get("cfg_n_cdi", len(DEFAULTS["subfondos_cdi"])))
                f_cdi = [
                    {"nombre": st.session_state.get(f"cdi_nom_{i}", f"CDI {i+1}"),
                     "ric":    st.session_state.get(f"cdi_ric_{i}", "").strip(), "idx": i}
                    for i in range(n_cdi_c)
                    if st.session_state.get(f"cdi_ric_{i}", "").strip()
                    and float(st.session_state.get(f"cdi_vol_{i}", 0)) > 0
                ]
                f_rv = [
                    {"nombre": st.session_state.get(f"rv_nom_{i}", f"RV {i+1}"),
                     "ric":    st.session_state.get(f"rv_ric_{i}", "").strip(), "idx": i}
                    for i in range(n_rv_c)
                    if st.session_state.get(f"rv_ric_{i}", "").strip()
                ]
                if len(f_cdi) + len(f_rv) >= 2:
                    with st.spinner("Calculando correlaciones CDI-CDI, CDI-RV y RV-RV desde LSEG..."):
                        corr_df, err_corr = obtener_correlaciones_lseg_todas(f_cdi, f_rv)
                    if corr_df is not None:
                        for fi in f_rv:
                            for fj in f_rv:
                                if fi["idx"] < fj["idx"] and fi["nombre"] in corr_df.columns and fj["nombre"] in corr_df.columns:
                                    st.session_state[f"corr_{fi['idx']}_{fj['idx']}"] = round(float(corr_df.loc[fi["nombre"], fj["nombre"]]), 2)
                        for fi in f_cdi:
                            for fj in f_cdi:
                                if fi["idx"] < fj["idx"] and fi["nombre"] in corr_df.columns and fj["nombre"] in corr_df.columns:
                                    st.session_state[f"corr_cdi_{fi['idx']}_{fj['idx']}"] = round(float(corr_df.loc[fi["nombre"], fj["nombre"]]), 2)
                        for fi in f_cdi:
                            for fj in f_rv:
                                if fi["nombre"] in corr_df.columns and fj["nombre"] in corr_df.columns:
                                    st.session_state[f"corr_cdi_rv_{fi['idx']}_{fj['idx']}"] = round(float(corr_df.loc[fi["nombre"], fj["nombre"]]), 2)
                        st.success(f"✅ Correlaciones actualizadas desde LSEG ({len(corr_df)} fondos)")
                        st.session_state["_widget_ver"] = st.session_state.get("_widget_ver", 0) + 1
                        st.rerun()
                    else:
                        st.warning(f"⚠️ Correlaciones: {err_corr}")
                else:
                    st.info("Configura al menos 2 fondos con LP/RIC (y vol>0 en CDI) para estimar correlaciones.")

        n_rv_int    = int(n_rv)
        corr_rv_mat = []
        default_corr = DEFAULTS["corr_rv"]

        for i in range(n_rv_int):
            fila = []
            cols_corr = st.columns(n_rv_int)
            for j in range(n_rv_int):
                if i == j:
                    fila.append(1.0)
                elif j < i:
                    fila.append(corr_rv_mat[j][i])
                else:
                    d_val = st.session_state.get(f"corr_{i}_{j}",
                        default_corr[i][j] if i < len(default_corr) and j < len(default_corr[i]) else 0.5)
                    if modo_experto:
                        with cols_corr[j]:
                            v = st.number_input(
                                f"ρ({subfondos_rv[i]['nombre']},{subfondos_rv[j]['nombre']})",
                                min_value=-1.0, max_value=1.0,
                                value=float(d_val), step=0.01, format="%.2f",
                                key=f"corr_{i}_{j}_{wv}"
                            )
                    else:
                        v = float(d_val)
                    st.session_state[f"corr_{i}_{j}"] = v
                    fila.append(v)
            corr_rv_mat.append(fila)

        # ── Correlaciones CDI entre sí ────────────────────────────────
        n_cdi_int    = int(n_cdi)
        cdi_vol_pos  = [i for i in range(n_cdi_int) if subfondos_cdi[i]["vol"] > 0]
        corr_cdi_mat = [[1.0 if i == j else 0.0
                         for j in range(n_cdi_int)]
                        for i in range(n_cdi_int)]
        default_corr_cdi = DEFAULTS["corr_cdi"]

        if len(cdi_vol_pos) > 1:
            if modo_experto:
                seccion(T_["sec_corr_cdi"])
                st.caption("Solo entre subfondos con volatilidad > 0")
            for ii, i in enumerate(cdi_vol_pos):
                fila_inputs = st.columns(len(cdi_vol_pos)) if modo_experto else None
                for jj, j in enumerate(cdi_vol_pos):
                    if i == j:
                        corr_cdi_mat[i][j] = 1.0
                    elif j < i:
                        corr_cdi_mat[i][j] = corr_cdi_mat[j][i]
                    else:
                        d_val = st.session_state.get(f"corr_cdi_{i}_{j}",
                            default_corr_cdi[i][j] if i < len(default_corr_cdi) and j < len(default_corr_cdi[i]) else 0.5)
                        if modo_experto:
                            with fila_inputs[jj]:
                                v = st.number_input(
                                    f"ρ({subfondos_cdi[i]['nombre']},{subfondos_cdi[j]['nombre']})",
                                    min_value=-1.0, max_value=1.0,
                                    value=float(d_val), step=0.01, format="%.2f",
                                    key=f"corr_cdi_{i}_{j}_{wv}"
                                )
                        else:
                            v = float(d_val)
                        st.session_state[f"corr_cdi_{i}_{j}"] = v
                        corr_cdi_mat[i][j] = v

        # ── Correlaciones CDI vs RV ───────────────────────────────────
        corr_cdi_rv_mat    = [[0.0] * n_rv_int for _ in range(n_cdi_int)]
        default_corr_cdi_rv = DEFAULTS["corr_cdi_rv"]

        if cdi_vol_pos and n_rv_int > 0:
            if modo_experto:
                seccion(T_["sec_corr_cdi_rv"])
                st.caption("Solo subfondos CDI con volatilidad > 0")
            for i in cdi_vol_pos:
                cols_crv = st.columns(n_rv_int) if modo_experto else None
                for j in range(n_rv_int):
                    d_val = st.session_state.get(f"corr_cdi_rv_{i}_{j}",
                        default_corr_cdi_rv[i][j] if i < len(default_corr_cdi_rv) and j < len(default_corr_cdi_rv[i]) else 0.05)
                    if modo_experto:
                        with cols_crv[j]:
                            v = st.number_input(
                                f"ρ({subfondos_cdi[i]['nombre']},{subfondos_rv[j]['nombre']})",
                                min_value=-1.0, max_value=1.0,
                                value=float(d_val), step=0.01, format="%.2f",
                                key=f"corr_cdi_rv_{i}_{j}_{wv}"
                            )
                    else:
                        v = float(d_val)
                    st.session_state[f"corr_cdi_rv_{i}_{j}"] = v
                    corr_cdi_rv_mat[i][j] = v

# fin columna derecha — dentro de with tab_cfg: con 4 espacios
    st.markdown("---")
    col_run, _ = st.columns([1, 3])
    with col_run:
        st.markdown("---")
        seccion(T_.get("sec_semilla", "Reproducibilidad"))
        _usar_semilla_ui = st.checkbox(
            T_.get("lbl_fijar_semilla", "Fijar semilla (reproducir resultado exacto)"),
            value=st.session_state.get("cfg_usar_semilla", False),
            key="cfg_usar_semilla",
            help=T_.get("tip_semilla", "Activa para obtener siempre el mismo resultado con estos parámetros")
        )
        if _usar_semilla_ui:
            st.number_input(
                T_.get("lbl_semilla", "Semilla"),
                min_value=1, max_value=999999,
                value=int(st.session_state.get("cfg_semilla_fija",
                          st.session_state.get("semilla_usada", 42))),
                step=1, key="cfg_semilla_fija",
                help=T_.get("tip_semilla_val", "Cualquier entero entre 1 y 999999")
            )
        else:
            _sem_usada = st.session_state.get("semilla_usada")
            if _sem_usada:
                st.caption(f"{T_.get('lbl_semilla_ultima', 'Última semilla usada')}: **{_sem_usada}**  "
                           f"— {T_.get('tip_semilla_copy', 'cópiala arriba para reproducir este resultado')}")

        if st.button(T_["btn_correr"], key="btn_correr",
                     use_container_width=True):
            st.session_state["_correr"] = True
            st.session_state["_correr_id"] = st.session_state.get("_run_count", 0) + 1
            st.session_state["_run_count"] = st.session_state["_correr_id"]

_expected_id = st.session_state.pop("_correr_id", None)
correr = st.session_state.pop("_correr", False)
if correr and _expected_id is None:
    correr = False
logger.debug(f"correr = {correr}")

# ═════════════════════════════════════════════════════════════════════════════
# EJECUCIÓN
# ═════════════════════════════════════════════════════════════════════════════

if correr:
    import time
    t0 = time.time()
    # Limpiar caché de Streamlit y resultados anteriores del session_state
    st.cache_data.clear()
    st.cache_resource.clear()
    for _k in ["resultado_base","resultado_opt","resultado_mk",
               "metricas_base","metricas_opt","metricas_mk",
               "frontera","cart_mk","cart_minvar","cart_tan",
               "shocks_shared","retornos_export",
               "log_debug_opt","log_debug_mk"]:
        st.session_state.pop(_k, None)


    w_rv_init = [s["peso"] for s in subfondos_rv]
    suma_w    = sum(w_rv_init)
    w_rv_init = [w/suma_w for w in w_rv_init]

    params = {
        "T":              T_val,
        "N":              N_val,
        "V0":             V0,
        "inflacion":      inflacion,
        "flujo_pct":      flujo_pct,
        "flujo_monto":    flujo_monto,
        "tasa_desc":      tasa_desc,
        "ciclo":          DEFAULTS["ciclo"],
        "subfondos_cdi":  subfondos_cdi,
        "subfondos_rv":   subfondos_rv,
        "corr_rv":        corr_rv_mat,
        "corr_cdi":       corr_cdi_mat,
        "corr_cdi_rv":    corr_cdi_rv_mat,
        "rec_retorno":    rec_ret,
        "rec_vol":        rec_vol,
        "opt_vol_max":    opt_vol_max,
        "opt_vol_cdi":    DEFAULTS["opt_vol_cdi"],
        "opt_N":          opt_N,
        "opt_lb_rv_prop": lb_rv,
        "opt_ub_rv_prop": ub_rv,
        "rf":             DEFAULTS["rf"],
        "obj_tipo":       obj_tipo,
        "obj_monto":      obj_monto,
        "opt_umbral_ruina": umbral_ruina,
        "umbral_flujo_max": umbral_flujo_max,
        # Modelos estocásticos avanzados
        "rv_nu":           rv_nu,
        "vasicek_activo":  vasicek_activo,
        "vasicek_kappa":   vasicek_kappa,
        "vasicek_sigma":   vasicek_sigma,
        # Riesgo de crédito en fondos a término [3.2]
        "prob_default":    prob_default,
        "lgd":             lgd,
        "rating_ref":      st.session_state.get("cfg_rating_sel", "— Manual —"),
        # Semilla (se actualiza después de generar shocks)
        "semilla_usada":   st.session_state.get("semilla_usada", None),
    }

    logger.debug(f"[{time.time()-t0:.1f}s] Params OK — N={N_val}, T={T_val}, CDI={len(subfondos_cdi)}, RV={len(subfondos_rv)}")

    # ── [5.1] Orquestación delegada a run.ejecutar_modelo (módulo puro) ──
    # La semilla: si el usuario fijó una, usarla; si no, aleatoria OS-level.
    _semilla_input = st.session_state.get("cfg_semilla_fija", None)
    _usar_semilla  = st.session_state.get("cfg_usar_semilla", False)
    if _usar_semilla and _semilla_input is not None:
        semilla_run = int(_semilla_input)
    else:
        import secrets
        semilla_run = secrets.randbelow(999998) + 1
    st.session_state["semilla_usada"] = semilla_run

    prog = st.progress(0.0, text=T_["msg_simulando"])
    def _progress(frac, texto=""):
        try:
            prog.progress(min(max(frac, 0.0), 1.0), text=texto or T_["msg_simulando"])
        except Exception:
            pass

    def cb_n1(w_cdi, obj, n, etapa):
        logger.debug(f"  n1 iter {n}: w_cdi={w_cdi:.3f}, obj={obj:.4f}")

    res = run.ejecutar_modelo(
        params, w_cdi_ini, w_rv_init, opt_activa=opt_activa,
        semilla=semilla_run, progress=_progress, cb_n1=cb_n1,
    )
    prog.empty()

    # Volcar el resultado de la orquestación en session_state para las pestañas
    params = res["params"]                      # params con subfondos CDI optimizados
    params["semilla_usada"] = res["semilla_usada"]
    st.session_state["Sigma_global"] = res["Sigma_global"]
    st.session_state["shocks_shared"] = res["shocks_shared"]
    st.session_state["retornos_export"] = res["retornos_export"]
    st.session_state["_run_id_retornos"] = st.session_state.get("_run_count", 0)
    st.session_state.update({
        "resultado_base": res["resultado_base"], "metricas_base": res["metricas_base"],
        "deficit_base":   res["deficit_base"],   "params": params,
        "moneda": moneda, "w_rv_init": w_rv_init,
        "resultado_opt":  res["resultado_opt"],  "metricas_opt": res["metricas_opt"],
        "w_cdi_opt":      res["w_cdi_opt"],       "w_rv_prop_opt": res["w_rv_prop_opt"],
    })
    for _k in ("opt_n1", "opt_n2", "opt_n3"):
        if _k in res:
            st.session_state[_k] = res[_k]
    st.session_state["frontera"] = res.get("frontera")
    if res.get("resultado_mk") is not None:
        st.session_state.update({
            "cart_mk": res["cart_mk"], "cart_minvar": res["cart_minvar"],
            "cart_tan": res["cart_tan"], "resultado_mk": res["resultado_mk"],
            "metricas_mk": res["metricas_mk"], "deficit_mk": res["deficit_mk"],
            "w_markowitz": res["w_markowitz"], "vol_modelo_mk": res["vol_modelo_mk"],
        })
    st.session_state.update({
        "flujo_max_base": res["flujo_max_base"],
        "flujo_max_opt":  res["flujo_max_opt"],
        "flujo_max_mk":   res["flujo_max_mk"],
    })

    logger.debug(f"[{time.time()-t0:.1f}s] === COMPLETADO ===")
    st.success(T_["msg_listo"])
    # Guardar cliente automáticamente si hay nombre
    _nom_auto = st.session_state.get("_cliente_cdi", "").strip()
    if _nom_auto:
        _guardar_cliente_cdi(_nom_auto, _snapshot_cdi())
   


# ═════════════════════════════════════════════════════════════════════════════
# PESTAÑA 2 — RESULTADOS
# ═════════════════════════════════════════════════════════════════════════════

with tab_res:
    met_b  = st.session_state.get("metricas_base")
    met_o  = st.session_state.get("metricas_opt")
    params = st.session_state.get("params", {})
    moneda = st.session_state.get("moneda", "CLP")

    if met_b is None:
        st.markdown(f'<div class="info-box">{T_["msg_correr"]}</div>', unsafe_allow_html=True)
    else:
        T_v = params.get("T", 20)
        V0  = params.get("V0", 1)
        inf = params.get("inflacion", 0.035)

        # Mostrar semilla usada para reproducibilidad
        _sem = st.session_state.get("semilla_usada")
        if _sem:
            st.caption(f"Semilla de simulación: **{_sem}** — para reproducir este resultado exacto, "
                       f"activa 'Fijar semilla' e ingresa este número antes de correr.")
        col_h1, col_h2 = st.columns(2)
        with col_h1:
            st.markdown(f"""<div style='background:#111827;border:1px solid #1e2d47;
                border-radius:8px;padding:10px 16px;margin-bottom:14px;'>
                <span style='font-family:IBM Plex Mono,monospace;font-size:9px;
                color:#38bdf8;text-transform:uppercase;letter-spacing:1.5px;'>Cartera Base</span>
                <div style='font-family:Syne,sans-serif;font-size:1.1rem;font-weight:700;
                color:#e2e8f0;margin-top:2px;'>w<sub>CDI</sub> = {met_b['w_cdi']:.2%}</div>
                </div>""", unsafe_allow_html=True)
        with col_h2:
            w_o = met_o['w_cdi'] if met_o else met_b['w_cdi']
            st.markdown(f"""<div style='background:#111827;border:1px solid #1e2d47;
                border-radius:8px;padding:10px 16px;margin-bottom:14px;
                border-left:3px solid #34d399;'>
                <span style='font-family:IBM Plex Mono,monospace;font-size:9px;
                color:#34d399;text-transform:uppercase;letter-spacing:1.5px;'>Cartera Óptima</span>
                <div style='font-family:Syne,sans-serif;font-size:1.1rem;font-weight:700;
                color:#e2e8f0;margin-top:2px;'>w<sub>CDI</sub> = {w_o:.2%}</div>
                </div>""", unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        for met, col in [(met_b, col1), (met_o or met_b, col2)]:
            with col:
                V_obj = met.get("V_obj", V0*(1+inf)**T_v)
                tarjeta(T_["met_prob_obj"],  fmt(met["prob_obj"],  moneda, pct=True),
                        color_met(met["prob_obj"], 0.90, 0.70))
                tarjeta(T_["met_prob_ruina"], fmt(met["prob_ruina"], moneda, pct=True),
                        color_met(met["prob_ruina"], 0.01, 0.10, False))
                tarjeta(T_["met_ret"],        fmt(met.get("ret_exp"), moneda, pct=True))
                tarjeta(T_["met_vol"],        fmt(met.get("vol_exp"), moneda, pct=True))
                tarjeta(T_["met_mean_final"], fmt(met["mean_final"], moneda))
                tarjeta(T_["met_v_obj"],      fmt(V_obj, moneda))
                tarjeta(T_["met_shortfall"],  fmt(met["shortfall"],  moneda))
                tarjeta(T_["met_cvar"],       fmt(met["CVaR"],       moneda))
                tarjeta(T_["met_p5"],         fmt(met["p5"],  moneda))
                tarjeta(T_["met_p50"],        fmt(met["p50"], moneda))
                tarjeta(T_["met_p95"],        fmt(met["p95"], moneda))

        # mostrar proporciones CDI optimizadas si existe nivel 3
        if st.session_state.get("opt_n3"):
            opt_n3 = st.session_state["opt_n3"]
            seccion("Proporciones CDI optimizadas")
            subfondos_cdi_opt = opt_n3["subfondos_cdi"]
            props             = opt_n3["proporciones"]
            
            cols = st.columns(len(subfondos_cdi_opt))
            for i, (sub, prop) in enumerate(zip(subfondos_cdi_opt, props)):
                with cols[i]:
                    color = "green" if prop > 0.01 else "red"
                    tarjeta(
                        sub["nombre"],
                        f"{prop:.1%}",
                        color
                    )

        st.markdown("---")

        res_b = st.session_state.get("resultado_base")
        res_o = st.session_state.get("resultado_opt")
        t_eje = np.arange(1, T_v+1)
        V_obj_line = np.array([V0*(1+inf)**t for t in t_eje])

        fig_evol = go.Figure()
        fig_evol.add_trace(go.Scatter(x=t_eje, y=res_b["V_trayect"].mean(1),
                                       name=T_["col_base"],
                                       line=dict(color=PLOT_COLORS["base"], width=2)))
        if res_o:
            fig_evol.add_trace(go.Scatter(x=t_eje, y=res_o["V_trayect"].mean(1),
                                           name=T_["col_optimo"],
                                           line=dict(color=PLOT_COLORS["optimo"], width=2, dash="dash")))
        fig_evol.add_trace(go.Scatter(x=t_eje, y=V_obj_line, name=T_["met_v_obj"],
                                       line=dict(color=PLOT_COLORS["objetivo"], width=1, dash="dot")))
        fig_evol.update_layout(**layout_plot(T_["tit_evol"], T_["lbl_anios_t"], T_["lbl_valor"]))
        st.plotly_chart(fig_evol, use_container_width=True)

        # [4 — Producto] Evolución año a año de la composición CDI vs RV.
        # Cálculo determinista a partir de la estructura (no toca el motor):
        # cada subfondo a término aporta cobertura hasta su vencimiento; el peso
        # del colchón RV (1-w_cdi) se mantiene mientras el bloque CDI se consume
        # con los flujos, de modo que el %RV EFECTIVO sobre el patrimonio
        # remanente deriva con el tiempo. Mostramos esa deriva.
        try:
            _w_cdi_v   = (met_o or met_b)["w_cdi"]
            _subs      = params.get("subfondos_cdi", [])
            _ciclo     = params.get("ciclo", 8)
            _years     = list(range(1, T_v + 1))
            # proporción de cada tramo CDI dentro del bloque CDI
            _suma_prop = sum(s.get("proporcion", 1) for s in _subs) or 1
            _props     = [s.get("proporcion", 1) / _suma_prop for s in _subs]
            _venc      = [max(s["anios"]) if s.get("anios") else _ciclo for s in _subs]
            # bloque CDI vivo en cada año = suma de tramos aún no vencidos,
            # reciclados por ciclo (el rebalanceo reconstituye la escalera)
            _cdi_vivo, _rv_share = [], []
            for t in _years:
                t_ciclo = ((t - 1) % _ciclo) + 1
                vivo = sum(p for p, v in zip(_props, _venc) if v >= t_ciclo)
                cdi_frac = _w_cdi_v * vivo
                rv_frac  = 1.0 - _w_cdi_v
                rec_frac = max(0.0, 1.0 - cdi_frac - rv_frac)
                tot = cdi_frac + rv_frac + rec_frac or 1
                _cdi_vivo.append(cdi_frac / tot * 100)
                _rv_share.append(rv_frac / tot * 100)
            _rec_share = [max(0.0, 100 - c - r) for c, r in zip(_cdi_vivo, _rv_share)]

            fig_glide = go.Figure()
            fig_glide.add_trace(go.Scatter(
                x=_years, y=_cdi_vivo, name="CDI (tramos a término)",
                mode="lines", stackgroup="comp", line=dict(width=0.5, color="#185fa5"),
                fillcolor="rgba(24,95,165,0.75)"))
            fig_glide.add_trace(go.Scatter(
                x=_years, y=_rec_share, name="Recaudación",
                mode="lines", stackgroup="comp", line=dict(width=0.5, color="#854f0b"),
                fillcolor="rgba(133,79,11,0.65)"))
            fig_glide.add_trace(go.Scatter(
                x=_years, y=_rv_share, name="RV (colchón)",
                mode="lines", stackgroup="comp", line=dict(width=0.5, color="#3b6d11"),
                fillcolor="rgba(59,109,17,0.70)"))
            fig_glide.update_layout(**layout_plot(
                "Composición de la cartera año a año (%)",
                T_["lbl_anios_t"], "% del patrimonio"))
            fig_glide.update_yaxes(range=[0, 100])
            st.plotly_chart(fig_glide, use_container_width=True)
            st.caption("Evolución determinista de la composición según la estructura "
                       "CDI: los tramos a término cubren flujos y se reconstituyen "
                       "cada ciclo; el colchón de RV se mantiene como porcentaje "
                       "objetivo. Es una vista estructural, no una trayectoria simulada.")
        except Exception:
            logger.debug("No se pudo renderizar el gráfico de composición", exc_info=True)

        col_g1, col_g2 = st.columns(2)
        with col_g1:
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Histogram(x=res_b["V_final"], name=T_["col_base"],
                                             marker_color=PLOT_COLORS["base"], opacity=0.75, nbinsx=50))
            if res_o:
                fig_hist.add_trace(go.Histogram(x=res_o["V_final"], name=T_["col_optimo"],
                                                 marker_color=PLOT_COLORS["optimo"], opacity=0.65, nbinsx=50))
            v_obj_ref = met_b.get("V_obj", V0*(1+inf)**T_v)
            if v_obj_ref > 0:
                fig_hist.add_vline(x=v_obj_ref, line_dash="dot",
                                    line_color=PLOT_COLORS["objetivo"])
            fig_hist.update_layout(**layout_plot(T_["tit_hist_final"], T_["lbl_valor"],
                                                  T_["lbl_frecuencia"]), barmode="overlay")
            st.plotly_chart(fig_hist, use_container_width=True)

        with col_g2:
            ruina_b = res_b["ruina"]
            ruina_filtrada = ruina_b[ruina_b < T_v]
            fig_ruina = go.Figure()
            if len(ruina_filtrada) > 0:
                fig_ruina.add_trace(go.Histogram(x=ruina_filtrada,
                                                  marker_color=PLOT_COLORS["markowitz"],
                                                  opacity=0.8, nbinsx=T_v))
            else:
                fig_ruina.add_annotation(text="Sin eventos de ruina", x=0.5, y=0.5,
                                          xref="paper", yref="paper", showarrow=False,
                                          font=dict(color="#38bdf8", size=14, family="Syne"))
            fig_ruina.update_layout(**layout_plot(T_["tit_hist_ruina"],
                                                   T_["lbl_anios_t"], T_["lbl_frecuencia"]))
            st.plotly_chart(fig_ruina, use_container_width=True)

        col_g3, col_g4 = st.columns(2)
        with col_g3:
            idx_w = int(np.argmin(res_b["V_final"]))
            fig_peor = go.Figure()
            fig_peor.add_trace(go.Scatter(x=t_eje, y=res_b["V_trayect"][:, idx_w],
                                           name=T_["col_base"],
                                           line=dict(color=PLOT_COLORS["markowitz"], width=2)))
            fig_peor.add_trace(go.Scatter(x=t_eje, y=V_obj_line, name=T_["met_v_obj"],
                                           line=dict(color=PLOT_COLORS["objetivo"], width=1, dash="dot")))
            fig_peor.update_layout(**layout_plot(T_["tit_peor"], T_["lbl_anios_t"], T_["lbl_valor"]))
            st.plotly_chart(fig_peor, use_container_width=True)

        with col_g4:
            idx_b = int(np.argmax(res_b["V_final"]))
            fig_mejor = go.Figure()
            fig_mejor.add_trace(go.Scatter(x=t_eje, y=res_b["V_trayect"][:, idx_b],
                                            name=T_["col_base"],
                                            line=dict(color=PLOT_COLORS["optimo"], width=2)))
            fig_mejor.add_trace(go.Scatter(x=t_eje, y=V_obj_line, name=T_["met_v_obj"],
                                            line=dict(color=PLOT_COLORS["objetivo"], width=1, dash="dot")))
            fig_mejor.update_layout(**layout_plot(T_["tit_mejor"], T_["lbl_anios_t"], T_["lbl_valor"]))
            st.plotly_chart(fig_mejor, use_container_width=True)

        # debug óptimo
        st.markdown("---")
        if st.session_state.get("metricas_opt") and st.session_state.get("params"):
            col_dbg, _ = st.columns([1, 3])
            with col_dbg:
                if st.button("🔍 Ver detalle año a año (Óptimo)", key="btn_debug_opt"):
                    _params       = st.session_state["params"]
                    _w_cdi_opt    = st.session_state.get("w_cdi_opt", DEFAULTS["w_cdi_inicial"])
                    _subfondos_rv = _params.get("subfondos_rv", [])
                    _w_rv_p_opt   = st.session_state.get("w_rv_prop_opt",
                                                        [1/max(len(_subfondos_rv),1)]*
                                                        len(_subfondos_rv))
                    try:
                        logger.debug("=== INICIANDO DEBUG ===")
                        logger.debug(f"w_cdi_opt: {_w_cdi_opt}")
                        logger.debug(f"w_rv_p_opt: {_w_rv_p_opt}")
                        log_opt = simular_optimo_debug(
                            _params, _w_cdi_opt, _w_rv_p_opt,
                            semilla=42
                        )
                        logger.debug(f"=== DEBUG OK, filas: {len(log_opt)} ===")
                        st.session_state["log_debug_opt"] = log_opt
                    except Exception as e:
                        import traceback
                        logger.debug("=== ERROR EN DEBUG ===")
                        logger.debug(traceback.format_exc())
                        st.error(f"Error: {e}")

            if st.session_state.get("log_debug_opt"):
                _mostrar_tabla_debug(
                    st.session_state["log_debug_opt"],
                    T_["col_optimo"], moneda
                )

        # ── EXPLICACIÓN EN LENGUAJE NATURAL ───────────────────────────
        st.markdown("---")
        seccion("Explicación para el cliente")
        col_exp1, col_exp2 = st.columns([1, 2])
        idioma_exp = col_exp1.selectbox(
            "Idioma", ["Español", "English", "Català"],
            key="_idioma_exp_cdi"
        )
        if col_exp2.button("✨ Generar explicación con IA", key="btn_exp_cdi",
                           use_container_width=True):
            import anthropic as _anth
            _cl = _anth.Anthropic()
            _met = met_o or met_b
            _p   = params
            _mon = moneda
            _V0  = _p.get("V0", 0)
            _T   = _p.get("T", 20)
            _inf = _p.get("inflacion", 0.02)
            _flujo_pct = _p.get("flujo_pct", 0.06)
            _prob_obj  = _met.get("prob_obj", 0)
            _prob_ruin = _met.get("prob_ruina", 0)
            _mean_fin  = _met.get("mean_final", 0)
            _p50       = _met.get("p50", 0)
            _flujo_anual = _V0 * _flujo_pct
            _V_obj     = _V0 * (1 + _inf) ** _T

            _idioma_inst = {
                "Español": "Escribe el texto en español.",
                "English": "Write the text in English.",
                "Català":  "Escriu el text en català.",
            }[idioma_exp]

            def _fmt_m(v):
                if abs(v) >= 1e6: return f"{v/1e6:.1f}M {_mon}"
                if abs(v) >= 1e3: return f"{v/1e3:.0f}K {_mon}"
                return f"{v:,.0f} {_mon}"

            _prompt = f"""Eres un asesor patrimonial experto. Genera un texto explicativo para un cliente sobre su plan de desacumulación (fase en la que vive del patrimonio acumulado), en lenguaje simple y sin jerga financiera técnica.

DATOS DEL MODELO:
- Patrimonio inicial: {_fmt_m(_V0)}
- Retiro anual: {_fmt_m(_flujo_anual)} ({_flujo_pct*100:.1f}% del patrimonio inicial)
- Horizonte: {_T} años
- Probabilidad de mantener el patrimonio durante todo el horizonte: {_prob_obj*100:.1f}%
- Probabilidad de agotar el patrimonio antes de tiempo: {_prob_ruin*100:.1f}%
- Patrimonio esperado al final (escenario central): {_fmt_m(_p50)}
- Objetivo de patrimonio final: {_fmt_m(_V_obj)}

INSTRUCCIONES:
1. Redacta 3 párrafos cortos explicando los resultados de forma clara y accesible.
2. El primer párrafo explica qué significa la probabilidad de éxito en términos simples.
3. El segundo párrafo habla del retiro anual y si es sostenible.
4. El tercer párrafo da una conclusión tranquilizadora o una recomendación simple si hay riesgo.
5. No uses palabras como "Monte Carlo", "percentil", "volatilidad", "Sharpe", "CDI", "RV".
6. Usa "usted" para dirigirte al cliente.
7. {_idioma_inst}
8. Devuelve SOLO el texto, sin títulos ni markdown."""

            with st.spinner("Generando explicación..."):
                try:
                    _resp = _cl.messages.create(
                        model="claude-sonnet-4-6",
                        max_tokens=800,
                        messages=[{"role": "user", "content": _prompt}]
                    )
                    _texto = _resp.content[0].text.strip()
                    st.session_state["_explicacion_cdi"] = _texto
                except Exception as _e:
                    st.error(f"Error: {_e}")

        if st.session_state.get("_explicacion_cdi"):
            st.text_area(
                "Texto generado — listo para copiar",
                value=st.session_state["_explicacion_cdi"],
                height=180,
                key="_display_exp_cdi"
            )
            st.caption("Copia este texto para usarlo en un email o informe.")


# ═════════════════════════════════════════════════════════════════════════════
# PESTAÑA 3 — MARKOWITZ
# ═════════════════════════════════════════════════════════════════════════════

with tab_mk:
    frontera  = st.session_state.get("frontera")
    cart_mk   = st.session_state.get("cart_mk")
    cart_tan  = st.session_state.get("cart_tan")
    cart_minv = st.session_state.get("cart_minvar")
    Sigma_g   = st.session_state.get("Sigma_global")
    met_o     = st.session_state.get("metricas_opt")
    params    = st.session_state.get("params", {})
    moneda    = st.session_state.get("moneda", "CLP")

    if frontera is None:
        st.markdown(f'<div class="info-box">{T_["msg_correr"]}</div>', unsafe_allow_html=True)
    else:
        subfondos_cdi = params.get("subfondos_cdi", [])
        subfondos_rv  = params.get("subfondos_rv",  [])
        n_cdi_int     = len(subfondos_cdi)
        nombres_all   = ([s["nombre"] for s in subfondos_cdi] +
                          [s["nombre"] for s in subfondos_rv])
        sig_all       = np.array([s["vol"] for s in subfondos_cdi] +
                                  [s["vol"] for s in subfondos_rv])
        mu_all        = np.array([s["retorno"] for s in subfondos_cdi] +
                                  [s["retorno"] for s in subfondos_rv])

        w_cdi_opt_  = st.session_state.get("w_cdi_opt", 0.546)
        w_rv_p_opt_ = st.session_state.get("w_rv_prop_opt",
                                             [1/max(len(subfondos_rv),1)]*len(subfondos_rv))
        pesos_c     = pesos_cdi(subfondos_cdi, w_cdi_opt_)
        w_rv_total  = 1.0 - w_cdi_opt_
        w_opt_full  = np.array(pesos_c + [w_rv_total*p for p in w_rv_p_opt_])
        ret_modelo  = float(w_opt_full @ mu_all)
        vol_modelo  = float(np.sqrt(w_opt_full @ Sigma_g @ w_opt_full))

        fig_mk = go.Figure()

        fig_mk.add_trace(go.Scatter(
            x=frontera["vol"], y=frontera["ret"], name=T_["frontera_ef"],
            line=dict(color=PLOT_COLORS["frontera"], width=2.5)
        ))

        fig_mk.add_trace(go.Scatter(
            x=sig_all, y=mu_all, mode="markers+text",
            name=T_["activos_ind"],
            marker=dict(color="#38bdf8", size=10, line=dict(color="#0a0f1e", width=1.5)),
            text=nombres_all, textposition="top right",
            textfont=dict(size=10, color="#94a3b8", family="IBM Plex Mono")
        ))

        # Usar ret_exp/vol_exp de met_o y met_mk (mismos valores que tabla)
        _met_o_ui  = st.session_state.get("metricas_opt", {})
        _met_mk_ui = st.session_state.get("metricas_mk", {})
        _vol_opt_plot = _met_o_ui.get("vol_exp") or vol_modelo
        _ret_opt_plot = _met_o_ui.get("ret_exp") or ret_modelo

        fig_mk.add_trace(go.Scatter(
            x=[_vol_opt_plot], y=[_ret_opt_plot], mode="markers",
            name=f"CDI+RV ({T_['col_optimo']})",
            marker=dict(color=PLOT_COLORS["markowitz"], size=14, symbol="star")
        ))

        if cart_mk:
            _vol_mk_plot = _met_mk_ui.get("vol_exp") or cart_mk["vol"]
            _ret_mk_plot = _met_mk_ui.get("ret_exp") or cart_mk["ret"]
            fig_mk.add_trace(go.Scatter(
                x=[_vol_mk_plot], y=[_ret_mk_plot], mode="markers",
                name=f"Markowitz ({T_['col_markowitz']})",
                marker=dict(color=PLOT_COLORS["optimo"], size=14, symbol="diamond")
            ))

        if cart_minv:
            fig_mk.add_trace(go.Scatter(
                x=[cart_minv["vol"]], y=[cart_minv["ret"]], mode="markers",
                name=T_["min_varianza"],
                marker=dict(color=PLOT_COLORS["minvar"], size=12, symbol="square")
            ))

        if cart_tan:
            fig_mk.add_trace(go.Scatter(
                x=[cart_tan["vol"]], y=[cart_tan["ret"]], mode="markers",
                name=T_["cart_tangente"],
                marker=dict(color=PLOT_COLORS["tangente"], size=12, symbol="triangle-up")
            ))
            rf       = params.get("rf", 0.03)
            vols_cml = np.linspace(0, max(sig_all)*1.3, 100)
            rets_cml = rf + (cart_tan["ret"] - rf) / cart_tan["vol"] * vols_cml
            fig_mk.add_trace(go.Scatter(x=vols_cml, y=rets_cml, name="CML",
                                         line=dict(color="#94a3b8", width=1.5, dash="dash")))

        fig_mk.add_vline(x=vol_modelo, line_dash="dot",
                          line_color=PLOT_COLORS["mk_riesgo"],
                          annotation_text=T_["riesgo_cdi"],
                          annotation_font_color=PLOT_COLORS["mk_riesgo"])

        fig_mk.update_layout(
            **layout_plot(T_["tit_frontera"], T_["lbl_volatilidad"], T_["lbl_retorno_esp"]),
            yaxis_range=[min(mu_all)*0.8, max(mu_all)*1.3],
            xaxis_range=[0, max(sig_all)*1.25],
        )
        st.plotly_chart(fig_mk, use_container_width=True)

        if cart_mk:
            _met_mk = st.session_state.get("metricas_mk", {})
            _ret_mk = _met_mk.get("ret_exp") or cart_mk["ret"]
            _vol_mk = _met_mk.get("vol_exp") or cart_mk["vol"]
            st.markdown(f"#### Pesos Markowitz (vol: {_vol_mk:.2%} | ret: {_ret_mk:.2%})")
            col_w1, col_w2 = st.columns(2)
            w_mk_list = cart_mk["w"]
            with col_w1:
                st.markdown(f"**{T_['pesos_cdi']}**")
                for i, s in enumerate(subfondos_cdi):
                    v = w_mk_list[i] if i < len(w_mk_list) else 0.0
                    st.write(f"{s['nombre']}: **{v:.2%}**")
            with col_w2:
                st.markdown(f"**{T_['pesos_rv']}**")
                for i, s in enumerate(subfondos_rv):
                    j = n_cdi_int + i
                    v = w_mk_list[j] if j < len(w_mk_list) else 0.0
                    st.write(f"{s['nombre']}: **{v:.2%}**")
                rv_tot = sum(w_mk_list[n_cdi_int:]) if len(w_mk_list) > n_cdi_int else 0.0
                st.write(f"RV total: **{rv_tot:.2%}**")

        if cart_tan:
            st.markdown("---")
            _rf_tan   = params.get("rf", 0.03)
            _sr_tan   = (cart_tan["ret"] - _rf_tan) / cart_tan["vol"] if cart_tan["vol"] > 0 else 0
            st.markdown(f"#### Pesos Cartera Tangente — máx. Sharpe  "
                        f"(vol: {cart_tan['vol']:.2%} | ret: {cart_tan['ret']:.2%} | SR: {_sr_tan:.2f})")
            col_t1, col_t2 = st.columns(2)
            w_tan_list = cart_tan["w"]
            with col_t1:
                st.markdown(f"**{T_['pesos_cdi']}**")
                for i, s in enumerate(subfondos_cdi):
                    v = w_tan_list[i] if i < len(w_tan_list) else 0.0
                    if v > 0.0001:
                        st.write(f"{s['nombre']}: **{v:.2%}**")
                    else:
                        st.write(f"{s['nombre']}: {v:.2%}")
            with col_t2:
                st.markdown(f"**{T_['pesos_rv']}**")
                for i, s in enumerate(subfondos_rv):
                    j = n_cdi_int + i
                    v = w_tan_list[j] if j < len(w_tan_list) else 0.0
                    if v > 0.0001:
                        st.write(f"{s['nombre']}: **{v:.2%}**")
                    else:
                        st.write(f"{s['nombre']}: {v:.2%}")
                rv_tot_tan = sum(w_tan_list[n_cdi_int:]) if len(w_tan_list) > n_cdi_int else 0.0
                st.write(f"RV total: **{rv_tot_tan:.2%}**")

        st.markdown("---")
        if cart_mk:
            if st.button("🔍 Ver detalle año a año (Markowitz)", key="btn_debug_mk"):
                try:
                    logger.debug("=== INICIANDO DEBUG MARKOWITZ ===")
                    with st.spinner("Calculando trayectoria..."):
                        log_mk = simular_markowitz_debug(
                            params, cart_mk["w"], semilla=42
                        )
                    logger.debug(f"=== DEBUG MK OK, filas: {len(log_mk)} ===")
                    st.session_state["log_debug_mk"] = log_mk
                except Exception as e:
                    import traceback
                    logger.debug("=== ERROR EN DEBUG MK ===")
                    logger.debug(traceback.format_exc())
                    st.error(f"Error: {e}")

        if st.session_state.get("log_debug_mk"):
            _mostrar_tabla_debug(
                st.session_state["log_debug_mk"],
                T_["col_markowitz"], moneda
            )




# ═════════════════════════════════════════════════════════════════════════════
# PESTAÑA 4 — COMPARATIVA
# ═════════════════════════════════════════════════════════════════════════════

with tab_comp:
    met_b  = st.session_state.get("metricas_base")
    met_o  = st.session_state.get("metricas_opt")
    met_m  = st.session_state.get("metricas_mk")
    def_b  = st.session_state.get("deficit_base")
    def_mk = st.session_state.get("deficit_mk")
    res_b  = st.session_state.get("resultado_base")
    fm_b   = st.session_state.get("flujo_max_base")
    fm_o   = st.session_state.get("flujo_max_opt")
    fm_m   = st.session_state.get("flujo_max_mk")
    res_o  = st.session_state.get("resultado_opt")
    res_m  = st.session_state.get("resultado_mk")
    params = st.session_state.get("params", {})
    moneda = st.session_state.get("moneda", "CLP")

    if met_b is None:
        st.markdown(f'<div class="info-box">{T_["msg_correr"]}</div>', unsafe_allow_html=True)
    else:
        T_v = params.get("T", 20)
        V0  = params.get("V0", 1)
        inf = params.get("inflacion", 0.035)
        t_eje      = np.arange(1, T_v+1)
        V_obj_line = np.array([V0*(1+inf)**t for t in t_eje])

        fig_comp = go.Figure()
        if res_b:
            fig_comp.add_trace(go.Scatter(x=t_eje, y=res_b["V_trayect"].mean(1),
                                           name=T_["col_base"],
                                           line=dict(color=PLOT_COLORS["base"], width=2)))
        if res_o:
            fig_comp.add_trace(go.Scatter(x=t_eje, y=res_o["V_trayect"].mean(1),
                                           name=T_["col_optimo"],
                                           line=dict(color=PLOT_COLORS["optimo"], width=2, dash="dash")))
        if res_m:
            fig_comp.add_trace(go.Scatter(x=t_eje, y=res_m["V_trayect"].mean(1),
                                           name=T_["col_markowitz"],
                                           line=dict(color=PLOT_COLORS["markowitz"], width=2, dash="dashdot")))
        fig_comp.add_trace(go.Scatter(x=t_eje, y=V_obj_line, name=T_["met_v_obj"],
                                       line=dict(color=PLOT_COLORS["objetivo"], width=1, dash="dot")))
        fig_comp.update_layout(**layout_plot(T_["tit_comparativa"], T_["lbl_anios_t"], T_["lbl_valor"]))
        st.plotly_chart(fig_comp, use_container_width=True)

        st.markdown(f"#### {T_['tit_comparativa']}")

        def fv(met, key, pct=False):
            if met is None: return "—"
            v = met.get(key)
            if v is None: return "—"
            if not pct and isinstance(v, float) and v < 0: return "Patrimonio agotado"
            if key in ("sharpe", "sortino"):
                return f"{v:.2f}"
            if key == "mean_ruina":
                return f"{v:.1f}"
            return fmt(v, moneda, pct=pct)

        metricas_tabla = [
            (T_["met_ret"],        "ret_exp",    True),
            (T_["met_vol"],        "vol_exp",    True),
            (T_["met_sharpe"],     "sharpe",     False),
            (T_["met_sortino"],    "sortino",    False),
            (T_["met_prob_obj"],   "prob_obj",   True),
            (T_["met_prob_ruina"], "prob_ruina", True),
            (T_["met_mean_ruina"], "mean_ruina", False),
            (T_["met_mean_final"], "mean_final", False),
            (T_["met_shortfall"],  "shortfall",  False),
            (T_["met_shortfall_c"],"sf_cond",    False),
            (T_["met_cvar"],       "CVaR",       False),
            (T_["met_p5"],         "p5",         False),
            (T_["met_p50"],        "p50",        False),
            (T_["met_p95"],        "p95",        False),
        ]

        rows = []
        for label, key, pct in metricas_tabla:
            rows.append({
                "Métrica":           label,
                T_["col_base"]:      fv(met_b, key, pct),
                T_["col_optimo"]:    fv(met_o, key, pct),
                T_["col_markowitz"]: fv(met_m, key, pct),
            })

        if def_b is not None and def_mk is not None:
            prob_db = float(np.mean(def_b > 0))
            prob_dm = float(np.mean(def_mk > 0))
            med_db  = float(np.mean(def_b))
            med_dm  = float(np.mean(def_mk))
            rows.append({
                "Métrica":           T_["met_deficit"],
                T_["col_base"]:      f"{prob_db:.2%}",
                T_["col_optimo"]:    "—",
                T_["col_markowitz"]: f"{prob_dm:.2%}",
            })
            rows.append({
                "Métrica":           T_["met_deficit_med"],
                T_["col_base"]:      f"{med_db:.2f}x",
                T_["col_optimo"]:    "—",
                T_["col_markowitz"]: f"{med_dm:.2f}x",
            })
            if prob_dm > 0:
                red = (1 - prob_db/prob_dm) * 100
                st.markdown(
                    f'<div class="info-box">💡 {T_["reduccion_def"]}: '
                    f'<strong>{red:.1f}%</strong></div>',
                    unsafe_allow_html=True
                )

        # fila flujo máximo
        def fmt_fm(val):
            if val is None: return "—"
            return f"{val:.2%}"

        umb_fm = params.get("umbral_flujo_max", 0.01)
        rows.append({
            "Métrica":           f"{T_['met_flujo_max']} ({umb_fm:.1%})",
            T_["col_base"]:      fmt_fm(fm_b),
            T_["col_optimo"]:    fmt_fm(fm_o),
            T_["col_markowitz"]: fmt_fm(fm_m),
        })

        df_tabla = pd.DataFrame(rows)
        st.dataframe(df_tabla, use_container_width=True, hide_index=True)

        st.markdown("---")

        resultados_export = {
            "metricas_base":  met_b, "metricas_opt":  met_o, "metricas_mk":  met_m,
            "resultado_base": res_b, "resultado_opt": res_o, "resultado_mk":  res_m,
            "deficit_base":   def_b, "deficit_mk":    def_mk,
            "w_markowitz":    st.session_state.get("w_markowitz", []),
            "flujo_max_base": st.session_state.get("flujo_max_base"),
            "flujo_max_opt":  st.session_state.get("flujo_max_opt"),
            "flujo_max_mk":   st.session_state.get("flujo_max_mk"),
        }

        col_xl, col_csv_zip, col_pdf_btn, col_nombre = st.columns([1, 1, 1, 2])

        with col_xl:
            xl_bytes = exportar_excel(resultados_export, params, T_, moneda)
            st.download_button(
                T_["btn_exportar_xl"], data=xl_bytes,
                file_name="resultados_cdi.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="dl_excel"
            )

        with col_csv_zip:
            # Usar siempre los resultados de la corrida actual (misma sesión)
            # para garantizar que CSV y tabla corresponden exactamente
            _retornos_exp = st.session_state.get("retornos_export", {})
            _run_id_ret   = st.session_state.get("_run_id_retornos", -1)
            _run_id_cur   = st.session_state.get("_run_count", 0)
            _res_csv = dict(resultados_export)
            if _run_id_ret == _run_id_cur:
                _res_csv.update(_retornos_exp)
            _zip_data = exportar_simulaciones_csv(_res_csv, params)
            if _zip_data:
                st.download_button(
                    T_.get("btn_csv_sim", "⬇ Simulaciones CSV"),
                    data=_zip_data,
                    file_name="simulaciones_cdi.zip",
                    mime="application/zip",
                    key="dl_csv_zip"
                )
            else:
                st.button(T_.get("btn_csv_sim", "⬇ Simulaciones CSV"),
                          disabled=True, key="dl_csv_zip_dis")

        with col_nombre:
            cliente_pdf = st.text_input(
                "Nombre del cliente (para el PDF)",
                value=st.session_state.get("_cliente_pdf", ""),
                placeholder="Ej: Fundación Ejemplo",
                key="_cliente_pdf",
                label_visibility="visible"
            )

        with col_pdf_btn:
            try:
                _nombre_archivo = (
                    f"planificacion_{cliente_pdf.strip().replace(' ','_').lower()}.pdf"
                    if cliente_pdf.strip() else "planificacion_cdi.pdf"
                )
                _frontera_data = {
                    "frontera":  st.session_state.get("frontera"),
                    "cart_mk":   st.session_state.get("cart_mk"),
                    "cart_tan":  st.session_state.get("cart_tan"),
                    "cart_minv": st.session_state.get("cart_minvar"),
                }
                pdf_bytes = exportar_pdf(
                    resultados_export, params, T_, moneda,
                    st.session_state.get("figuras", {}),
                    cliente=cliente_pdf.strip(),
                    frontera_data=_frontera_data
                )
                if pdf_bytes:
                    st.download_button(
                        T_["btn_exportar_pdf"], data=pdf_bytes,
                        file_name=_nombre_archivo,
                        mime="application/pdf", key="dl_pdf"
                    )
                else:
                    st.error("No se pudo generar el PDF. Verifica que `playwright` esté instalado.")
            except Exception as _e:
                import traceback
                st.error(f"Error al generar PDF: {_e}")
                logger.debug(traceback.format_exc())