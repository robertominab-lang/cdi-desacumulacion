### exportar.py — Exportación Excel y PDF

import io
import logging
import datetime
import numpy as np
import pandas as pd

logger = logging.getLogger("cdi.exportar")


# ─────────────────────────────────────────────────────────────────────────────
# EXCEL  (sin cambios)
# ─────────────────────────────────────────────────────────────────────────────

def exportar_excel(resultados, params, textos, moneda):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        met_b = resultados.get("metricas_base")
        met_o = resultados.get("metricas_opt")
        met_m = resultados.get("metricas_mk")

        def fmt_val(v):
            if v is None: return "—"
            if isinstance(v, float):
                return f"{v:.4f}" if abs(v) < 10 else f"{v:,.0f}"
            return str(v)

        metricas_lista = [
            ("Retorno esperado",   "ret_exp"),
            ("Volatilidad",        "vol_exp"),
            ("Prob. cumplir obj.", "prob_obj"),
            ("Prob. ruina",        "prob_ruina"),
            ("Valor medio final",  "mean_final"),
            ("Objetivo final",     "V_obj"),
            ("Shortfall promedio", "shortfall"),
            ("Shortfall cond.",    "sf_cond"),
            ("CVaR (peor 5%)",     "CVaR"),
            ("Percentil 5",        "p5"),
            ("Percentil 50",       "p50"),
            ("Percentil 95",       "p95"),
        ]
        rows = []
        for label, key in metricas_lista:
            rows.append({
                "Métrica":   label,
                "Base":      fmt_val(met_b.get(key) if met_b else None),
                "Óptimo":    fmt_val(met_o.get(key) if met_o else None),
                "Markowitz": fmt_val(met_m.get(key) if met_m else None),
            })
        def_b = resultados.get("deficit_base")
        def_m = resultados.get("deficit_mk")
        if def_b is not None and def_m is not None:
            rows.append({"Métrica": "Prob. déficit CDI",
                         "Base": f"{np.mean(def_b > 0):.4f}", "Óptimo": "—",
                         "Markowitz": f"{np.mean(def_m > 0):.4f}"})
            rows.append({"Métrica": "Déficit medio CDI",
                         "Base": f"{np.mean(def_b):.2f}", "Óptimo": "—",
                         "Markowitz": f"{np.mean(def_m):.2f}"})
        pd.DataFrame(rows).to_excel(writer, sheet_name="Resumen", index=False)

        subfondos_cdi = params.get("subfondos_cdi", [])
        subfondos_rv  = params.get("subfondos_rv",  [])
        rows_pesos    = []
        def get_pesos_fila(met, label):
            if met is None: return {}
            w_cdi  = met.get("w_cdi", 0)
            w_rv   = met.get("w_rv",  0)
            w_rv_p = met.get("w_rv_prop", [1/max(len(subfondos_rv),1)]*len(subfondos_rv))
            suma_p = sum(s["proporcion"] for s in subfondos_cdi)
            pesos_c = [w_cdi * s["proporcion"] / suma_p for s in subfondos_cdi]
            pesos_r = [w_rv * p for p in w_rv_p]
            fila = {"Cartera": label}
            for i, s in enumerate(subfondos_cdi): fila[s["nombre"]] = f"{pesos_c[i]:.4f}"
            for i, s in enumerate(subfondos_rv):  fila[s["nombre"]] = f"{pesos_r[i]:.4f}" if i < len(pesos_r) else "—"
            fila["w_cdi total"] = f"{w_cdi:.4f}"
            fila["w_rv total"]  = f"{w_rv:.4f}"
            return fila
        rows_pesos.append(get_pesos_fila(met_b, "Base"))
        rows_pesos.append(get_pesos_fila(met_o, "Óptimo"))
        if met_m:
            fila_mk = {"Cartera": "Markowitz"}
            w_mk = resultados.get("w_markowitz", [])
            n_cdi = len(subfondos_cdi)
            for i, s in enumerate(subfondos_cdi): fila_mk[s["nombre"]] = f"{w_mk[i]:.4f}" if i < len(w_mk) else "—"
            for i, s in enumerate(subfondos_rv):
                j = n_cdi + i
                fila_mk[s["nombre"]] = f"{w_mk[j]:.4f}" if j < len(w_mk) else "—"
            rows_pesos.append(fila_mk)
        pd.DataFrame(rows_pesos).to_excel(writer, sheet_name="Pesos", index=False)

        rows_params = [
            {"Parámetro": "V0",         "Valor": params.get("V0")},
            {"Parámetro": "T",          "Valor": params.get("T")},
            {"Parámetro": "N",          "Valor": params.get("N")},
            {"Parámetro": "Inflación",  "Valor": params.get("inflacion")},
            {"Parámetro": "Flujo %",    "Valor": params.get("flujo_pct")},
            {"Parámetro": "Moneda",     "Valor": moneda},
            {"Parámetro": "Semilla MC", "Valor": params.get("semilla_usada", "—")},
        ]
        for s in subfondos_cdi:
            rows_params += [{"Parámetro": f"CDI {s['nombre']} retorno", "Valor": s["retorno"]},
                            {"Parámetro": f"CDI {s['nombre']} vol",     "Valor": s["vol"]}]
        for s in subfondos_rv:
            rows_params += [{"Parámetro": f"RV {s['nombre']} retorno", "Valor": s["retorno"]},
                            {"Parámetro": f"RV {s['nombre']} vol",     "Valor": s["vol"]}]
        pd.DataFrame(rows_params).to_excel(writer, sheet_name="Parámetros", index=False)

        T = params.get("T", 20)
        df_tray = pd.DataFrame({"Año": range(1, T+1)})
        res_b = resultados.get("resultado_base")
        res_o = resultados.get("resultado_opt")
        res_m_r = resultados.get("resultado_mk")
        if res_b:   df_tray["Base"]      = res_b["V_trayect"].mean(axis=1)
        if res_o:   df_tray["Óptimo"]    = res_o["V_trayect"].mean(axis=1)
        if res_m_r: df_tray["Markowitz"] = res_m_r["V_trayect"].mean(axis=1)
        V0_xl  = params.get("V0", 1)
        inf_xl = params.get("inflacion", 0.035)
        df_tray["Objetivo"] = [V0_xl * (1+inf_xl)**t for t in range(1, T+1)]
        df_tray.to_excel(writer, sheet_name="Trayectoria", index=False)
    buf.seek(0)
    return buf.read()


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

_SYM = {"EUR":"€","USD":"USD ","CLP":"$","UF":"UF ","GBP":"£",
        "MXN":"MX$","COP":"COP ","PEN":"S/ "}

def _money(v, moneda):
    if v is None: return "—"
    if isinstance(v, (int, float)) and v < 0: return "Patrimonio agotado"
    s  = _SYM.get(moneda, "")
    av = abs(v)
    if av >= 1e9: return f"{s}{v/1e9:.2f}B"
    if av >= 1e6: return f"{s}{v/1e6:.1f}M"
    return f"{s}{v:,.0f}"

def _pct(v, dec=2):
    if v is None: return "—"
    return f"{v:.{dec}%}"

def _dec2(v):
    if v is None: return "—"
    return f"{v:.2f}"

def _fmt_metric(v, kind, moneda):
    if v is None: return "—"
    if kind == "pct":   return _pct(v)
    if kind == "money": return _money(v, moneda)
    if kind == "dec":   return _dec2(v)
    if kind == "mult":  return f"{v:.2f}×"
    return str(v)

def _best_worst(vals, lower_better=False):
    nums = [(i, v) for i, v in enumerate(vals) if isinstance(v, (int, float))]
    if len(nums) < 2: return -1, -1
    best  = (min if lower_better else max)(nums, key=lambda x: x[1])[0]
    worst = (max if lower_better else min)(nums, key=lambda x: x[1])[0]
    return best, worst

def _donut_svg(w_cdi, w_rv, w_rec):
    """SVG donut matching exactly the mockup using stroke-dasharray technique."""
    r   = 32
    cx  = cy = 45
    circ = 2 * 3.14159265 * r  # ~201.06

    total = w_cdi + w_rv + w_rec
    if total <= 0: total = 1

    d_cdi = circ * w_cdi / total
    d_rv  = circ * w_rv  / total
    d_rec = circ * w_rec / total
    gap   = circ - d_cdi  # remaining for first circle's gap

    offset_rv  = -d_cdi
    offset_rec = -d_cdi - d_rv

    cdi_pct = f"{w_cdi:.0%}"

    # background circle
    bg = f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#e6f1fb" stroke-width="12"/>'
    # CDI arc
    c1 = (f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#185fa5" stroke-width="12" '
          f'stroke-dasharray="{d_cdi:.1f} {circ-d_cdi:.1f}" stroke-dashoffset="0" '
          f'transform="rotate(-90 {cx} {cy})"/>')
    # RV arc
    c2 = (f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#3b6d11" stroke-width="12" '
          f'stroke-dasharray="{d_rv:.1f} {circ-d_rv:.1f}" stroke-dashoffset="{offset_rv:.1f}" '
          f'transform="rotate(-90 {cx} {cy})"/>')
    # Rec arc
    c3 = ""
    if w_rec > 0.005:
        c3 = (f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#854f0b" stroke-width="12" '
              f'stroke-dasharray="{d_rec:.1f} {circ-d_rec:.1f}" stroke-dashoffset="{offset_rec:.1f}" '
              f'transform="rotate(-90 {cx} {cy})"/>')

    labels = (f'<text x="{cx}" y="{cy-2}" text-anchor="middle" font-size="11" '
              f'font-weight="500" fill="#185fa5" font-family="monospace">{cdi_pct}</text>'
              f'<text x="{cx}" y="{cy+8}" text-anchor="middle" font-size="7" '
              f'fill="#888" font-family="monospace">CDI</text>')

    return (f'<svg width="90" height="90" viewBox="0 0 90 90">'
            f'{bg}{c1}{c2}{c3}{labels}</svg>')



def _frontera_svg(frontera, cart_mk, cart_tan, cart_minv,
                  met_o, met_mk, moneda):
    """
    SVG de la frontera eficiente para la página 3 del PDF.
    Muestra: curva frontera, punto óptimo CDI, punto Markowitz, punto tangente.
    """
    if frontera is None:
        return ""

    W, H    = 660, 170
    pad_l   = 52
    pad_b   = 22
    pad_t   = 12
    cw      = W - pad_l - 6
    ch      = H - pad_b - pad_t

    vols_f = frontera["vol"]
    rets_f = frontera["ret"]

    # rango de ejes con margen
    x_min = 0.0
    x_max = max(vols_f.max() * 1.25, 0.10)
    y_min = min(rets_f.min() * 0.90, 0.01)
    y_max = rets_f.max() * 1.15

    def px(v):
        return pad_l + (v - x_min) / (x_max - x_min) * cw

    def py(r):
        ratio = (r - y_min) / (y_max - y_min) if y_max > y_min else 0
        return H - pad_b - ratio * ch

    # Grid horizontal
    grids = ""
    for frac in [0.25, 0.5, 0.75]:
        gv  = y_min + frac * (y_max - y_min)
        gy  = py(gv)
        grids += (f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{W-4}" y2="{gy:.1f}" '
                  f'stroke="#1e2d47" stroke-width="0.5" stroke-dasharray="3,3"/>')
        grids += (f'<text x="{pad_l-3}" y="{gy+3:.1f}" font-size="7.5" fill="#475569" '
                  f'text-anchor="end" font-family="monospace">{gv:.1%}</text>')

    # Eje x ticks
    xticks = ""
    for frac in [0, 0.25, 0.5, 0.75, 1.0]:
        gv  = x_min + frac * (x_max - x_min)
        gx  = px(gv)
        xticks += (f'<text x="{gx:.1f}" y="{H-4}" font-size="7.5" fill="#475569" '
                   f'text-anchor="middle" font-family="monospace">{gv:.2%}</text>')

    # Ejes
    axes = (f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H-pad_b}" '
            f'stroke="#1e2d47" stroke-width="0.8"/>'
            f'<line x1="{pad_l}" y1="{H-pad_b}" x2="{W-4}" y2="{H-pad_b}" '
            f'stroke="#1e2d47" stroke-width="0.8"/>')

    # Curva de la frontera
    pts = " ".join(f"{px(v):.1f},{py(r):.1f}"
                   for v, r in zip(vols_f, rets_f))
    curva = f'<polyline points="{pts}" fill="none" stroke="#7f77dd" stroke-width="2.0"/>'

    # Puntos especiales
    puntos = ""

    # Punto óptimo CDI (estrella naranja)
    if met_o:
        vo = met_o.get("vol_exp", 0)
        ro = met_o.get("ret_exp", 0)
        if vo and ro:
            xo, yo = px(vo), py(ro)
            puntos += (f'<polygon points="{xo},{yo-6} {xo+3.5},{yo+2} {xo-5},{yo-2} '
                       f'{xo+5},{yo-2} {xo-3.5},{yo+2}" '
                       f'fill="#f97316" stroke="#0a0f1e" stroke-width="0.8"/>')
            puntos += (f'<text x="{xo+7}" y="{yo+3}" font-size="7.5" fill="#f97316" '
                       f'font-family="monospace">Óptimo CDI</text>')

    # Punto Markowitz (diamante verde)
    if met_mk and cart_mk:
        vm = met_mk.get("vol_exp") or cart_mk.get("vol", 0)
        rm = met_mk.get("ret_exp") or cart_mk.get("ret", 0)
        if vm and rm:
            xm, ym = px(vm), py(rm)
            puntos += (f'<polygon points="{xm},{ym-6} {xm+5},{ym} {xm},{ym+6} {xm-5},{ym}" '
                       f'fill="#34d399" stroke="#0a0f1e" stroke-width="0.8"/>')
            puntos += (f'<text x="{xm+7}" y="{ym+3}" font-size="7.5" fill="#34d399" '
                       f'font-family="monospace">Markowitz</text>')

    # Punto tangente (triángulo púrpura)
    if cart_tan:
        vt = cart_tan.get("vol", 0)
        rt = cart_tan.get("ret", 0)
        if vt and rt:
            xt, yt = px(vt), py(rt)
            puntos += (f'<polygon points="{xt},{yt-6} {xt+5},{yt+5} {xt-5},{yt+5}" '
                       f'fill="#a78bfa" stroke="#0a0f1e" stroke-width="0.8"/>')
            puntos += (f'<text x="{xt+7}" y="{yt+3}" font-size="7.5" fill="#a78bfa" '
                       f'font-family="monospace">Tangente (SR máx)</text>')

    # Mínima varianza (cuadrado rosa)
    if cart_minv:
        vv = cart_minv.get("vol", 0)
        rv = cart_minv.get("ret", 0)
        if vv and rv:
            xv, yv = px(vv), py(rv)
            puntos += (f'<rect x="{xv-4}" y="{yv-4}" width="8" height="8" '
                       f'fill="#f472b6" stroke="#0a0f1e" stroke-width="0.8"/>')

    # Labels ejes
    xlabel = (f'<text x="{pad_l + cw/2:.1f}" y="{H}" font-size="8" fill="#475569" '
              f'text-anchor="middle" font-family="monospace">Volatilidad anual</text>')
    ylabel = (f'<text x="8" y="{pad_t + ch/2:.1f}" font-size="8" fill="#475569" '
              f'text-anchor="middle" font-family="monospace" '
              f'transform="rotate(-90 8 {pad_t + ch/2:.1f})">Retorno esperado</text>')

    return (f'<svg viewBox="0 0 {W} {H}" preserveAspectRatio="none">'
            + grids + axes + xticks + curva + puntos + xlabel + ylabel
            + "</svg>")


def _chart_svg(traj_b, traj_o, traj_m, obj_arr, T_v, V0, moneda):
    """SVG line chart — Y arranca cerca de V0 para mostrar evolución real."""
    W, H    = 660, 155
    pad_l   = 48
    pad_b   = 18
    pad_t   = 10
    chart_w = W - pad_l - 4
    chart_h = H - pad_b - pad_t

    all_v = []
    for tr in [traj_b, traj_o, traj_m, obj_arr]:
        if tr is not None: all_v.extend(tr)
    v_max = max(all_v) * 1.04 if all_v else V0 * 3
    # Y-min: 90% de V0 para que las líneas ocupen bien el espacio
    v_min = V0 * 0.90

    def px(t):
        return pad_l + (t / T_v) * chart_w

    def py(v):
        ratio = (v - v_min) / (v_max - v_min) if v_max > v_min else 0
        return H - pad_b - ratio * chart_h

    def polyline(traj, color, sw=1.5, dash=""):
        if traj is None: return ""
        pts = " ".join(f"{px(t+1):.1f},{py(v):.1f}" for t, v in enumerate(traj))
        d = f' stroke-dasharray="{dash}"' if dash else ""
        return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{sw}"{d}/>'

    # grid
    grids = []
    for frac, lbl in [(0.25, None), (0.5, None), (0.75, None)]:
        gv = v_min + frac * (v_max - v_min)
        gy = py(gv)
        grids.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{W}" y2="{gy:.1f}" '
                     f'stroke="#1e2d47" stroke-width="0.6" stroke-dasharray="4,4" opacity="1.0"/>')
        lbl_txt = _money(gv, moneda)
        grids.append(f'<text x="{pad_l-3}" y="{gy+3:.1f}" font-size="8" fill="#475569" '
                     f'text-anchor="end" font-family="monospace">{lbl_txt}</text>')

    # axes
    axes = (f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H-pad_b}" '
            f'stroke="#1e2d47" stroke-width="0.6" opacity="1.0"/>'
            f'<line x1="{pad_l}" y1="{H-pad_b}" x2="{W}" y2="{H-pad_b}" '
            f'stroke="#1e2d47" stroke-width="0.6" opacity="1.0"/>')

    # x labels
    x_lbls = (f'<text x="{px(0)+4:.1f}" y="{H}" font-size="9" fill="#475569" font-family="monospace">Año 0</text>'
              f'<text x="{px(T_v//2):.1f}" y="{H}" font-size="9" fill="#475569" text-anchor="middle" font-family="monospace">{T_v//2}</text>'
              f'<text x="{px(T_v):.1f}" y="{H}" font-size="9" fill="#475569" text-anchor="end" font-family="monospace">{T_v}</text>')

    lines = (
        polyline(obj_arr, "#475569", 1.2, "4,3") +
        polyline(traj_b,  "#38bdf8", 2.0) +
        polyline(traj_m,  "#f87171", 2.0, "2,3") +
        polyline(traj_o,  "#34d399", 2.0, "5,2")
    )

    return (f'<svg viewBox="0 0 {W} {H}" preserveAspectRatio="none">'
            + "".join(grids) + axes + x_lbls + lines + "</svg>")


# ─────────────────────────────────────────────────────────────────────────────
# HTML BUILDERS
# ─────────────────────────────────────────────────────────────────────────────

_BASE_CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: Arial, sans-serif; background: #0a0f1e; color: #e2e8f0; }

/* ── SHARED ── */
.pdf-footer { padding: 11px 30px; border-top: 0.5px solid #1e2d47;
              display: flex; justify-content: space-between; align-items: center;
              background: #0a0f1e; }
.pdf-footer span { font-size: 9px; font-family: 'Courier New', monospace;
                   color: #475569; }
.pg-badge { background: #0f1e36; color: #38bdf8; padding: 3px 10px;
            border-radius: 3px; font-size: 9px; font-family: 'Courier New', monospace; }
.section-label { font-size: 9px; font-family: 'Courier New', monospace; color: #38bdf8;
                 letter-spacing: 2px; text-transform: uppercase; padding-bottom: 8px;
                 border-bottom: 0.5px solid #1e2d47; margin-bottom: 14px; }
.divider { height: 0.5px; background: #1e2d47; margin: 16px 0; }

/* ══ PÁGINA 1 — PORTADA ══ */
.cover { background: #0a1628; min-height: 680px; display: flex; flex-direction: column;
         page-break-after: always; }
.cover-accent-bar { height: 3px;
  background: linear-gradient(90deg, #1d4ed8 0%, #38bdf8 60%, transparent 100%); }
.cover-top { flex: 1; padding: 36px 36px 28px;
             display: flex; flex-direction: column; justify-content: space-between; }
.cover-eyebrow { font-size: 8px; font-family: 'Courier New', monospace; color: #38bdf8;
                 letter-spacing: 3px; text-transform: uppercase; margin-bottom: 32px; }
.cover-title-block { flex: 1; display: flex; flex-direction: column; justify-content: center; }
.cover-title { font-size: 32px; font-weight: 700; color: #f8fafc; line-height: 1.15;
               letter-spacing: -0.5px; max-width: 500px; }
.cover-subtitle { font-size: 11px; font-family: 'Courier New', monospace; color: #38bdf8;
                  letter-spacing: 2.5px; text-transform: uppercase; margin-top: 14px; }
.cover-client-block { margin-top: 32px; padding-top: 20px;
                      border-top: 0.5px solid rgba(56,189,248,0.25);
                      display: flex; justify-content: space-between; align-items: flex-end; }
.cover-client-label { font-size: 8px; font-family: 'Courier New', monospace;
                      color: rgba(255,255,255,0.3); letter-spacing: 1.5px;
                      text-transform: uppercase; margin-bottom: 4px; }
.cover-client-name { font-size: 20px; font-weight: 600; color: #f8fafc; }
.cover-params { display: flex; gap: 24px; }
.cover-param { text-align: right; }
.cover-param-label { font-size: 7px; font-family: 'Courier New', monospace;
                     color: rgba(255,255,255,0.3); text-transform: uppercase;
                     letter-spacing: 1px; margin-bottom: 3px; }
.cover-param-value { font-size: 11px; font-family: 'Courier New', monospace;
                     color: rgba(255,255,255,0.7); }
.cover-stripe { height: 62px; background: #0f1e36; padding: 0 40px;
                display: flex; align-items: center; justify-content: space-between; }
.cover-stripe-item { display: flex; flex-direction: column; gap: 2px; }
.cover-stripe-l { font-size: 7px; font-family: 'Courier New', monospace;
                  color: rgba(255,255,255,0.3); letter-spacing: 1px; text-transform: uppercase; }
.cover-stripe-v { font-size: 13px; font-family: 'Courier New', monospace; color: #e2e8f0; }
.cover-stripe-v.cyan { color: #38bdf8; }
.cover-stripe-sep { width: 0.5px; height: 24px; background: rgba(255,255,255,0.1); }

/* ══ PÁGINA 2 — CARTERA ══ */
.p2 { padding: 22px 30px 16px; page-break-after: always; background: #0a0f1e; }
.p2-header { background: #0f1e36; margin: -20px -26px 18px -26px; padding: 14px 26px 12px; }
.p2-header-title { font-size: 12px; font-weight: 700; color: #f8fafc; }
.p2-header-sub   { font-size: 7px; font-family: 'Courier New', monospace; color: #38bdf8;
                   letter-spacing: 2px; text-transform: uppercase; margin-top: 3px; }
.p2-header-client { font-size: 8px; font-family: 'Courier New', monospace;
                    color: rgba(255,255,255,0.4); float: right; margin-top: -24px; }

.alloc-row { display: flex; gap: 12px; margin-bottom: 16px; }
.alloc-donut { flex: 0 0 96px; }
.alloc-legend { flex: 1; display: flex; flex-direction: column; justify-content: center; gap: 7px; }
.legend-item { display: flex; align-items: center; gap: 7px; }
.legend-dot { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }
.legend-name { font-size: 11px; color: #e2e8f0; font-weight: 500; flex: 1; }
.legend-bar-wrap { flex: 1; background: #1e2d47; border-radius: 2px; height: 4px; overflow: hidden; }
.legend-bar { height: 100%; border-radius: 2px; }
.legend-pct { font-size: 11px; font-family: 'Courier New', monospace; color: #94a3b8;
              min-width: 34px; text-align: right; }

.swim { display: flex; flex-direction: column; gap: 4px; margin-bottom: 3px; }
.swim-row { display: flex; height: 24px; }
.swim-track { flex: 1; background: #111827; border-radius: 3px;
              position: relative; overflow: hidden; }
.swim-bar { height: 100%; border-radius: 2px; display: flex; align-items: center;
            justify-content: center; position: absolute; top: 0; }
.swim-bar-text { font-size: 9px; font-family: 'Courier New', monospace;
                 color: rgba(255,255,255,0.92); padding: 0 6px;
                 white-space: nowrap; overflow: hidden; }
.swim-axis { display: flex; margin-top: 4px; margin-bottom: 10px; }
.swim-tick { flex: 1; text-align: center; font-size: 8px;
             font-family: 'Courier New', monospace; color: #475569; }

.wf { display: flex; flex-direction: column; }
.wf-hrow { display: flex; background: #111827; border-bottom: 0.5px solid #1e2d47; }
.wf-year { width: 36px; flex-shrink: 0; display: flex; align-items: center;
           justify-content: center; font-size: 9px; font-family: 'Courier New', monospace;
           color: #475569; background: #111827;
           border-right: 0.5px solid #1e2d47; }
.wf-row { display: flex; border-bottom: 0.5px solid #1e2d47; }
.wf-row:last-child { border-bottom: none; }
.wf-fund { flex: 1; padding: 5px 10px; display: flex; align-items: center; gap: 8px; }
.wf-dot { width: 6px; height: 6px; border-radius: 50%; flex-shrink: 0; }
.wf-fname { font-size: 10px; font-weight: 600; color: #e2e8f0; flex: 1; }
.wf-badge { font-size: 7px; padding: 1px 4px; border-radius: 2px; flex-shrink: 0; }
.wf-bar-wrap { width: 90px; height: 8px; background: #1e2d47;
               border-radius: 2px; overflow: hidden; flex-shrink: 0; }
.wf-bar-fill { height: 100%; border-radius: 2px; }
.wf-pct { width: 34px; text-align: right; font-size: 9px;
          font-family: 'Courier New', monospace; color: #94a3b8; flex-shrink: 0; }
.wf-ret { width: 42px; text-align: right; font-size: 9px;
          font-family: 'Courier New', monospace; flex-shrink: 0; }
.wf-vol { width: 40px; text-align: right; font-size: 9px;
          font-family: 'Courier New', monospace; color: #475569; flex-shrink: 0; }
.wf-hcell { font-size: 8px; font-family: 'Courier New', monospace; color: #475569;
            text-transform: uppercase; letter-spacing: 0.7px; padding: 4px 0; }

.rv-card { border: 0.5px solid #1e2d47; border-radius: 6px; overflow: hidden; background: #0d1424; }
.rv-header { padding: 8px 12px; display: flex; align-items: center; gap: 8px;
             border-bottom: 0.5px solid #1e2d47; background: #111827; }
.rv-metrics { display: grid; grid-template-columns: repeat(4, 1fr); background: #0d1424; }
.rv-metric { padding: 8px 10px; border-right: 0.5px solid #1e2d47; }
.rv-metric:last-child { border-right: none; }
.rv-ml { font-size: 8px; font-family: 'Courier New', monospace; color: #475569;
         text-transform: uppercase; letter-spacing: 0.7px; margin-bottom: 3px; }
.rv-mv { font-size: 12px; font-weight: 500; font-family: 'Courier New', monospace;
         color: #e2e8f0; }

/* ══ PÁGINA 3 — COMPARATIVA ══ */
.p3 { padding: 22px 30px 16px; background: #0a0f1e; }
.p3-header { background: #0f1e36; margin: -20px -26px 18px -26px; padding: 14px 26px 12px; }

.chart-area { height: 160px; background: #0d1424; border-radius: 6px; border: 0.5px solid #1e2d47;
              overflow: hidden; margin-bottom: 10px; }
.chart-area svg { width: 100%; height: 100%; }
.chart-legend { display: flex; gap: 16px; margin-bottom: 12px; }
.cl-item { display: flex; align-items: center; gap: 5px; font-size: 10px;
           font-family: 'Courier New', monospace; color: #94a3b8; }
.cl-line { width: 16px; height: 2px; border-radius: 1px; flex-shrink: 0; }

.comp-table { width: 100%; border-collapse: collapse; }
.comp-table th { font-size: 8px; font-family: 'Courier New', monospace; color: #475569;
                 text-transform: uppercase; letter-spacing: 0.8px; padding: 5px 8px;
                 background: #111827; border-bottom: 0.5px solid #1e2d47; text-align: right; }
.comp-table th:first-child { text-align: left; }
.comp-table td { font-size: 9px; font-family: 'Courier New', monospace; padding: 5px 8px;
                 border-bottom: 0.5px solid #1e2d47; text-align: right; color: #94a3b8; }
.comp-table td:first-child { text-align: left; color: #cbd5e1; font-size: 9px;
                              font-family: Arial, sans-serif; }
.comp-table tr:last-child td { border-bottom: none; }
.comp-table tr:nth-child(even) td { background: #0d1424; }
.comp-table td.best  { color: #34d399; font-weight: 600; }
.comp-table td.worst { color: #f87171; }
.comp-table tr.group-header td { background: #111827; font-size: 8px;
                                  font-family: 'Courier New', monospace; color: #38bdf8;
                                  text-transform: uppercase; letter-spacing: 1px;
                                  padding: 4px 8px; border-bottom: 0.5px solid #1e2d47; }
.comp-table tr.group-header td:first-child { text-align: left; }
"""


def _page_header_html(title_tag, subtitle, cliente):
    client_html = f'<span style="float:right;font-size:9px;font-family:Courier New,monospace;color:rgba(255,255,255,0.35);">{cliente}</span>' if cliente else ""
    return f"""
<div style="background:#0f1e36;margin:-22px -30px 18px -30px;padding:16px 30px 13px;border-bottom:2px solid #0a0f1e;position:relative;">
  <div style="position:absolute;top:0;left:0;width:38%;height:3px;background:#38bdf8;"></div>
  {client_html}
  <div style="font-size:12px;font-weight:700;color:#f8fafc;margin-top:4px;">{title_tag}</div>
  <div style="font-size:8px;font-family:'Courier New',monospace;color:#38bdf8;
              letter-spacing:2.5px;text-transform:uppercase;margin-top:4px;">{subtitle}</div>
</div>"""


def _footer_html(cliente, pg, total):
    client_str = f"{cliente} · Confidencial" if cliente else "Confidencial"
    return f"""
<div class="pdf-footer">
  <span>Planificación Patrimonial — Endowment + CDI</span>
  <span>{client_str}</span>
  <div class="pg-badge">{pg} / {total}</div>
</div>"""


# ── PÁGINA 1 ──────────────────────────────────────────────────────────────────

def _html_cover(params, moneda, cliente):
    V0       = params.get("V0", 0)
    T_val    = params.get("T", 20)
    inf      = params.get("inflacion", 0.02)
    flujo    = params.get("flujo_pct", 0.06)
    n_sim    = params.get("N", 100_000)
    n_cdi    = len(params.get("subfondos_cdi", []))
    semilla_pdf = params.get("semilla_usada", "—")
    fecha    = datetime.date.today().strftime("%b %Y").upper()

    client_html = ""
    if cliente:
        client_html = f"""
        <div class="cover-client-block">
          <div>
            <div class="cover-client-label">Preparado para</div>
            <div class="cover-client-name">{cliente}</div>
          </div>
          <div class="cover-params">
            <div class="cover-param">
              <div class="cover-param-label">Patrimonio inicial</div>
              <div class="cover-param-value">{_money(V0, moneda)}</div>
            </div>
            <div class="cover-param">
              <div class="cover-param-label">Horizonte</div>
              <div class="cover-param-value">{T_val} años</div>
            </div>
            <div class="cover-param">
              <div class="cover-param-label">Fecha</div>
              <div class="cover-param-value">{fecha}</div>
            </div>
          </div>
        </div>"""
    else:
        client_html = f"""
        <div class="cover-client-block">
          <div></div>
          <div class="cover-params">
            <div class="cover-param">
              <div class="cover-param-label">Patrimonio inicial</div>
              <div class="cover-param-value">{_money(V0, moneda)}</div>
            </div>
            <div class="cover-param">
              <div class="cover-param-label">Horizonte</div>
              <div class="cover-param-value">{T_val} años</div>
            </div>
            <div class="cover-param">
              <div class="cover-param-label">Fecha</div>
              <div class="cover-param-value">{fecha}</div>
            </div>
          </div>
        </div>"""

    return f"""
<div class="cover">
  <div class="cover-accent-bar"></div>
  <div class="cover-top">
    <div class="cover-eyebrow">Informe de Planificación Patrimonial</div>
    <div class="cover-title-block">
      <div class="cover-title">Planificación Patrimonial<br>Endowment + CDI</div>
      <div class="cover-subtitle">Simulación y optimización de portafolios</div>
    </div>
    {client_html}
  </div>
  <div class="cover-stripe">
    <div class="cover-stripe-item">
      <div class="cover-stripe-l">Simulaciones</div>
      <div class="cover-stripe-v cyan">{n_sim:,}</div>
    </div>
    <div class="cover-stripe-sep"></div>
    <div class="cover-stripe-item">
      <div class="cover-stripe-l">Inflación anual</div>
      <div class="cover-stripe-v">{_pct(inf)}</div>
    </div>
    <div class="cover-stripe-sep"></div>
    <div class="cover-stripe-item">
      <div class="cover-stripe-l">Flujo anual</div>
      <div class="cover-stripe-v">{_pct(flujo)}</div>
    </div>
    <div class="cover-stripe-sep"></div>
    <div class="cover-stripe-item">
      <div class="cover-stripe-l">Moneda</div>
      <div class="cover-stripe-v">{moneda}</div>
    </div>
    <div class="cover-stripe-sep"></div>
    <div class="cover-stripe-item">
      <div class="cover-stripe-l">Subfondos CDI</div>
      <div class="cover-stripe-v">{n_cdi}</div>
    </div>
    <div class="cover-stripe-sep"></div>
    <div class="cover-stripe-item">
      <div class="cover-stripe-l">Semilla MC</div>
      <div class="cover-stripe-v" style="color:rgba(255,255,255,0.5);">{semilla_pdf}</div>
    </div>
  </div>
</div>"""


# ── PÁGINA 2 ──────────────────────────────────────────────────────────────────

def _html_portfolio(params, resultados, moneda, cliente):
    met_o         = resultados.get("metricas_opt") or resultados.get("metricas_base") or {}
    subfondos_cdi = params.get("subfondos_cdi", [])
    subfondos_rv  = params.get("subfondos_rv",  [])

    w_cdi = met_o.get("w_cdi", 0.60)
    w_rv  = met_o.get("w_rv",  0.25)
    w_rec = max(0.0, 1.0 - w_cdi - w_rv)

    # donut
    donut_svg = _donut_svg(w_cdi, w_rv, w_rec)

    # legend rows
    legend_items = [("CDI Total", "#185fa5", w_cdi),
                    ("Renta Variable", "#3b6d11", w_rv)]
    if w_rec > 0.005:
        legend_items.append(("Fondo Recaudación", "#854f0b", w_rec))
    legend_html = ""
    for name, col, pct in legend_items:
        bar_w = int(pct * 100)
        legend_html += f"""
        <div class="legend-item">
          <div class="legend-dot" style="background:{col};"></div>
          <span class="legend-name">{name}</span>
          <div class="legend-bar-wrap">
            <div class="legend-bar" style="width:{bar_w}%;background:{col};"></div>
          </div>
          <span class="legend-pct">{_pct(pct)}</span>
        </div>"""

    # swimlane
    n_cdi   = len(subfondos_cdi)
    colors  = ["#0c447c","#185fa5","#2a77c4","#378add","#0f6e56","#2a77c4","#185fa5","#0c447c"]
    swim_rows = ""
    swim_ticks = ""
    slot_pct = 100.0 / max(n_cdi, 1)
    for i, sub in enumerate(subfondos_cdi):
        col  = colors[i % len(colors)]
        left = i * slot_pct
        name = sub.get("nombre", f"F{i+1}")
        swim_rows += f"""
        <div class="swim-row">
          <div class="swim-track">
            <div class="swim-bar" style="left:{left:.1f}%;width:{slot_pct:.1f}%;background:{col};">
              <span class="swim-bar-text">{name}</span>
            </div>
          </div>
        </div>"""
        anios = sub.get("anios", [i+1])
        tick  = f"Año {anios[0]}" if i == 0 else str(anios[0])
        swim_ticks += f'<div class="swim-tick">{tick}</div>'

    # CDI table rows
    sum_prop = sum(s.get("proporcion", 1) for s in subfondos_cdi) or 1
    wf_rows  = ""
    w_rv_prop = met_o.get("w_rv_prop", [1/max(len(subfondos_rv),1)]*len(subfondos_rv))

    # Máximo p_in para normalizar barras dentro del CDI
    p_in_vals = [s.get("proporcion",1)/sum_prop for s in subfondos_cdi]
    max_p_in  = max(p_in_vals) if p_in_vals else 1

    for i, sub in enumerate(subfondos_cdi):
        col     = colors[i % len(colors)]
        p_in    = p_in_vals[i]
        p_tot   = w_cdi * p_in
        bar_w   = int((p_in / max_p_in) * 95)   # escala relativa al mayor fondo CDI
        anios   = sub.get("anios", [i+1])
        yr_lbl  = f"A{anios[0]}" if anios else f"A{i+1}"
        tipo    = sub.get("a_termino", False)
        badge   = ('<span class="wf-badge" style="background:#faeeda;color:#854f0b;">Término</span>'
                   if tipo else
                   '<span class="wf-badge" style="background:#e6f1fb;color:#185fa5;">Variable</span>')
        ret_v   = sub.get("retorno", 0)
        vol_v   = sub.get("vol", 0)
        ret_col = "#3b6d11" if ret_v >= 0.03 else ("#854f0b" if ret_v > 0 else "#a32d2d")

        wf_rows += f"""
        <div class="wf-row">
          <div class="wf-year">{yr_lbl}</div>
          <div class="wf-fund">
            <div class="wf-dot" style="background:{col};"></div>
            <div class="wf-fname">{sub.get('nombre','')}</div>
            {badge}
            <div class="wf-bar-wrap">
              <div class="wf-bar-fill" style="width:{bar_w}%;background:{col};"></div>
            </div>
            <div class="wf-pct">{_pct(p_tot, 1)}</div>
            <div class="wf-ret" style="color:{ret_col};">{_pct(ret_v)}</div>
            <div class="wf-vol">{_pct(vol_v)}</div>
          </div>
        </div>"""

    # RV cards
    rf      = params.get("rf", 0.03)
    rv_html = ""
    for i, sub in enumerate(subfondos_rv):
        p_rv  = w_rv_prop[i] if i < len(w_rv_prop) else 0
        p_tot = w_rv * p_rv
        ret_v = sub.get("retorno", 0)
        vol_v = sub.get("vol", 0.01)
        sh    = (ret_v - rf) / vol_v if vol_v > 0 else 0
        rv_html += f"""
        <div class="rv-card" style="margin-bottom:8px;">
          <div class="rv-header">
            <div class="wf-dot" style="background:#3b6d11;width:7px;height:7px;"></div>
            <span style="font-size:10px;font-weight:600;color:#0f172a;flex:1;">{sub.get('nombre','')}</span>
            <span class="wf-badge" style="background:#eaf3de;color:#3b6d11;font-size:8px;padding:2px 6px;border-radius:2px;">Renta Variable</span>
            <span style="font-size:9px;font-family:'Courier New',monospace;color:#64748b;margin-left:10px;">Peso: {_pct(p_tot)}</span>
          </div>
          <div class="rv-metrics">
            <div class="rv-metric"><div class="rv-ml">Retorno esp.</div><div class="rv-mv" style="color:#3b6d11;">{_pct(ret_v)}</div></div>
            <div class="rv-metric"><div class="rv-ml">Volatilidad</div><div class="rv-mv" style="color:#a32d2d;">{_pct(vol_v)}</div></div>
            <div class="rv-metric"><div class="rv-ml">Sharpe</div><div class="rv-mv">{_dec2(sh)}</div></div>
            <div class="rv-metric"><div class="rv-ml">Peso portaf.</div><div class="rv-mv" style="color:#185fa5;">{_pct(p_tot)}</div></div>
          </div>
        </div>"""

    header = _page_header_html("Planificación Patrimonial — Endowment + CDI",
                               "Composición de la cartera", cliente)
    footer = _footer_html(cliente, 2, 4)

    return f"""
<div class="p2">
  {header}

  <div class="section-label">Portafolio óptimo — Asignación de activos</div>
  <div class="alloc-row">
    <div class="alloc-donut">{donut_svg}</div>
    <div class="alloc-legend">{legend_html}</div>
  </div>

  <div class="divider"></div>
  <div class="section-label">Subfondos CDI — Estructura temporal</div>

  <div class="swim">{swim_rows}
    <div class="swim-axis">{swim_ticks}</div>
  </div>

  <div class="wf">
    <div class="wf-hrow">
      <div style="width:32px;border-right:0.5px solid #e2e8f0;flex-shrink:0;"></div>
      <div class="wf-fund" style="padding:3px 8px;">
        <div class="wf-hcell" style="flex:1;">Fondo</div>
        <div class="wf-hcell" style="width:80px;text-align:center;">Peso en CDI</div>
        <div class="wf-hcell" style="width:30px;text-align:right;">%</div>
        <div class="wf-hcell" style="width:38px;text-align:right;">Retorno</div>
        <div class="wf-hcell" style="width:36px;text-align:right;">Volat.</div>
      </div>
    </div>
    {wf_rows}
  </div>

  <div class="divider"></div>
  <div class="section-label">Subfondos Renta Variable</div>
  {rv_html}

  {footer}
</div>"""


# ── PÁGINA 3 ──────────────────────────────────────────────────────────────────

def _html_comparison(params, resultados, moneda, cliente, frontera_data=None):
    met_b  = resultados.get("metricas_base") or {}
    met_o  = resultados.get("metricas_opt")  or {}
    met_m  = resultados.get("metricas_mk")   or {}
    def_b  = resultados.get("deficit_base")
    def_mk = resultados.get("deficit_mk")

    T_v   = params.get("T", 20)
    V0    = params.get("V0", 1)
    inf   = params.get("inflacion", 0.02)
    rf    = params.get("rf", 0.03)

    res_b = resultados.get("resultado_base")
    res_o = resultados.get("resultado_opt")
    res_m = resultados.get("resultado_mk")
    def mean_traj(res):
        return res["V_trayect"].mean(axis=1) if res else None

    traj_b  = mean_traj(res_b)
    traj_o  = mean_traj(res_o)
    traj_m  = mean_traj(res_m)
    obj_arr = np.array([V0*(1+inf)**t for t in range(1, T_v+1)])

    chart_svg = _chart_svg(traj_b, traj_o, traj_m, obj_arr, T_v, V0, moneda)

    # Frontera Markowitz (datos opcionales)
    frontera_svg = ""
    if frontera_data:
        frontera_svg = _frontera_svg(
            frontera_data.get("frontera"),
            frontera_data.get("cart_mk"),
            frontera_data.get("cart_tan"),
            frontera_data.get("cart_minv"),
            resultados.get("metricas_opt"),
            resultados.get("metricas_mk"),
            moneda
        )

    def g(met, key): return met.get(key)

    # table builder
    def td(v, cls=""):
        c = f' class="{cls}"' if cls else ""
        return f"<td{c}>{v}</td>"

    def data_row(label, vals, kind, lower_better=False):
        fmts = [_fmt_metric(v, kind, moneda) for v in vals]
        best, worst = _best_worst(vals, lower_better)
        cells = ""
        for i, (v, f) in enumerate(zip(vals, fmts)):
            cls = "best" if i == best else ("worst" if i == worst else "")
            cells += td(f, cls)
        return f"<tr><td>{label}</td>{cells}</tr>"

    def group(label):
        return f'<tr class="group-header"><td colspan="4">{label}</td></tr>'

    fm_b = resultados.get("flujo_max_base")
    fm_o = resultados.get("flujo_max_opt")
    fm_m = resultados.get("flujo_max_mk")
    umb  = params.get("umbral_flujo_max", 0.01)

    V_obj = V0 * (1 + inf) ** T_v

    table_rows = (
        group("Rentabilidad y riesgo") +
        data_row("Retorno esperado",  [g(met_b,"ret_exp"), g(met_o,"ret_exp"), g(met_m,"ret_exp")],  "pct") +
        data_row("Volatilidad",       [g(met_b,"vol_exp"), g(met_o,"vol_exp"), g(met_m,"vol_exp")],  "pct", True) +
        data_row("Ratio Sharpe",      [g(met_b,"sharpe"),  g(met_o,"sharpe"),  g(met_m,"sharpe")],   "dec") +
        data_row("Ratio Sortino",     [g(met_b,"sortino"), g(met_o,"sortino"), g(met_m,"sortino")],  "dec") +

        group("Probabilidades") +
        data_row("Prob. cumplir objetivo", [g(met_b,"prob_obj"),   g(met_o,"prob_obj"),   g(met_m,"prob_obj")],   "pct") +
        data_row("Prob. ruina",            [g(met_b,"prob_ruina"), g(met_o,"prob_ruina"), g(met_m,"prob_ruina")], "pct", True) +
        data_row("Año medio de ruina",     [g(met_b,"mean_ruina"), g(met_o,"mean_ruina"), g(met_m,"mean_ruina")], "dec") +

        group("Distribución del valor final") +
        data_row("Valor medio final", [g(met_b,"mean_final"), g(met_o,"mean_final"), g(met_m,"mean_final")], "money") +
        f'<tr><td>Objetivo final (inflación)</td><td colspan="3" style="text-align:center;color:#94a3b8;">{_money(V_obj, moneda)}</td></tr>' +
        data_row("Percentil 5",  [g(met_b,"p5"),  g(met_o,"p5"),  g(met_m,"p5")],  "money") +
        data_row("Percentil 50", [g(met_b,"p50"), g(met_o,"p50"), g(met_m,"p50")], "money") +
        data_row("Percentil 95", [g(met_b,"p95"), g(met_o,"p95"), g(met_m,"p95")], "money") +

        group("Riesgo de cola") +
        data_row("Shortfall promedio",    [g(met_b,"shortfall"), g(met_o,"shortfall"), g(met_m,"shortfall")], "money", True) +
        data_row("Shortfall condicional", [g(met_b,"sf_cond"),   g(met_o,"sf_cond"),   g(met_m,"sf_cond")],   "money", True) +
        data_row("CVaR (peor 5%)",        [g(met_b,"CVaR"),      g(met_o,"CVaR"),      g(met_m,"CVaR")],      "money") +

        group("Capacidad de distribución") +
        data_row(f"Flujo máx. (ruina ≤ {_pct(umb)})", [fm_b, fm_o, fm_m], "pct")
    )

    header = _page_header_html("Planificación Patrimonial — Endowment + CDI",
                               "Comparativa, evolución y métricas", cliente)
    footer = _footer_html(cliente, 3, 4)

    frontera_block = ""
    if frontera_svg:
        frontera_block = f"""
  <div class="section-label">Frontera eficiente de Markowitz</div>
  <div class="chart-area" style="height:175px;">{frontera_svg}</div>
  <div class="chart-legend" style="margin-bottom:8px;">
    <div class="cl-item"><div style="width:16px;height:2px;background:#7f77dd;display:inline-block;"></div>&nbsp;Frontera eficiente</div>
    <div class="cl-item"><div style="width:10px;height:10px;background:#f97316;display:inline-block;clip-path:polygon(50% 0%,100% 80%,0% 80%);transform:rotate(180deg);"></div>&nbsp;Óptimo CDI</div>
    <div class="cl-item"><div style="width:10px;height:10px;background:#34d399;display:inline-block;clip-path:polygon(50% 0%,100% 50%,50% 100%,0% 50%);"></div>&nbsp;Markowitz</div>
  </div>
  <div class="divider"></div>"""

    return f"""
<div class="p3">
  {header}

  {frontera_block}

  <div class="section-label">Evolución promedio del patrimonio</div>
  <div class="chart-area">{chart_svg}</div>
  <div class="chart-legend">
    <div class="cl-item"><div class="cl-line" style="background:#38bdf8;"></div>Base</div>
    <div class="cl-item"><div class="cl-line" style="background:#34d399;height:0;border-top:2px dashed #34d399;"></div>Óptimo</div>
    <div class="cl-item"><div class="cl-line" style="height:0;border-top:2px dotted #f87171;width:16px;"></div>Markowitz</div>
    <div class="cl-item"><div class="cl-line" style="height:0;border-top:1.5px dashed #475569;width:16px;"></div>Objetivo inflación</div>
  </div>

  <div class="section-label">Comparativa de estrategias</div>
  <table class="comp-table">
    <thead>
      <tr>
        <th style="width:38%;text-align:left;">Métrica</th>
        <th style="color:#38bdf8;">Base</th>
        <th style="color:#34d399;">Óptimo</th>
        <th style="color:#f87171;">Markowitz</th>
      </tr>
    </thead>
    <tbody>
      {table_rows}
    </tbody>
  </table>

  {footer}
</div>"""



def _html_supuestos(params, moneda, cliente, frontera_data=None):
    """Página 4: supuestos del modelo CDI y advertencias legales."""
    T_v   = params.get("T", 20)
    V0    = params.get("V0", 0)
    inf   = params.get("inflacion", 0.02)
    flujo = params.get("flujo_pct", 0.06)
    ciclo = params.get("ciclo", 8)
    nu    = params.get("rv_nu", 100)
    vas   = params.get("vasicek_activo", False)
    kappa = params.get("vasicek_kappa", 0.20)
    obj_tipo = params.get("obj_tipo", "inflacion")

    obj_txt = {"cero": "supervivencia del capital (sin objetivo de legado)",
               "inflacion": f"preservar el poder adquisitivo (V0 capitalizado a inflación {inf*100:.1f}%)",
               "discrecional": f"monto discrecional de {_money(params.get('obj_monto', 0), moneda)}"}.get(
                   obj_tipo, "preservar el poder adquisitivo")

    cola_txt = ("distribución normal (sin colas pesadas)" if nu >= 100 else
                f"t-Student con {nu} grados de libertad (colas pesadas, "
                f"kurtosis elevada típica de renta variable)")

    vas_txt = ("Las tasas de los fondos flotantes siguen un proceso de Vasicek "
               f"(Ornstein-Uhlenbeck) con reversión a la media a velocidad κ={kappa:.2f}; "
               "la volatilidad del proceso se calibra a la volatilidad individual de "
               "cada subfondo (desviación estacionaria = vol del fondo)."
               if vas else
               "Los fondos flotantes simulan con retorno y volatilidad fijos "
               "(sin proceso de tasas estocástico).")

    tasa_desc = params.get("tasa_desc", params.get("rf", 0.03))
    prob_def  = float(params.get("prob_default", 0.0))
    lgd       = float(params.get("lgd", 0.40))

    if prob_def > 0:
        rating_ref = params.get("rating_ref", "— Manual —")
        proc = ""
        if rating_ref and "Manual" not in rating_ref:
            proc = (f" Esta probabilidad corresponde a la calidad crediticia de "
                    f"referencia {rating_ref.strip()}, según las tasas históricas de "
                    f"impago a 1 año de las agencias (S&P Global / Moody's, 1981–2024).")
        credito_txt = (
            "Los subfondos a término incorporan riesgo de crédito: con una probabilidad "
            f"anual de impago del {prob_def*100:.2f}% sufren, en su vencimiento, una "
            f"pérdida del {lgd*100:.0f}% (LGD) sobre el valor de pago." + proc +
            " La volatilidad mark-to-market intermedia también se modela y se acota a "
            "bandas razonables.")
    else:
        credito_txt = (
            "Los subfondos a término convergen de forma determinista a su valor de "
            "vencimiento (1+retorno)^plazo: se asume mantenimiento hasta vencimiento, sin "
            "riesgo de crédito en el punto de pago. ESTE ES EL SUPUESTO MÁS OPTIMISTA del "
            "modelo; para emisores que no sean de máxima calidad crediticia, la "
            "probabilidad de éxito mostrada debe leerse como una cota superior. El modelo "
            "permite activar un escenario de impago para estresar este supuesto. La "
            "volatilidad mark-to-market intermedia sí se modela y se acota a bandas "
            "razonables.")

    supuestos = [
        f"Horizonte de {T_v} años con {params.get('N', 0):,} simulaciones de Monte Carlo. "
        f"Objetivo final: {obj_txt}.",

        f"Flujo de retiro anual del {flujo*100:.1f}% sobre el patrimonio inicial, "
        f"indexado a una inflación del {inf*100:.1f}% anual.",

        "Estructura CDI por tramos: subfondos a término que cubren los flujos año a año, "
        "fondo de recaudación que acumula excedentes, y renta variable como colchón de "
        "emergencia. El rebalanceo se realiza al final de cada ciclo de "
        f"{ciclo} años por valor presente de los flujos futuros.",

        "El valor presente de las necesidades de flujo se descuenta a una tasa libre de "
        f"riesgo / curva ({tasa_desc*100:.2f}%), no al retorno (con riesgo) de los fondos: "
        "una obligación de pago casi cierta debe medirse contra una tasa sin riesgo, lo "
        "que da una estimación de cobertura más prudente.",

        credito_txt,

        "Al final del horizonte (y en cada vencimiento) el capital se consolida en el "
        "fondo monetario, desde el cual el cliente realiza los rescates mes a mes. Esta "
        "liquidación es deliberada y refleja la operativa real del modelo CDI —no una "
        "simplificación—: el evento de realización de plusvalías se concentra en el "
        "trasvaso al monetario, y los retiros mensuales posteriores no generan nuevas "
        "plusvalías relevantes al provenir de un fondo de muy baja volatilidad. La fase "
        "posterior simula precisamente este goteo mensual (anualidad mensual sobre el "
        "monetario).",

        vas_txt,

        f"Los retornos de renta variable se modelan con {cola_txt} y se transforman a "
        "espacio log-normal, garantizando que ninguna pérdida anual supere el -100%.",

        "Definición de ruina: el patrimonio total es insuficiente para cubrir los flujos "
        "comprometidos (valor final negativo). La probabilidad de ruina mostrada es la "
        "fracción de escenarios simulados en esa situación.",

        "Las tres estrategias (Base, Óptimo y Markowitz) se evalúan sobre EXACTAMENTE los "
        "mismos escenarios de mercado (common random numbers), de modo que las diferencias "
        "reflejan la gestión y no el azar.",

        "Las rentabilidades pasadas no garantizan rentabilidades futuras. Este documento es "
        "una simulación con fines ilustrativos y no constituye una recomendación "
        "personalizada de inversión ni asesoramiento fiscal o legal.",
    ]

    items = "".join(
        f'<div style="display:flex;gap:12px;margin-bottom:11px;">'
        f'<div style="color:#38bdf8;font-family:Courier New,monospace;font-size:10px;'
        f'padding-top:1px;min-width:18px;">{i+1:02d}</div>'
        f'<div style="font-size:10px;color:#94a3b8;line-height:1.6;flex:1;">{txt}</div>'
        f'</div>'
        for i, txt in enumerate(supuestos))

    aviso = """
  <div style="margin-top:16px;padding:14px 18px;background:#0f1e36;
              border-left:3px solid #f97316;border-radius:0 4px 4px 0;">
    <div style="font-size:8px;font-family:Courier New,monospace;color:#f97316;
                letter-spacing:2px;text-transform:uppercase;margin-bottom:7px;">
      Advertencia importante</div>
    <div style="font-size:9.5px;color:#94a3b8;line-height:1.6;">
      Este informe ha sido generado mediante una herramienta de simulación y debe ser
      revisado por su asesor antes de tomar cualquier decisión de inversión. El valor de
      las inversiones puede subir o bajar y el capital está sujeto a riesgo: la probabilidad
      de éxito o de ruina mostrada es una estimación estadística, no una garantía de
      resultado. Los parámetros del modelo (retornos esperados, volatilidades, correlaciones,
      reversión de tasas) son supuestos que deben revisarse periódicamente. Cualquier
      consideración fiscal es aproximada y depende de las circunstancias personales y de la
      jurisdicción del inversor; consulte a un asesor fiscal.
    </div>
  </div>"""

    header = _page_header_html(
        "Supuestos y Advertencias",
        "Metodología · Parámetros del modelo · Avisos legales",
        cliente)
    footer = _footer_html(cliente, 4, 4)

    return f"""
<div class="p4">
  {header}
  <div class="section-label">Supuestos empleados en la simulación</div>
  {items}
  {aviso}
  {footer}
</div>"""


# ─────────────────────────────────────────────────────────────────────────────
# EXPORTAR SIMULACIONES CSV (3 archivos en ZIP, separador ";")
# ─────────────────────────────────────────────────────────────────────────────

def exportar_simulaciones_csv(resultados, params):
    """
    Genera un ZIP con 3 archivos CSV separados por ";":
        retornos_cdi.csv  — retorno de cada subfondo CDI en cada (período, sim)
        retornos_rv.csv   — retorno de cada subfondo RV + ponderado en cada (período, sim)
        patrimonio.csv    — patrimonio de Base/Óptimo/Markowitz + objetivo en cada (período, sim)

    Estructura de filas: una fila por (período t, simulación n).
    Columnas fijas: Periodo ; Simulacion ; [datos...]

    Para fondos CDI a término: retorno vacío en períodos posteriores al vencimiento.
    Ruina: patrimonio = -1.

    Retorna bytes del ZIP.
    """
    import io, zipfile
    import numpy as np

    subfondos_cdi = params.get("subfondos_cdi", [])
    subfondos_rv  = params.get("subfondos_rv",  [])
    T             = params.get("T", 20)
    V0            = params.get("V0", 1)
    inflacion     = params.get("inflacion", 0.02)

    # Vencimientos de cada subfondo CDI
    vencimientos = {}
    for idx, s in enumerate(subfondos_cdi):
        vencimientos[idx] = max(s["anios"]) if s["anios"] else T

    # Resultados simulados
    res_b  = resultados.get("resultado_base")
    res_o  = resultados.get("resultado_opt")
    res_mk = resultados.get("resultado_mk")

    # Número de simulaciones real (puede diferir si alguno no corrió)
    N = 0
    for res in [res_b, res_o, res_mk]:
        if res is not None and "V_trayect" in res:
            N = res["V_trayect"].shape[1]
            break
    if N == 0:
        return None

    # Retornos CDI: guardados en session_state como r_cdi_export si existen,
    # si no los reconstituimos a partir de acum (no disponible aquí).
    # Usamos las trayectorias de patrimonio que sí tenemos.
    # Para los retornos exactos necesitamos acceder a los arrays generados.
    # Los pasamos via resultados["r_cdi_sim"], etc. (ver app.py)
    r_cdi_sim = resultados.get("r_cdi_sim")   # shape: (K, T, N) o None
    r_rv_sim  = resultados.get("r_rv_sim")    # shape: (M, T, N) o None
    r_rv_port = resultados.get("r_rv_port")   # shape: (T, N) o None

    sep       = ";"          # separador de columnas
    dec_sep   = ","          # separador decimal europeo (Excel ES/EU)

    def fmt_num(x, decimales=6):
        """Formatea número con coma decimal para Excel europeo."""
        if x == "" or x is None:
            return ""
        return f"{float(x):.{decimales}f}".replace(".", dec_sep)

    def fmt_money(x):
        """Formatea patrimonio con 2 decimales."""
        if x == "" or x is None:
            return ""
        return f"{float(x):.2f}".replace(".", dec_sep)

    # ── 1. retornos_cdi.csv ────────────────────────────────────────────────────
    buf_cdi = io.StringIO()

    # Cabecera nivel 1: nombre subfondo (cada uno ocupa 1 col de datos)
    header1_parts = ["Periodo", "Simulacion"]
    for s in subfondos_cdi:
        header1_parts.append(f"{s['nombre']} retorno")
    buf_cdi.write(sep.join(header1_parts) + "\n")

    if r_cdi_sim is not None:
        K = len(subfondos_cdi)
        for t in range(T):
            for n in range(N):
                row = [str(t + 1), str(n + 1)]
                for k in range(K):
                    venc_k = vencimientos.get(k, T)
                    if t < venc_k:
                        val = r_cdi_sim[k][t][n]
                        row.append(fmt_num(val, 6))
                    else:
                        row.append("")   # fondo ya venció
                buf_cdi.write(sep.join(row) + "\n")
    else:
        # Sin datos de retornos detallados — escribir nota
        buf_cdi.write(f"Sin datos{sep}Ejecuta el modelo con exportar_retornos=True")

    # ── 2. retornos_rv.csv ─────────────────────────────────────────────────────
    buf_rv = io.StringIO()

    header_rv = ["Periodo", "Simulacion"]
    for s in subfondos_rv:
        header_rv.append(f"{s['nombre']} retorno")
    header_rv.append("RV ponderado")
    buf_rv.write(sep.join(header_rv) + "\n")

    if r_rv_sim is not None and r_rv_port is not None:
        M = len(subfondos_rv)
        for t in range(T):
            for n in range(N):
                row = [str(t + 1), str(n + 1)]
                for m in range(M):
                    row.append(fmt_num(r_rv_sim[m][t][n], 6))
                row.append(fmt_num(r_rv_port[t][n], 6))
                buf_rv.write(sep.join(row) + "\n")
    else:
        buf_rv.write(f"Sin datos{sep}Ejecuta el modelo con exportar_retornos=True")

    # ── 3. patrimonio.csv ──────────────────────────────────────────────────────
    buf_pat = io.StringIO()

    header_pat = ["Periodo", "Simulacion",
                  "Base", "Optimo", "Markowitz",
                  "V_obj_t"]
    buf_pat.write(sep.join(header_pat) + "\n")

    # V_obj por período
    V_obj_t = [V0 * (1 + inflacion) ** t for t in range(1, T + 1)]

    def tray(res):
        if res is not None and "V_trayect" in res:
            return res["V_trayect"]   # shape (T, N)
        return None

    tray_b  = tray(res_b)
    tray_o  = tray(res_o)
    tray_mk = tray(res_mk)

    for t in range(T):
        for n in range(N):
            row = [str(t + 1), str(n + 1)]

            # Base
            if tray_b is not None:
                row.append(fmt_money(tray_b[t, n]))
            else:
                row.append("")

            # Óptimo
            if tray_o is not None:
                row.append(fmt_money(tray_o[t, n]))
            else:
                row.append("")

            # Markowitz
            if tray_mk is not None:
                row.append(fmt_money(tray_mk[t, n]))
            else:
                row.append("")

            # Objetivo
            row.append(fmt_money(V_obj_t[t]))

            buf_pat.write(sep.join(row) + "\n")

    # ── Empaquetar en ZIP ──────────────────────────────────────────────────────
    buf_zip = io.BytesIO()
    with zipfile.ZipFile(buf_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("retornos_cdi.csv",  buf_cdi.getvalue())
        zf.writestr("retornos_rv.csv",   buf_rv.getvalue())
        zf.writestr("patrimonio.csv",    buf_pat.getvalue())
    buf_zip.seek(0)
    return buf_zip.read()

# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def exportar_pdf(resultados, params, textos, moneda, figuras, cliente="", frontera_data=None):
    """
    Genera PDF de 3 páginas pixel-perfect al mockup HTML, vía playwright.
    Nombre de archivo sugerido: planificacion_{cliente}.pdf
    """
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return None

    cover = _html_cover(params, moneda, cliente)
    page2 = _html_portfolio(params, resultados, moneda, cliente)
    page3 = _html_comparison(params, resultados, moneda, cliente, frontera_data=frontera_data)
    page4 = _html_supuestos(params, moneda, cliente, frontera_data=frontera_data)

    css_extra = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body { background: #f8fafc; width: 794px; }
.cover { width:794px; min-height:1123px; page-break-after: always; }
.p2    { width:794px; min-height:1123px; page-break-after: always; }
.p3    { width:794px; min-height:1123px; page-break-after: always; }
.p4    { width:794px; min-height:1123px; padding: 22px 30px 16px; background: #0a0f1e; }
@page { margin: 0; size: A4; }
"""

    html = (
        "<!DOCTYPE html><html lang='es'><head><meta charset='UTF-8'>"
        "<style>" + _BASE_CSS + css_extra + "</style></head><body>"
        + cover + page2 + page3 + page4
        + "</body></html>"
    )

    # Playwright en Windows/Streamlit necesita subprocess para evitar conflictos de event loop
    import tempfile, os, subprocess, sys

    # Escribir HTML a archivo temporal
    with tempfile.NamedTemporaryFile(mode='w', suffix='.html',
                                     delete=False, encoding='utf-8') as f:
        f.write(html)
        tmp_html = f.name

    tmp_pdf = tmp_html.replace('.html', '.pdf')

    # Script auxiliar que corre playwright en proceso limpio
    script = f"""
import sys
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    browser = p.chromium.launch()
    pg = browser.new_page(viewport={{"width": 794, "height": 1123}})
    pg.goto("file:///{tmp_html.replace(chr(92), "/")}")
    pg.wait_for_load_state("networkidle")
    pg.pdf(
        path=r"{tmp_pdf}",
        format="A4",
        print_background=True,
        margin={{"top":"0","right":"0","bottom":"0","left":"0"}},
    )
    browser.close()
"""

    try:
        result = subprocess.run(
            [sys.executable, '-c', script],
            capture_output=True, text=True, timeout=60
        )
        if result.returncode != 0:
            logger.error("Playwright falló al renderizar el PDF: %s", result.stderr)
            return None
        if os.path.exists(tmp_pdf):
            with open(tmp_pdf, 'rb') as f:
                pdf_bytes = f.read()
            return pdf_bytes if pdf_bytes else None
        return None
    except Exception:
        logger.error("Error generando el PDF", exc_info=True)
        return None
    finally:
        for p in [tmp_html, tmp_pdf]:
            try:
                os.unlink(p)
            except OSError:
                logger.debug("No se pudo borrar el temporal %s", p)