# -*- coding: utf-8 -*-
"""
run.py — Orquestación pura del modelo CDI (sin Streamlit).

[5.1] Extrae del monolito app.py la tubería de cálculo:
   construir Sigma → shocks compartidos → simular Base → optimizar (3 niveles)
   → simular Óptimo → frontera + Markowitz → flujo máximo.

No importa streamlit ni toca session_state: devuelve un único dict con todos
los resultados, lo que la hace testeable de forma independiente de la UI. El
progreso se reporta mediante un callback opcional ``progress(frac, texto)``.

app.py se limita a: construir ``params``, llamar a ``ejecutar_modelo`` y volcar
el dict de salida en ``st.session_state`` para que las pestañas lo rendericen.
"""

import logging
import numpy as np

from modelo import (simular, simular_markowitz, generar_shocks,
                    calcular_metricas, calcular_deficit_cdi, calcular_flujo_max,
                    pesos_cdi, cholesky_rv, nearest_spd,
                    construir_sigma_global, construir_flujos)
from optimizacion import (optimizar_nivel1, optimizar_nivel2, optimizar_nivel3_cdi,
                          calcular_frontera, cartera_mismo_riesgo,
                          cartera_minima_varianza, cartera_tangente)

logger = logging.getLogger("cdi.run")


def _noop(frac, texto=""):
    pass


def _sigma_psd(subfondos_cdi, subfondos_rv, corr_cdi, corr_rv, corr_cdi_rv):
    S = construir_sigma_global(subfondos_cdi, subfondos_rv,
                               corr_cdi, corr_rv, corr_cdi_rv)
    try:
        np.linalg.cholesky(S)
    except np.linalg.LinAlgError:
        S = nearest_spd(S)
    return S


def _metricas_con_pesos_exactos(met, w_full, mu_all, Sigma_g, rf):
    """Recalcula ret/vol/sharpe esperados con los pesos exactos de la cartera."""
    met = dict(met)
    met["ret_exp"] = float(w_full @ mu_all)
    met["vol_exp"] = float(np.sqrt(w_full @ Sigma_g @ w_full))
    if met["vol_exp"] > 0:
        met["sharpe"] = float((met["ret_exp"] - rf) / met["vol_exp"])
    return met


def capturar_retornos_export(params, w_rv_init, shocks=None):
    """
    Reconstruye los arrays de retornos de la simulación base para exportar a CSV.
    Si se pasan los ``shocks`` ya generados, reutiliza esos escenarios; si no,
    regenera con una semilla nueva. Devuelve dict {r_cdi_sim, r_rv_sim, r_rv_port}.
    """
    from modelo import _r_cdi_con_mtm
    from scipy.stats import t as t_dist

    T_e = params["T"]; N_e = params["N"]
    sc  = params["subfondos_cdi"]; sr = params["subfondos_rv"]
    crv = params["corr_rv"]; nu_rv = params.get("rv_nu", 100)
    n_rv = len(sr)
    L_chol, _ = cholesky_rv(sr, crv)

    if shocks is not None:
        z   = shocks["z_rv_std"]
        Rrv = (L_chol @ z).reshape(n_rv, T_e, N_e)
        for i, s in enumerate(sr):
            Rrv[i] += s["retorno"]
        r_cdi_arr = np.zeros((len(sc), T_e, N_e))
        shk = shocks["r_cdi_shocks"]
        for k in range(len(sc)):
            rows = min(shk[k].shape[0], T_e)
            r_cdi_arr[k, :rows, :] = shk[k][:rows, :]
    else:
        anio_a_sub = {a: idx for idx, s in enumerate(sc) for a in s["anios"]}
        ciclo_max = max(anio_a_sub) if anio_a_sub else params.get("ciclo", 8)
        r_cdi_list = _r_cdi_con_mtm(sc, ciclo_max, N_e, params=params)
        r_cdi_arr = np.zeros((len(sc), T_e, N_e))
        for k in range(len(sc)):
            rows = min(ciclo_max, T_e)
            r_cdi_arr[k, :rows, :] = r_cdi_list[k][:rows, :]
        if nu_rv < 100:
            z = t_dist.rvs(df=nu_rv, size=(n_rv, T_e * N_e)) * np.sqrt((nu_rv - 2) / nu_rv)
        else:
            z = np.random.randn(n_rv, T_e * N_e)
        Rrv = (L_chol @ z).reshape(n_rv, T_e, N_e)
        for i, s in enumerate(sr):
            Rrv[i] += s["retorno"]

    w_rv_arr = np.array(w_rv_init)
    r_rv_port = np.einsum("i,its->ts", w_rv_arr, Rrv)
    return {"r_cdi_sim": r_cdi_arr, "r_rv_sim": Rrv, "r_rv_port": r_rv_port}


def ejecutar_modelo(params, w_cdi_ini, w_rv_init, opt_activa=True,
                    semilla=None, progress=None, cb_n1=None, cb_n2=None):
    """
    Ejecuta la tubería completa y devuelve un dict de resultados.

    Parámetros
    ----------
    params      : dict de configuración (igual que consume modelo.simular).
    w_cdi_ini   : peso CDI inicial de la cartera Base.
    w_rv_init   : proporciones RV iniciales (suman 1).
    opt_activa  : si False, Óptimo = Base (no se optimiza).
    semilla     : semilla para los shocks compartidos (None -> aleatoria).
    progress    : callback opcional progress(frac:float, texto:str).
    cb_n1, cb_n2: callbacks opcionales para las iteraciones de optimización.

    Devuelve
    --------
    dict con: Sigma_global, shocks_shared, semilla_usada, params (actualizado),
    resultado_base/opt/mk, metricas_base/opt/mk, deficit_base/mk,
    w_cdi_opt, w_rv_prop_opt, opt_n1/n2/n3, frontera, cart_mk/minvar/tan,
    w_markowitz, vol_modelo_mk, flujo_max_base/opt/mk, retornos_export.
    """
    progress = progress or _noop
    subfondos_cdi = params["subfondos_cdi"]
    subfondos_rv  = params["subfondos_rv"]
    rf            = params.get("rf", 0.03)
    out = {}

    # ── Sigma global PSD ──────────────────────────────────────────────
    progress(0.05, "Construyendo matriz de covarianzas...")
    Sigma_g = _sigma_psd(subfondos_cdi, subfondos_rv,
                         params["corr_cdi"], params["corr_rv"], params["corr_cdi_rv"])
    out["Sigma_global"] = Sigma_g
    mu_all = np.array([s["retorno"] for s in subfondos_cdi] +
                      [s["retorno"] for s in subfondos_rv])
    n_cdi = len(subfondos_cdi)

    # ── Shocks compartidos (common random numbers) ────────────────────
    if semilla is None:
        import secrets
        semilla = secrets.randbelow(999998) + 1
    params = dict(params)
    params["semilla_usada"] = semilla
    progress(0.15, "Generando escenarios de mercado...")
    shocks = generar_shocks(params, semilla=semilla)
    out["shocks_shared"] = shocks
    out["semilla_usada"] = semilla

    # ── Cartera Base ──────────────────────────────────────────────────
    progress(0.25, "Simulando cartera Base...")
    res_b = simular(params, w_cdi_ini, w_rv_init, shocks=shocks)
    met_b = calcular_metricas(res_b, params, w_cdi_ini, w_rv_init,
                              Sigma_g, subfondos_cdi, subfondos_rv)
    w_base = np.array(pesos_cdi(subfondos_cdi, w_cdi_ini) +
                      [(1 - w_cdi_ini) * p for p in w_rv_init])
    met_b = _metricas_con_pesos_exactos(met_b, w_base, mu_all, Sigma_g, rf)
    out["resultado_base"] = res_b
    out["metricas_base"]  = met_b
    out["deficit_base"]   = calcular_deficit_cdi(params, w_cdi_ini, semilla=123)
    out["retornos_export"] = capturar_retornos_export(params, w_rv_init, shocks=shocks)

    # ── Optimización en 3 niveles ─────────────────────────────────────
    w_cdi_opt, w_rv_prop_opt = w_cdi_ini, w_rv_init
    if opt_activa:
        progress(0.35, "Optimizando ratio CDI/RV...")
        opt_n1 = optimizar_nivel1(params, w_rv_init, callback=cb_n1)
        w_cdi_opt = opt_n1["w_cdi"]
        out["opt_n1"] = opt_n1

        progress(0.5, "Optimizando mix interno RV...")
        opt_n2 = optimizar_nivel2(params, w_cdi_opt, callback=cb_n2)
        w_rv_prop_opt = opt_n2["w_rv_prop"]
        out["opt_n2"] = opt_n2

        progress(0.65, "Optimizando mix interno CDI...")
        params_n3 = dict(params); params_n3["w_rv_prop_opt"] = w_rv_prop_opt
        opt_n3 = optimizar_nivel3_cdi(params_n3, w_cdi_opt)
        out["opt_n3"] = opt_n3
        params["subfondos_cdi"] = opt_n3["subfondos_cdi"]

    # ── Cartera Óptima ────────────────────────────────────────────────
    progress(0.72, "Simulando cartera Óptima...")
    res_o = simular(params, w_cdi_opt, w_rv_prop_opt, shocks=shocks)
    met_o = calcular_metricas(res_o, params, w_cdi_opt, w_rv_prop_opt,
                              Sigma_g, subfondos_cdi, subfondos_rv)
    w_opt = np.array(pesos_cdi(params["subfondos_cdi"], w_cdi_opt) +
                     [(1 - w_cdi_opt) * p for p in w_rv_prop_opt])
    met_o = _metricas_con_pesos_exactos(met_o, w_opt, mu_all, Sigma_g, rf)
    out["resultado_opt"] = res_o
    out["metricas_opt"]  = met_o
    out["w_cdi_opt"]     = w_cdi_opt
    out["w_rv_prop_opt"] = w_rv_prop_opt

    # ── Frontera de Markowitz + cartera de mismo riesgo ───────────────
    progress(0.82, "Calculando frontera de Markowitz...")
    L1 = float(construir_flujos(params["V0"], params["flujo_pct"],
                                params.get("flujo_monto"), params["inflacion"], 1)[0])
    frontera = calcular_frontera(Sigma_g, mu_all, n_puntos=300,
                                 lb_cdi=0.02, ub=0.70, n_cdi=n_cdi,
                                 L1=L1, V0=params["V0"])
    out["frontera"] = frontera

    if frontera is not None:
        vol_modelo = float(np.sqrt(w_opt @ Sigma_g @ w_opt))
        cart_mk     = cartera_mismo_riesgo(frontera, vol_modelo)
        cart_minvar = cartera_minima_varianza(frontera)
        cart_tan    = cartera_tangente(frontera, rf=rf)
        w_mk_full   = cart_mk["w"]
        w_mk_cdi_tot = sum(w_mk_full[:n_cdi])
        w_mk_rv     = np.array(w_mk_full[n_cdi:])
        w_mk_rv_sum = float(w_mk_rv.sum())
        w_mk_rv_prop = ((w_mk_rv / w_mk_rv_sum).tolist() if w_mk_rv_sum > 0
                        else [1 / max(len(subfondos_rv), 1)] * len(subfondos_rv))

        progress(0.9, "Simulando cartera Markowitz...")
        res_mk = simular_markowitz(params, w_mk_full, shocks=shocks)
        met_mk = calcular_metricas(res_mk, params, w_mk_cdi_tot, w_mk_rv_prop,
                                   Sigma_g, subfondos_cdi, subfondos_rv)
        met_mk = _metricas_con_pesos_exactos(met_mk, np.array(w_mk_full),
                                             mu_all, Sigma_g, rf)
        out.update({
            "cart_mk": cart_mk, "cart_minvar": cart_minvar, "cart_tan": cart_tan,
            "resultado_mk": res_mk, "metricas_mk": met_mk,
            "deficit_mk": calcular_deficit_cdi(params, w_mk_cdi_tot, semilla=123),
            "w_markowitz": w_mk_full, "vol_modelo_mk": vol_modelo,
        })

    # ── Flujo máximo (prob_ruina <= umbral) ───────────────────────────
    progress(0.96, "Calculando flujo máximo sostenible...")
    umb_fm = params.get("umbral_flujo_max", 0.01)
    out["flujo_max_base"] = calcular_flujo_max(params, w_cdi_ini, w_rv_init, umbral_ruina=umb_fm)
    out["flujo_max_opt"]  = calcular_flujo_max(params, w_cdi_opt, w_rv_prop_opt, umbral_ruina=umb_fm)
    out["flujo_max_mk"]   = None
    if out.get("cart_mk"):
        wmf = out["cart_mk"]["w"]
        wmc = sum(wmf[:n_cdi])
        wmr = (np.array(wmf[n_cdi:]) / sum(wmf[n_cdi:])).tolist()
        out["flujo_max_mk"] = calcular_flujo_max(params, wmc, wmr, umbral_ruina=umb_fm)

    out["params"] = params         # params con subfondos_cdi optimizados
    progress(1.0, "Completado")
    return out
