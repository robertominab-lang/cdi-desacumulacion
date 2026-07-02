### optimizacion.py — Optimización 2 etapas + Markowitz

import logging
import numpy as np
from scipy.optimize import minimize
from modelo import (simular, simular_cdi_liviano, pesos_cdi, construir_flujos,
                    cholesky_rv, vol_rv_ponderada, nearest_spd)

logger = logging.getLogger("cdi.optimizacion")



# ─────────────────────────────────────────────────────────────────────────────
# FUNCIÓN OBJETIVO
# ─────────────────────────────────────────────────────────────────────────────

def _obj(w_cdi, w_rv_prop, params):
    p      = dict(params)
    p["N"] = params.get("opt_N", 5_000)

    semillas   = [42, 123, 7]
    resultados = []

    for seed in semillas:
        res = simular(p, float(w_cdi), w_rv_prop, semilla=seed)
        resultados.append(res)

    V_f_all  = np.concatenate([r["V_final"] for r in resultados])
    T        = p["T"]
    V0       = p["V0"]
    V_obj    = _calcular_v_obj(params)

    # usar V_final < 0 como definicion de ruina (consistente con simular())
    prob_ruina   = float(np.mean(V_f_all < 0))
    umbral_ruina = params.get("opt_umbral_ruina", 0.05)

    if prob_ruina > umbral_ruina:
        # fuera del umbral: penalizar fuertemente la ruina.
        # (No se calcula mean_final aquí: si la ruina es total el slice de
        #  supervivientes está vacío y produciría NaN.)
        return 1000 * prob_ruina

    # dentro del umbral: comportamiento según tipo de objetivo
    prob_obj     = float(np.mean(V_f_all >= V_obj))
    vivos        = V_f_all[V_f_all >= 0]
    mean_final   = float(np.mean(vivos)) if vivos.size > 0 else 0.0
    pen_residual = 10 * prob_ruina

    if V_obj <= 0:
        # Objetivo = cero: prob_obj es idéntica a (1-prob_ruina) — no aporta info.
        # Optimizar directamente el valor esperado final normalizado.
        # La ruina ya está controlada por pen_residual + la barrera de 1000x.
        return pen_residual - 5.0 * (mean_final / V0)

    else:
        # Objetivo > 0: maximizar prob_obj primero, luego valor esperado
        return (pen_residual
                + 100 * (1 - prob_obj)
                - 1.0 * (mean_final / V_obj))


def _calcular_v_obj(params):
    """Calcula el objetivo final según el tipo seleccionado."""
    V0        = params["V0"]
    T         = params["T"]
    inflacion = params["inflacion"]
    obj_tipo  = params.get("obj_tipo", "inflacion")

    if obj_tipo == "cero":
        return 0.0
    elif obj_tipo == "inflacion":
        return V0 * (1 + inflacion) ** T
    elif obj_tipo == "discrecional":
        return float(params.get("obj_monto", V0))
    return V0 * (1 + inflacion) ** T


def _restriccion_vol(w_arr, vol_rv, vol_cdi, vol_max):
    w_cdi    = w_arr[0]
    w_rv     = 1.0 - w_cdi
    vol_port = np.sqrt((w_cdi*vol_cdi)**2 + (w_rv*vol_rv)**2)
    return vol_max - vol_port


# ─────────────────────────────────────────────────────────────────────────────
# ETAPA 1: w_cdi vs w_rv_total
# ─────────────────────────────────────────────────────────────────────────────

def optimizar_nivel1(params, w_rv_prop_init, callback=None):
    """Optimiza el ratio CDI/RV con búsqueda por grilla + refinamiento local."""
    subfondos_cdi = params["subfondos_cdi"]
    subfondos_rv  = params["subfondos_rv"]
    corr_rv       = params["corr_rv"]
    vol_rv        = vol_rv_ponderada(subfondos_rv, w_rv_prop_init, corr_rv)
    vol_cdi       = params.get("opt_vol_cdi", 0.0021049)
    vol_max       = params.get("opt_vol_max", 0.10)

    # w_min basado en VP flujos primer ciclo
    L         = construir_flujos(params["V0"], params["flujo_pct"],
                                  params.get("flujo_monto"),
                                  params["inflacion"], params["T"])
    anio_a_sub = {}
    for idx, s in enumerate(subfondos_cdi):
        for a in s["anios"]:
            anio_a_sub[a] = idx
    ciclo = params.get("ciclo", 8)

    anio_a_ret = {}
    for s in subfondos_cdi:
        for a in s["anios"]:
            anio_a_ret[a] = s["retorno"]

    PV = sum(
        L[t-1] / (1 + anio_a_ret.get(t, params["rec_retorno"])) ** t
        for t in range(1, min(ciclo, params["T"]) + 1)
    )
    w_min = max(float(PV / params["V0"]), 0.05)

    # ── FASE 1: búsqueda por grilla gruesa ───────────────────────────
    grilla  = np.arange(w_min, 0.96, 0.05)
    mejor_w = w_min
    mejor_obj = float("inf")
    iters = {"n": 0}

    for w in grilla:
        # verificar restricción de volatilidad
        w_rv     = 1.0 - w
        vol_port = np.sqrt((w * vol_cdi)**2 + (w_rv * vol_rv)**2)
        if vol_port > vol_max:
            continue
        obj = _obj(w, w_rv_prop_init, params)
        iters["n"] += 1
        if callback:
            callback(float(w), obj, iters["n"], "grilla")
        if obj < mejor_obj:
            mejor_obj = obj
            mejor_w   = float(w)

    # ── FASE 2: refinamiento local alrededor del mejor ────────────────
    w_lo = max(w_min, mejor_w - 0.08)
    w_hi = min(0.95,  mejor_w + 0.08)

    result = minimize(
        lambda w_arr: _obj(w_arr[0], w_rv_prop_init, params),
        [mejor_w],
        method="SLSQP",
        bounds=[(w_lo, w_hi)],
        constraints=[{"type": "ineq",
                      "fun": _restriccion_vol,
                      "args": (vol_rv, vol_cdi, vol_max)}],
        options={"maxiter": 50, "ftol": 1e-4}
    )

    w_final = float(result.x[0])
    iters["n"] += result.nit

    return {
        "w_cdi":   w_final,
        "w_rv":    1.0 - w_final,
        "obj":     float(result.fun),
        "exito":   result.success,
        "mensaje": result.message,
        "n_iter":  iters["n"],
    }

    
# ─────────────────────────────────────────────────────────────────────────────
# ETAPA 2: mix interno RV
# ─────────────────────────────────────────────────────────────────────────────

def optimizar_nivel2(params, w_cdi_fijo, callback=None):
    """Optimiza proporciones internas RV con w_cdi fijo."""
    subfondos_rv = params["subfondos_rv"]
    n_rv         = len(subfondos_rv)
    lb           = params.get("opt_lb_rv_prop", 0.00)
    ub           = params.get("opt_ub_rv_prop", 0.50)

    iters = {"n": 0}

    def obj(w_arr):
        w_arr = np.array(w_arr)
        val   = _obj(w_cdi_fijo, w_arr, params)
        iters["n"] += 1
        if callback:
            callback(w_arr.tolist(), val, iters["n"], "nivel2")
        return val

    constraints = [{"type": "eq", "fun": lambda w: sum(w) - 1.0}]
    bounds      = [(lb, ub)] * n_rv
    w0          = [1/n_rv] * n_rv

    result = minimize(obj, w0, method="SLSQP", bounds=bounds,
                      constraints=constraints,
                      options={"maxiter": 100, "ftol": 1e-4})

    w_opt = np.array(result.x)
    w_opt = np.clip(w_opt, lb, ub)
    w_opt = w_opt / w_opt.sum()

    return {
        "w_rv_prop": w_opt.tolist(),
        "obj":       float(result.fun),
        "exito":     result.success,
        "mensaje":   result.message,
        "n_iter":    iters["n"],
    }

# ─────────────────────────────────────────────────────────────────────────────
# FUNCIÓN OBJETIVO NIVEL 3 — específica CDI
# ─────────────────────────────────────────────────────────────────────────────

_PENALIDAD_RV = 2.0   # coste relativo de vender RV vs usar recaudación

def _obj_nivel3(prop_arr, params, w_cdi_fijo, w_rv_prop):
    """
    Función objetivo para optimización de proporciones internas CDI.

    Minimiza el costo esperado de cobertura de flujos:

        costo_deficit_t  = deficit_rec_t * 1.0
                         + deficit_rv_t  * _PENALIDAD_RV

        costo_excedente_t = excedente_t * vol_subfondo_t * (T - t)
            → subfondos a término (vol=0): excedente no se penaliza
              porque es predecible y "bueno" (rindió más de lo necesario)
            → subfondos con volatilidad: excedente se penaliza porque
              refleja sobredimensionamiento de un fondo incierto

    Normalizado por V0 para independencia de escala.
    """
    subfondos_cdi  = params["subfondos_cdi"]
    subfondos_nuevos = []
    for i, s in enumerate(subfondos_cdi):
        s_nuevo = dict(s)
        s_nuevo["proporcion"] = float(prop_arr[i])
        subfondos_nuevos.append(s_nuevo)

    p = dict(params)
    p["subfondos_cdi"] = subfondos_nuevos

    semillas    = [42, 123, 7]
    costo_total = 0.0
    n_sims      = 0

    for seed in semillas:
        res = simular_cdi_liviano(p, w_cdi_fijo, semilla=seed)

        N         = res["N"]
        T         = res["T"]
        ciclo_max = res["ciclo_max"]

        for ti in range(ciclo_max):
            t         = ti + 1
            anos_rest = max(T - t, 0)

            # costo déficit: rec barato, RV caro
            c_def = (res["deficit_rec"][ti] * 1.0
                     + res["deficit_rv"][ti]  * _PENALIDAD_RV)

            # costo excedente: solo subfondos volátiles
            # vol=0 (a término) → sin penalización, el excedente es predecible
            vol_t = res["vol_sub"][ti]
            c_exc = res["excedente"][ti] * vol_t * anos_rest

            costo_total += float(np.sum(c_def + c_exc))
            n_sims      += N

    return costo_total / (n_sims * p["V0"])


def optimizar_nivel3_cdi(params, w_cdi_fijo, callback=None):
    """
    Optimiza proporciones internas de subfondos CDI con w_cdi total fijo.

    Función objetivo: minimizar costo esperado de cobertura de flujos CDI
        = E[ déficit*costo_déficit + excedente*spread_perdido*años_restantes ]

    Restricciones:
        - monetario (idx=0) >= L(1) / (V0 * w_cdi) para cubrir flujo año 1
        - resto >= 0
        - suma = 1
    """
    subfondos_cdi = params["subfondos_cdi"]
    n_cdi         = len(subfondos_cdi)

    L      = construir_flujos(params["V0"], params["flujo_pct"],
                               params.get("flujo_monto"),
                               params["inflacion"], params["T"])
    lb_mon = min(float(L[0] / (params["V0"] * w_cdi_fijo)), 0.50)

    w_rv_prop = params.get("w_rv_prop_opt",
                            [1 / max(len(params["subfondos_rv"]), 1)] *
                            len(params["subfondos_rv"]))

    iters = {"n": 0}

    def obj(prop_arr):
        val = _obj_nivel3(prop_arr, params, w_cdi_fijo, w_rv_prop)
        iters["n"] += 1
        if callback:
            callback(prop_arr.tolist(), val, iters["n"], "nivel3")
        return val

    bounds      = [(lb_mon, 1.0)] + [(0.0, 1.0)] * (n_cdi - 1)
    constraints = [{"type": "eq", "fun": lambda p: p.sum() - 1.0}]

    # punto inicial: proporcional al VP de cada flujo descontado al retorno del subfondo
    # da una distribución razonable como arranque
    props_init = np.zeros(n_cdi)
    anio_a_sub = {}
    for idx, s in enumerate(subfondos_cdi):
        for a in s["anios"]:
            anio_a_sub[a] = idx

    for idx, s in enumerate(subfondos_cdi):
        vp = sum(L[a - 1] / (1 + s["retorno"]) ** a
                 for a in s["anios"] if a - 1 < len(L))
        props_init[idx] = max(vp, 1e-6)

    props_init[0] = max(props_init[0], lb_mon * props_init.sum())
    props_init    = props_init / props_init.sum()

    result = minimize(obj, props_init, method="SLSQP",
                      bounds=bounds, constraints=constraints,
                      options={"maxiter": 100, "ftol": 1e-5})

    props_opt = np.array(result.x)
    props_opt = np.clip(props_opt, 0, 1)
    props_opt = props_opt / props_opt.sum()

    subfondos_opt = []
    for i, s in enumerate(subfondos_cdi):
        s_nuevo = dict(s)
        s_nuevo["proporcion"] = float(props_opt[i])
        subfondos_opt.append(s_nuevo)

    return {
        "subfondos_cdi": subfondos_opt,
        "proporciones":  props_opt.tolist(),
        "obj":           float(result.fun),
        "exito":         result.success,
        "mensaje":       result.message,
        "n_iter":        iters["n"],
    }

# ─────────────────────────────────────────────────────────────────────────────
# FRONTERA DE MARKOWITZ
# ─────────────────────────────────────────────────────────────────────────────

def calcular_frontera(Sigma, mu, n_puntos=300, lb_cdi=0.02, ub=0.70,
                      n_cdi=4, L1=None, V0=None):
    """
    Frontera eficiente con restricciones mínimas:
    - pesos >= 0, suman 1
    - fondo monetario (idx 0) >= L(1)/V0 para cubrir flujo año 1
    - sin restricción de diversificación en RV
    """
    from scipy.optimize import minimize as sp_min

    n_act      = len(mu)
    ret_target = np.linspace(mu.min()*1.001, mu.max()*0.999, n_puntos)

    # límite inferior fondo monetario
    lb_vec = np.zeros(n_act)
    ub_vec = np.ones(n_act)

    if L1 is not None and V0 is not None and V0 > 0:
        lb_vec[0] = min(float(L1 / V0), 0.30)   # monetario >= flujo año 1 / V0
    else:
        lb_vec[0] = lb_cdi

    # resto CDI: mínimo pequeño para evitar soluciones degeneradas
    for i in range(1, n_cdi):
        lb_vec[i] = 1e-6

    # RV: sin restricción mínima
    for i in range(n_cdi, n_act):
        lb_vec[i] = 1e-6

    vol_front = []
    ret_front = []
    w_front   = []

    for r_t in ret_target:
        def obj_qp(w):
            return float(w @ Sigma @ w)

        def grad_qp(w):
            return 2 * Sigma @ w

        constraints = [
            {"type": "eq",   "fun": lambda w: w.sum() - 1},
            {"type": "ineq", "fun": lambda w: w @ mu - r_t},
        ]
        bounds = [(lb_vec[i], ub_vec[i]) for i in range(n_act)]
        w0     = np.ones(n_act) / n_act
        w0[0]  = max(w0[0], lb_vec[0])
        w0     = w0 / w0.sum()

        try:
            res = sp_min(obj_qp, w0, jac=grad_qp, method="SLSQP",
                         bounds=bounds, constraints=constraints,
                         options={"maxiter": 500, "ftol": 1e-10})
            if res.success and res.fun >= 0:
                vol_front.append(float(np.sqrt(res.fun)))
                ret_front.append(float(res.x @ mu))
                w_front.append(res.x.tolist())
        except Exception:
            logger.debug("Punto de frontera no convergió para r_t=%.4f", r_t)
            continue

    if not vol_front:
        return None

    vol_front = np.array(vol_front)
    ret_front = np.array(ret_front)
    w_front   = np.array(w_front)

    idx_sort  = np.argsort(vol_front)
    vol_front = vol_front[idx_sort]
    ret_front = ret_front[idx_sort]
    w_front   = w_front[idx_sort]

    eficiente = np.concatenate([[True], np.diff(ret_front) >= 0])
    vol_front = vol_front[eficiente]
    ret_front = ret_front[eficiente]
    w_front   = w_front[eficiente]

    return {
        "vol": vol_front,
        "ret": ret_front,
        "w":   w_front,
    }


def cartera_mismo_riesgo(frontera, vol_objetivo):
    """Encuentra la cartera en la frontera con volatilidad más cercana a vol_objetivo."""
    idx = int(np.argmin(np.abs(frontera["vol"] - vol_objetivo)))
    return {
        "vol": float(frontera["vol"][idx]),
        "ret": float(frontera["ret"][idx]),
        "w":   frontera["w"][idx].tolist(),
    }


def cartera_minima_varianza(frontera):
    idx = int(np.argmin(frontera["vol"]))
    return {
        "vol": float(frontera["vol"][idx]),
        "ret": float(frontera["ret"][idx]),
        "w":   frontera["w"][idx].tolist(),
    }


def cartera_tangente(frontera, rf=0.03):
    sharpe = (frontera["ret"] - rf) / frontera["vol"]
    idx    = int(np.argmax(sharpe))
    return {
        "vol":    float(frontera["vol"][idx]),
        "ret":    float(frontera["ret"][idx]),
        "w":      frontera["w"][idx].tolist(),
        "sharpe": float(sharpe[idx]),
    }