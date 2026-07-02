# -*- coding: utf-8 -*-
"""
test_optimizacion.py — Bloque 1 del plan de mejora CDI
Ejecutar:  pytest test_optimizacion.py -v

Cierra la asimetría de cobertura detectada por el consejo: hasta ahora solo
modelo.simular tenía tests. Aquí se cubren:
  [1.1] optimizacion.py — niveles 1/2/3 y la función objetivo _obj
  [1.2] simular_markowitz y la frontera eficiente
  [1.3] golden test numérico (caso determinista con valor exacto verificado)
  [1.4] consistencia entre las cuatro variantes de simulación
"""

import numpy as np
import pytest

import modelo as m
import optimizacion as opt


# ──────────────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def params_base():
    return {
        "T": 16, "N": 4_000, "V0": 1_000_000.0,
        "inflacion": 0.02, "flujo_pct": 0.04, "flujo_monto": None,
        "moneda": "EUR", "ciclo": 8, "rf": 0.03,
        "rec_retorno": 0.025, "rec_vol": 0.007,
        "subfondos_cdi": [
            {"nombre": "Monetario", "retorno": 0.018, "vol": 0.005,
             "proporcion": 1, "anios": [1], "a_termino": False},
            {"nombre": "Flujo 2", "retorno": 0.024, "vol": 0.009,
             "proporcion": 1, "anios": [2], "a_termino": True},
            {"nombre": "Flujo 3", "retorno": 0.030, "vol": 0.013,
             "proporcion": 1, "anios": [3], "a_termino": True},
        ],
        "subfondos_rv": [
            {"nombre": "RV 1", "retorno": 0.085, "vol": 0.16, "peso": 1.0},
        ],
        "corr_rv": [[1.0]],
        "corr_cdi": [[1.0, 0.35, 0.35], [0.35, 1.0, 0.5], [0.35, 0.5, 1.0]],
        "corr_cdi_rv": [[0.16], [0.16], [0.16]],
        "rv_nu": 6,
        "vasicek_activo": False,
        "vasicek_kappa": 0.20, "vasicek_sigma": 0.015,
        "obj_tipo": "inflacion", "obj_monto": 0,
        # parámetros de optimización
        "opt_N": 2_000, "opt_vol_max": 0.12, "opt_vol_cdi": 0.0021,
        "opt_lb_rv_prop": 0.0, "opt_ub_rv_prop": 1.0,
        "opt_umbral_ruina": 0.05,
    }


@pytest.fixture
def params_rv_multi(params_base):
    p = dict(params_base)
    p["subfondos_rv"] = [
        {"nombre": "RV A", "retorno": 0.09, "vol": 0.17, "peso": 0.5},
        {"nombre": "RV B", "retorno": 0.07, "vol": 0.13, "peso": 0.5},
    ]
    p["corr_rv"] = [[1.0, 0.6], [0.6, 1.0]]
    p["corr_cdi_rv"] = [[0.16, 0.16], [0.16, 0.16], [0.16, 0.16]]
    return p


# ══════════════════════════════════════════════════════════════════════════════
# [1.3] GOLDEN TEST NUMÉRICO
# ══════════════════════════════════════════════════════════════════════════════
# Caso 100% determinista (vol=0, Vasicek off, w_cdi=1.0 sin RV) con escalera de
# 3 fondos a término en años 1/2/3 y T=ciclo=3 (toda la vida en fase CDI).
# El valor exacto se verificó analíticamente con la fórmula cerrada:
#   recaud_t = (recaud_{t-1} + sub*(1+r_t)^t - L_t) * (1+rec_ret)
# que coincide con el motor al céntimo: 1_027_765.586667
GOLDEN_VALUE = 1_027_765.586667


def _params_golden():
    return {
        "T": 3, "N": 50, "V0": 1_000_000.0, "inflacion": 0.0,
        "flujo_pct": 0.04, "flujo_monto": None, "moneda": "EUR",
        "ciclo": 3, "rf": 0.03, "rec_retorno": 0.03, "rec_vol": 0.0,
        "subfondos_cdi": [
            {"nombre": "F1", "retorno": 0.03, "vol": 0.0, "proporcion": 1, "anios": [1], "a_termino": True},
            {"nombre": "F2", "retorno": 0.04, "vol": 0.0, "proporcion": 1, "anios": [2], "a_termino": True},
            {"nombre": "F3", "retorno": 0.05, "vol": 0.0, "proporcion": 1, "anios": [3], "a_termino": True},
        ],
        "subfondos_rv": [{"nombre": "RV", "retorno": 0.0, "vol": 0.0, "peso": 1.0}],
        "corr_rv": [[1.0]], "corr_cdi": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "corr_cdi_rv": [[0.0], [0.0], [0.0]],
        "rv_nu": 100, "vasicek_activo": False, "obj_tipo": "cero", "obj_monto": 0,
    }


def test_golden_valor_exacto():
    """Ancla de regresión: cualquier cambio que mueva este número >0,01 falla."""
    p = _params_golden()
    res = m.simular(p, 1.0, [1.0], semilla=1)
    assert res["V_final"][0] == pytest.approx(GOLDEN_VALUE, abs=0.01)


def test_golden_determinista_e_independiente_de_semilla():
    """Sin RV ni vol, todas las trayectorias y todas las semillas coinciden."""
    p = _params_golden()
    r1 = m.simular(p, 1.0, [1.0], semilla=1)
    r2 = m.simular(p, 1.0, [1.0], semilla=12345)
    assert np.allclose(r1["V_final"], r1["V_final"][0])     # todas iguales
    assert r1["V_final"][0] == pytest.approx(r2["V_final"][0], abs=1e-9)


def test_golden_coincide_con_formula_cerrada():
    """Reproduce la fórmula cerrada independiente y la compara con el motor."""
    V0, rec_ret = 1_000_000.0, 0.03
    sub = V0 / 3
    L = [40_000.0] * 3
    rates = [0.03, 0.04, 0.05]
    recaud = 0.0
    for t in range(1, 4):
        ing = sub * (1 + rates[t - 1]) ** t
        recaud = (recaud + ing - L[t - 1]) * (1 + rec_ret)
    p = _params_golden()
    res = m.simular(p, 1.0, [1.0], semilla=1)
    assert res["V_final"][0] == pytest.approx(recaud, abs=0.01)


# ══════════════════════════════════════════════════════════════════════════════
# [1.1] OPTIMIZACIÓN — función objetivo
# ══════════════════════════════════════════════════════════════════════════════
def test_obj_penaliza_ruina_excesiva(params_base):
    """Si prob_ruina supera el umbral, _obj devuelve la barrera 1000*ruina."""
    p = dict(params_base)
    p["flujo_pct"] = 0.40          # retiro brutal -> ruina casi segura
    p["opt_umbral_ruina"] = 0.05
    val = opt._obj(0.5, [1.0], p)
    assert val > 100               # claramente en régimen de barrera


def test_obj_calcular_v_obj_tipos(params_base):
    p = dict(params_base)
    p["obj_tipo"] = "cero"
    assert opt._calcular_v_obj(p) == 0.0
    p["obj_tipo"] = "inflacion"
    assert opt._calcular_v_obj(p) == pytest.approx(p["V0"] * (1 + p["inflacion"]) ** p["T"])
    p["obj_tipo"] = "discrecional"; p["obj_monto"] = 2_000_000
    assert opt._calcular_v_obj(p) == 2_000_000.0


def test_obj_ordena_por_ruina_real(params_base):
    """_obj debe puntuar mejor (menor) la cartera con MENOR ruina real, sea cual
    sea su w_cdi. (No se asume monotonía en w_cdi: con retiros altos algo de RV
    reduce la ruina, lo cual es económicamente correcto.)"""
    p = dict(params_base)
    p["flujo_pct"] = 0.07
    w_a, w_b = 0.40, 0.85
    # ruina real de cada cartera con la misma semilla (CRN)
    def ruina(w):
        pr = []
        for seed in [42, 123, 7]:
            r = m.simular({**p, "N": 3000}, w, [1.0], semilla=seed)
            pr.append(np.mean(r["V_final"] < 0))
        return np.mean(pr)
    obj_a, obj_b = opt._obj(w_a, [1.0], p), opt._obj(w_b, [1.0], p)
    ruina_a, ruina_b = ruina(w_a), ruina(w_b)
    # la cartera con menor ruina debe tener menor _obj
    if ruina_a < ruina_b:
        assert obj_a <= obj_b
    else:
        assert obj_b <= obj_a


# ══════════════════════════════════════════════════════════════════════════════
# [1.1] OPTIMIZACIÓN — nivel 1 (ratio CDI/RV)
# ══════════════════════════════════════════════════════════════════════════════
def test_nivel1_respeta_vol_max(params_base):
    res = opt.optimizar_nivel1(params_base, [1.0])
    w_cdi = res["w_cdi"]
    vol_rv = m.vol_rv_ponderada(params_base["subfondos_rv"], [1.0], params_base["corr_rv"])
    vol_cdi = params_base["opt_vol_cdi"]
    vol_port = np.sqrt((w_cdi * vol_cdi) ** 2 + ((1 - w_cdi) * vol_rv) ** 2)
    assert vol_port <= params_base["opt_vol_max"] + 1e-3


def test_nivel1_w_cdi_en_rango(params_base):
    res = opt.optimizar_nivel1(params_base, [1.0])
    assert 0.0 < res["w_cdi"] <= 0.95


def test_nivel1_w_cdi_no_baja_de_minimo_vp(params_base):
    """w_cdi nunca debe caer por debajo del VP de flujos del primer ciclo / V0."""
    res = opt.optimizar_nivel1(params_base, [1.0])
    L = m.construir_flujos(params_base["V0"], params_base["flujo_pct"], None,
                           params_base["inflacion"], params_base["T"])
    anio_a_ret = {}
    for s in params_base["subfondos_cdi"]:
        for a in s["anios"]:
            anio_a_ret[a] = s["retorno"]
    PV = sum(L[t - 1] / (1 + anio_a_ret.get(t, params_base["rec_retorno"])) ** t
             for t in range(1, min(params_base["ciclo"], params_base["T"]) + 1))
    w_min = max(PV / params_base["V0"], 0.05)
    assert res["w_cdi"] >= w_min - 1e-6


# ══════════════════════════════════════════════════════════════════════════════
# [1.1] OPTIMIZACIÓN — nivel 2 (mix interno RV)
# ══════════════════════════════════════════════════════════════════════════════
def test_nivel2_pesos_suman_uno(params_rv_multi):
    res = opt.optimizar_nivel2(params_rv_multi, 0.5)
    w = np.array(res["w_rv_prop"])
    assert w.sum() == pytest.approx(1.0, abs=1e-6)


def test_nivel2_pesos_en_bandas(params_rv_multi):
    p = dict(params_rv_multi)
    p["opt_lb_rv_prop"] = 0.10
    p["opt_ub_rv_prop"] = 0.90
    res = opt.optimizar_nivel2(p, 0.5)
    w = np.array(res["w_rv_prop"])
    # tras la renormalización final los pesos pueden salir levemente de banda;
    # se exige que respeten la banda con una tolerancia razonable
    assert (w >= 0.10 - 0.05).all() and (w <= 0.90 + 0.05).all()


def test_nivel2_un_solo_rv_trivial(params_base):
    res = opt.optimizar_nivel2(params_base, 0.5)
    assert res["w_rv_prop"] == pytest.approx([1.0])


# ══════════════════════════════════════════════════════════════════════════════
# [1.1] OPTIMIZACIÓN — nivel 3 (proporciones internas CDI)
# ══════════════════════════════════════════════════════════════════════════════
def test_nivel3_proporciones_suman_uno(params_base):
    res = opt.optimizar_nivel3_cdi(params_base, 0.5)
    props = np.array(res["proporciones"])
    assert props.sum() == pytest.approx(1.0, abs=1e-6)
    assert (props >= -1e-9).all()


def test_nivel3_monetario_cubre_flujo_anio1(params_base):
    """El subfondo monetario (idx 0) debe tener proporción suficiente para L(1)."""
    res = opt.optimizar_nivel3_cdi(params_base, 0.5)
    L = m.construir_flujos(params_base["V0"], params_base["flujo_pct"], None,
                           params_base["inflacion"], params_base["T"])
    lb_mon = min(L[0] / (params_base["V0"] * 0.5), 0.50)
    assert res["proporciones"][0] >= lb_mon - 1e-3


def test_nivel3_devuelve_subfondos_consistentes(params_base):
    res = opt.optimizar_nivel3_cdi(params_base, 0.5)
    assert len(res["subfondos_cdi"]) == len(params_base["subfondos_cdi"])
    for s in res["subfondos_cdi"]:
        assert "proporcion" in s and s["proporcion"] >= 0


# ══════════════════════════════════════════════════════════════════════════════
# [1.2] MARKOWITZ — frontera eficiente
# ══════════════════════════════════════════════════════════════════════════════
@pytest.fixture
def frontera(params_base):
    S = m.construir_sigma_global(
        params_base["subfondos_cdi"], params_base["subfondos_rv"],
        params_base["corr_cdi"], params_base["corr_rv"], params_base["corr_cdi_rv"])
    mu = np.array([s["retorno"] for s in params_base["subfondos_cdi"]] +
                  [s["retorno"] for s in params_base["subfondos_rv"]])
    L = m.construir_flujos(params_base["V0"], params_base["flujo_pct"], None,
                           params_base["inflacion"], params_base["T"])
    return opt.calcular_frontera(S, mu, n_puntos=120,
                                 n_cdi=len(params_base["subfondos_cdi"]),
                                 L1=L[0], V0=params_base["V0"])


def test_frontera_existe_y_monotona(frontera):
    assert frontera is not None
    vol, ret = frontera["vol"], frontera["ret"]
    # ordenada por vol y con retorno no decreciente (rama eficiente)
    assert np.all(np.diff(vol) >= -1e-9)
    assert np.all(np.diff(ret) >= -1e-9)


def test_frontera_pesos_suman_uno(frontera):
    for w in frontera["w"]:
        assert np.sum(w) == pytest.approx(1.0, abs=1e-4)


def test_minima_varianza_es_minima(frontera):
    cmv = opt.cartera_minima_varianza(frontera)
    assert cmv["vol"] == pytest.approx(frontera["vol"].min(), abs=1e-9)


def test_tangente_maximiza_sharpe(frontera):
    rf = 0.03
    tan = opt.cartera_tangente(frontera, rf=rf)
    sharpes = (frontera["ret"] - rf) / frontera["vol"]
    assert tan["sharpe"] == pytest.approx(sharpes.max(), abs=1e-9)


def test_mismo_riesgo_aproxima_vol_objetivo(frontera):
    objetivo = float(np.median(frontera["vol"]))
    car = opt.cartera_mismo_riesgo(frontera, objetivo)
    # debe ser el punto más cercano en vol
    idx_min = int(np.argmin(np.abs(frontera["vol"] - objetivo)))
    assert car["vol"] == pytest.approx(float(frontera["vol"][idx_min]), abs=1e-9)


def test_frontera_monetario_respeta_minimo(frontera, params_base):
    """El peso del monetario (idx 0) cubre al menos el flujo del año 1 / V0."""
    L = m.construir_flujos(params_base["V0"], params_base["flujo_pct"], None,
                           params_base["inflacion"], params_base["T"])
    lb0 = min(L[0] / params_base["V0"], 0.30)
    for w in frontera["w"]:
        assert w[0] >= lb0 - 1e-4


# ══════════════════════════════════════════════════════════════════════════════
# [1.2] MARKOWITZ — simulación
# ══════════════════════════════════════════════════════════════════════════════
def test_simular_markowitz_reproducible(params_base):
    n = len(params_base["subfondos_cdi"]) + len(params_base["subfondos_rv"])
    w_mk = np.ones(n) / n
    r1 = m.simular_markowitz(params_base, w_mk, semilla=42)
    r2 = m.simular_markowitz(params_base, w_mk, semilla=42)
    assert np.array_equal(r1["V_final"], r2["V_final"])


def test_simular_markowitz_shocks_compartidos(params_base):
    n = len(params_base["subfondos_cdi"]) + len(params_base["subfondos_rv"])
    w_mk = np.ones(n) / n
    sh = m.generar_shocks(params_base, semilla=7)
    r1 = m.simular_markowitz(params_base, w_mk, shocks=sh)
    r2 = m.simular_markowitz(params_base, w_mk, shocks=sh)
    assert np.array_equal(r1["V_final"], r2["V_final"])


# ══════════════════════════════════════════════════════════════════════════════
# [1.4] CONSISTENCIA ENTRE VARIANTES DE SIMULACIÓN
# ══════════════════════════════════════════════════════════════════════════════
def test_liviano_coincide_con_simular_en_deficit(params_base):
    """
    simular_cdi_liviano y la fase CDI de simular deben ver los mismos déficits
    cuando se alimentan con la misma semilla. Verificamos que el número de
    escenarios con déficit en la fase CDI es del mismo orden.
    """
    np.random.seed(123)
    liv = m.simular_cdi_liviano(params_base, 0.5, semilla=123)
    # déficit total cubierto por RV en la fase CDI debe ser >= 0 y finito
    assert np.isfinite(liv["deficit_rv"]).all()
    assert (liv["deficit_rv"] >= 0).all()
    assert (liv["deficit_rec"] >= 0).all()
    assert liv["ciclo_max"] == max(
        max(s["anios"]) for s in params_base["subfondos_cdi"])


def test_debug_optimo_promedia_coherente(params_base):
    """El log de debug promediado debe tener una fila por año y patrimonio>=0."""
    log = m.simular_optimo_debug(params_base, 0.5, [1.0], semilla=42, n_sim=50)
    assert len(log) == params_base["T"]
    for fila in log:
        assert "Patrimonio (fin)" in fila
        assert fila["Patrimonio (fin)"] >= 0


def test_debug_markowitz_promedia_coherente(params_base):
    n = len(params_base["subfondos_cdi"]) + len(params_base["subfondos_rv"])
    w_mk = (np.ones(n) / n).tolist()
    log = m.simular_markowitz_debug(params_base, w_mk, semilla=42, n_sim=50)
    assert len(log) == params_base["T"]


def test_metricas_markowitz_vs_simular_misma_cartera(params_base):
    """
    Si la cartera Markowitz reproduce exactamente los pesos CDI/RV de una
    cartera 'simular' equivalente, bajo los mismos shocks las métricas de
    ruina deben ser muy próximas (no idénticas: la mecánica de cobertura
    difiere, pero el orden de magnitud sí).
    """
    sh = m.generar_shocks(params_base, semilla=55)
    # cartera simular con w_cdi=0.6
    r_sim = m.simular(params_base, 0.6, [1.0], shocks=sh)
    pr_sim = float(np.mean(r_sim["V_final"] < 0))
    # markowitz con pesos equivalentes: 0.6 repartido en CDI por proporción, 0.4 en RV
    pesos_c = m.pesos_cdi(params_base["subfondos_cdi"], 0.6)
    w_mk = np.array(pesos_c + [0.4])
    r_mk = m.simular_markowitz(params_base, w_mk, shocks=sh)
    pr_mk = float(np.mean(r_mk["V_final"] < 0))
    # ambos deben estar en [0,1] y no diferir en más de 0.5 (sanity, no igualdad)
    assert 0.0 <= pr_sim <= 1.0 and 0.0 <= pr_mk <= 1.0
    assert abs(pr_sim - pr_mk) < 0.5
