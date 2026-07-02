# -*- coding: utf-8 -*-
"""
test_run.py — Tests de la orquestación pura (run.ejecutar_modelo).
Ejecutar:  pytest test_run.py -v
"""

import numpy as np
import pytest

import run


@pytest.fixture
def params():
    return {
        "T": 16, "N": 3_000, "V0": 1_000_000.0,
        "inflacion": 0.02, "flujo_pct": 0.04, "flujo_monto": None,
        "tasa_desc": 0.025, "ciclo": 8, "rf": 0.03,
        "rec_retorno": 0.025, "rec_vol": 0.007,
        "subfondos_cdi": [
            {"nombre": "Monetario", "retorno": 0.018, "vol": 0.005, "proporcion": 1, "anios": [1], "a_termino": False},
            {"nombre": "F2", "retorno": 0.024, "vol": 0.009, "proporcion": 1, "anios": [2], "a_termino": True},
            {"nombre": "F3", "retorno": 0.030, "vol": 0.013, "proporcion": 1, "anios": [3], "a_termino": True},
        ],
        "subfondos_rv": [{"nombre": "RV 1", "retorno": 0.085, "vol": 0.16, "peso": 1.0}],
        "corr_rv": [[1.0]],
        "corr_cdi": [[1.0, 0.35, 0.35], [0.35, 1.0, 0.5], [0.35, 0.5, 1.0]],
        "corr_cdi_rv": [[0.16], [0.16], [0.16]],
        "rv_nu": 6, "vasicek_activo": False,
        "vasicek_kappa": 0.20, "vasicek_sigma": 0.015,
        "obj_tipo": "inflacion", "obj_monto": 0,
        "opt_N": 1_500, "opt_vol_max": 0.12, "opt_vol_cdi": 0.0021,
        "opt_lb_rv_prop": 0.0, "opt_ub_rv_prop": 1.0,
        "opt_umbral_ruina": 0.05, "umbral_flujo_max": 0.01,
        "prob_default": 0.0, "lgd": 0.40,
    }


def test_ejecutar_devuelve_claves_esperadas(params):
    out = run.ejecutar_modelo(params, 0.5, [1.0], opt_activa=True, semilla=42)
    for k in ["Sigma_global", "shocks_shared", "semilla_usada",
              "resultado_base", "metricas_base", "deficit_base",
              "resultado_opt", "metricas_opt", "w_cdi_opt", "w_rv_prop_opt",
              "frontera", "flujo_max_base", "flujo_max_opt", "params",
              "retornos_export"]:
        assert k in out, f"falta clave {k}"


def test_ejecutar_reproducible_por_semilla(params):
    o1 = run.ejecutar_modelo(params, 0.5, [1.0], opt_activa=True, semilla=7)
    o2 = run.ejecutar_modelo(params, 0.5, [1.0], opt_activa=True, semilla=7)
    assert np.array_equal(o1["resultado_base"]["V_final"],
                          o2["resultado_base"]["V_final"])
    assert np.array_equal(o1["resultado_opt"]["V_final"],
                          o2["resultado_opt"]["V_final"])


def test_progress_callback_llega_a_uno(params):
    fracs = []
    run.ejecutar_modelo(params, 0.5, [1.0], opt_activa=True, semilla=1,
                        progress=lambda f, t="": fracs.append(f))
    assert fracs[-1] == pytest.approx(1.0)
    assert all(0.0 <= f <= 1.0 for f in fracs)
    assert fracs == sorted(fracs)            # monótono no decreciente


def test_sin_optimizacion_opt_igual_a_base(params):
    out = run.ejecutar_modelo(params, 0.5, [1.0], opt_activa=False, semilla=3)
    assert out["w_cdi_opt"] == pytest.approx(0.5)
    assert out["w_rv_prop_opt"] == [1.0]
    # con los mismos shocks y misma cartera, Base y Óptimo coinciden
    assert np.array_equal(out["resultado_base"]["V_final"],
                          out["resultado_opt"]["V_final"])


def test_sigma_global_psd(params):
    out = run.ejecutar_modelo(params, 0.5, [1.0], opt_activa=False, semilla=1)
    S = out["Sigma_global"]
    assert np.allclose(S, S.T)
    assert np.linalg.eigvalsh(S).min() >= -1e-9


def test_optimo_respeta_vol_max(params):
    out = run.ejecutar_modelo(params, 0.5, [1.0], opt_activa=True, semilla=11)
    assert out["metricas_opt"]["vol_exp"] <= params["opt_vol_max"] + 0.02


def test_metricas_percentiles_ordenados(params):
    out = run.ejecutar_modelo(params, 0.5, [1.0], opt_activa=True, semilla=5)
    for clave in ["metricas_base", "metricas_opt"]:
        m = out[clave]
        assert m["p5"] <= m["p50"] <= m["p95"]


def test_default_aumenta_ruina_via_run(params):
    p0 = dict(params); p0["prob_default"] = 0.0
    p1 = dict(params); p1["prob_default"] = 0.15; p1["lgd"] = 0.5
    o0 = run.ejecutar_modelo(p0, 0.7, [1.0], opt_activa=False, semilla=9)
    o1 = run.ejecutar_modelo(p1, 0.7, [1.0], opt_activa=False, semilla=9)
    r0 = float(np.mean(o0["resultado_base"]["V_final"] < 0))
    r1 = float(np.mean(o1["resultado_base"]["V_final"] < 0))
    assert r1 >= r0 - 1e-9


def test_retornos_export_shapes(params):
    out = run.ejecutar_modelo(params, 0.5, [1.0], opt_activa=False, semilla=2)
    rex = out["retornos_export"]
    K, T, N = len(params["subfondos_cdi"]), params["T"], params["N"]
    assert rex["r_cdi_sim"].shape == (K, T, N)
    assert rex["r_rv_port"].shape == (T, N)
