# -*- coding: utf-8 -*-
"""
test_modelo.py — Suite de tests del motor CDI (pytest)
Ejecutar:  pytest test_modelo.py -v

Cubre las invariantes que el consejo LLM-Council pidió blindar:
  - Conservación de patrimonio (flujos que entran = salen)
  - Calibración de medias CDI (flotante y a término) y RV (t-Student)
  - Semántica del Vasicek: reversión a mu y vol estacionaria = vol del fondo
  - Convergencia exacta de fondos a término en su vencimiento
  - Monotonía de prob_ruina respecto al flujo
  - Reproducibilidad por semilla y common random numbers (shocks compartidos)
"""

import numpy as np
import pytest

import modelo as m


# ──────────────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def params_base():
    return {
        "T": 20, "N": 20_000, "V0": 1_000_000.0,
        "inflacion": 0.02, "flujo_pct": 0.05, "flujo_monto": None,
        "moneda": "EUR", "ciclo": 8, "rf": 0.03,
        "rec_retorno": 0.025, "rec_vol": 0.007,
        "subfondos_cdi": [
            {"nombre": "Monetario", "retorno": 0.018, "vol": 0.005,
             "proporcion": 1, "anios": [1], "a_termino": False},
            {"nombre": "Flujo 2", "retorno": 0.024, "vol": 0.009,
             "proporcion": 1, "anios": [2], "a_termino": True},
            {"nombre": "Flujo 3", "retorno": 0.026, "vol": 0.013,
             "proporcion": 1, "anios": [3], "a_termino": True},
        ],
        "subfondos_rv": [
            {"nombre": "RV 1", "retorno": 0.08, "vol": 0.16, "peso": 1.0},
        ],
        "corr_rv": [[1.0]],
        "corr_cdi": [[1.0, 0.35, 0.35], [0.35, 1.0, 0.5], [0.35, 0.5, 1.0]],
        "corr_cdi_rv": [[0.16], [0.16], [0.16]],
        "rv_nu": 6,
        "vasicek_activo": False,
        "vasicek_kappa": 0.20, "vasicek_sigma": 0.015,
        "obj_tipo": "inflacion", "obj_monto": 0,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Construcción de flujos
# ──────────────────────────────────────────────────────────────────────────────
def test_flujos_indexados_inflacion():
    L = m.construir_flujos(1_000_000, 0.05, None, 0.02, 5)
    assert L[0] == pytest.approx(50_000)
    assert L[4] == pytest.approx(50_000 * 1.02 ** 4)


def test_flujos_monto_fijo_prevalece():
    L = m.construir_flujos(1_000_000, 0.05, 30_000, 0.02, 3)
    assert L[0] == pytest.approx(30_000)         # monto fijo ignora el pct
    assert L[2] == pytest.approx(30_000 * 1.02 ** 2)


# ──────────────────────────────────────────────────────────────────────────────
# [3.1] Tasa de descuento del VP de necesidades (libre de riesgo, no realizada)
# ──────────────────────────────────────────────────────────────────────────────
def test_necesidad_vp_descuenta_a_tasa_desc():
    """El VP usa tasa_desc, no el retorno realizado de la recaudación."""
    L = np.array([0.0, 100.0, 100.0, 100.0])
    vp = m.calcular_necesidad_vp(1, L, ciclo=2, T=4, tasa_desc=0.03)
    esperado = 100.0 / 1.03 + 100.0 / 1.03 ** 2     # dos flujos del próximo ciclo
    assert vp == pytest.approx(esperado, rel=1e-9)


def test_necesidad_vp_mayor_con_tasa_menor():
    """A menor tasa de descuento, mayor VP (más exigente en cobertura)."""
    L = np.array([0.0, 100.0, 100.0, 100.0])
    vp_alta = m.calcular_necesidad_vp(1, L, ciclo=2, T=4, tasa_desc=0.08)
    vp_baja = m.calcular_necesidad_vp(1, L, ciclo=2, T=4, tasa_desc=0.01)
    assert vp_baja > vp_alta


def test_necesidad_vp_acepta_array_por_escenario():
    L = np.array([0.0, 100.0, 100.0])
    tasa = np.array([0.02, 0.05, 0.10])
    vp = m.calcular_necesidad_vp(1, L, ciclo=2, T=3, tasa_desc=tasa)
    assert vp.shape == (3,)
    assert vp[0] > vp[2]      # menor tasa -> mayor VP


def test_necesidad_vp_tasa_negativa_se_pisa_a_cero():
    L = np.array([0.0, 100.0])
    vp = m.calcular_necesidad_vp(1, L, ciclo=1, T=2, tasa_desc=-0.05)
    assert vp == pytest.approx(100.0)   # tasa<0 se pisa a 0 -> sin descuento


# ──────────────────────────────────────────────────────────────────────────────
# Sigma global: PSD y simetría
# ──────────────────────────────────────────────────────────────────────────────
def test_sigma_global_psd_simetrica(params_base):
    S = m.construir_sigma_global(
        params_base["subfondos_cdi"], params_base["subfondos_rv"],
        params_base["corr_cdi"], params_base["corr_rv"], params_base["corr_cdi_rv"])
    assert np.allclose(S, S.T)
    assert np.linalg.eigvalsh(S).min() >= -1e-10   # PSD tras reparación


def test_nearest_spd_repara():
    # Matriz claramente no-PSD
    A = np.array([[1.0, 0.99, 0.99], [0.99, 1.0, -0.99], [0.99, -0.99, 1.0]])
    B = m.nearest_spd(A)
    assert np.linalg.cholesky(B) is not None        # no lanza
    assert np.allclose(B, B.T)


# ──────────────────────────────────────────────────────────────────────────────
# Calibración de retornos CDI
# ──────────────────────────────────────────────────────────────────────────────
def test_cdi_flotante_media_calibrada(params_base):
    sub = [{"nombre": "F", "retorno": 0.04, "vol": 0.01,
            "proporcion": 1, "anios": [1], "a_termino": False}]
    np.random.seed(1)
    r = m._r_cdi_con_mtm(sub, ciclo_max=10, N=200_000, params={"vasicek_activo": False})
    assert r[0].mean() == pytest.approx(0.04, abs=0.001)
    assert r[0].std() == pytest.approx(0.01, abs=0.001)


def test_cdi_a_termino_converge_exacto(params_base):
    # Un fondo a término debe llegar EXACTAMENTE a (1+mu)^t_venc acumulado
    sub = [{"nombre": "T", "retorno": 0.03, "vol": 0.02,
            "proporcion": 1, "anios": [4], "a_termino": True}]
    np.random.seed(2)
    r = m._r_cdi_con_mtm(sub, ciclo_max=4, N=50_000, params={"vasicek_activo": False})
    acum = np.cumprod(1 + r[0], axis=0)
    objetivo = (1 + 0.03) ** 4
    assert np.allclose(acum[-1], objetivo, rtol=1e-9)   # convergencia determinista


def test_cdi_a_termino_sin_vol_es_constante():
    sub = [{"nombre": "T0", "retorno": 0.03, "vol": 0.0,
            "proporcion": 1, "anios": [3], "a_termino": True}]
    r = m._r_cdi_con_mtm(sub, ciclo_max=5, N=1000, params={"vasicek_activo": False})
    assert np.allclose(r[0], 0.03)


def test_cdi_a_termino_mtm_intermedio_acotado():
    """[2.2] Los retornos MtM intermedios de un fondo a término no deben oscilar
    sin límite: se acotan a ~[mu-4σ, mu+4σ] y a un piso duro de -60%."""
    sub = [{"nombre": "T", "retorno": 0.03, "vol": 0.05,
            "proporcion": 1, "anios": [6], "a_termino": True}]
    np.random.seed(11)
    r = m._r_cdi_con_mtm(sub, ciclo_max=6, N=100_000, params={"vasicek_activo": False})
    intermedios = r[0][:-1]            # excluye el año de vencimiento (ajustado)
    assert intermedios.min() >= -0.60 - 1e-9      # piso duro respetado
    # ninguna oscilación intermedia absurda (> +100% en un año)
    assert intermedios.max() < 1.0


def test_cdi_a_termino_mtm_dispersion_tipica_acotada():
    """[Consejo 1 → 10] La DISPERSIÓN típica (std) del MtM intermedio debe ser
    coherente con la volatilidad configurada del fondo, no solo respetar los
    límites absolutos. Empíricamente std ≈ 0,67–0,85·vol (decrece con el plazo);
    se exige que quede dentro de [0,3·vol, 1,5·vol] para descartar tanto una
    varianza absurda como un MtM degenerado a casi-constante."""
    for vol in (0.02, 0.05, 0.10, 0.18):
        for t_venc in (3, 5, 8):
            sub = [{"nombre": "T", "retorno": 0.04, "vol": vol,
                    "proporcion": 1, "anios": [t_venc], "a_termino": True}]
            np.random.seed(42)
            r = m._r_cdi_con_mtm(sub, ciclo_max=t_venc, N=60_000,
                                 params={"vasicek_activo": False})
            std_interm = float(r[0][:-1].std())
            assert 0.30 * vol <= std_interm <= 1.50 * vol, (
                f"vol={vol}, t_venc={t_venc}: std intermedia {std_interm:.4f} "
                f"fuera de [{0.30*vol:.4f}, {1.50*vol:.4f}]")


def test_cdi_a_termino_converge_pese_a_la_cota():
    """La cota MtM no rompe la convergencia exacta al vencimiento."""
    sub = [{"nombre": "T", "retorno": 0.04, "vol": 0.06,
            "proporcion": 1, "anios": [5], "a_termino": True}]
    np.random.seed(12)
    r = m._r_cdi_con_mtm(sub, ciclo_max=5, N=40_000, params={"vasicek_activo": False})
    acum = np.cumprod(1 + r[0], axis=0)
    assert np.allclose(acum[-1], (1 + 0.04) ** 5, rtol=1e-9)


def test_cdi_a_termino_dispersion_intermedia_acotada():
    """[Consejo C1] La dispersión TÍPICA (std) de los retornos MtM intermedios
    de un fondo a término debe ser proporcional a la vol del fondo (no solo
    estar dentro de los límites absolutos). Empíricamente std ≈ 0,71·vol; se
    exige que quede holgadamente por debajo de 1,5·vol para descartar varianzas
    absurdas año a año dentro de las bandas."""
    for vol in (0.05, 0.10, 0.18):
        sub = [{"nombre": "T", "retorno": 0.05, "vol": vol,
                "proporcion": 1, "anios": [6], "a_termino": True}]
        np.random.seed(11)
        r = m._r_cdi_con_mtm(sub, ciclo_max=6, N=80_000,
                             params={"vasicek_activo": False})
        std_inter = r[0][:-1].std()          # excluye el año de vencimiento
        assert std_inter < 1.5 * vol         # cota superior de dispersión
        assert std_inter > 0.3 * vol         # no degenera a cero (sí hay MtM)
        # coherencia con la relación empírica observada (~0,71·vol)
        assert abs(std_inter / vol - 0.71) < 0.20


# ──────────────────────────────────────────────────────────────────────────────
# [3.2] Riesgo de crédito / impago en fondos a término
# ──────────────────────────────────────────────────────────────────────────────
def test_default_cero_no_cambia_nada():
    """prob_default=0 (o ausente) deja la convergencia determinista intacta."""
    sub = [{"nombre": "T", "retorno": 0.05, "vol": 0.0,
            "proporcion": 1, "anios": [4], "a_termino": True}]
    np.random.seed(1)
    r0 = m._r_cdi_con_mtm(sub, 4, 50_000, params={"vasicek_activo": False, "prob_default": 0.0})
    np.random.seed(1)
    r1 = m._r_cdi_con_mtm(sub, 4, 50_000, params={"vasicek_activo": False})
    assert np.allclose(r0[0], r1[0])
    acum = np.cumprod(1 + r0[0], axis=0)[-1]
    assert np.allclose(acum, (1.05) ** 4)         # sin haircut


def test_default_aplica_haircut_a_fraccion_correcta():
    """Con prob_default=p, aprox. p de los escenarios sufren el LGD en vencimiento."""
    sub = [{"nombre": "T", "retorno": 0.05, "vol": 0.0,
            "proporcion": 1, "anios": [5], "a_termino": True}]
    np.random.seed(2)
    r = m._r_cdi_con_mtm(sub, 5, 200_000,
                         params={"vasicek_activo": False, "prob_default": 0.10, "lgd": 0.40})
    acum = np.cumprod(1 + r[0], axis=0)[-1]
    valor_normal = (1.05) ** 5
    valor_default = valor_normal * 0.60
    frac_default = np.mean(np.isclose(acum, valor_default, rtol=1e-6))
    assert frac_default == pytest.approx(0.10, abs=0.01)
    assert acum.min() == pytest.approx(valor_default, rel=1e-6)


def test_default_con_vol_tambien_aplica():
    """El haircut también opera en fondos a término con vol intermedia."""
    sub = [{"nombre": "T", "retorno": 0.05, "vol": 0.05,
            "proporcion": 1, "anios": [5], "a_termino": True}]
    np.random.seed(3)
    r = m._r_cdi_con_mtm(sub, 5, 200_000,
                         params={"vasicek_activo": False, "prob_default": 0.20, "lgd": 0.50})
    acum = np.cumprod(1 + r[0], axis=0)[-1]
    # dos clusters: ~80% en (1.05)^5 y ~20% en la mitad
    frac_bajo = np.mean(acum < (1.05) ** 5 * 0.75)
    assert frac_bajo == pytest.approx(0.20, abs=0.02)


def test_default_aumenta_prob_ruina(params_base):
    """Activar riesgo de impago no puede REDUCIR la probabilidad de ruina."""
    p0 = dict(params_base); p0["prob_default"] = 0.0
    p1 = dict(params_base); p1["prob_default"] = 0.15; p1["lgd"] = 0.50
    r0 = m.simular(p0, 0.7, [1.0], semilla=42)
    r1 = m.simular(p1, 0.7, [1.0], semilla=42)
    ruina0 = float(np.mean(r0["V_final"] < 0))
    ruina1 = float(np.mean(r1["V_final"] < 0))
    assert ruina1 >= ruina0 - 1e-9


# ──────────────────────────────────────────────────────────────────────────────
# Semántica Vasicek (fijada para que nadie la rompa sin enterarse)
# ──────────────────────────────────────────────────────────────────────────────
def test_vasicek_revierte_a_mu():
    sub = [{"nombre": "V", "retorno": 0.0757, "vol": 0.0197,
            "proporcion": 1, "anios": [2], "a_termino": False}]
    np.random.seed(3)
    r = m._r_cdi_con_mtm(sub, ciclo_max=20, N=100_000,
                         params={"vasicek_activo": True, "vasicek_kappa": 0.20,
                                 "vasicek_sigma": 0.0})
    assert r[0].mean() == pytest.approx(0.0757, abs=0.001)


def test_vasicek_respeta_vol_individual():
    # [Fix coherencia] la vol estacionaria del proceso debe igualar la vol del
    # fondo, no una vol global homogénea. Dos fondos con vols distintas deben
    # simular con vols distintas.
    subs = [{"nombre": "A", "retorno": 0.07, "vol": 0.02,
             "proporcion": 1, "anios": [1], "a_termino": False},
            {"nombre": "B", "retorno": 0.07, "vol": 0.05,
             "proporcion": 1, "anios": [2], "a_termino": False}]
    np.random.seed(4)
    r = m._r_cdi_con_mtm(subs, ciclo_max=25, N=150_000,
                         params={"vasicek_activo": True, "vasicek_kappa": 0.20,
                                 "vasicek_sigma": 0.0})
    std_a = r[0][10:].std()   # estacionario
    std_b = r[1][10:].std()
    assert std_a == pytest.approx(0.02, abs=0.003)
    assert std_b == pytest.approx(0.05, abs=0.004)
    assert std_b > std_a * 1.8   # respeta la heterogeneidad


def test_vasicek_sigma_actua_como_suelo():
    # Si vasicek_sigma global es alto, actúa como mínimo de la vol del proceso
    sub = [{"nombre": "V", "retorno": 0.05, "vol": 0.001,
            "proporcion": 1, "anios": [2], "a_termino": False}]
    np.random.seed(5)
    r = m._r_cdi_con_mtm(sub, ciclo_max=20, N=100_000,
                         params={"vasicek_activo": True, "vasicek_kappa": 0.20,
                                 "vasicek_sigma": 0.03})
    # suelo: sigma_v=0.03 -> std estacionaria = 0.03/sqrt(2*0.2) ~ 0.0474
    assert r[0][10:].std() > 0.01   # claramente por encima de la vol nominal 0.001


# ──────────────────────────────────────────────────────────────────────────────
# RV t-Student: calibración y colas
# ──────────────────────────────────────────────────────────────────────────────
def test_rv_log_to_simple_media_calibrada():
    sub = [{"nombre": "RV", "retorno": 0.10, "vol": 0.15, "peso": 1.0}]
    np.random.seed(6)
    z = np.random.randn(1, 500_000)
    R_raw = z * 0.15 + 0.10
    R_simple = m._rv_log_to_simple(R_raw, sub)
    assert R_simple.mean() == pytest.approx(0.10, abs=0.005)
    assert (R_simple > -1.0).all()   # nunca peor que -100% por construcción


def test_rv_t_student_colas_mas_pesadas():
    sub = [{"nombre": "RV", "retorno": 0.0, "vol": 0.20, "peso": 1.0}]
    from scipy.stats import t as t_dist
    np.random.seed(7)
    n = 300_000
    z_t = t_dist.rvs(df=5, size=(1, n)) * np.sqrt((5 - 2) / 5)
    z_n = np.random.randn(1, n)
    R_t = m._rv_log_to_simple(z_t * 0.20 + 0.0, sub)
    R_n = m._rv_log_to_simple(z_n * 0.20 + 0.0, sub)
    # kurtosis de la t debe superar a la normal
    from scipy.stats import kurtosis
    assert kurtosis(R_t.ravel()) > kurtosis(R_n.ravel())


# ──────────────────────────────────────────────────────────────────────────────
# Simulación completa: invariantes
# ──────────────────────────────────────────────────────────────────────────────
def test_simular_reproducible_por_semilla(params_base):
    r1 = m.simular(params_base, 0.5, [1.0], semilla=42)
    r2 = m.simular(params_base, 0.5, [1.0], semilla=42)
    assert np.array_equal(r1["V_final"], r2["V_final"])


def test_shocks_compartidos_mismos_escenarios(params_base):
    # Con los mismos shocks, dos carteras IGUALES dan resultado idéntico;
    # esto valida que el canal de common random numbers funciona.
    sh = m.generar_shocks(params_base, semilla=99)
    r1 = m.simular(params_base, 0.5, [1.0], shocks=sh)
    r2 = m.simular(params_base, 0.5, [1.0], shocks=sh)
    assert np.array_equal(r1["V_final"], r2["V_final"])


def test_prob_ruina_monotona_en_flujo(params_base):
    # A mayor flujo de retiro, mayor probabilidad de ruina (no decreciente)
    sh = m.generar_shocks(params_base, semilla=11)
    probs = []
    for fpct in [0.03, 0.06, 0.10]:
        p = dict(params_base); p["flujo_pct"] = fpct
        # regenerar shocks con misma semilla para CRN justo
        sh = m.generar_shocks(p, semilla=11)
        r = m.simular(p, 0.5, [1.0], shocks=sh)
        probs.append(float(np.mean(r["V_final"] < 0)))
    assert probs[0] <= probs[1] <= probs[2]


def test_ruina_total_si_flujo_excede_patrimonio(params_base):
    # Flujo del 60% anual sobre un patrimonio que no puede sostenerlo -> ruina alta
    p = dict(params_base); p["flujo_pct"] = 0.60; p["T"] = 20
    r = m.simular(p, 0.5, [1.0], semilla=3)
    assert float(np.mean(r["V_final"] < 0)) > 0.5


def test_sin_flujo_patrimonio_crece(params_base):
    # Sin retiros y con activos de retorno positivo, la mediana final supera V0
    p = dict(params_base); p["flujo_pct"] = 0.0
    r = m.simular(p, 0.3, [1.0], semilla=7)
    vivos = r["V_final"][r["V_final"] >= 0]
    assert np.median(vivos) > p["V0"]


def test_w_cdi_extremos_no_rompen(params_base):
    for w in [0.05, 0.5, 0.95]:
        r = m.simular(params_base, w, [1.0], semilla=1)
        assert r["V_final"].shape[0] == params_base["N"]
        assert np.isfinite(r["V_final"][r["V_final"] >= 0]).all()


# ──────────────────────────────────────────────────────────────────────────────
# Métricas
# ──────────────────────────────────────────────────────────────────────────────
def test_metricas_objetivo_cero_prob_obj_es_complemento_ruina(params_base):
    # Con objetivo "cero", prob_obj == 1 - prob_ruina (el consejo lo señaló)
    p = dict(params_base); p["obj_tipo"] = "cero"
    r = m.simular(p, 0.5, [1.0], semilla=5)
    met = m.calcular_metricas(r, p, 0.5, [1.0])
    assert met["prob_obj"] == pytest.approx(1 - met["prob_ruina"], abs=1e-9)


def test_metricas_objetivo_inflacion(params_base):
    p = dict(params_base); p["obj_tipo"] = "inflacion"
    r = m.simular(p, 0.5, [1.0], semilla=5)
    met = m.calcular_metricas(r, p, 0.5, [1.0])
    assert met["V_obj"] == pytest.approx(p["V0"] * (1 + p["inflacion"]) ** p["T"])
    assert 0.0 <= met["prob_obj"] <= 1.0


def test_metricas_percentiles_ordenados(params_base):
    r = m.simular(params_base, 0.5, [1.0], semilla=5)
    met = m.calcular_metricas(r, params_base, 0.5, [1.0])
    assert met["p5"] <= met["p50"] <= met["p95"]


def test_metricas_sharpe_con_sigma(params_base):
    S = m.construir_sigma_global(
        params_base["subfondos_cdi"], params_base["subfondos_rv"],
        params_base["corr_cdi"], params_base["corr_rv"], params_base["corr_cdi_rv"])
    r = m.simular(params_base, 0.5, [1.0], semilla=5)
    met = m.calcular_metricas(r, params_base, 0.5, [1.0],
                              Sigma_global=S,
                              subfondos_cdi=params_base["subfondos_cdi"],
                              subfondos_rv=params_base["subfondos_rv"])
    assert met["ret_exp"] is not None and met["vol_exp"] > 0
    assert met["sharpe"] is not None


# ──────────────────────────────────────────────────────────────────────────────
# Déficit CDI y flujo máximo
# ──────────────────────────────────────────────────────────────────────────────
def test_deficit_cdi_no_negativo(params_base):
    d = m.calcular_deficit_cdi(params_base, 0.5, semilla=1)
    assert (d >= 0).all()
    assert d.shape[0] == params_base["N"]


def test_flujo_max_decrece_con_umbral_estricto(params_base):
    p = dict(params_base); p["opt_N"] = 2_000
    f_laxo    = m.calcular_flujo_max(p, 0.5, [1.0], umbral_ruina=0.10, semilla=1)
    f_estricto = m.calcular_flujo_max(p, 0.5, [1.0], umbral_ruina=0.01, semilla=1)
    assert f_laxo is None or f_estricto is None or f_estricto <= f_laxo + 1e-6


# ──────────────────────────────────────────────────────────────────────────────
# Helpers de refactor (rebalanceo / separación) — comportamiento puro
# ──────────────────────────────────────────────────────────────────────────────
def test_separar_monetario_respeta_flujo():
    N = 5
    recaud = np.full(N, 100.0)
    mone   = np.zeros(N)
    vivo   = np.ones(N, dtype=bool)
    L      = np.array([0, 30.0, 0, 0])
    rec2, mon2 = m._separar_monetario(recaud, mone, vivo, t=1, L=L, T=4)
    assert np.allclose(mon2, 30.0)            # separa L[1]
    assert np.allclose(rec2, 70.0)            # lo resta de recaudación
    assert np.allclose(rec2 + mon2, recaud)   # conservación


def test_separar_monetario_limitado_por_recaudacion():
    N = 3
    recaud = np.array([10.0, 50.0, 100.0])
    mone   = np.zeros(N)
    vivo   = np.ones(N, dtype=bool)
    L      = np.array([0, 40.0, 0])
    rec2, mon2 = m._separar_monetario(recaud, mone, vivo, t=1, L=L, T=3)
    # no puede separar más de lo que hay en recaudación
    assert mon2[0] == pytest.approx(10.0)
    assert mon2[1] == pytest.approx(40.0)
    assert (rec2 >= -1e-9).all()
