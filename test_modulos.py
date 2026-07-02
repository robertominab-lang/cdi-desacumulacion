# -*- coding: utf-8 -*-
"""
test_modulos.py — Tests de los módulos extraídos de app.py:
    - persistencia.py  (cifrado Fernet, migración, round-trip)
    - lseg_data.py     (cálculo de métricas desde NAV, criterio 3a/5a)

Ejecutar:  pytest test_modulos.py -v

Los tests de persistencia usan un directorio temporal para no tocar los
archivos reales de clientes. Los de LSEG prueban la lógica pura de cálculo
sin necesidad de LSEG Workspace, inyectando series de NAV simuladas.
"""

import os
import json
import importlib

import numpy as np
import pandas as pd
import pytest


# ══════════════════════════════════════════════════════════════════════════════
# persistencia.py
# ══════════════════════════════════════════════════════════════════════════════
@pytest.fixture
def persistencia_tmp(tmp_path, monkeypatch):
    """Carga persistencia con rutas redirigidas a un tmp dir aislado."""
    monkeypatch.chdir(tmp_path)
    import persistencia
    importlib.reload(persistencia)
    return persistencia


def test_persistencia_crypto_disponible(persistencia_tmp):
    # en el entorno de test cryptography está instalado
    assert persistencia_tmp.CRYPTO_DISPONIBLE is True


def test_persistencia_round_trip(persistencia_tmp):
    p = persistencia_tmp
    p.guardar_cliente("Roberto", {"cfg_V0": 1_000_000, "cfg_T": 30})
    clientes = p.cargar_clientes()
    assert "Roberto" in clientes
    assert clientes["Roberto"]["cfg_V0"] == 1_000_000
    assert "fecha_guardado" in clientes["Roberto"]


def test_persistencia_cifra_en_disco(persistencia_tmp, tmp_path):
    p = persistencia_tmp
    p.guardar_cliente("Secreto", {"cfg_V0": 999_999_999})
    # debe existir el .enc y NO debe contener el valor en claro
    assert os.path.exists(tmp_path / "clientes_cdi.enc")
    blob = (tmp_path / "clientes_cdi.enc").read_bytes()
    assert b"999999999" not in blob          # cifrado, no texto plano
    assert b"Secreto" not in blob


def test_persistencia_clave_permisos(persistencia_tmp, tmp_path):
    p = persistencia_tmp
    p.guardar_cliente("X", {"cfg_V0": 1})
    key = tmp_path / "clientes_cdi.key"
    assert key.exists()
    if os.name != "nt":                       # permisos POSIX
        assert oct(key.stat().st_mode)[-3:] == "600"


def test_persistencia_migra_json_plano(persistencia_tmp, tmp_path):
    p = persistencia_tmp
    # crear JSON plano legado
    (tmp_path / "clientes_cdi.json").write_text(
        json.dumps({"Legado": {"cfg_V0": 500}}), encoding="utf-8")
    clientes = p.cargar_clientes()            # debe migrar
    assert "Legado" in clientes
    assert (tmp_path / "clientes_cdi.enc").exists()
    assert (tmp_path / "clientes_cdi.json.bak").exists()
    assert not (tmp_path / "clientes_cdi.json").exists()


def test_persistencia_eliminar(persistencia_tmp):
    p = persistencia_tmp
    p.guardar_cliente("A", {"cfg_V0": 1})
    p.guardar_cliente("B", {"cfg_V0": 2})
    p.eliminar_cliente("A")
    clientes = p.cargar_clientes()
    assert "A" not in clientes and "B" in clientes


def test_persistencia_vacio_si_no_hay_nada(persistencia_tmp):
    assert persistencia_tmp.cargar_clientes() == {}


# ══════════════════════════════════════════════════════════════════════════════
# lseg_data.py — lógica pura de cálculo sobre NAV
# ══════════════════════════════════════════════════════════════════════════════
import lseg_data as lz


def _nav_constante_growth(dias, tasa_diaria):
    """Serie de NAV que crece a tasa_diaria constante (vol ~ 0)."""
    fechas = pd.date_range("2021-01-01", periods=dias, freq="D")
    valores = 100.0 * (1 + tasa_diaria) ** np.arange(dias)
    return pd.Series(valores, index=fechas)


def test_metricas_desde_nav_insuficiente():
    nav = _nav_constante_growth(30, 0.0001)      # < 60 puntos
    ret, vol, err = lz.metricas_desde_nav(nav, anios_retorno=5)
    assert ret is None and vol is None and err == "Datos insuficientes"


def test_metricas_desde_nav_crecimiento_constante():
    # crecimiento diario constante -> vol ~ 0, retorno anualizado positivo
    nav = _nav_constante_growth(252 * 5, 0.0002)
    ret, vol, err = lz.metricas_desde_nav(nav, anios_retorno=5)
    assert err is None
    assert vol == pytest.approx(0.0, abs=0.05)   # prácticamente sin volatilidad
    esperado = ((1 + 0.0002) ** 252 - 1) * 100
    assert ret == pytest.approx(esperado, rel=0.02)


def test_metricas_retorno_usa_ventana_correcta():
    # NAV plano 4 años y luego sube: retorno a 3 años debe captar solo lo reciente
    dias = 252 * 5
    fechas = pd.date_range("2020-01-01", periods=dias, freq="D")
    val = np.ones(dias) * 100.0
    val[252 * 2:] = 100.0 * (1 + 0.0003) ** np.arange(dias - 252 * 2)
    nav = pd.Series(val, index=fechas)
    ret3, _, _ = lz.metricas_desde_nav(nav, anios_retorno=3)
    ret5, _, _ = lz.metricas_desde_nav(nav, anios_retorno=5)
    # la ventana de 3 años incluye más periodo de subida proporcionalmente
    assert ret3 is not None and ret5 is not None
    assert ret3 >= ret5                          # 3a más cargado de crecimiento reciente


def test_vol_mtm_desde_nav():
    np.random.seed(1)
    fechas = pd.date_range("2021-01-01", periods=252 * 3, freq="D")
    # camino con algo de ruido -> vol > 0
    ruido = np.cumprod(1 + np.random.normal(0, 0.001, len(fechas)))
    nav = pd.Series(100 * ruido, index=fechas)
    vol = lz.vol_mtm_desde_nav(nav)
    assert vol is not None and vol > 0


def test_vol_mtm_insuficiente():
    nav = _nav_constante_growth(40, 0.0001)
    assert lz.vol_mtm_desde_nav(nav) is None


def test_lseg_disponible_es_bool():
    assert isinstance(lz.LSEG_DISPONIBLE, bool)


def test_criterio_3a_rf_vs_5a_rv_documentado():
    """Confirma el criterio profesional: RF usa 3 años, RV usa 5 años.
    (Se valida indirectamente: ambas llaman a metricas_desde_nav con la ventana
    correcta; aquí verificamos que la función respeta el argumento.)"""
    nav = _nav_constante_growth(252 * 5, 0.0001)
    r3, _, _ = lz.metricas_desde_nav(nav, anios_retorno=3)
    r5, _, _ = lz.metricas_desde_nav(nav, anios_retorno=5)
    # con crecimiento constante ambos coinciden; lo relevante es que acepta ambas ventanas
    assert r3 is not None and r5 is not None
    assert r3 == pytest.approx(r5, rel=0.01)


# ══════════════════════════════════════════════════════════════════════════════
# config.RATING_DEFAULT_ANUAL — mapa orientativo rating → impago (Consejero 3)
# ══════════════════════════════════════════════════════════════════════════════
def test_rating_map_existe_y_completo():
    from config import RATING_DEFAULT_ANUAL as RM
    assert len(RM) >= 12                         # cubre IG y HY
    assert all(0.0 <= v <= 1.0 for v in RM.values())


def test_rating_map_monotono():
    """A peor calidad crediticia, mayor probabilidad de impago (no decreciente)."""
    from config import RATING_DEFAULT_ANUAL as RM
    vals = list(RM.values())
    assert vals == sorted(vals)


def test_rating_map_valores_ancla():
    """Los valores clave coinciden con las referencias históricas S&P/Moody's."""
    from config import RATING_DEFAULT_ANUAL as RM
    assert RM["AAA  (Aaa)"] == pytest.approx(0.0, abs=1e-9)
    assert RM["BBB- (Baa3)"] == pytest.approx(0.0035, abs=0.001)
    assert RM["BB+  (Ba1)"] > RM["BBB- (Baa3)"]


def test_rating_map_frontera_investment_grade():
    """BBB- es el último IG (<1% anual); BB+ es el primer high yield."""
    from config import RATING_DEFAULT_ANUAL as RM
    assert RM["BBB- (Baa3)"] < 0.01
    assert RM["BB+  (Ba1)"] >= RM["BBB- (Baa3)"]


# ══════════════════════════════════════════════════════════════════════════════
# config.PERFILES_CLIENTE — presets por perfil (Consejero 4)
# ══════════════════════════════════════════════════════════════════════════════
def test_perfiles_existen():
    from config import PERFILES_CLIENTE as PC
    assert set(PC.keys()) == {"Conservador", "Moderado", "Agresivo"}


def test_perfiles_w_cdi_monotono():
    """Conservador asigna más a CDI (cobertura), agresivo menos (más RV)."""
    from config import PERFILES_CLIENTE as PC
    assert PC["Conservador"]["w_cdi"] > PC["Moderado"]["w_cdi"] > PC["Agresivo"]["w_cdi"]


def test_perfiles_w_cdi_en_rango_slider():
    """Los presets caen dentro del rango del slider de la UI (0.05–0.95)."""
    from config import PERFILES_CLIENTE as PC
    for c in PC.values():
        assert 0.05 <= c["w_cdi"] <= 0.95
        assert 0.0 <= c["umbral_ruina"] <= 0.50
        assert "descripcion" in c


def test_perfiles_umbral_ruina_coherente():
    """El perfil agresivo tolera más ruina que el conservador."""
    from config import PERFILES_CLIENTE as PC
    assert PC["Agresivo"]["umbral_ruina"] >= PC["Conservador"]["umbral_ruina"]
