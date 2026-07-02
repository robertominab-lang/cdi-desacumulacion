# -*- coding: utf-8 -*-
"""
lseg_data.py — Obtención de datos de mercado desde LSEG Workspace.

Extraído de app.py para poder testear la lógica de procesamiento (cálculo de
retornos/volatilidades a partir del NAV, correlaciones) de forma aislada,
inyectando un proveedor de NAV simulado.

Si ``lseg.data`` no está instalado, ``LSEG_DISPONIBLE`` queda en False y la app
oculta los botones de descarga; el resto funciona con valores manuales.

Criterio profesional de cálculo (Roberto):
    - Retorno renta fija (flotante): 3 años.   Retorno renta variable: 5 años.
    - Volatilidad: siempre 5 años, anualizada con sqrt(252).
"""

import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

logger = logging.getLogger("cdi.lseg")

try:
    import lseg.data as ld
    LSEG_DISPONIBLE = True
except ImportError:
    ld = None
    LSEG_DISPONIBLE = False


def _lseg_nav_historico(ric, anios=5):
    """Descarga NAV histórico alineado por fecha. Devuelve Series con índice de fecha."""
    fecha_fin    = datetime.today().strftime("%Y-%m-%d")
    fecha_inicio = (datetime.today() - timedelta(days=365 * anios)).strftime("%Y-%m-%d")
    datos = ld.get_data(
        universe=[ric],
        fields=["TR.FundNAV", "TR.FundNAVDate"],
        parameters={"SDate": fecha_inicio, "EDate": fecha_fin, "Frq": "D"}
    )
    datos = datos.dropna(subset=["NAV"])
    datos["NAV"] = datos["NAV"].astype(float)
    if "NAV Date" in datos.columns:
        datos["fecha"] = pd.to_datetime(datos["NAV Date"])
        datos = datos.set_index("fecha")["NAV"]
        datos = datos[~datos.index.duplicated(keep="last")]
    else:
        datos = datos["NAV"].reset_index(drop=True)
    return datos


# ── Cálculos puros sobre una serie de NAV (testeables sin LSEG) ──────────────
def metricas_desde_nav(nav, anios_retorno):
    """
    A partir de una serie de NAV calcula (retorno_%, vol_%) con el criterio:
    retorno anualizado sobre los últimos ``anios_retorno`` años y volatilidad
    anualizada sobre toda la serie disponible (hasta 5 años). Devuelve
    (None, None, mensaje) si hay datos insuficientes.
    """
    if len(nav) < 60:
        return None, None, "Datos insuficientes"
    retornos = nav.pct_change().dropna()
    vol = float(retornos.std() * np.sqrt(252) * 100)
    dias = 252 * anios_retorno
    nav_p = nav.iloc[-dias:] if len(nav) >= dias else nav
    ret = float(((1 + nav_p.pct_change().dropna().mean()) ** 252 - 1) * 100)
    return round(ret, 4), round(vol, 4), None


def vol_mtm_desde_nav(nav):
    """Volatilidad MtM anualizada (%) de un fondo a término. None si insuficiente."""
    if len(nav) < 60:
        return None
    return round(float(nav.pct_change().dropna().std() * np.sqrt(252) * 100), 4)


def obtener_datos_lseg_cdi(ric, a_termino):
    """Para CDI: si a término devuelve (ytm, vol_mtm), si flotante (retorno_3a, vol_5a)."""
    try:
        ld.open_session()
        if a_termino:
            ytm_data = ld.get_data(universe=[ric], fields=["TR.YieldToMaturity"])
            ytm = (float(ytm_data["Yield To Maturity"].iloc[0]) / 100
                   if "Yield To Maturity" in ytm_data.columns else None)
            nav = _lseg_nav_historico(ric, 5)
            ld.close_session()
            vol = vol_mtm_desde_nav(nav)
            if vol is None:
                return None, None, "Datos insuficientes"
            return (round(float(ytm * 100), 4) if ytm else None), vol, None
        else:
            nav = _lseg_nav_historico(ric, 5)
            ld.close_session()
            return metricas_desde_nav(nav, anios_retorno=3)   # renta fija: 3 años
    except Exception as e:
        _cerrar_sesion_segura()
        logger.error("Error LSEG: %s", e)
        return None, None, str(e)


def obtener_datos_lseg_rv(ric):
    """Para RV: retorno 5 años y volatilidad 5 años."""
    try:
        ld.open_session()
        nav = _lseg_nav_historico(ric, 5)
        ld.close_session()
        return metricas_desde_nav(nav, anios_retorno=5)       # renta variable: 5 años
    except Exception as e:
        _cerrar_sesion_segura()
        logger.error("Error LSEG: %s", e)
        return None, None, str(e)


def obtener_correlaciones_lseg_rv(fondos_info):
    """fondos_info: lista de dicts {nombre, ric}. Devuelve (corr_df, error)."""
    try:
        ld.open_session()
        navs = {f["nombre"]: _lseg_nav_historico(f["ric"], 5) for f in fondos_info}
        ld.close_session()
        df = pd.DataFrame(navs).dropna().pct_change().dropna()
        if len(df) < 30:
            return None, f"Pocos días comunes ({len(df)})"
        return df.corr(), None
    except Exception as e:
        _cerrar_sesion_segura()
        logger.error("Error LSEG correlaciones: %s", e)
        return None, str(e)


def obtener_correlaciones_lseg_todas(fondos_cdi_info, fondos_rv_info):
    """
    Correlaciones entre todos los fondos con RIC disponible.
    fondos_*_info: listas de dicts {nombre, ric, idx}. Devuelve (corr_df, error).
    """
    try:
        ld.open_session()
        navs = {}
        for f in fondos_cdi_info + fondos_rv_info:
            if f.get("ric", "").strip():
                navs[f["nombre"]] = _lseg_nav_historico(f["ric"].strip(), 5)
        ld.close_session()
        if len(navs) < 2:
            return None, "Se necesitan al menos 2 fondos con LP para calcular correlaciones"
        df = pd.DataFrame(navs).dropna().pct_change().dropna()
        if len(df) < 30:
            return None, f"Pocos días comunes ({len(df)})"
        return df.corr(), None
    except Exception as e:
        _cerrar_sesion_segura()
        logger.error("Error LSEG correlaciones: %s", e)
        return None, str(e)


def _cerrar_sesion_segura():
    try:
        ld.close_session()
    except Exception:
        logger.warning("No se pudo cerrar la sesión LSEG", exc_info=True)
