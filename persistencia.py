# -*- coding: utf-8 -*-
"""
persistencia.py — Memoria de clientes cifrada en disco (Fernet).

Extraído de app.py para poder testear el cifrado de forma aislada (los datos
de clientes son lo más sensible que maneja la app). El cifrado es opcional pero
muy recomendado por RGPD: si la librería ``cryptography`` no está instalada, se
degrada a texto plano con aviso (``CRYPTO_DISPONIBLE`` queda en False).

API pública:
    CRYPTO_DISPONIBLE                  -> bool
    cargar_clientes()                  -> dict
    guardar_cliente(nombre, cfg)       -> None
    eliminar_cliente(nombre)           -> None
"""

import os
import json
import datetime as dt
import logging

logger = logging.getLogger("cdi.persistencia")

try:
    from cryptography.fernet import Fernet
    CRYPTO_DISPONIBLE = True
except ImportError:
    CRYPTO_DISPONIBLE = False

ARCHIVO_CLIENTES     = "clientes_cdi.json"   # legado (texto plano)
ARCHIVO_CLIENTES_ENC = "clientes_cdi.enc"    # cifrado Fernet
ARCHIVO_CLAVE        = "clientes_cdi.key"     # NO subir a git / NO compartir


def _obtener_fernet():
    """Crea/recupera la clave local de cifrado con permisos restringidos."""
    if not CRYPTO_DISPONIBLE:
        return None
    try:
        if os.path.exists(ARCHIVO_CLAVE):
            with open(ARCHIVO_CLAVE, "rb") as f:
                clave = f.read()
        else:
            clave = Fernet.generate_key()
            with open(ARCHIVO_CLAVE, "wb") as f:
                f.write(clave)
            try:
                os.chmod(ARCHIVO_CLAVE, 0o600)
            except Exception:
                logger.warning("No se pudieron restringir permisos de %s", ARCHIVO_CLAVE)
        return Fernet(clave)
    except Exception:
        logger.error("clientes_cdi.key dañada o inaccesible; contacta con quien "
                     "gestiona el respaldo de claves", exc_info=True)
        return None


def cargar_clientes():
    """Carga el diccionario de clientes, migrando el JSON plano legado si existe."""
    fer = _obtener_fernet()
    # Preferir archivo cifrado
    if fer and os.path.exists(ARCHIVO_CLIENTES_ENC):
        try:
            with open(ARCHIVO_CLIENTES_ENC, "rb") as f:
                return json.loads(fer.decrypt(f.read()).decode("utf-8"))
        except Exception:
            logger.error("No se pudo descifrar clientes_cdi.enc (¿clave incorrecta?)",
                         exc_info=True)
            return {}
    # Migración automática desde el JSON plano legado
    if os.path.exists(ARCHIVO_CLIENTES):
        with open(ARCHIVO_CLIENTES, "r", encoding="utf-8") as f:
            clientes = json.load(f)
        if fer:
            escribir_clientes(clientes)
            try:
                os.replace(ARCHIVO_CLIENTES, ARCHIVO_CLIENTES + ".bak")
            except Exception:
                logger.warning("No se pudo renombrar el JSON legado a .bak", exc_info=True)
        return clientes
    return {}


def escribir_clientes(clientes):
    """Escribe el diccionario completo (cifrado si hay clave, plano si no)."""
    fer = _obtener_fernet()
    if fer:
        datos = json.dumps(clientes, ensure_ascii=False).encode("utf-8")
        with open(ARCHIVO_CLIENTES_ENC, "wb") as f:
            f.write(fer.encrypt(datos))
    else:
        # Fallback sin cifrado (instalar `cryptography` para activar el cifrado)
        with open(ARCHIVO_CLIENTES, "w", encoding="utf-8") as f:
            json.dump(clientes, f, ensure_ascii=False, indent=2)


def guardar_cliente(nombre, cfg):
    """Guarda/actualiza un cliente con la fecha de hoy."""
    clientes = cargar_clientes()
    clientes[nombre] = {**cfg, "fecha_guardado": dt.date.today().isoformat()}
    escribir_clientes(clientes)


def eliminar_cliente(nombre):
    """Elimina un cliente si existe."""
    clientes = cargar_clientes()
    if nombre in clientes:
        del clientes[nombre]
        escribir_clientes(clientes)
