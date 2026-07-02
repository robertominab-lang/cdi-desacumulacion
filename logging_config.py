# -*- coding: utf-8 -*-
"""
logging_config.py — Configuración central de logging para la app CDI.

Importar y llamar a ``configurar_logging()`` una vez al arranque (en app.py).
El nivel se controla con la variable de entorno CDI_LOG_LEVEL
(DEBUG, INFO, WARNING, ERROR); por defecto INFO.

Todos los módulos usan ``logging.getLogger("cdi.<modulo>")`` y heredan este
formato y nivel, en lugar de hacer ``print`` o configurar logging por su cuenta.
"""

import logging
import os

_CONFIGURADO = False


def configurar_logging(nivel=None):
    """Configura el logging raíz del paquete 'cdi' una sola vez (idempotente)."""
    global _CONFIGURADO
    if _CONFIGURADO:
        return logging.getLogger("cdi")

    if nivel is None:
        nivel = os.environ.get("CDI_LOG_LEVEL", "INFO").upper()
    nivel_num = getattr(logging, str(nivel), logging.INFO)

    logger = logging.getLogger("cdi")
    logger.setLevel(nivel_num)

    # Evita duplicar handlers si Streamlit reejecuta el script
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        ))
        logger.addHandler(handler)

    # No propagar al root para no duplicar con la config por defecto de Streamlit
    logger.propagate = False
    _CONFIGURADO = True
    return logger
