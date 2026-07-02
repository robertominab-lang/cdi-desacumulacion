================================================================================
  MODELO CDI — PLAN DE DECUMULACIÓN PATRIMONIAL
  Guía de despliegue y estructura del proyecto
================================================================================

--------------------------------------------------------------------------------
1. ARRANQUE RÁPIDO (Windows + Anaconda)
--------------------------------------------------------------------------------
Opción A (recomendada): doble clic en "Iniciar CDI.bat".
   La primera vez crea el entorno conda 'cdi' (Python 3.12), instala todo y
   arranca la app. Las siguientes veces solo arranca. Para detener: Ctrl + C.

Opción B (manual, desde Anaconda Prompt):
   cd <carpeta del proyecto>
   pip install -r requirements.txt
   playwright install chromium        (solo si vas a exportar PDF)
   streamlit run app.py

La app se abre en el navegador. Variable de entorno opcional CDI_LOG_LEVEL
(DEBUG / INFO / WARNING / ERROR) controla el detalle del log; por defecto INFO.

--------------------------------------------------------------------------------
2. ARCHIVOS DE CÓDIGO (los 9 módulos van en la MISMA carpeta)
--------------------------------------------------------------------------------
   app.py            Interfaz Streamlit (punto de entrada). Pantallas, parámetros,
                     modo simple/experto, presets por perfil, gráficos.
   run.py            Orquestación pura: simular -> optimizar -> Markowitz ->
                     flujo máximo. Sin Streamlit (testeable).
   modelo.py         Motor Monte Carlo CDI: fases, MtM, Vasicek, riesgo de
                     crédito, métricas, déficit y flujo máximo.
   optimizacion.py   Optimización en 3 niveles + frontera de Markowitz.
   exportar.py       Generación de Excel, PDF (4 páginas) y CSV (ZIP).
   config.py         Constantes y textos ES/EN, mapa rating->impago, presets.
   logging_config.py Configuración central de logging.
   persistencia.py   Memoria de clientes cifrada en disco (Fernet, RGPD).
   lseg_data.py      Obtención de datos de mercado desde LSEG Workspace.

--------------------------------------------------------------------------------
3. ARCHIVOS DE DESPLIEGUE
--------------------------------------------------------------------------------
   requirements.txt  Dependencias (pip install -r requirements.txt).
   Iniciar CDI.bat   Lanzador Windows con auto-instalación la primera vez.

--------------------------------------------------------------------------------
4. TESTS (opcionales en producción; recomendados en desarrollo)
--------------------------------------------------------------------------------
   test_modelo.py        Motor: conservación, calibración, Vasicek, MtM,
                         riesgo de crédito, golden test al céntimo.
   test_optimizacion.py  Optimización 3 niveles, frontera, Markowitz.
   test_run.py           Orquestación end-to-end.
   test_exportar.py      Excel, CSV, PDF (cabecera + nº de páginas), SVGs.
   test_modulos.py       Persistencia (cifrado), LSEG, mapa rating, presets.

   Ejecutar todo:  pytest
   (120 tests; deben pasar todos.)

--------------------------------------------------------------------------------
5. DEPENDENCIAS Y NOTAS
--------------------------------------------------------------------------------
   - cryptography : activa el cifrado de datos de clientes. Sin ella, la app
                    funciona pero guarda en texto plano (con aviso en pantalla).
   - playwright + chromium : solo para exportar PDF.
   - lseg.data : NO se instala con pip; viene con LSEG/Refinitiv Workspace.
                 Si no está, la app funciona con valores manuales y oculta los
                 botones de descarga de datos.

--------------------------------------------------------------------------------
6. ARCHIVOS QUE GENERA LA APP EN TIEMPO DE EJECUCIÓN (no incluir en el repo)
--------------------------------------------------------------------------------
   clientes_cdi.enc       Datos de clientes CIFRADOS.
   clientes_cdi.key       Clave de cifrado. NO compartir, NO subir a git,
                          hacer copia de seguridad en lugar seguro.
   clientes_cdi.json.bak  Respaldo del JSON plano tras la migración a cifrado.

   IMPORTANTE: si pierdes clientes_cdi.key no podrás descifrar clientes_cdi.enc.

--------------------------------------------------------------------------------
7. AVISO PROFESIONAL
--------------------------------------------------------------------------------
   Esta herramienta es una simulación con fines de planificación. Antes de
   usarla con patrimonio real de clientes, conviene que un colega de confianza
   revise los supuestos cuantitativos (retornos, volatilidades, correlaciones,
   riesgo de crédito) y la operativa fiscal, que dependen del criterio
   profesional del asesor más que del código.
================================================================================
