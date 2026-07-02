### config.py — Configuración y textos bilingüe

DEFAULTS = {
    # ── Generales ─────────────────────────────────────────────────────
    "T":           20,
    "N":           100_000,
    "V0":          1_753_487,
    "inflacion":   0.020,
    "flujo_pct":   0.06,
    "flujo_monto": None,
    "moneda":      "EUR",
    "tasa_desc":   0.0246,
    "ciclo":       8,
    "rf":          0.03,

    # ── Riesgo de crédito en fondos a término [3.2] ───────────────────
    # prob_default=0 -> convergencia determinista (comportamiento clásico CDI).
    # Activar para estresar la tesis de "flujos asegurados por los vencimientos".
    "prob_default": 0.0,    # probabilidad anual de impago por fondo a término
    "lgd":          0.40,   # loss given default (pérdida sobre el valor de pago)

    # ── Fondo Recaudación ──────────────────────────────────────────────
    "rec_retorno": 0.0246,
    "rec_vol":     0.0074,

    # ── Subfondos CDI (máx 8) ──────────────────────────────────────────
    "subfondos_cdi": [
        {"nombre": "Monetario", "retorno": 0.0180, "vol": 0.0056,
         "proporcion": 1, "anios": [1], "a_termino": False},
        {"nombre": "Flujo 2",   "retorno": 0.0241, "vol": 0.0090,
         "proporcion": 1, "anios": [2], "a_termino": True},
        {"nombre": "Flujo 3",   "retorno": 0.0260, "vol": 0.0130,
         "proporcion": 1, "anios": [3], "a_termino": True},
        {"nombre": "Flujo 4",   "retorno": 0.0279, "vol": 0.0170,
         "proporcion": 1, "anios": [4], "a_termino": True},
         {"nombre": "Flujo 5",   "retorno": 0.0470, "vol": 0.0240,
         "proporcion": 1, "anios": [5], "a_termino": True},
         {"nombre": "Flujo 6",   "retorno": 0.0316, "vol": 0.0220,
         "proporcion": 1, "anios": [6], "a_termino": True},
         {"nombre": "Flujo 7",   "retorno": 0.0497, "vol": 0.0480,
         "proporcion": 1, "anios": [7], "a_termino": True},
         {"nombre": "Flujo 8",   "retorno": 0.0247, "vol": 0.0497,
         "proporcion": 1, "anios": [8], "a_termino": False},
    ],

    # ── Subfondos RV ───────────────────────────────────────────────────
    "subfondos_rv": [
    {"nombre": "RV 1", "retorno": 0.1063, "vol": 0.1276, "peso": 1},
    ],

    # correlaciones entre subfondos RV
    "corr_rv": [
        [1.00, 0.95, 0.88],
        [0.95, 1.00, 0.92],
        [0.88, 0.92, 1.00],
    ],

    # correlaciones CDI vs RV (fila=CDI, col=RV) — 8 subfondos CDI
    "corr_cdi_rv": [
        [0.16, 0.16, 0.16],
        [0.16, 0.16, 0.16],
        [0.16, 0.16, 0.16],
        [0.16, 0.16, 0.16],
        [0.38, 0.38, 0.38],
        [0.18, 0.18, 0.18],
        [0.42, 0.42, 0.42],
        [0.12, 0.12, 0.12],
    ],

    # correlaciones CDI entre si — 8x8
    # fondos a término (vol=0) la correlación es irrelevante (Sigma_ij=0)
    # pero se expone en UI para cuando el usuario configure vol>0
    "corr_cdi": [
        [1.00, 0.35, 0.35, 0.35, 0.07, 0.36, 0.31, 0.23],
        [0.35, 1.00, 1.00, 1.00, 0.28, 0.72, 0.47, 0.50],
        [0.35, 1.00, 1.00, 1.00, 0.28, 0.72, 0.47, 0.50],
        [0.35, 1.00, 1.00, 1.00, 0.28, 0.72, 0.47, 0.50],
        [0.07, 0.28, 0.28, 0.28, 1.00, 0.39, 0.13, 0.38],
        [0.36, 0.72, 0.72, 0.72, 0.39, 1.00, 0.55, 0.73],
        [0.31, 0.47, 0.47, 0.47, 0.13, 0.55, 1.00, 0.36],
        [0.23, 0.50, 0.50, 0.50, 0.38, 0.73, 0.36, 1.00],
    ],

    # ── Optimización ──────────────────────────────────────────────────
    "w_cdi_inicial":  0.48,
    "opt_activa":     True,
    "opt_vol_max":    0.10,
    "opt_vol_cdi":    0.0021049,
    "opt_N":          10_000,
    "opt_lb_rv_prop": 0.00,
    "opt_ub_rv_prop": 1.00,
    "umbral_flujo_max": 0.01,

    # ── Distribución RV (t-Student) ───────────────────────────────────────────
    # rv_nu: grados de libertad de la t-Student para retornos de Renta Variable.
    # 100   = prácticamente normal (comportamiento original)
    # 5-6   = colas pesadas típicas de renta variable diversificada
    # 3-4   = mercados emergentes / activos de alto riesgo
    "rv_nu": 6,

    # ── Proceso Vasicek para CDI ──────────────────────────────────────────────
    # vasicek_activo : activa el proceso O-U para fondos flotantes y MtM dinámico
    # vasicek_kappa  : velocidad de reversión (0.1=lenta, 0.5=rápida)
    # vasicek_sigma  : volatilidad del proceso de tasas (vol anual de la tasa)
    "vasicek_activo": True,
    "vasicek_kappa":  0.20,
    "vasicek_sigma":  0.015,
}

MONEDAS = ["CLP", "USD", "EUR", "UF", "GBP", "MXN", "COP", "PEN"]

# ── Mapa orientativo rating → probabilidad ANUAL de impago ───────────────────
# Cifras de referencia basadas en las tasas históricas de impago a 1 año de las
# agencias (S&P Global y Moody's, promedios 1981–2024). Sirven para CALIBRAR el
# parámetro prob_default del modelo con una guía defendible, no como predicción
# exacta: el impago real depende del emisor, el sector y el momento del ciclo.
# Escala S&P con su equivalente Moody's entre paréntesis en la etiqueta.
RATING_DEFAULT_ANUAL = {
    "AAA  (Aaa)":        0.0000,   # histórico ~0%
    "AA   (Aa)":         0.0002,   # ~0,02%
    "A    (A)":          0.0006,   # ~0,06%
    "BBB+ (Baa1)":       0.0015,   # ~0,15%
    "BBB  (Baa2)":       0.0020,   # ~0,20%
    "BBB- (Baa3)":       0.0035,   # ~0,35%  (último escalón investment grade)
    "BB+  (Ba1)":        0.0060,   # ~0,60%
    "BB   (Ba2)":        0.0095,   # ~0,95%
    "BB-  (Ba3)":        0.0150,   # ~1,50%
    "B+   (B1)":         0.0250,   # ~2,50%
    "B    (B2)":         0.0400,   # ~4,00%
    "B-   (B3)":         0.0650,   # ~6,50%
    "CCC+ (Caa1)":       0.1000,   # ~10%
    "CCC  (Caa2)":       0.1500,   # ~15%
    "CCC- (Caa3)":       0.2500,   # ~25%
    "CC/C (Ca/C)":       0.4000,   # ~40%+
}

# ── Presets por perfil de cliente [4 — Producto] ─────────────────────────────
# Puntos de partida orientativos que el asesor puede aplicar y luego ajustar.
# w_cdi = peso del bloque CDI (cobertura de flujos); 1-w_cdi = colchón RV.
# Un perfil conservador asigna más a CDI (más certeza de flujos), uno agresivo
# deja más en RV (más crecimiento, más riesgo de secuencia).
PERFILES_CLIENTE = {
    "Conservador": {
        "w_cdi": 0.80, "rv_nu": 4, "umbral_ruina": 0.02,
        "descripcion": "Máxima cobertura de flujos vía CDI; colchón RV reducido.",
    },
    "Moderado": {
        "w_cdi": 0.60, "rv_nu": 6, "umbral_ruina": 0.05,
        "descripcion": "Equilibrio entre cobertura de flujos y crecimiento.",
    },
    "Agresivo": {
        "w_cdi": 0.40, "rv_nu": 6, "umbral_ruina": 0.10,
        "descripcion": "Mayor exposición a RV para crecimiento y legado.",
    },
}

SIMBOLOS = {
    "CLP": "$", "USD": "USD ", "EUR": "€",
    "UF": "UF ", "GBP": "£", "MXN": "MX$",
    "COP": "COP ", "PEN": "S/ ",
}

# ── Textos bilingüe ────────────────────────────────────────────────────────

T_ES = {
    "titulo":           "Modelo CDI — Monte Carlo",
    "subtitulo":        "Simulación y optimización de portafolios CDI",
    "tab_config":       "⚙️ Datos",
    "tab_resultados":   "📊 Resultados",
    "tab_markowitz":    "📈 Markowitz",
    "tab_comparativa":  "🔍 Comparativa",
    "btn_correr":       "▶ Correr Modelo",
    "btn_exportar_xl":  "⬇ Descargar Excel",
    "btn_exportar_pdf": "⬇ Descargar PDF",
    "btn_guardar_cfg":  "💾 Guardar configuración",
    "btn_cargar_cfg":   "📂 Cargar configuración",
    "sec_general":      "Parámetros generales",
    "sec_cdi":          "Subfondos CDI",
    "sec_rv":           "Subfondos Renta Variable",
    "sec_corr":         "Correlaciones RV",
    "sec_corr_cdi":     "Correlaciones CDI entre sí",
    "sec_corr_cdi_rv":  "Correlaciones CDI vs RV",
    "sec_opt":          "Optimización",
    "sec_rec":          "Fondo Recaudación",
    "lbl_v0":           "Patrimonio inicial (V0)",
    "lbl_T":            "Horizonte (años)",
    "lbl_N":            "Simulaciones",
    "lbl_inflacion":    "Inflación anual",
    "lbl_flujo":        "Flujo anual",
    "lbl_flujo_pct":    "Porcentaje sobre V0",
    "lbl_flujo_monto":  "Monto fijo",
    "lbl_moneda":       "Moneda",
    "lbl_w_cdi":        "Peso CDI inicial",
    "lbl_opt_activa":   "Activar optimización",
    "lbl_vol_max":      "Volatilidad máxima portafolio",
    "lbl_opt_N":        "N para optimización",
    "lbl_lb_rv":        "Mínimo por subfondo RV",
    "lbl_ub_rv":        "Máximo por subfondo RV",
    "lbl_nombre":       "Nombre",
    "lbl_retorno":      "Retorno",
    "lbl_vol":          "Volatilidad",
    "lbl_prop":         "Proporción relativa",
    "lbl_anios":        "Años que cubre",
    "lbl_peso":         "Peso inicial",
    "lbl_n_cdi":        "Número de subfondos CDI",
    "lbl_n_rv":         "Número de subfondos RV",
    "met_prob_obj":     "Prob. cumplir objetivo",
    "met_prob_ruina":   "Prob. ruina",
    "met_mean_final":   "Valor medio final",
    "met_v_obj":        "Objetivo final",
    "met_shortfall":    "Shortfall promedio",
    "met_shortfall_c":  "Shortfall condicional",
    "met_cvar":         "CVaR (peor 5%)",
    "met_p5":           "Percentil 5",
    "met_p50":          "Percentil 50",
    "met_p95":          "Percentil 95",
    "met_ret":          "Retorno esperado",
    "met_sharpe":       "Ratio Sharpe",
    "met_sortino":      "Ratio Sortino",
    "met_mean_ruina":   "Año medio de ruina",
    "met_vol":          "Volatilidad",
    "met_deficit":      "Prob. déficit CDI",
    "met_deficit_med":  "Déficit medio CDI",
    "tit_evol":         "Evolución promedio del patrimonio",
    "tit_hist_final":   "Distribución valor final",
    "tit_hist_ruina":   "Distribución año de ruina",
    "tit_peor":         "Peor escenario",
    "tit_mejor":        "Mejor escenario",
    "tit_frontera":     "Frontera Eficiente de Markowitz",
    "tit_comparativa":  "Comparativa Base vs Óptimo vs Markowitz",
    "col_base":         "Base",
    "col_optimo":       "Óptimo",
    "col_markowitz":    "Markowitz",
    "lbl_anios_t":      "Años",
    "lbl_valor":        "Valor",
    "lbl_frecuencia":   "Frecuencia",
    "lbl_volatilidad":  "Volatilidad",
    "lbl_retorno_esp":  "Retorno esperado",
    "msg_correr":       "Configura los parámetros y presiona ▶ Correr Modelo",
    "msg_simulando":    "Simulando escenario base...",
    "msg_optimizando":  "Optimizando ratio CDI/RV...",
    "msg_opt_rv":       "Optimizando mix interno RV...",
    "msg_markowitz":    "Calculando frontera de Markowitz...",
    "msg_listo":        "✅ Simulación completada",
    "pesos_cdi":        "Pesos CDI",
    "pesos_rv":         "Pesos RV",
    "frontera_ef":      "Frontera eficiente",
    "activos_ind":      "Activos individuales",
    "min_varianza":     "Mínima varianza",
    "cart_tangente":    "Cartera tangente",
    "riesgo_cdi":       "Riesgo CDI+RV",
    "reduccion_def":    "Reducción déficit CDI vs Markowitz",
    "lbl_obj_tipo":        "Tipo de objetivo final",
    "lbl_obj_monto":       "Monto objetivo discrecional",
    "lbl_umbral_ruina":    "Umbral máximo de ruina",
    "lbl_umbral_flujo_max": "Umbral ruina para flujo máximo",
    "met_flujo_max":        "Flujo máximo (ruina ≤ umbral)",
    "obj_cero":            "Sin objetivo (0)",
    "obj_inflacion":       "Inflación acumulada en T",
    "obj_discrecional":    "Monto discrecional",
    "lbl_a_termino": "Fondo a término (mark-to-market)",
    "lbl_rv_nu":          "Colas RV (grados libertad t-Student)",
    "lbl_tasa_desc":      "Tasa de descuento del VP de flujos (libre de riesgo)",
    "lbl_vasicek":        "Modelo Vasicek para tasas CDI",
    "lbl_vasicek_kappa":  "Velocidad de reversión (κ)",
    "lbl_vasicek_sigma":  "Volatilidad del proceso de tasas (σ_v)",
    "tip_rv_nu":          "100=normal, 6=colas pesadas (renta variable), 4=mercados emergentes",
    "tip_vasicek":        "Activa tasas de interés estocásticas en CDI y volatilidad MtM dinámica",
}

T_EN = {
    "titulo":           "CDI Model — Monte Carlo",
    "subtitulo":        "CDI portfolio simulation and optimization",
    "tab_config":       "⚙️ Configuration",
    "tab_resultados":   "📊 Results",
    "tab_markowitz":    "📈 Markowitz",
    "tab_comparativa":  "🔍 Comparison",
    "btn_correr":       "▶ Run Model",
    "btn_exportar_xl":  "⬇ Download Excel",
    "btn_exportar_pdf": "⬇ Download PDF",
    "btn_guardar_cfg":  "💾 Save configuration",
    "btn_cargar_cfg":   "📂 Load configuration",
    "sec_general":      "General parameters",
    "sec_cdi":          "CDI Sub-funds",
    "sec_rv":           "Equity Sub-funds",
    "sec_corr":         "RV Correlations",
    "sec_corr_cdi":     "CDI inter-correlations",
    "sec_corr_cdi_rv":  "CDI vs RV correlations",
    "sec_opt":          "Optimization",
    "sec_rec":          "Collection Fund",
    "lbl_v0":           "Initial wealth (V0)",
    "lbl_T":            "Horizon (years)",
    "lbl_N":            "Simulations",
    "lbl_inflacion":    "Annual inflation",
    "lbl_flujo":        "Annual cash flow",
    "lbl_flujo_pct":    "Percentage of V0",
    "lbl_flujo_monto":  "Fixed amount",
    "lbl_moneda":       "Currency",
    "lbl_w_cdi":        "Initial CDI weight",
    "lbl_opt_activa":   "Enable optimization",
    "lbl_vol_max":      "Max portfolio volatility",
    "lbl_opt_N":        "N for optimization",
    "lbl_lb_rv":        "Min per RV sub-fund",
    "lbl_ub_rv":        "Max per RV sub-fund",
    "lbl_nombre":       "Name",
    "lbl_retorno":      "Return",
    "lbl_vol":          "Volatility",
    "lbl_prop":         "Relative weight",
    "lbl_anios":        "Years covered",
    "lbl_peso":         "Initial weight",
    "lbl_n_cdi":        "Number of CDI sub-funds",
    "lbl_n_rv":         "Number of RV sub-funds",
    "met_prob_obj":     "Prob. meet objective",
    "met_prob_ruina":   "Ruin probability",
    "met_mean_final":   "Mean final value",
    "met_v_obj":        "Final objective",
    "met_shortfall":    "Mean shortfall",
    "met_shortfall_c":  "Conditional shortfall",
    "met_cvar":         "CVaR (worst 5%)",
    "met_p5":           "Percentile 5",
    "met_p50":          "Percentile 50",
    "met_p95":          "Percentile 95",
    "met_ret":          "Expected return",
    "met_sharpe":       "Sharpe Ratio",
    "met_sortino":      "Sortino Ratio",
    "met_mean_ruina":   "Mean ruin year",
    "met_vol":          "Volatility",
    "met_deficit":      "CDI deficit prob.",
    "met_deficit_med":  "Mean CDI deficit",
    "tit_evol":         "Average wealth evolution",
    "tit_hist_final":   "Final value distribution",
    "tit_hist_ruina":   "Ruin year distribution",
    "tit_peor":         "Worst scenario",
    "tit_mejor":        "Best scenario",
    "tit_frontera":     "Markowitz Efficient Frontier",
    "tit_comparativa":  "Base vs Optimal vs Markowitz",
    "col_base":         "Base",
    "col_optimo":       "Optimal",
    "col_markowitz":    "Markowitz",
    "lbl_anios_t":      "Years",
    "lbl_valor":        "Value",
    "lbl_frecuencia":   "Frequency",
    "lbl_volatilidad":  "Volatility",
    "lbl_retorno_esp":  "Expected return",
    "msg_correr":       "Set parameters and press ▶ Run Model",
    "msg_simulando":    "Running base simulation...",
    "msg_optimizando":  "Optimizing CDI/RV ratio...",
    "msg_opt_rv":       "Optimizing internal RV mix...",
    "msg_markowitz":    "Computing Markowitz frontier...",
    "msg_listo":        "✅ Simulation complete",
    "pesos_cdi":        "CDI Weights",
    "pesos_rv":         "RV Weights",
    "frontera_ef":      "Efficient frontier",
    "activos_ind":      "Individual assets",
    "min_varianza":     "Minimum variance",
    "cart_tangente":    "Tangent portfolio",
    "riesgo_cdi":       "CDI+RV risk",
    "reduccion_def":    "CDI deficit reduction vs Markowitz",
    "lbl_obj_tipo":        "Final objective type",
    "lbl_obj_monto":       "Discretionary objective amount",
    "lbl_umbral_ruina":    "Maximum ruin threshold",
    "lbl_umbral_flujo_max": "Ruin threshold for max flow",
    "met_flujo_max":        "Max flow (ruin ≤ threshold)",
    "obj_cero":            "No objective (0)",
    "obj_inflacion":       "Accumulated inflation at T",
    "obj_discrecional":    "Discretionary amount",
    "lbl_a_termino": "Fixed-term fund (mark-to-market)",
    "lbl_rv_nu":          "RV tail heaviness (t-Student df)",
    "lbl_tasa_desc":      "Cash-flow PV discount rate (risk-free)",
    "lbl_vasicek":        "Vasicek model for CDI rates",
    "lbl_vasicek_kappa":  "Mean reversion speed (κ)",
    "lbl_vasicek_sigma":  "Rate volatility (σ_v)",
    "tip_rv_nu":          "100=normal, 6=heavy tails (equity), 4=emerging markets",
    "tip_vasicek":        "Activates stochastic interest rates for CDI and dynamic MtM vol",
}

TEXTOS = {"es": T_ES, "en": T_EN}