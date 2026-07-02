### modelo.py — Simulación Monte Carlo CDI con RV múltiple

import numpy as np
from scipy.stats import t as t_dist


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# GENERADORES ESTOCÁSTICOS AVANZADOS
# ─────────────────────────────────────────────────────────────────────────────

def _t_student_scaled(mu, sigma, nu, shape):
    """
    Genera retornos con distribución t-Student escalada a media mu y desv sigma.
    Si nu <= 2 usa nu=3 para garantizar varianza finita.
    Si nu >= 100 es prácticamente normal.
    Para nu finito captura colas pesadas (kurtosis = 6/(nu-4) para nu>4).
    """
    nu_safe = max(float(nu), 2.01)
    # t escalada: media=mu, varianza=sigma^2 (corrección por var(t)=nu/(nu-2))
    escala  = sigma * np.sqrt((nu_safe - 2) / nu_safe)
    z       = t_dist.rvs(df=nu_safe, size=shape)
    return mu + escala * z


def _rv_log_to_simple(R_log_raw, subfondos_rv):
    """
    Convierte retornos generados como log-normales a retornos simples.
    Garantiza r_simple > -100% por construcción matemática (exp() > 0).

    L_chol @ z produce: [L_chol·z]_i ~ sigma_i · z_corr
    Luego se suma mu_arith_i.
    Aquí ajustamos mu_arith → mu_log = log(1+mu) - 0.5*sigma²
    y aplicamos exp() - 1.

    Con esta transformación:
      - El peor retorno posible es -100% (activo llega a cero, nunca negativo)
      - Las colas pesadas de la t-Student se preservan en el espacio log
      - E[r_simple] ≈ mu_arith configurado por el usuario
    """
    R_simple = np.empty_like(R_log_raw)
    for i, s in enumerate(subfondos_rv):
        mu_arith = s["retorno"]
        sigma    = s["vol"]
        mu_log   = np.log(1.0 + mu_arith) - 0.5 * sigma ** 2
        # R_log_raw[i] = mu_arith + sigma·z_corr → sustituir mu_arith por mu_log
        R_log    = R_log_raw[i] - mu_arith + mu_log
        R_simple[i] = np.exp(R_log) - 1.0
    return R_simple


def _vasicek_paths(r0, kappa, theta, sigma_v, T, N):
    """
    Simula N trayectorias del proceso de Ornstein-Uhlenbeck (Vasicek):
        dr(t) = kappa * (theta - r(t)) * dt + sigma_v * dW(t)
    
    Discretización exacta (sin sesgo de Euler):
        r(t+1) = r(t)*exp(-kappa) + theta*(1-exp(-kappa)) + sigma_v*sqrt((1-exp(-2*kappa))/(2*kappa))*z
    
    Retorna array (T, N) con los retornos anuales del proceso.
    Parámetros:
        r0      : tasa inicial (nivel actual)
        kappa   : velocidad de reversión a la media (típico 0.1–0.5)
        theta   : nivel de largo plazo (media de reversión)
        sigma_v : volatilidad del proceso de tasas
        T, N    : horizonte y número de simulaciones
    """
    exp_k    = np.exp(-kappa)
    var_step = sigma_v**2 * (1 - np.exp(-2*kappa)) / (2*kappa) if kappa > 1e-8 else sigma_v**2
    std_step = np.sqrt(max(var_step, 0.0))

    paths    = np.zeros((T, N))
    r_prev   = np.full(N, r0)
    for ti in range(T):
        z          = np.random.randn(N)
        r_next     = r_prev * exp_k + theta * (1 - exp_k) + std_step * z
        # Tasa no puede ser menor que un piso (evitar tasas muy negativas)
        r_next     = np.maximum(r_next, -0.05)
        paths[ti]  = r_next
        r_prev     = r_next
    return paths


def _sigma_mtm_dinamica(r_paths, duracion, sigma_spread):
    """
    Calcula la volatilidad mark-to-market dinámica de un bono a término.
    σ_MtM(t) ≈ D_mod(t) × σ_spread

    Donde D_mod(t) es la duración modificada residual en t:
        D_mod(t) ≈ (τ - t) / (1 + r(t))   [aproximación de bono cero cupón]
    
    En realidad usamos la tasa Vasicek corriente como proxy del yield del bono.
    Retorna array (T, N) con la volatilidad anual estimada.
    """
    T, N   = r_paths.shape
    sigma  = np.zeros((T, N))
    for ti in range(T):
        d_mod     = max(duracion - ti, 0) / np.maximum(1 + r_paths[ti], 0.01)
        sigma[ti] = d_mod * sigma_spread
    return sigma


def construir_flujos(V0, flujo_pct, flujo_monto, inflacion, T):
    flujo0 = flujo_monto if flujo_monto is not None else flujo_pct * V0
    return np.array([flujo0 * (1 + inflacion) ** t for t in range(T)])


def construir_sigma_global(subfondos_cdi, subfondos_rv, corr_cdi, corr_rv, corr_cdi_rv):
    n_cdi = len(subfondos_cdi)
    n_rv  = len(subfondos_rv)
    n     = n_cdi + n_rv

    sig = np.array(
        [s["vol"] for s in subfondos_cdi] +
        [s["vol"] for s in subfondos_rv]
    )

    C = np.eye(n)

    for i in range(n_cdi):
        for j in range(n_cdi):
            if i < len(corr_cdi) and j < len(corr_cdi[i]):
                C[i, j] = corr_cdi[i][j]

    for i in range(n_rv):
        for j in range(n_rv):
            if i < len(corr_rv) and j < len(corr_rv[i]):
                C[n_cdi+i, n_cdi+j] = corr_rv[i][j]

    for i in range(n_cdi):
        for j in range(n_rv):
            v = (corr_cdi_rv[i][j]
                 if i < len(corr_cdi_rv) and j < len(corr_cdi_rv[i])
                 else 0.07)
            C[i, n_cdi+j] = v
            C[n_cdi+j, i] = v

    Sigma = np.diag(sig) @ C @ np.diag(sig)
    Sigma = (Sigma + Sigma.T) / 2

    try:
        np.linalg.cholesky(Sigma)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(Sigma)
        eigvals = np.maximum(eigvals, 1e-8)
        Sigma   = eigvecs @ np.diag(eigvals) @ eigvecs.T
        Sigma   = (Sigma + Sigma.T) / 2

    return Sigma


def nearest_spd(A, max_iter=100):
    B = (A + A.T) / 2
    _, s, Vt = np.linalg.svd(B)
    H    = Vt.T @ np.diag(s) @ Vt
    Ahat = (B + H) / 2
    Ahat = (Ahat + Ahat.T) / 2
    k = 0
    while k < max_iter:
        try:
            np.linalg.cholesky(Ahat)
            return Ahat
        except np.linalg.LinAlgError:
            k     += 1
            mineig = np.min(np.real(np.linalg.eigvals(Ahat)))
            Ahat  += (-mineig * k**2 + np.finfo(float).eps * abs(mineig) + 1e-8) * np.eye(A.shape[0])
    eigvals, eigvecs = np.linalg.eigh(Ahat)
    eigvals = np.maximum(eigvals, 1e-8)
    return eigvecs @ np.diag(eigvals) @ eigvecs.T


def cholesky_rv(subfondos_rv, corr_rv):
    n   = len(subfondos_rv)
    sig = np.array([s["vol"] for s in subfondos_rv])
    C   = np.array(corr_rv) if n > 1 else np.array([[1.0]])
    Sig = np.diag(sig) @ C @ np.diag(sig)
    Sig = (Sig + Sig.T) / 2
    try:
        L = np.linalg.cholesky(Sig)
    except np.linalg.LinAlgError:
        Sig = nearest_spd(Sig)
        L   = np.linalg.cholesky(Sig)
    return L, Sig


def pesos_cdi(subfondos_cdi, w_cdi):
    suma = sum(s["proporcion"] for s in subfondos_cdi)
    return [w_cdi * s["proporcion"] / suma for s in subfondos_cdi]


def retorno_rv_ponderado(subfondos_rv, w_rv_prop):
    return sum(w * s["retorno"] for w, s in zip(w_rv_prop, subfondos_rv))


def vol_rv_ponderada(subfondos_rv, w_rv_prop, corr_rv):
    _, Sig = cholesky_rv(subfondos_rv, corr_rv)
    w = np.array(w_rv_prop)
    return float(np.sqrt(w @ Sig @ w))


def _anio_ultimo_flujo(subfondo):
    return max(subfondo["anios"]) if subfondo["anios"] else 0


def _construir_vencimientos(subfondos_cdi):
    return {idx: _anio_ultimo_flujo(s) for idx, s in enumerate(subfondos_cdi)}


# ─────────────────────────────────────────────────────────────────────────────
# SIMULACIÓN VECTORIZADA (cartera base/óptima CDI)
# ─────────────────────────────────────────────────────────────────────────────

def _r_cdi_con_mtm(subfondos_cdi, ciclo_max, N, params=None):
    """
    Genera retornos CDI con mark-to-market y procesos estocásticos avanzados.

    Fondos FLOTANTES (a_termino=False):
        - Si Vasicek activo: proceso O-U con reversión a la media
          dr = kappa*(theta-r)*dt + sigma_v*dW
        - Si no: retorno + vol * N(0,1) (comportamiento original)

    Fondos A TÉRMINO con vol > 0:
        - Retornos intermedios: r(t) ~ N(0,1) con σ_MtM DINÁMICA
          σ_MtM(t) = D_mod(t) × σ_spread, donde D_mod(t) = (τ-t)/(1+r_tasa(t))
          La tasa r_tasa(t) sigue proceso Vasicek (si activo) o es constante.
        - Año de vencimiento: ajustado para convergencia exacta a (1+μ)^τ.

    Fondos A TÉRMINO sin vol: retorno fijo (backward compatible).
    """
    # Extraer configuración Vasicek del params (si existe)
    usar_vasicek = False
    if params is not None:
        usar_vasicek = params.get("vasicek_activo", False)
        kappa_g  = params.get("vasicek_kappa",  0.20)
        sigma_vg = params.get("vasicek_sigma",  0.015)

    # [3.2] Riesgo de crédito/impago en fondos a término. Por defecto desactivado
    # (prob_default=0 -> comportamiento idéntico al anterior). Si se activa, con
    # probabilidad prob_default cada fondo a término sufre, en su vencimiento,
    # una pérdida del LGD (loss given default) sobre el valor de pago. Permite
    # estresar la tesis CDI de "flujos asegurados por los vencimientos".
    prob_default = float(params.get("prob_default", 0.0)) if params else 0.0
    lgd          = float(params.get("lgd", 0.40)) if params else 0.40

    r_cdi = []
    for s in subfondos_cdi:
        a_term = s.get("a_termino", False)
        vol    = s.get("vol", 0.0)
        mu     = s["retorno"]

        if not a_term:
            # ── FONDO FLOTANTE ──────────────────────────────────────────
            if usar_vasicek and vol > 0:
                # Proceso Vasicek (Ornstein-Uhlenbeck) sobre el RETORNO anual
                # del fondo: revierte a su retorno esperado mu con velocidad
                # kappa. Para RESPETAR la volatilidad individual del subfondo,
                # sigma_v se calibra de modo que la desviación estacionaria del
                # proceso, sigma_v / sqrt(2*kappa), iguale la vol configurada:
                #     sigma_v_fondo = vol * sqrt(2*kappa)
                # Así cada flotante mantiene su propia vol y NO se impone una
                # vol global homogénea. El parámetro params["vasicek_sigma"]
                # actúa como mínimo (suelo) para la vol del proceso de tasas.
                sigma_v_fondo = max(vol * np.sqrt(2.0 * max(kappa_g, 1e-6)),
                                    sigma_vg)
                r_paths = _vasicek_paths(
                    r0=mu, kappa=kappa_g, theta=mu,
                    sigma_v=sigma_v_fondo, T=ciclo_max, N=N
                )
                r_cdi.append(r_paths)
            else:
                r_cdi.append(mu + vol * np.random.randn(ciclo_max, N))

        elif a_term and vol > 0:
            # ── FONDO A TÉRMINO CON MtM DINÁMICO ───────────────────────
            t_venc = max(s["anios"]) if s["anios"] else ciclo_max
            t_venc = min(t_venc, ciclo_max)

            # σ_spread estimado como vol / D_mod_inicial
            # D_mod_inicial ≈ t_venc / (1 + mu)
            d_mod_ini   = t_venc / max(1 + mu, 0.01)
            sigma_spread = vol / max(d_mod_ini, 0.1)

            # Trayectorias de tasas para calcular D_mod dinámico.
            # Calibración coherente: la vol del proceso de tasas se deriva de la
            # vol MtM del propio fondo (sigma_spread), con vasicek_sigma de suelo.
            if usar_vasicek:
                sigma_v_tasa = max(sigma_spread * np.sqrt(2.0 * max(kappa_g, 1e-6)),
                                   sigma_vg)
                r_tasa = _vasicek_paths(
                    r0=mu, kappa=kappa_g, theta=mu,
                    sigma_v=sigma_v_tasa, T=ciclo_max, N=N
                )
            else:
                # Tasa fija = mu (MtM con duración decreciente pero spread constante)
                r_tasa = np.full((ciclo_max, N), mu)

            # σ_MtM(t) = D_mod(t) × σ_spread
            sigma_mtm = _sigma_mtm_dinamica(r_tasa, t_venc, sigma_spread)

            # Retornos intermedios con σ dinámico
            r_mtm = mu + sigma_mtm * np.random.randn(ciclo_max, N)

            # [2.2] Cota de la oscilación MtM intermedia: un bono a vencimiento no
            # puede revalorizarse/desvalorizarse de forma ilimitada año a año. Se
            # acota el retorno intermedio a [mu - 4σ_MtM, mu + 4σ_MtM] y, además,
            # a un piso duro de -60% (un MtM nunca implica pérdida total intra-vida
            # de un bono investment grade). El año de vencimiento se ajusta después
            # para preservar la convergencia exacta.
            piso_mtm = mu - 4.0 * sigma_mtm
            techo_mtm = mu + 4.0 * sigma_mtm
            r_mtm = np.clip(r_mtm, np.maximum(piso_mtm, -0.60), techo_mtm)

            # Forzar convergencia exacta al vencimiento
            acum_pre = np.ones(N)
            for ti_pre in range(t_venc - 1):
                acum_pre = acum_pre * (1 + r_mtm[ti_pre])
            valor_objetivo = (1 + mu) ** t_venc
            # [3.2] Impago: con prob_default el valor de pago sufre el LGD
            vt = np.full(N, valor_objetivo)
            if prob_default > 0.0:
                defaults = np.random.random(N) < prob_default
                vt[defaults] = valor_objetivo * (1.0 - lgd)
            r_mtm[t_venc - 1] = vt / acum_pre - 1
            r_cdi.append(r_mtm)

        else:
            # ── FONDO A TÉRMINO SIN VOL ─────────────────────────────────
            r_mtm = np.full((ciclo_max, N), mu)
            # [3.2] Impago también para fondos a término sin vol intermedia:
            # el retorno del año de vencimiento absorbe el LGD en los escenarios
            # en default, de modo que el acumulado a vencimiento cae (1-lgd).
            if prob_default > 0.0:
                t_venc = max(s["anios"]) if s["anios"] else ciclo_max
                t_venc = min(t_venc, ciclo_max)
                defaults = np.random.random(N) < prob_default
                # acumulado normal a vencimiento = (1+mu)^t_venc; aplicar (1-lgd)
                # ajustando el retorno del último año en los escenarios afectados
                r_venc = np.full(N, mu)
                r_venc[defaults] = (1 + mu) * (1.0 - lgd) - 1.0
                r_mtm[t_venc - 1] = r_venc
            r_cdi.append(r_mtm)

    return r_cdi



# ─────────────────────────────────────────────────────────────────────────────
# GENERADOR DE SHOCKS COMPARTIDOS
# ─────────────────────────────────────────────────────────────────────────────

def generar_shocks(params, semilla=None):
    """
    Genera TODOS los números aleatorios necesarios para una simulación completa.
    Deben pasarse a simular() y simular_markowitz() para garantizar que las
    tres carteras (Base, Óptimo, Markowitz) enfrentan EXACTAMENTE los mismos
    escenarios de mercado — solo cambia cómo cada cartera los gestiona.

    Retorna dict con:
        r_cdi_shocks : list de K arrays (ciclo_max, N) — shocks CDI
        r_rec        : (T, N)  — retornos fondo recaudación
        r_mon_post   : (T, N)  — retornos monetario fase posterior
        z_rv_std     : (n_rv, T*N) — innovaciones RV estandarizadas (pre-Cholesky)
    """
    if semilla is not None:
        np.random.seed(semilla)

    T             = params["T"]
    N             = params["N"]
    subfondos_cdi = params["subfondos_cdi"]
    subfondos_rv  = params["subfondos_rv"]
    rec_ret       = params["rec_retorno"]
    rec_vol       = params["rec_vol"]
    ret_mon       = subfondos_cdi[0]["retorno"]
    vol_mon       = subfondos_cdi[0]["vol"]
    n_rv          = len(subfondos_rv)
    nu_rv         = params.get("rv_nu", 100)

    anio_a_sub = {}
    for idx, s in enumerate(subfondos_cdi):
        for a in s["anios"]:
            anio_a_sub[a] = idx
    ciclo         = params.get("ciclo", 8)
    ciclo_max     = max(anio_a_sub.keys()) if anio_a_sub else ciclo

    # Shocks CDI (incluye lógica Vasicek/MtM — consume números aleatorios)
    r_cdi_shocks = _r_cdi_con_mtm(subfondos_cdi, ciclo_max, N, params=params)

    # Retornos recaudación
    r_rec = rec_ret + rec_vol * np.random.randn(T, N)

    # Retornos monetario fase posterior
    if subfondos_cdi[0].get("a_termino", False):
        r_mon_post = np.full((T, N), ret_mon)
    else:
        r_mon_post = ret_mon + vol_mon * np.random.randn(T, N)

    # Innovaciones RV estandarizadas (pre-Cholesky, pre-mu)
    # Se guarda z_std para que cada cartera aplique su propio L_chol
    # (los pesos w_rv_prop pueden diferir, pero los shocks subyacentes son los mismos)
    if nu_rv < 100:
        z_rv_std = t_dist.rvs(df=nu_rv, size=(n_rv, T * N)) * np.sqrt((nu_rv - 2) / nu_rv)
    else:
        z_rv_std = np.random.randn(n_rv, T * N)

    return {
        "r_cdi_shocks": r_cdi_shocks,   # list de K arrays (ciclo_max, N)
        "r_rec":        r_rec,           # (T, N)
        "r_mon_post":   r_mon_post,      # (T, N)
        "z_rv_std":     z_rv_std,        # (n_rv, T*N)
        "ciclo_max":    ciclo_max,
    }


def _rebalanceo_vp(recaudacion, rv, vivo, t, hist_rec, L, ciclo, T,
                   necesidad_vp_fn, tasa_desc):
    """
    Rebalanceo de fin de ciclo (idéntico en fase CDI y posterior):
    vende RV para cubrir el VP de los flujos del próximo ciclo si la
    recaudación no alcanza. Devuelve (recaudacion, rv) actualizados.
    [3.1] El VP de la necesidad se descuenta a ``tasa_desc`` (libre de riesgo),
    no al retorno realizado de la recaudación.
    """
    necesidad   = necesidad_vp_fn(t, L, ciclo, T, tasa_desc)
    falta       = np.maximum(0.0, necesidad - recaudacion)
    venta_rv    = np.minimum(rv, np.where(vivo, falta, 0))
    rv          = np.where(vivo, rv - venta_rv, rv)
    recaudacion = np.where(vivo, recaudacion + venta_rv, recaudacion)
    return recaudacion, rv


def _separar_monetario(recaudacion, monetario, vivo, t, L, T):
    """
    Separa de la recaudación el monetario necesario para el flujo del año
    siguiente (idéntico en ambas fases). Devuelve (recaudacion, monetario).
    """
    if t + 1 <= T:
        mon_sep     = np.where(vivo, np.minimum(recaudacion, L[t]), 0)
        recaudacion = np.where(vivo, recaudacion - mon_sep, recaudacion)
        monetario   = np.where(vivo, mon_sep, monetario)
    return recaudacion, monetario


def calcular_necesidad_vp(t_inicio, L, ciclo, T, tasa_desc, ret_prom=None):
    """
    Valor presente de los flujos del próximo ciclo.

    [3.1] La tasa de descuento es ``tasa_desc`` (libre de riesgo / curva), no el
    retorno realizado del fondo de recaudación. Descontar una NECESIDAD de
    fondos comprometida a la rentabilidad de un activo con riesgo sobreestima la
    capacidad de cubrirla: el flujo hay que tenerlo con (casi) certeza, así que
    su valor presente debe medirse contra una tasa sin riesgo. ``tasa_desc``
    puede ser un escalar (curva plana) o un array por escenario.

    ``ret_prom`` se mantiene solo por compatibilidad de forma (para derivar el
    shape del array de salida cuando ``tasa_desc`` es escalar); no se usa como
    tasa de descuento.
    """
    n_sig = min(ciclo, T - t_inicio)
    # forma de salida: por escenario si tasa_desc es array, escalar si no
    tasa = np.asarray(tasa_desc, dtype=float)
    if tasa.ndim == 0 and ret_prom is not None:
        necesidad = np.zeros(np.asarray(ret_prom).shape)
    else:
        necesidad = np.zeros(tasa.shape) if tasa.ndim > 0 else 0.0
    tasa_piso = np.maximum(tasa, 0.0)   # nunca descontar a tasa negativa
    for k in range(n_sig):
        necesidad = necesidad + L[t_inicio + k] / (1 + tasa_piso) ** (k + 1)
    return necesidad


def simular(params, w_cdi, w_rv_prop, semilla=None, shocks=None):
    """
    shocks: dict generado por generar_shocks(). Si se provee, se usan esos
    números aleatorios en lugar de generar nuevos — garantiza que Base,
    Óptimo y Markowitz enfrentan exactamente los mismos escenarios.
    Si shocks=None se genera internamente (comportamiento original).
    """
    if shocks is None and semilla is not None:
        np.random.seed(semilla)

    T             = params["T"]
    N             = params["N"]
    V0            = params["V0"]
    inflacion     = params["inflacion"]
    ciclo         = params["ciclo"]
    subfondos_cdi = params["subfondos_cdi"]
    subfondos_rv  = params["subfondos_rv"]
    corr_rv       = params["corr_rv"]
    rec_ret       = params["rec_retorno"]
    rec_vol       = params["rec_vol"]
    ret_mon       = subfondos_cdi[0]["retorno"]
    vol_mon       = subfondos_cdi[0]["vol"]
    # [3.1] tasa de descuento del VP de necesidades: libre de riesgo / curva.
    # Cae a 'rf' si no se especifica 'tasa_desc'.
    tasa_desc     = params.get("tasa_desc", params.get("rf", 0.03))

    n_rv  = len(subfondos_rv)
    w_rv  = 1.0 - w_cdi
    pesos = pesos_cdi(subfondos_cdi, w_cdi)

    L = construir_flujos(V0, params["flujo_pct"],
                          params.get("flujo_monto"), inflacion, T)

    anio_a_sub = {}
    for idx, s in enumerate(subfondos_cdi):
        for a in s["anios"]:
            anio_a_sub[a] = idx
    ciclo_max = max(anio_a_sub.keys()) if anio_a_sub else ciclo

    val_0 = np.array([V0 * p for p in pesos])

    # ── Shocks: externos (compartidos) o internos (independientes) ────────────
    if shocks is not None:
        r_cdi      = shocks["r_cdi_shocks"]
        r_rec      = shocks["r_rec"]
        r_mon_post = shocks["r_mon_post"]
        z_rv_std   = shocks["z_rv_std"]
    else:
        r_cdi      = _r_cdi_con_mtm(subfondos_cdi, ciclo_max, N, params=params)
        r_rec      = rec_ret + rec_vol * np.random.randn(T, N)
        if subfondos_cdi[0].get("a_termino", False):
            r_mon_post = np.full((T, N), ret_mon)
        else:
            r_mon_post = ret_mon + vol_mon * np.random.randn(T, N)
        nu_rv = params.get("rv_nu", 100)
        if nu_rv < 100:
            z_rv_std = t_dist.rvs(df=nu_rv, size=(n_rv, T * N)) * np.sqrt((nu_rv - 2) / nu_rv)
        else:
            z_rv_std = np.random.randn(n_rv, T * N)

    # Aplicar Cholesky + mu a las innovaciones RV (los pesos w_rv_prop sí varían por cartera)
    L_chol, _ = cholesky_rv(subfondos_rv, corr_rv)
    R_rv_raw  = (L_chol @ z_rv_std).reshape(n_rv, T, N)
    for i, s in enumerate(subfondos_rv):
        R_rv_raw[i] += s["retorno"]
    # Convertir a retornos simples log-normales: garantiza r > -100%
    R_rv_raw = _rv_log_to_simple(R_rv_raw, subfondos_rv)
    w_rv_arr = np.array(w_rv_prop)
    r_rv     = np.einsum("i,its->ts", w_rv_arr, R_rv_raw)

    acum_cdi = []
    for idx in range(len(subfondos_cdi)):
        acum_cdi.append(np.cumprod(1 + r_cdi[idx], axis=0))

    pendientes_pre = np.zeros((ciclo_max, N))
    for ti in range(ciclo_max):
        t = ti + 1
        for idx_s, sub in enumerate(subfondos_cdi):
            if t < min(sub["anios"]):
                pendientes_pre[ti] += val_0[idx_s] * acum_cdi[idx_s][ti]

    recaudacion = np.zeros(N)
    rv          = np.full(N, V0 * w_rv)
    monetario   = np.zeros(N)
    ruina       = np.zeros(N, dtype=int)
    vivo        = np.ones(N, dtype=bool)
    V_tray      = np.zeros((T, N))
    hist_rec    = np.zeros((ciclo, N))

    for t in range(1, T + 1):
        ti      = t - 1
        idx_cic = ti % ciclo

        # condicion de ruina
        if t <= ciclo_max:
            total_pat = recaudacion + rv + monetario + pendientes_pre[ti]
        else:
            total_pat = recaudacion + rv + monetario

        nueva_ruina        = vivo & (total_pat <= 0)
        ruina[nueva_ruina] = t
        vivo[nueva_ruina]  = False
        if not vivo.any():
            break

        # ── FASE CDI ──────────────────────────────────────────────────
        if t <= ciclo_max:

            if t in anio_a_sub:
                idx_s   = anio_a_sub[t]
                ingreso = val_0[idx_s] * acum_cdi[idx_s][ti]
            else:
                ingreso = np.zeros(N)

            neto        = ingreso - L[ti]
            mask_exc    = vivo & (neto >= 0)
            recaudacion = np.where(mask_exc, recaudacion + neto, recaudacion)

            mask_def    = vivo & (neto < 0)
            def_abs     = np.where(mask_def, np.abs(neto), 0.0)
            cubre_rec   = np.minimum(recaudacion, def_abs)
            recaudacion = np.where(mask_def, recaudacion - cubre_rec, recaudacion)
            rv          = np.where(mask_def, rv - (def_abs - cubre_rec), rv)

            recaudacion = np.where(vivo, recaudacion * (1 + r_rec[ti]), recaudacion)
            rv          = np.where(vivo, rv * (1 + r_rv[ti]), rv)

            hist_rec[idx_cic] = r_rec[ti]

            # FIN DE CICLO CDI: rebalanceo
            if t == ciclo_max:
                recaudacion, rv = _rebalanceo_vp(
                    recaudacion, rv, vivo, t, hist_rec, L, ciclo, T,
                    calcular_necesidad_vp, tasa_desc)
                recaudacion, monetario = _separar_monetario(
                    recaudacion, monetario, vivo, t, L, T)

        # ── FASE POSTERIOR ────────────────────────────────────────────
        else:
            idx_cic = ti % ciclo

            # monetario capitaliza y paga flujo
            monetario   = np.where(vivo,
                                    monetario * (1 + r_mon_post[ti]),
                                    monetario)
            falta_mon   = np.maximum(0.0, L[ti] - monetario)
            monetario   = np.where(vivo,
                                    np.maximum(0.0, monetario - L[ti]),
                                    monetario)

            # recaudacion cubre si falta
            cubre_rec   = np.minimum(recaudacion,
                                      np.where(vivo, falta_mon, 0))
            recaudacion = np.where(vivo, recaudacion - cubre_rec, recaudacion)
            falta_mon   = np.where(vivo,
                                    np.maximum(0.0, falta_mon - cubre_rec),
                                    falta_mon)

            # RV emergencia
            mask_emerg  = vivo & (falta_mon > 0)
            venta_emerg = np.minimum(rv, np.where(mask_emerg, falta_mon, 0))
            rv          = np.where(mask_emerg, rv - venta_emerg, rv)

            # capitalizar recaudacion y RV
            recaudacion = np.where(vivo,
                                    recaudacion * (1 + r_rec[ti]),
                                    recaudacion)
            rv          = np.where(vivo, rv * (1 + r_rv[ti]), rv)

            hist_rec[idx_cic] = r_rec[ti]

            # FIN DE CICLO POSTERIOR: rebalanceo
            es_fin_ciclo = (t % ciclo == 0) and (t < T)

            if es_fin_ciclo:
                recaudacion, rv = _rebalanceo_vp(
                    recaudacion, rv, vivo, t, hist_rec, L, ciclo, T,
                    calcular_necesidad_vp, tasa_desc)
                recaudacion, monetario = _separar_monetario(
                    recaudacion, monetario, vivo, t, L, T)

            elif t < T:
                recaudacion, monetario = _separar_monetario(
                    recaudacion, monetario, vivo, t, L, T)

        # patrimonio total
        if t <= ciclo_max:
            Vt = recaudacion + rv + monetario + pendientes_pre[ti]
        else:
            Vt = recaudacion + rv + monetario

        V_tray[ti] = np.where(vivo, Vt, -1.0)

    ruina[ruina == 0] = T
    V_final = recaudacion + rv + monetario
    V_final[ruina < T]                     = -1.0
    # Patrimonio = 0 también es ruina: no puede pagar futuros flujos
    ruina[(ruina == T) & (V_final <= 0)]   = T
    V_final[(ruina == T) & (V_final <= 0)] = -1.0

    return {"V_final": V_final, "V_trayect": V_tray, "ruina": ruina}


# ─────────────────────────────────────────────────────────────────────────────
# DÉFICIT CDI VECTORIZADO
# ─────────────────────────────────────────────────────────────────────────────

def calcular_deficit_cdi(params, w_cdi, semilla=None):
    if semilla is not None:
        np.random.seed(semilla)

    T             = params["T"]
    N             = params["N"]
    V0            = params["V0"]
    inflacion     = params["inflacion"]
    subfondos_cdi = params["subfondos_cdi"]

    pesos = pesos_cdi(subfondos_cdi, w_cdi)
    val_0 = np.array([V0 * p for p in pesos])
    L     = construir_flujos(V0, params["flujo_pct"],
                              params.get("flujo_monto"), inflacion, T)

    anio_a_sub = {}
    for idx, s in enumerate(subfondos_cdi):
        for a in s["anios"]:
            anio_a_sub[a] = idx
    ciclo_max = max(anio_a_sub.keys())

    r_cdi = _r_cdi_con_mtm(subfondos_cdi, ciclo_max, N)

    acum_cdi = []
    for idx in range(len(subfondos_cdi)):
        acum_cdi.append(np.cumprod(1 + r_cdi[idx], axis=0))

    deficit_mat = np.zeros((ciclo_max, N), dtype=np.int8)
    for t in range(1, ciclo_max + 1):
        ti = t - 1
        if t in anio_a_sub:
            idx_s   = anio_a_sub[t]
            ingreso = val_0[idx_s] * acum_cdi[idx_s][ti]
            deficit_mat[ti] = (ingreso < L[ti]).astype(np.int8)

    return deficit_mat.sum(axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# MÉTRICAS
# ─────────────────────────────────────────────────────────────────────────────

def calcular_metricas(resultado, params, w_cdi, w_rv_prop,
                      Sigma_global=None, subfondos_cdi=None, subfondos_rv=None):
    V_final   = resultado["V_final"]
    ruina     = resultado["ruina"]
    T         = params["T"]
    V0        = params["V0"]
    inflacion = params["inflacion"]
    obj_tipo  = params.get("obj_tipo", "inflacion")
    obj_monto = params.get("obj_monto", 0)

    if obj_tipo == "cero":
        V_obj = 0.0
    elif obj_tipo == "inflacion":
        V_obj = V0 * (1 + inflacion) ** T
    elif obj_tipo == "discrecional":
        V_obj = float(obj_monto)
    else:
        V_obj = V0 * (1 + inflacion) ** T

    prob_obj   = float(np.mean(V_final >= V_obj))
    shortfall  = float(np.mean(np.maximum(0, V_obj - V_final)))
    fallan     = V_final < V_obj
    sf_cond    = float(np.mean(V_obj - V_final[fallan])) if fallan.sum() > 0 else 0.0
    sf_rel     = (float(np.mean(np.maximum(0, (V_obj - V_final) / V_obj)))
                  if V_obj > 0
                  else float(np.mean(V_final < 0)))
    umbral     = float(np.percentile(V_final, 5))
    CVaR       = float(np.mean(V_final[V_final <= umbral]))
    prob_ruina = float(np.mean(V_final < 0))
    ruinas_idx = ruina[V_final < 0]
    mean_ruina = float(np.mean(ruinas_idx)) if len(ruinas_idx) > 0 else float(T)
    mean_final = float(np.mean(V_final))
    p5         = float(np.percentile(V_final, 5))
    p50        = float(np.percentile(V_final, 50))
    p95        = float(np.percentile(V_final, 95))

    ret_exp = None
    vol_exp = None
    sharpe  = None
    sortino = None
    if Sigma_global is not None and subfondos_cdi and subfondos_rv:
        pesos_c = pesos_cdi(subfondos_cdi, w_cdi)
        w_rv    = 1.0 - w_cdi
        w_full  = np.array(pesos_c + [w_rv * p for p in w_rv_prop])
        mu_full = np.array(
            [s["retorno"] for s in subfondos_cdi] +
            [s["retorno"] for s in subfondos_rv]
        )
        ret_exp = float(w_full @ mu_full)
        vol_exp = float(np.sqrt(w_full @ Sigma_global @ w_full))
        rf      = params.get("rf", 0.03)

        # Sharpe: (ret_exp - rf) / vol_exp
        if vol_exp > 0:
            sharpe = float((ret_exp - rf) / vol_exp)

        # Sortino: (ret_exp - rf) / downside_vol
        # incluye ruinas como retorno = -100% para no sesgar hacia arriba
        # (se evalúa la potencia solo sobre V_final>=0 para no generar NaN)
        V_safe       = np.where(V_final >= 0, V_final, V0)   # placeholder válido
        ret_pos      = (V_safe / V0) ** (1.0 / T) - 1.0
        ret_sim      = np.where(V_final >= 0, ret_pos, -1.0)
        exceso_neg   = np.minimum(0.0, ret_sim - rf)
        downside_vol = float(np.sqrt(np.mean(exceso_neg ** 2)))
        if downside_vol > 0:
            sortino = float((ret_exp - rf) / downside_vol)

    return {
        "V_obj":      V_obj,
        "prob_obj":   prob_obj,
        "shortfall":  shortfall,
        "sf_cond":    sf_cond,
        "sf_rel":     sf_rel,
        "CVaR":       CVaR,
        "prob_ruina": prob_ruina,
        "mean_ruina": mean_ruina,
        "mean_final": mean_final,
        "p5":         p5,
        "p50":        p50,
        "p95":        p95,
        "ret_exp":    ret_exp,
        "vol_exp":    vol_exp,
        "sharpe":     sharpe,
        "sortino":    sortino,
        "w_cdi":      w_cdi,
        "w_rv":       1.0 - w_cdi,
        "w_rv_prop":  list(w_rv_prop),
    }


# ─────────────────────────────────────────────────────────────────────────────
# SIMULACIÓN MARKOWITZ
# ─────────────────────────────────────────────────────────────────────────────

def simular_markowitz(params, w_mk, semilla=None, shocks=None):
    """
    shocks: dict de generar_shocks(). Si se provee, usa los mismos escenarios
    que Base y Óptimo para comparación justa.
    """
    if shocks is None and semilla is not None:
        np.random.seed(semilla)

    T             = params["T"]
    N             = params["N"]
    V0            = params["V0"]
    inflacion     = params["inflacion"]
    subfondos_cdi = params["subfondos_cdi"]
    subfondos_rv  = params["subfondos_rv"]
    corr_rv       = params["corr_rv"]
    rec_ret       = params["rec_retorno"]
    rec_vol       = params["rec_vol"]
    ciclo         = params["ciclo"]
    tasa_desc     = params.get("tasa_desc", params.get("rf", 0.03))   # [3.1]

    n_cdi = len(subfondos_cdi)
    n_rv  = len(subfondos_rv)

    L = construir_flujos(V0, params["flujo_pct"],
                          params.get("flujo_monto"), inflacion, T)

    w_cdi_vec    = np.array(w_mk[:n_cdi])
    w_rv_vec     = np.array(w_mk[n_cdi:])
    w_rv_tot     = float(w_rv_vec.sum())
    w_rv_prop    = (w_rv_vec / w_rv_tot).tolist() if w_rv_tot > 0 else [1/n_rv]*n_rv
    ciclo_max    = max(_anio_ultimo_flujo(s) for s in subfondos_cdi)
    vencimientos = _construir_vencimientos(subfondos_cdi)

    # ── Shocks: externos (compartidos) o internos ────────────────────────────
    if shocks is not None:
        # r_cdi_shocks tiene shape (ciclo_max, N) por subfondo
        # simular_markowitz itera hasta T — extender si ciclo_max < T
        raw_cdi = shocks["r_cdi_shocks"]
        r_cdi   = []
        for k, arr in enumerate(raw_cdi):
            if arr.shape[0] < T:
                # Rellenar con el retorno esperado del subfondo (sin ruido)
                # más allá del vencimiento el valor ya no fluctúa
                ext = np.full((T - arr.shape[0], N), subfondos_cdi[k]["retorno"])
                r_cdi.append(np.vstack([arr, ext]))
            else:
                r_cdi.append(arr[:T])
        r_rec      = shocks["r_rec"]
        z_rv_std   = shocks["z_rv_std"]
    else:
        r_cdi    = _r_cdi_con_mtm(subfondos_cdi, T, N, params=params)
        r_rec    = rec_ret + rec_vol * np.random.randn(T, N)
        nu_rv    = params.get("rv_nu", 100)
        if nu_rv < 100:
            z_rv_std = t_dist.rvs(df=nu_rv, size=(n_rv, T * N)) * np.sqrt((nu_rv - 2) / nu_rv)
        else:
            z_rv_std = np.random.randn(n_rv, T * N)

    L_chol, _ = cholesky_rv(subfondos_rv, corr_rv)
    R_rv_raw  = (L_chol @ z_rv_std).reshape(n_rv, T, N)
    for i, s in enumerate(subfondos_rv):
        R_rv_raw[i] += s["retorno"]
    # Convertir a retornos simples log-normales: garantiza r > -100%
    R_rv_raw = _rv_log_to_simple(R_rv_raw, subfondos_rv)
    w_rv_arr = np.array(w_rv_prop)
    r_rv     = np.einsum("i,its->ts", w_rv_arr, R_rv_raw)

    val_cdi_sim = np.tile(
        (V0 * w_cdi_vec)[:, np.newaxis], (1, N)
    ).astype(float)
    rv          = np.full(N, V0 * w_rv_tot)
    recaudacion = np.zeros(N)
    monetario   = np.zeros(N)
    hist_rec    = np.zeros((ciclo, N))
    ruina       = np.zeros(N, dtype=int)
    vivo        = np.ones(N, dtype=bool)
    V_tray      = np.zeros((T, N))

    ret_mon = subfondos_cdi[0]["retorno"]
    vol_mon = subfondos_cdi[0]["vol"]
    if shocks is not None:
        r_mon_post = shocks["r_mon_post"]
    elif subfondos_cdi[0].get("a_termino", False):
        r_mon_post = np.full((T, N), ret_mon)
    else:
        r_mon_post = ret_mon + vol_mon * np.random.randn(T, N)

    for t in range(1, T + 1):
        ti = t - 1

        total              = val_cdi_sim.sum(axis=0) + rv + recaudacion + monetario
        nueva_ruina        = vivo & (total <= 0)
        ruina[nueva_ruina] = t
        vivo[nueva_ruina]  = False
        if not vivo.any():
            break

        for idx in range(n_cdi):
            val_cdi_sim[idx] = np.where(vivo,
                                         val_cdi_sim[idx] * (1 + r_cdi[idx][ti]),
                                         val_cdi_sim[idx])

        flujo_t   = L[ti]
        pendiente = np.full(N, flujo_t)

        if t <= ciclo_max:
            # capitalizar rv y recaudacion en fase CDI
            rv          = np.where(vivo, rv * (1 + r_rv[ti]), rv)
            recaudacion = np.where(vivo, recaudacion * (1 + r_rec[ti]), recaudacion)

            if t == 1:
                disponible     = val_cdi_sim[0].copy()
                venta          = np.minimum(np.where(vivo, pendiente, 0), disponible)
                val_cdi_sim[0] = np.where(vivo, val_cdi_sim[0] - venta, val_cdi_sim[0])
                pendiente      = np.where(vivo, np.maximum(0, pendiente - venta), pendiente)
                if t == vencimientos[0]:
                    excedente      = np.where(vivo, np.maximum(0.0, val_cdi_sim[0]), 0)
                    recaudacion    = np.where(vivo, recaudacion + excedente, recaudacion)
                    val_cdi_sim[0] = np.where(vivo, 0.0, val_cdi_sim[0])

            else:
                for idx in range(1, n_cdi):
                    s_cdi = subfondos_cdi[idx]

                    if s_cdi.get("a_termino", False):
                        venc = vencimientos[idx]
                        if t < venc:
                            continue
                        if t == venc:
                            disponible       = val_cdi_sim[idx].copy()
                            venta            = np.minimum(np.where(vivo, pendiente, 0),
                                                           disponible)
                            val_cdi_sim[idx] = np.where(vivo,
                                                          val_cdi_sim[idx] - venta,
                                                          val_cdi_sim[idx])
                            pendiente        = np.where(vivo,
                                                         np.maximum(0, pendiente - venta),
                                                         pendiente)
                            excedente        = np.where(vivo,
                                                         np.maximum(0.0, val_cdi_sim[idx]),
                                                         0)
                            recaudacion      = np.where(vivo,
                                                         recaudacion + excedente,
                                                         recaudacion)
                            val_cdi_sim[idx] = np.where(vivo, 0.0, val_cdi_sim[idx])
                        continue

                    ultimo  = vencimientos[idx]
                    en_anio = t in s_cdi["anios"]

                    if en_anio:
                        disponible       = val_cdi_sim[idx].copy()
                        venta            = np.minimum(np.where(vivo, pendiente, 0),
                                                       disponible)
                        val_cdi_sim[idx] = np.where(vivo,
                                                      val_cdi_sim[idx] - venta,
                                                      val_cdi_sim[idx])
                        pendiente        = np.where(vivo,
                                                     np.maximum(0, pendiente - venta),
                                                     pendiente)
                        if t == ultimo:
                            excedente        = np.where(vivo,
                                                         np.maximum(0.0, val_cdi_sim[idx]),
                                                         0)
                            recaudacion      = np.where(vivo,
                                                         recaudacion + excedente,
                                                         recaudacion)
                            val_cdi_sim[idx] = np.where(vivo, 0.0, val_cdi_sim[idx])

                    if np.all(pendiente[vivo] <= 1e-6):
                        break

                mask_rec    = vivo & (pendiente > 0)
                cubre_rec   = np.minimum(recaudacion, np.where(mask_rec, pendiente, 0))
                recaudacion = np.where(mask_rec, recaudacion - cubre_rec, recaudacion)
                pendiente   = np.where(mask_rec, np.maximum(0, pendiente - cubre_rec), pendiente)

                mask_rv   = vivo & (pendiente > 0)
                venta_rv  = np.minimum(rv, np.where(mask_rv, pendiente, 0))
                rv        = np.where(mask_rv, rv - venta_rv, rv)

            # FIN CICLO CDI: rebalanceo igual que simular()
            if t == ciclo_max:
                hist_rec[0]  = r_rec[ti]   # primer dato para fase posterior
                # Markowitz aproxima el retorno promedio de recaudación con la
                # tasa esperada (no tiene histórico completo en este punto).
                necesidad    = calcular_necesidad_vp(t, L, ciclo, T, tasa_desc)
                falta        = np.maximum(0.0, necesidad - recaudacion)
                venta_rv_reb = np.minimum(rv, np.where(vivo, falta, 0))
                rv           = np.where(vivo, rv - venta_rv_reb, rv)
                recaudacion  = np.where(vivo, recaudacion + venta_rv_reb, recaudacion)
                recaudacion, monetario = _separar_monetario(
                    recaudacion, monetario, vivo, t, L, T)

        else:
            idx_cic = ti % ciclo

            # al inicio de la fase posterior: volcar cualquier remanente CDI a recaudación
            if t == ciclo_max + 1:
                remanente   = val_cdi_sim.sum(axis=0)
                recaudacion = np.where(vivo, recaudacion + remanente, recaudacion)
                val_cdi_sim[:] = 0.0

            # monetario capitaliza con retiros mensuales y paga flujo anual
            r_m_post    = np.where(vivo,
                                    (1.0 + r_mon_post[ti]) ** (1.0/12) - 1.0,
                                    0.0)
            factor_post = (1.0 + r_m_post) ** 12
            C_post      = flujo_t / 12.0
            # np.where evalúa ambas ramas: blindar el divisor para no generar
            # NaN/inf cuando r_m_post ~ 0 (el resultado se descarta igualmente).
            r_m_safe    = np.where(r_m_post > 1e-12, r_m_post, 1.0)
            anualidad   = np.where(r_m_post > 1e-12,
                                   (factor_post - 1.0) / r_m_safe,
                                   12.0)
            mon_vf      = np.where(vivo,
                                    monetario * factor_post - C_post * anualidad,
                                    monetario)
            falta_mon   = np.where(vivo, np.maximum(0.0, -mon_vf), 0.0)
            monetario   = np.where(vivo, np.maximum(0.0, mon_vf), monetario)

            # recaudacion cubre si falta
            cubre_rec   = np.minimum(recaudacion, np.where(vivo, falta_mon, 0))
            recaudacion = np.where(vivo, recaudacion - cubre_rec, recaudacion)
            falta_mon   = np.where(vivo, np.maximum(0.0, falta_mon - cubre_rec), falta_mon)

            # RV emergencia
            mask_emerg  = vivo & (falta_mon > 0)
            venta_emerg = np.minimum(rv, np.where(mask_emerg, falta_mon, 0))
            rv          = np.where(mask_emerg, rv - venta_emerg, rv)

            # capitalizar recaudacion y RV
            recaudacion = np.where(vivo, recaudacion * (1 + r_rec[ti]), recaudacion)
            rv          = np.where(vivo, rv * (1 + r_rv[ti]), rv)

            hist_rec[idx_cic] = r_rec[ti]

            # rebalanceo en múltiplos de ciclo igual que simular()
            es_fin_ciclo = (t % ciclo == 0) and (t < T)
            if es_fin_ciclo:
                necesidad    = calcular_necesidad_vp(t, L, ciclo, T, tasa_desc)
                falta        = np.maximum(0.0, necesidad - recaudacion)
                venta_rv     = np.minimum(rv, np.where(vivo, falta, 0))
                rv           = np.where(vivo, rv - venta_rv, rv)
                recaudacion  = np.where(vivo, recaudacion + venta_rv, recaudacion)
                recaudacion, monetario = _separar_monetario(
                    recaudacion, monetario, vivo, t, L, T)
            elif t < T:
                recaudacion, monetario = _separar_monetario(
                    recaudacion, monetario, vivo, t, L, T)

        Vt = val_cdi_sim.sum(axis=0) + rv + recaudacion + monetario
        V_tray[ti] = np.where(vivo, Vt, -1.0)

    ruina[ruina == 0] = T
    V_final = val_cdi_sim.sum(axis=0) + rv + recaudacion + monetario
    V_final[ruina < T]                    = -1.0
    ruina[(ruina == T) & (V_final < 0)]   = T
    V_final[(ruina == T) & (V_final < 0)] = -1.0

    return {"V_final": V_final, "V_trayect": V_tray, "ruina": ruina}


# ─────────────────────────────────────────────────────────────────────────────
# DEBUG: TRAYECTORIA DETALLADA AÑO A AÑO
# ─────────────────────────────────────────────────────────────────────────────

def _debug_trayectoria(params, w_cdi_val, w_rv_prop_val,
                        w_mk=None, semilla=42, sim_idx=0):
    if semilla is not None:
        np.random.seed(semilla)

    T             = params["T"]
    N             = max(sim_idx + 1, 100)
    V0            = params["V0"]
    inflacion     = params["inflacion"]
    ciclo         = params["ciclo"]
    subfondos_cdi = params["subfondos_cdi"]
    subfondos_rv  = params["subfondos_rv"]
    corr_rv       = params["corr_rv"]
    rec_ret       = params["rec_retorno"]
    rec_vol       = params["rec_vol"]
    ret_mon       = subfondos_cdi[0]["retorno"]
    vol_mon       = subfondos_cdi[0]["vol"]

    n_cdi = len(subfondos_cdi)
    n_rv  = len(subfondos_rv)

    L = construir_flujos(V0, params["flujo_pct"],
                          params.get("flujo_monto"), inflacion, T)

    if w_mk is not None:
        w_cdi_vec = list(w_mk[:n_cdi])
        w_rv_vec  = list(w_mk[n_cdi:])
        w_rv_tot  = sum(w_rv_vec)
        w_rv_p    = [w/w_rv_tot for w in w_rv_vec] if w_rv_tot > 0 else [1/n_rv]*n_rv
    else:
        pesos_c   = pesos_cdi(subfondos_cdi, w_cdi_val)
        w_cdi_vec = pesos_c
        w_rv_tot  = 1.0 - w_cdi_val
        w_rv_p    = list(w_rv_prop_val)

    ciclo_max    = max(_anio_ultimo_flujo(s) for s in subfondos_cdi)
    vencimientos = _construir_vencimientos(subfondos_cdi)

    r_cdi = _r_cdi_con_mtm(subfondos_cdi, T, N, params=params)

    r_rec      = rec_ret + rec_vol * np.random.randn(T, N)
    r_mon_post = ret_mon + vol_mon * np.random.randn(T, N)

    L_chol, _ = cholesky_rv(subfondos_rv, corr_rv)
    Z_rv      = np.random.randn(n_rv, T * N)
    R_rv_raw  = (L_chol @ Z_rv).reshape(n_rv, T, N)
    for i, s in enumerate(subfondos_rv):
        R_rv_raw[i] += s["retorno"]
    w_rv_arr = np.array(w_rv_p)
    r_rv     = np.einsum("i,its->ts", w_rv_arr, R_rv_raw)

    s = sim_idx
    val_cdi   = [float(V0 * w_cdi_vec[i]) for i in range(n_cdi)]
    rv_val    = float(V0 * w_rv_tot)
    rec_val   = 0.0
    mon_val   = 0.0
    hist_rec  = []
    log       = []

    for t in range(1, T + 1):
        ti      = t - 1
        idx_cic = ti % ciclo

        flujo_t    = float(L[ti])
        ventas     = {sub["nombre"]: 0.0 for sub in subfondos_cdi}
        excedentes = {sub["nombre"]: 0.0 for sub in subfondos_cdi}
        venta_rec  = 0.0
        venta_rv_t = 0.0
        venta_reb  = 0.0
        mon_sep    = 0.0

        # ── FASE CDI ──────────────────────────────────────────────────
        if t <= ciclo_max:

            if w_mk is not None:
                # logica Markowitz
                for idx in range(n_cdi):
                    val_cdi[idx] *= (1 + float(r_cdi[idx][ti, s]))
                rv_val  *= (1 + float(r_rv[ti, s]))
                rec_val *= (1 + float(r_rec[ti, s]))

                if t == 1:
                    v = min(flujo_t, val_cdi[0])
                    ventas[subfondos_cdi[0]["nombre"]] = v
                    val_cdi[0] -= v
                    pendiente   = max(0.0, flujo_t - v)
                    if t == vencimientos[0]:
                        exc = max(0.0, val_cdi[0])
                        excedentes[subfondos_cdi[0]["nombre"]] = exc
                        rec_val   += exc
                        val_cdi[0] = 0.0
                else:
                    pendiente = flujo_t
                    for idx in range(1, n_cdi):
                        sub = subfondos_cdi[idx]
                        if sub.get("a_termino", False):
                            venc = vencimientos[idx]
                            if t < venc: continue
                            if t == venc:
                                v = min(pendiente, val_cdi[idx])
                                ventas[sub["nombre"]] = v
                                val_cdi[idx] -= v
                                pendiente = max(0.0, pendiente - v)
                                exc = max(0.0, val_cdi[idx])
                                excedentes[sub["nombre"]] = exc
                                rec_val     += exc
                                val_cdi[idx] = 0.0
                            continue
                        ultimo  = vencimientos[idx]
                        en_anio = t in sub["anios"]
                        if en_anio:
                            v = min(pendiente, val_cdi[idx])
                            ventas[sub["nombre"]] = v
                            val_cdi[idx] -= v
                            pendiente = max(0.0, pendiente - v)
                            if t == ultimo:
                                exc = max(0.0, val_cdi[idx])
                                excedentes[sub["nombre"]] = exc
                                rec_val     += exc
                                val_cdi[idx] = 0.0
                        if pendiente <= 1e-6: break

                    if pendiente > 0:
                        v         = min(rec_val, pendiente)
                        venta_rec = v
                        rec_val  -= v
                        pendiente = max(0.0, pendiente - v)
                    if pendiente > 0:
                        v          = min(rv_val, pendiente)
                        venta_rv_t = v
                        rv_val    -= v

            else:
                # logica óptimo CDI
                for idx, sub in enumerate(subfondos_cdi):
                    ultimo = max(sub["anios"]) if sub["anios"] else 0
                    if t <= ultimo and val_cdi[idx] > 0:
                        r_idx = min(ti, len(r_cdi[idx]) - 1)
                        val_cdi[idx] *= (1 + float(r_cdi[idx][r_idx, s]))
                rv_val *= (1 + float(r_rv[ti, s]))

                anio_a_sub_local = {}
                for idx, sub in enumerate(subfondos_cdi):
                    for a in sub["anios"]:
                        anio_a_sub_local[a] = idx

                if t in anio_a_sub_local:
                    idx_s   = anio_a_sub_local[t]
                    ingreso = val_cdi[idx_s]
                else:
                    ingreso = 0.0

                neto = ingreso - flujo_t
                if neto >= 0:
                    rec_val += neto
                    if t in anio_a_sub_local:
                        ventas[subfondos_cdi[anio_a_sub_local[t]]["nombre"]] = flujo_t
                        val_cdi[anio_a_sub_local[t]] = 0.0
                else:
                    if t in anio_a_sub_local:
                        ventas[subfondos_cdi[anio_a_sub_local[t]]["nombre"]] = ingreso
                        val_cdi[anio_a_sub_local[t]] = 0.0
                    deficit = abs(neto)
                    if rec_val >= deficit:
                        venta_rec = deficit
                        rec_val  -= deficit
                    else:
                        venta_rec  = rec_val
                        venta_rv_t = deficit - rec_val
                        rv_val    -= venta_rv_t
                        rec_val    = 0.0

                rec_val *= (1 + float(r_rec[ti, s]))
                hist_rec.append(float(r_rec[ti, s]))

                # FIN CICLO CDI: rebalanceo
                if t == ciclo_max:
                    ret_prom = sum(hist_rec) / len(hist_rec) if hist_rec else rec_ret
                    n_sig    = min(ciclo, T - t)
                    necesidad = sum(
                        L[t + k] / (1 + max(ret_prom, 0.001)) ** (k + 1)
                        for k in range(n_sig)
                    )
                    falta     = max(0.0, necesidad - rec_val)
                    venta_reb = min(rv_val, falta)
                    rv_val   -= venta_reb
                    rec_val  += venta_reb

                    if t + 1 <= T:
                        mon_sep  = min(rec_val, float(L[t]))
                        rec_val -= mon_sep
                        mon_val  = mon_sep

        # ── FASE POSTERIOR ────────────────────────────────────────────
        else:
            rv_val *= (1 + float(r_rv[ti, s]))

            # monetario capitaliza y paga
            mon_val   *= (1 + float(r_mon_post[ti, s]))
            falta_mon  = max(0.0, flujo_t - mon_val)
            mon_val    = max(0.0, mon_val - flujo_t)

            if falta_mon > 0:
                v         = min(rec_val, falta_mon)
                venta_rec = v
                rec_val  -= v
                falta_mon = max(0.0, falta_mon - v)

            if falta_mon > 0:
                v          = min(rv_val, falta_mon)
                venta_rv_t = v
                rv_val    -= v

            rec_val *= (1 + float(r_rec[ti, s]))
            hist_rec.append(float(r_rec[ti, s]))

            es_fin_ciclo = (t % ciclo == 0) and (t < T)
            if es_fin_ciclo:
                ret_prom  = sum(hist_rec[-ciclo:]) / ciclo
                n_sig     = min(ciclo, T - t)
                necesidad = sum(
                    L[t + k] / (1 + max(ret_prom, 0.001)) ** (k + 1)
                    for k in range(n_sig)
                )
                falta     = max(0.0, necesidad - rec_val)
                venta_reb = min(rv_val, falta)
                rv_val   -= venta_reb
                rec_val  += venta_reb

                if t + 1 <= T:
                    mon_sep  = min(rec_val, float(L[t]))
                    rec_val -= mon_sep
                    mon_val  = mon_sep

            elif t < T:
                mon_sep  = min(rec_val, float(L[t]))
                rec_val -= mon_sep
                mon_val  = mon_sep

        patrimonio = sum(val_cdi) + rv_val + rec_val + mon_val

        fila = {
            "Año":                       t,
            "Flujo (ini)":               round(flujo_t, 0),
            "Recaudación (fin)":         round(rec_val, 0),
            "RV (fin)":                  round(rv_val, 0),
            "Monetario (fin)":           round(mon_val, 0),
            "Venta Rec (ini)":           round(venta_rec, 0),
            "Venta RV emergencia (ini)": round(venta_rv_t, 0),
            "Venta RV rebalanceo (fin)": round(venta_reb, 0),
            "Monetario separado (fin)":  round(mon_sep, 0),
            "Patrimonio (fin)":          round(patrimonio, 0),
        }

        for idx, sub in enumerate(subfondos_cdi):
            fila[f"{sub['nombre']} (fin)"]               = round(val_cdi[idx], 0)
            fila[f"Venta {sub['nombre']} (ini)"]         = round(ventas[sub["nombre"]], 0)
            if excedentes.get(sub["nombre"], 0) > 0:
                fila[f"Excedente→Rec {sub['nombre']} (fin)"] = round(excedentes[sub["nombre"]], 0)

        log.append(fila)

    return log


def simular_markowitz_debug(params, w_mk, semilla=42, n_sim=1000):
    """Debug trayectoria Markowitz — promedio de n_sim simulaciones."""
    logs = []
    for i in range(n_sim):
        log = _debug_trayectoria(params,
                                  w_cdi_val=None,
                                  w_rv_prop_val=None,
                                  w_mk=w_mk,
                                  semilla=semilla + i,
                                  sim_idx=0)
        logs.append(log)
    return _promediar_logs(logs)


def simular_optimo_debug(params, w_cdi, w_rv_prop, semilla=42, n_sim=1000):
    """Debug trayectoria óptimo — promedio de n_sim simulaciones."""
    logs = []
    for i in range(n_sim):
        log = _debug_trayectoria(params,
                                  w_cdi_val=w_cdi,
                                  w_rv_prop_val=w_rv_prop,
                                  w_mk=None,
                                  semilla=semilla + i,
                                  sim_idx=0)
        logs.append(log)
    return _promediar_logs(logs)


# ─────────────────────────────────────────────────────────────────────────────
# SIMULACIÓN LIVIANA CDI — para optimización nivel 3
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# FLUJO MÁXIMO CON PROB RUINA ≤ UMBRAL
# ─────────────────────────────────────────────────────────────────────────────

def calcular_flujo_max(params, w_cdi, w_rv_prop, umbral_ruina=0.01, semilla=42):
    """
    Búsqueda binaria del flujo máximo anual (como % de V0) tal que
    prob_ruina <= umbral_ruina.

    Usa N reducido para rapidez — mismo orden que opt_N.
    Retorna el flujo_pct máximo encontrado, o None si incluso flujo=0 supera umbral.
    """
    p = dict(params)
    p["N"]           = params.get("opt_N", 5_000)
    p["flujo_monto"] = None   # siempre trabajar en % de V0

    def prob_ruina_flujo(flujo_pct):
        p["flujo_pct"] = flujo_pct
        res = simular(p, w_cdi, w_rv_prop, semilla=semilla)
        return float(np.mean(res["V_final"] < 0))

    # verificar caso extremo: flujo=0 ya supera umbral
    if prob_ruina_flujo(0.0) > umbral_ruina:
        return None

    # búsqueda binaria entre 0 y 50%
    lo, hi = 0.0, 0.50
    for _ in range(20):   # 20 iteraciones → precisión ~0.05bps
        mid = (lo + hi) / 2
        if prob_ruina_flujo(mid) <= umbral_ruina:
            lo = mid
        else:
            hi = mid

    return float(lo)


def simular_cdi_liviano(params, w_cdi, semilla=None):
    """
    Simula solo la fase CDI (años 1..ciclo_max) de forma vectorizada.
    Devuelve arrays año a año para calcular déficit y excedente por subfondo.
    No simula RV ni fase posterior — más rápido para optimización nivel 3.

    Retorna dict con arrays shape (ciclo_max, N):
        ingreso[t]      — ingreso del subfondo que vence en año t
        flujo[t]        — flujo requerido en año t
        deficit_rec[t]  — déficit cubierto por recaudación
        deficit_rv[t]   — déficit cubierto por RV (emergencia)
        excedente[t]    — excedente enviado a recaudación al vencer subfondo
        ret_sub[t]      — retorno del subfondo que vence en año t
        vol_sub[t]      — volatilidad del subfondo que vence en año t
    """
    if semilla is not None:
        np.random.seed(semilla)

    T             = params["T"]
    N             = params.get("opt_N", 2_000)
    V0            = params["V0"]
    inflacion     = params["inflacion"]
    ciclo         = params["ciclo"]
    subfondos_cdi = params["subfondos_cdi"]
    rec_ret       = params["rec_retorno"]
    rec_vol       = params["rec_vol"]

    L         = construir_flujos(V0, params["flujo_pct"],
                                  params.get("flujo_monto"), inflacion, T)
    pesos     = pesos_cdi(subfondos_cdi, w_cdi)
    val_0     = np.array([V0 * p for p in pesos])

    anio_a_sub = {}
    for idx, s in enumerate(subfondos_cdi):
        for a in s["anios"]:
            anio_a_sub[a] = idx
    ciclo_max = max(anio_a_sub.keys()) if anio_a_sub else ciclo

    r_cdi = _r_cdi_con_mtm(subfondos_cdi, ciclo_max, N, params=params)

    r_rec = rec_ret + rec_vol * np.random.randn(ciclo_max, N)

    acum_cdi = [np.cumprod(1 + r_cdi[idx], axis=0)
                for idx in range(len(subfondos_cdi))]

    ingreso_arr     = np.zeros((ciclo_max, N))
    flujo_arr       = np.zeros((ciclo_max, N))
    deficit_rec_arr = np.zeros((ciclo_max, N))
    deficit_rv_arr  = np.zeros((ciclo_max, N))
    excedente_arr   = np.zeros((ciclo_max, N))
    ret_sub_arr     = np.zeros(ciclo_max)
    vol_sub_arr     = np.zeros(ciclo_max)

    recaudacion = np.zeros(N)
    w_rv        = 1.0 - w_cdi
    rv          = np.full(N, V0 * w_rv)

    for t in range(1, ciclo_max + 1):
        ti = t - 1

        if t in anio_a_sub:
            idx_s           = anio_a_sub[t]
            ingreso         = val_0[idx_s] * acum_cdi[idx_s][ti]
            ret_sub_arr[ti] = subfondos_cdi[idx_s]["retorno"]
            vol_sub_arr[ti] = subfondos_cdi[idx_s]["vol"]
        else:
            ingreso         = np.zeros(N)
            ret_sub_arr[ti] = rec_ret
            vol_sub_arr[ti] = 0.0

        flujo_t = L[ti]
        neto    = ingreso - flujo_t

        mask_exc          = neto >= 0
        excedente         = np.where(mask_exc, neto, 0.0)
        excedente_arr[ti] = excedente
        recaudacion       = np.where(mask_exc, recaudacion + excedente, recaudacion)

        mask_def            = neto < 0
        def_abs             = np.where(mask_def, np.abs(neto), 0.0)
        cubre_rec           = np.minimum(recaudacion, def_abs)
        recaudacion         = np.where(mask_def, recaudacion - cubre_rec, recaudacion)
        deficit_rec_arr[ti] = cubre_rec
        resto_def           = def_abs - cubre_rec
        cubre_rv            = np.minimum(rv, resto_def)
        rv                  = np.where(mask_def, rv - cubre_rv, rv)
        deficit_rv_arr[ti]  = cubre_rv

        ingreso_arr[ti] = ingreso
        flujo_arr[ti]   = flujo_t
        recaudacion     = recaudacion * (1 + r_rec[ti])

    return {
        "ingreso":     ingreso_arr,
        "flujo":       flujo_arr,
        "deficit_rec": deficit_rec_arr,
        "deficit_rv":  deficit_rv_arr,
        "excedente":   excedente_arr,
        "ret_sub":     ret_sub_arr,
        "vol_sub":     vol_sub_arr,
        "ciclo_max":   ciclo_max,
        "N":           N,
        "T":           T,
        "rec_retorno": rec_ret,
    }


def _promediar_logs(logs):
    """Promedia año a año todas las columnas numéricas de múltiples logs."""
    T = len(logs[0])
    resultado = []
    for ti in range(T):
        fila_base = logs[0][ti].copy()
        for key in fila_base:
            if key == "Año":
                continue
            vals = [log[ti][key] for log in logs if key in log[ti]]
            if vals and isinstance(vals[0], (int, float)):
                fila_base[key] = round(sum(vals) / len(vals), 0)
        resultado.append(fila_base)
    return resultado