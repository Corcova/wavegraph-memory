"""Simulador numérico e ferramentas de problema inverso para o Estudo 1 do WaveGraph-Memory."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline


@dataclass(frozen=True)
class ParametrosCorda:
    """Parâmetros físicos homogêneos das cordas."""

    rho: float = 1.0  # kg/m
    tensao: float = 4.0  # N

    @property
    def c(self) -> float:
        """Velocidade de propagação da onda (m/s)."""
        return float(np.sqrt(self.tensao / self.rho))

    @property
    def impedancia(self) -> float:
        """Impedância característica Z = sqrt(rho * T) = T / c (N*s/m)."""
        return float(np.sqrt(self.rho * self.tensao))


@dataclass(frozen=True)
class ParametrosVertice:
    """Parâmetros do oscilador massa-mola-amortecedor no vértice central."""

    m: float = 0.0  # kg
    gamma: float = 0.0  # N*s/m
    k: float = 0.0  # N/m

    def frequencia_natural(self) -> float:
        if self.m <= 0.0 or self.k <= 0.0:
            return 0.0
        return float(np.sqrt(self.k / self.m))

    def frequencia_amortecida(self, impedancia_total: float) -> float:
        """Frequência angular amortecida considerando amortecimento interno + radiativo."""
        if self.m <= 0.0 or self.k <= 0.0:
            return 0.0
        gamma_eff = self.gamma + impedancia_total
        disc = self.k / self.m - (gamma_eff / (2.0 * self.m)) ** 2
        return float(np.sqrt(max(disc, 0.0)))

    def taxa_decaimento(self, impedancia_total: float) -> float:
        """Taxa de decaimento exponencial alpha = (gamma + 3Z)/(2m) (1/s)."""
        if self.m <= 0.0:
            return np.inf
        return float((self.gamma + impedancia_total) / (2.0 * self.m))


def pulso_gaussiano(
    x: np.ndarray,
    xc: float,
    sigma_x: float,
    amplitude: float = 1.0,
    c: float = 2.0,
    direcao: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Retorna deslocamento e velocidade iniciais de um pulso gaussiano viajante.

    Para `direcao = -1`, a onda viaja no sentido de x decrescente (em direção ao vértice x=0):
        u(x, t) = phi(x + c*t) => u_t(x, 0) = +c * phi'(x).
    Para `direcao = +1`, viaja no sentido de x crescente:
        u(x, t) = phi(x - c*t) => u_t(x, 0) = -c * phi'(x).
    """
    z = (x - xc) / sigma_x
    u = amplitude * np.exp(-0.5 * z * z)
    du_dx = -(x - xc) / (sigma_x**2) * u
    v = (-direcao * c) * du_dx
    return u, v


def pulso_gabor(
    x: np.ndarray,
    xc: float,
    sigma_x: float,
    freq_hz: float,
    amplitude: float = 1.0,
    c: float = 2.0,
    direcao: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Retorna deslocamento e velocidade iniciais de um pacote de Gabor viajante."""
    dx_c = x - xc
    env = amplitude * np.exp(-0.5 * (dx_c / sigma_x) ** 2)
    kc = 2.0 * np.pi * freq_hz / c
    cos_t = np.cos(kc * dx_c)
    sin_t = np.sin(kc * dx_c)
    u = env * cos_t
    du_dx = env * (-(dx_c / (sigma_x**2)) * cos_t - kc * sin_t)
    v = (-direcao * c) * du_dx
    return u, v


def calcular_energia_continua_aprox(
    x: np.ndarray, u: np.ndarray, v: np.ndarray, params: ParametrosCorda
) -> float:
    """Energia mecânica aproximada na malha espacial para normalização de condições iniciais."""
    dx = float(x[1] - x[0])
    du_dx = np.gradient(u, dx)
    densidade = 0.5 * params.rho * v**2 + 0.5 * params.tensao * du_dx**2
    return float(np.trapezoid(densidade, x))


def normalizar_energia_inicial(
    u: np.ndarray,
    v: np.ndarray,
    x: np.ndarray,
    params: ParametrosCorda,
    energia_alvo: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Escala (u, v) linearmente para que a energia inicial seja igual a energia_alvo."""
    e0 = calcular_energia_continua_aprox(x, u, v, params)
    fator = float(np.sqrt(energia_alvo / e0))
    return u * fator, v * fator, fator


def simular_corda_1d_com_energia(
    comprimento: float = 10.0,
    intervalos: int = 800,
    t_max: float = 3.0,
    cfl: float = 0.5,
    centro: float = 2.0,
    largura: float = 0.25,
    amplitude: float = 1.0,
    sensores: Sequence[float] = (4.0, 7.0),
    params: ParametrosCorda = ParametrosCorda(),
    instantes_perfil: Sequence[float] = (0.0, 1.0, 2.5),
) -> dict:
    """Simula um pulso viajando à direita em corda 1D com extremos fixos e rastreia energia discreta."""
    c = params.c
    x = np.linspace(0.0, comprimento, intervalos + 1)
    dx = comprimento / intervalos
    dt = cfl * dx / c
    n_passos = int(round(t_max / dt))
    tempo = np.arange(n_passos + 1) * dt

    sensores_arr = np.asarray(sensores, dtype=float)
    indices_s = np.rint(sensores_arr / dx).astype(int)

    u0, v0 = pulso_gaussiano(x, centro, largura, amplitude=amplitude, c=c, direcao=+1)
    u0[0] = 0.0
    u0[-1] = 0.0
    v0[0] = 0.0
    v0[-1] = 0.0

    anterior = u0.copy()
    atual = u0.copy()
    atual[1:-1] = (
        u0[1:-1]
        + dt * v0[1:-1]
        + 0.5 * cfl**2 * (u0[2:] - 2.0 * u0[1:-1] + u0[:-2])
    )
    atual[0] = 0.0
    atual[-1] = 0.0

    registros = np.zeros((len(tempo), len(indices_s)))
    registros[0] = anterior[indices_s]
    registros[1] = atual[indices_s]

    energia_total = np.zeros(len(tempo) - 1)
    energia_cinetica = np.zeros(len(tempo) - 1)
    energia_potencial = np.zeros(len(tempo) - 1)

    def _energia_meio_passo(u_ant: np.ndarray, u_atu: np.ndarray) -> tuple[float, float]:
        vel = (u_atu[1:-1] - u_ant[1:-1]) / dt
        ec = 0.5 * params.rho * dx * float(np.sum(vel * vel))
        grad_ant = u_ant[1:] - u_ant[:-1]
        grad_atu = u_atu[1:] - u_atu[:-1]
        ep = 0.5 * (params.tensao / dx) * float(np.sum(grad_ant * grad_atu))
        return ec, ep

    ec0, ep0 = _energia_meio_passo(anterior, atual)
    energia_cinetica[0] = ec0
    energia_potencial[0] = ep0
    energia_total[0] = ec0 + ep0

    alvo_passos = {int(round(t_inst / dt)): t_inst for t_inst in instantes_perfil}
    perfis: dict[float, np.ndarray] = {}
    if 0 in alvo_passos:
        perfis[0.0] = anterior.copy()

    for n in range(1, n_passos):
        seguinte = np.zeros_like(atual)
        seguinte[1:-1] = (
            2.0 * atual[1:-1]
            - anterior[1:-1]
            + cfl**2 * (atual[2:] - 2.0 * atual[1:-1] + atual[:-2])
        )
        anterior, atual = atual, seguinte
        registros[n + 1] = atual[indices_s]
        ec, ep = _energia_meio_passo(anterior, atual)
        energia_cinetica[n] = ec
        energia_potencial[n] = ep
        energia_total[n] = ec + ep
        if (n + 1) in alvo_passos:
            perfis[float(tempo[n + 1])] = atual.copy()

    exato = amplitude * np.exp(
        -0.5 * ((sensores_arr[None, :] - centro - c * tempo[:, None]) / largura) ** 2
    )
    erro_max = float(np.max(np.abs(registros - exato)))
    t_chegada = tempo[np.argmax(registros, axis=0)]
    atraso_medido = float(t_chegada[1] - t_chegada[0])
    atraso_teorico = float((sensores_arr[1] - sensores_arr[0]) / c)
    drift_energia_rel = float(
        np.max(np.abs(energia_total - energia_total[0])) / energia_total[0]
    )

    return {
        "x": x,
        "dx": dx,
        "dt": dt,
        "tempo": tempo,
        "tempo_energia": tempo[:-1] + 0.5 * dt,
        "sensores": sensores_arr,
        "registros": registros,
        "exato": exato,
        "perfis": perfis,
        "t_chegada": t_chegada,
        "atraso_medido": atraso_medido,
        "atraso_teorico": atraso_teorico,
        "erro_max": erro_max,
        "energia_cinetica": energia_cinetica,
        "energia_potencial": energia_potencial,
        "energia_total": energia_total,
        "drift_energia_rel": drift_energia_rel,
    }


def simular_grafo_y(
    comprimento: float = 20.0,
    intervalos: int = 1000,
    t_max: float = 11.0,
    cfl: float = 0.5,
    params_corda: ParametrosCorda = ParametrosCorda(),
    params_vertice: ParametrosVertice = ParametrosVertice(),
    pulsos: Sequence[dict] | None = None,
    sensores: dict[int, Sequence[float]] | None = None,
    condicao_inicial_fn: Callable[[np.ndarray, ParametrosCorda], tuple[np.ndarray, np.ndarray]] | None = None,
    rastrear_energia: bool = True,
) -> dict:
    """Simula propagação de ondas em grafo em Y (3 arestas idênticas, x=0 no vértice, x=L fixo).

    Args:
        pulsos: lista de dicts com chaves opcionais:
            'xc' (float), 'sigma_x' (float), 'amplitude' (float), 'tipo' ('gaussiano'|'gabor'), 'freq_hz' (float).
        sensores: dicionário {aresta_idx: [posições em m]}.
        condicao_inicial_fn: função opcional (x, params_corda) -> (u0_aresta0, v0_aresta0) que sobrescreve `pulsos`.
    """
    c = params_corda.c
    rho = params_corda.rho
    tensao = params_corda.tensao

    x = np.linspace(0.0, comprimento, intervalos + 1)
    dx = comprimento / intervalos
    dt = cfl * dx / c
    n_passos = int(round(t_max / dt))
    tempo = np.arange(n_passos + 1) * dt

    # Estado: u[e, j] para e in {0, 1, 2}, j in {0, ..., N}
    u0 = np.zeros((3, intervalos + 1), dtype=float)
    v0 = np.zeros((3, intervalos + 1), dtype=float)

    if condicao_inicial_fn is not None:
        u_init, v_init = condicao_inicial_fn(x, params_corda)
        u0[0] = u_init
        v0[0] = v_init
    else:
        if pulsos is None:
            pulsos = [{"xc": 3.0, "sigma_x": 0.30, "amplitude": 1.0, "tipo": "gaussiano"}]
        for p in pulsos:
            tipo = p.get("tipo", "gaussiano")
            xc = float(p["xc"])
            sigma_x = float(p["sigma_x"])
            amp = float(p.get("amplitude", 1.0))
            if tipo == "gabor":
                du, dv = pulso_gabor(
                    x, xc, sigma_x, float(p["freq_hz"]), amplitude=amp, c=c, direcao=-1
                )
            else:
                du, dv = pulso_gaussiano(x, xc, sigma_x, amplitude=amp, c=c, direcao=-1)
            u0[0] += du
            v0[0] += dv

    # Enforce Dirichlet nos extremos externos e continuidade no vértice
    u0[:, -1] = 0.0
    v0[:, -1] = 0.0
    q0 = float(u0[0, 0])
    vq0 = float(v0[0, 0])
    u0[:, 0] = q0
    v0[:, 0] = vq0

    m_eff = params_vertice.m + 1.5 * rho * dx
    gamma_v = params_vertice.gamma
    k_v = params_vertice.k

    # Primeiro passo (Taylor 2a ordem)
    anterior = u0.copy()
    atual = np.zeros_like(u0)
    atual[:, 1:-1] = (
        u0[:, 1:-1]
        + dt * v0[:, 1:-1]
        + 0.5 * cfl**2 * (u0[:, 2:] - 2.0 * u0[:, 1:-1] + u0[:, :-2])
    )
    forca_vertice_0 = (tensao / dx) * float(np.sum(u0[:, 1] - q0))
    a_v0 = (forca_vertice_0 - gamma_v * vq0 - k_v * q0) / m_eff
    q1 = q0 + dt * vq0 + 0.5 * (dt**2) * a_v0
    atual[:, 0] = q1
    atual[:, -1] = 0.0

    # Configurar sensores
    if sensores is None:
        sensores = {1: [2.0]}
    sensores_idx: dict[int, np.ndarray] = {}
    sensores_pos: dict[int, np.ndarray] = {}
    registros: dict[int, np.ndarray] = {}
    for aresta, posicoes in sensores.items():
        pos_arr = np.asarray(posicoes, dtype=float)
        idx_arr = np.rint(pos_arr / dx).astype(int)
        sensores_pos[aresta] = pos_arr
        sensores_idx[aresta] = idx_arr
        reg = np.zeros((len(tempo), len(idx_arr)), dtype=float)
        reg[0] = anterior[aresta, idx_arr]
        reg[1] = atual[aresta, idx_arr]
        registros[aresta] = reg

    qv = np.zeros(len(tempo), dtype=float)
    qv[0] = anterior[0, 0]
    qv[1] = atual[0, 0]

    # Energia discreta exata nos meios-passos t_{n+1/2}
    if rastrear_energia:
        e_ramos = np.zeros((len(tempo) - 1, 3), dtype=float)
        e_vertice = np.zeros(len(tempo) - 1, dtype=float)
        e_diss = np.zeros(len(tempo) - 1, dtype=float)

        def _computar_energias(u_ant: np.ndarray, u_atu: np.ndarray) -> tuple[np.ndarray, float]:
            vel_int = (u_atu[:, 1:-1] - u_ant[:, 1:-1]) / dt
            vel_v = (u_atu[0, 0] - u_ant[0, 0]) / dt
            ec_ramos = 0.5 * rho * dx * (0.5 * vel_v**2 + np.sum(vel_int * vel_int, axis=1))
            grad_ant = u_ant[:, 1:] - u_ant[:, :-1]
            grad_atu = u_atu[:, 1:] - u_atu[:, :-1]
            ep_ramos = 0.5 * (tensao / dx) * np.sum(grad_ant * grad_atu, axis=1)
            ev = 0.5 * params_vertice.m * vel_v**2 + 0.5 * k_v * float(u_atu[0, 0] * u_ant[0, 0])
            return ec_ramos + ep_ramos, float(ev)

        e_ramos[0], e_vertice[0] = _computar_energias(anterior, atual)
        e_diss_acum = 0.0
        e_diss[0] = 0.0
    else:
        e_ramos = np.empty((0, 3))
        e_vertice = np.empty(0)
        e_diss = np.empty(0)
        e_diss_acum = 0.0

    coef_next = m_eff / (dt**2) + gamma_v / (2.0 * dt)
    coef_curr = 2.0 * m_eff / (dt**2) - k_v
    coef_prev = m_eff / (dt**2) - gamma_v / (2.0 * dt)
    cfl2 = cfl**2
    t_over_dx = tensao / dx

    for n in range(1, n_passos):
        seguinte = np.zeros_like(atual)
        seguinte[:, 1:-1] = (
            2.0 * atual[:, 1:-1]
            - anterior[:, 1:-1]
            + cfl2 * (atual[:, 2:] - 2.0 * atual[:, 1:-1] + atual[:, :-2])
        )
        q_curr = float(atual[0, 0])
        q_prev = float(anterior[0, 0])
        forca_cordas = t_over_dx * float(np.sum(atual[:, 1] - q_curr))
        q_next = (coef_curr * q_curr - coef_prev * q_prev + forca_cordas) / coef_next
        seguinte[:, 0] = q_next
        seguinte[:, -1] = 0.0

        if rastrear_energia:
            vel_centrada = (q_next - q_prev) / (2.0 * dt)
            e_diss_acum += gamma_v * dt * (vel_centrada**2)
            e_ramos[n], e_vertice[n] = _computar_energias(atual, seguinte)
            e_diss[n] = e_diss_acum

        anterior, atual = atual, seguinte
        qv[n + 1] = q_next
        for aresta, idx_arr in sensores_idx.items():
            registros[aresta][n + 1] = atual[aresta, idx_arr]

    resultado = {
        "x": x,
        "dx": dx,
        "dt": dt,
        "tempo": tempo,
        "qv": qv,
        "sensores_pos": sensores_pos,
        "registros": registros,
        "u_final": atual,
    }
    if rastrear_energia:
        e_cordas = np.sum(e_ramos, axis=1)
        e_total = e_cordas + e_vertice + e_diss
        drift_rel = float(np.max(np.abs(e_total - e_total[0])) / e_total[0])
        resultado.update(
            {
                "tempo_energia": tempo[:-1] + 0.5 * dt,
                "e_ramos": e_ramos,
                "e_cordas": e_cordas,
                "e_vertice": e_vertice,
                "e_diss": e_diss,
                "e_total": e_total,
                "drift_energia_rel": drift_rel,
            }
        )
    return resultado


def solucao_analitica_vertice_dinamico(
    tempo: np.ndarray,
    xc: float,
    sigma_x: float,
    amplitude: float = 1.0,
    params_corda: ParametrosCorda = ParametrosCorda(),
    params_vertice: ParametrosVertice = ParametrosVertice(),
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve exatamente (via RK45) a EDO reduzida do vértice antes dos ecos externos:
        m_v q'' + (gamma_v + 3Z) q' + k_v q = 2 Z g_in'(t),
    onde g_in(t) = phi(c*t) para um pulso gaussiano inicialmente centrado em xc.
    """
    c = params_corda.c
    z = params_corda.impedancia
    m_v = params_vertice.m
    gamma_v = params_vertice.gamma
    k_v = params_vertice.k

    def g_in(t: float) -> float:
        return float(amplitude * np.exp(-0.5 * ((c * t - xc) / sigma_x) ** 2))

    def dg_in_dt(t: float) -> float:
        arg = c * t - xc
        return float(-c * arg / (sigma_x**2) * amplitude * np.exp(-0.5 * (arg / sigma_x) ** 2))

    if m_v == 0.0 and gamma_v == 0.0 and k_v == 0.0:
        q_vals = (2.0 / 3.0) * np.array([g_in(float(t)) for t in tempo])
        dq_vals = (2.0 / 3.0) * np.array([dg_in_dt(float(t)) for t in tempo])
        return q_vals, dq_vals

    def rhs(t: float, y: list[float]) -> list[float]:
        q, qdot = y
        qddot = (2.0 * z * dg_in_dt(t) - (gamma_v + 3.0 * z) * qdot - k_v * q) / m_v
        return [qdot, qddot]

    q0 = (2.0 / 3.0) * g_in(0.0) if m_v == 0.0 else g_in(0.0)
    dq0 = 0.0
    sol = solve_ivp(
        rhs,
        (float(tempo[0]), float(tempo[-1])),
        [q0, dq0],
        t_eval=tempo,
        method="RK45",
        rtol=1e-10,
        atol=1e-12,
    )
    return sol.y[0], sol.y[1]


def construir_matriz_resposta(
    tempo: np.ndarray,
    resposta_unitaria: np.ndarray,
    atrasos_pulsos: Sequence[float],
    t_obs_inicio: float,
    t_obs_fim: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Constrói a matriz de projeto Phi na janela [t_obs_inicio, t_obs_fim] por deslocamento temporal."""
    mask = (tempo >= t_obs_inicio - 1e-12) & (tempo <= t_obs_fim + 1e-12)
    t_win = tempo[mask]
    dt = float(tempo[1] - tempo[0])
    spline = CubicSpline(tempo, resposta_unitaria, bc_type="natural", extrapolate=False)

    phi = np.zeros((len(t_win), len(atrasos_pulsos)), dtype=float)
    for col, delta_t in enumerate(atrasos_pulsos):
        # Se delta_t for múltiplo exato da grade, usar indexação exata sem erro de interpolação
        n_shift = delta_t / dt
        if abs(n_shift - round(n_shift)) < 1e-9:
            shift = int(round(n_shift))
            idx_win = np.flatnonzero(mask)
            idx_src = idx_win - shift
            valid = idx_src >= 0
            phi[valid, col] = resposta_unitaria[idx_src[valid]]
        else:
            t_eval = t_win - delta_t
            vals = spline(t_eval)
            vals = np.where((t_eval >= tempo[0]) & (t_eval <= tempo[-1]), vals, 0.0)
            phi[:, col] = vals
    return t_win, phi


def resolver_tikhonov(
    phi: np.ndarray, y_obs: np.ndarray, reg_lambda: float = 0.0
) -> np.ndarray:
    """Resolve (Phi^T Phi + lambda I) a = Phi^T y_obs."""
    n_cols = phi.shape[1]
    gram = phi.T @ phi + reg_lambda * np.eye(n_cols)
    rhs = phi.T @ y_obs
    return np.linalg.solve(gram, rhs)


def numero_condicionamento(phi: np.ndarray) -> float:
    """Número de condicionamento espectral de Phi (ou inf se degenerada)."""
    s = np.linalg.svd(phi, compute_uv=False)
    if s.size == 0 or s[-1] <= 1e-15:
        return float(np.inf)
    return float(s[0] / s[-1])


def avaliar_monte_carlo(
    phi: np.ndarray,
    a_true: np.ndarray,
    sigma_noise: float,
    reg_lambda: float,
    n_mc: int = 200,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """Avalia estatísticas de erro relativo ||a_hat - a_true||_2 / ||a_true||_2 de forma vetorizada."""
    if rng is None:
        rng = np.random.default_rng(42)
    y_clean = phi @ a_true
    ruido = rng.normal(0.0, sigma_noise, size=(len(y_clean), n_mc))
    y_noisy = y_clean[:, None] + ruido

    n_cols = phi.shape[1]
    gram = phi.T @ phi + reg_lambda * np.eye(n_cols)
    proj = np.linalg.solve(gram, phi.T)
    a_hat = proj @ y_noisy  # shape: (n_cols, n_mc)

    norm_true = float(np.linalg.norm(a_true))
    erros = np.linalg.norm(a_hat - a_true[:, None], axis=0) / norm_true
    return {
        "mediana": float(np.median(erros)),
        "p25": float(np.percentile(erros, 25)),
        "p75": float(np.percentile(erros, 75)),
        "media": float(np.mean(erros)),
        "desvio": float(np.std(erros)),
        "cond": numero_condicionamento(phi),
    }
