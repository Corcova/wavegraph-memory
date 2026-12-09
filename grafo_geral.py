"""Solver de EDP (equação da onda) em grafo métrico arbitrário com vértices dinâmicos.

Mesmo esquema do `wavegraph_sim.simular_grafo_y` (leapfrog nas arestas; Kirchhoff com
massa-mola-amortecedor nos vértices), generalizado para qualquer topologia, e com
extremos externos absorventes (condição de Mur de 1ª ordem) para simular caudas longas.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Vertice:
    nome: str
    m: float = 0.0
    gamma: float = 0.0
    k: float = 0.0
    absorvente: bool = False  # extremo externo transparente (Mur)


@dataclass
class Aresta:
    a: str           # vértice em x = 0
    b: str           # vértice em x = L
    L: float
    nome: str = ""


@dataclass
class Grafo:
    vertices: dict[str, Vertice] = field(default_factory=dict)
    arestas: list[Aresta] = field(default_factory=list)

    def add_v(self, nome: str, **kw) -> None:
        self.vertices[nome] = Vertice(nome, **kw)

    def add_a(self, a: str, b: str, L: float, nome: str = "") -> None:
        self.arestas.append(Aresta(a, b, L, nome or f"{a}-{b}"))


def simular(
    g: Grafo,
    t_max: float,
    pulso: dict,
    sensor: tuple[str, float],
    rho: float = 1.0,
    tensao: float = 4.0,
    dx: float = 0.02,
    cfl: float = 0.5,
    registrar_vertices: tuple[str, ...] = (),
) -> dict:
    """Simula a propagação de um pulso gaussiano viajante.

    pulso = {"aresta": nome, "xc": posição (m, a partir do vértice `a`), "sigma_x": ..., "amplitude": ...};
    o pulso viaja em direção ao vértice `a` da aresta. sensor = (nome_aresta, x a partir de `a`).
    """
    c = np.sqrt(tensao / rho)
    dt = cfl * dx / c
    r2 = cfl**2
    n_passos = int(np.ceil(t_max / dt))

    idx_a = {a.nome: i for i, a in enumerate(g.arestas)}
    n_int = [max(int(round(a.L / dx)), 2) for a in g.arestas]
    x_ar = [np.arange(n + 1) * (a.L / n) for a, n in zip(g.arestas, n_int)]
    # Cada aresta tem seu próprio passo dx_e = L / n (≈ dx); CFL local r_e = c·dt/dx_e
    dxs = [a.L / n for a, n in zip(g.arestas, n_int)]
    if min(dxs) < 0.5 * dx:
        raise ValueError("Aresta curta demais para o dx escolhido.")
    r2s = [(c * dt / d) ** 2 for d in dxs]
    if max(r2s) > 1.0:
        raise ValueError("CFL local > 1 em alguma aresta.")

    # Estado em três níveis de tempo
    u_ant = [np.zeros(n + 1) for n in n_int]
    u_atu = [np.zeros(n + 1) for n in n_int]

    # Pulso viajante exato em dois níveis: u(x, t) = φ(x + c t), viajando para x = 0
    ia = idx_a[pulso["aresta"]]
    xc, sx, amp = pulso["xc"], pulso["sigma_x"], pulso.get("amplitude", 1.0)
    phi = lambda x: amp * np.exp(-0.5 * ((x - xc) / sx) ** 2)
    u_ant[ia] = phi(x_ar[ia] - c * 0.0)
    u_atu[ia] = phi(x_ar[ia] + c * dt)

    # Incidência vértice -> (aresta, lado)
    incid: dict[str, list[tuple[int, int]]] = {v: [] for v in g.vertices}
    for i, a in enumerate(g.arestas):
        incid[a.a].append((i, 0))
        incid[a.b].append((i, -1))

    def q_de(v: str, u: list[np.ndarray]) -> float:
        i, lado = incid[v][0]
        return float(u[i][lado])

    # Coerência inicial dos vértices (o pulso começa longe deles)
    for v in g.vertices:
        for niv in (u_ant, u_atu):
            q = q_de(v, niv)
            for i, lado in incid[v]:
                niv[i][lado] = q

    # Coeficientes dos vértices dinâmicos/passivos
    coefs = {}
    for nome, v in g.vertices.items():
        grau = len(incid[nome])
        m_eff = v.m + sum(0.5 * rho * dxs[i] for i, _ in incid[nome])
        coefs[nome] = (
            m_eff / dt**2 + v.gamma / (2 * dt),
            2 * m_eff / dt**2 - v.k,
            m_eff / dt**2 - v.gamma / (2 * dt),
        )
    murs = [(c * dt - d) / (c * dt + d) for d in dxs]
    t_over_dxs = [tensao / d for d in dxs]

    i_s = idx_a[sensor[0]]
    j_s = int(round(sensor[1] / dxs[i_s]))
    tempo = np.arange(n_passos + 1) * dt
    reg = np.zeros(n_passos + 1)
    reg[0], reg[1] = u_ant[i_s][j_s], u_atu[i_s][j_s]
    reg_v = {v: np.zeros(n_passos + 1) for v in registrar_vertices}
    for v in registrar_vertices:
        reg_v[v][0], reg_v[v][1] = q_de(v, u_ant), q_de(v, u_atu)

    for n in range(1, n_passos):
        u_seg = []
        for i in range(len(g.arestas)):
            un = np.empty_like(u_atu[i])
            un[1:-1] = 2 * u_atu[i][1:-1] - u_ant[i][1:-1] + r2s[i] * (u_atu[i][2:] - 2 * u_atu[i][1:-1] + u_atu[i][:-2])
            u_seg.append(un)
        for nome, v in g.vertices.items():
            if v.absorvente:
                (i, lado), = incid[nome]
                viz = 1 if lado == 0 else -2
                q_new = u_atu[i][viz] + murs[i] * (u_seg[i][viz] - u_atu[i][lado])
            else:
                q_c = q_de(nome, u_atu)
                q_p = q_de(nome, u_ant)
                forca = 0.0
                for i, lado in incid[nome]:
                    viz = 1 if lado == 0 else -2
                    forca += t_over_dxs[i] * (u_atu[i][viz] - q_c)
                c_n, c_c, c_p = coefs[nome]
                q_new = (c_c * q_c - c_p * q_p + forca) / c_n
            for i, lado in incid[nome]:
                u_seg[i][lado] = q_new
        u_ant, u_atu = u_atu, u_seg
        reg[n + 1] = u_atu[i_s][j_s]
        for v in registrar_vertices:
            reg_v[v][n + 1] = q_de(v, u_atu)

    return {"tempo": tempo, "sinal": reg, "vertices": reg_v, "dt": dt}
