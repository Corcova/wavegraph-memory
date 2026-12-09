"""Topologia em estrela com hastes ressonantes: projeto pela equação característica e validação na EDP.

Topologia: uma junção passiva J na linha principal (entrada -> J -> sensor) e N_v hastes curtas
de comprimento ℓ presas em J, cada uma terminada num ressonador massa-mola (m_v, k_v).
Polos da rede = raízes de D(s) = 2Z + Σ_v Z_in,v(s), com
    Z_in,v(s) = Z (Z_R,v + Z tanh(sℓ/c)) / (Z + Z_R,v tanh(sℓ/c)),   Z_R,v(s) = m_v s + γ_v + k_v / s.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

from exemplo_transmissao_imagem import (
    blocos_ocultos_cenario,
    blocos_para_mascara_temporal,
    construir_matriz_imagem,
    gerar_digito_5_16x16,
)
from grafo_geral import Grafo, simular
from wavegraph_sim import resolver_tikhonov

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figuras"
RES_DIR = BASE_DIR / "resultados"

Z, TENSAO, C = 2.0, 4.0, 2.0
DT_SEP = 0.80
SIGMA_RUIDO = 0.01
LIMIAR_SNR = 3.0
T_MAX = 60.0
B = 5
T_BLOCO = (B - 1) * DT_SEP + 0.45
ALPHA_ALVO = 1.0 / (2.0 * T_BLOCO)                              # condição R3: τ* = 2T
OMEGA_ALVO = np.array([(2 * np.pi - 5 * np.pi / 6), (2 * np.pi - np.pi / 2), (2 * np.pi - np.pi / 6)]) / DT_SEP  # R2
LAMBDA_ALVO = -ALPHA_ALVO + 1j * OMEGA_ALVO

CENARIOS = [
    ("A_completo", 0.80, "A"),
    ("B1_apagao_1px", 0.80, "B1"),
    ("B2_apagao_2px_quad", 0.80, "B2"),
    ("C1_apagao_2px_colinear", 1.05, "C1"),
    ("C2_apagao_5px_longo", 0.80, "C2"),
]


# ---------------------------------------------------------------- projeto (equação característica)
def z_in(s, m, k, ell, gamma=0.0):
    z_r = m * s + gamma + k / s
    th = np.tanh(s * ell / C)
    return Z * (z_r + Z * th) / (Z + z_r * th)


def d_rede(s, ms, ks, ells):
    return 2 * Z + sum(z_in(s, m, k, l) for m, k, l in zip(ms, ks, ells))


def projetar_estrela(ell: float) -> tuple[np.ndarray, np.ndarray]:
    """Resolve D(λ_v) = 0 nos 3 polos-alvo para (m_v, k_v), com hastes de comprimento ℓ."""
    ells = [ell] * 3

    def res(p):
        d = np.array([d_rede(lam, p[:3], p[3:], ells) for lam in LAMBDA_ALVO])
        return np.concatenate([d.real, d.imag])

    x0 = np.concatenate([np.full(3, 2.0), 2.0 * OMEGA_ALVO**2])
    sol = least_squares(res, x0, bounds=(1e-3, np.inf), xtol=1e-14, ftol=1e-14)
    if sol.cost > 1e-10:
        raise RuntimeError(f"Projeto inviável para ℓ = {ell}")
    return sol.x[:3], sol.x[3:]


def projetar_ingenuo() -> tuple[np.ndarray, np.ndarray]:
    """Cada ressonador projetado isolado (haste semi-infinita, α = Z/2m), ignorando o acoplamento por J."""
    m = Z / (2 * ALPHA_ALVO)
    return np.full(3, m), m * (OMEGA_ALVO**2 + ALPHA_ALVO**2)


# ---------------------------------------------------------------- EDP
def grafo_estrela(ms, ks, ell) -> Grafo:
    g = Grafo()
    g.add_v("J")
    for e in ("in", "out"):
        g.add_v(e, absorvente=True)
        g.add_a("J", e, 10.0, e)
    for v in range(len(ms)):
        g.add_v(f"R{v}", m=float(ms[v]), k=float(ks[v]))
        g.add_a("J", f"R{v}", ell, f"haste{v}")
    return g


def grafo_y(m, k) -> Grafo:
    g = Grafo()
    g.add_v("J", m=m, k=k)
    for e in ("in", "out", "x"):
        g.add_v(e, absorvente=True)
        g.add_a("J", e, 10.0, e)
    return g


def resposta_edp(g: Grafo) -> tuple[np.ndarray, np.ndarray]:
    r = simular(g, T_MAX, {"aresta": "in", "xc": 3.0, "sigma_x": 0.3}, ("out", 2.0))
    passo = int(round(0.02 / r["dt"]))
    return r["tempo"][::passo], r["sinal"][::passo]


def matrix_pencil(y: np.ndarray, dt: float, ordem: int) -> np.ndarray:
    n = len(y)
    L = n // 2
    Y = np.array([y[i:i + L + 1] for i in range(n - L)])
    _, _, vh = np.linalg.svd(Y, full_matrices=False)
    V = vh[:ordem].conj().T
    z = np.linalg.eigvals(np.linalg.pinv(V[:-1]) @ V[1:])
    p = np.log(z.astype(complex)) / dt
    p = p[np.imag(p) > 1e-6]
    return p[np.argsort(np.imag(p))]


def polos_edp(t_h, h) -> np.ndarray:
    sel = (t_h > 4.5) & (t_h < 30.0)
    return matrix_pencil(h[sel][::5], 5 * (t_h[1] - t_h[0]), 6)


# ---------------------------------------------------------------- reconstrução
def avaliar(t_h, h, a_true, cenario, dt_sep) -> dict:
    t_g, phi = construir_matriz_imagem(t_h, h, a_true.size, dt_sep)
    phi = np.nan_to_num(phi)
    blocos = blocos_ocultos_cenario(cenario)
    obs, _ = blocos_para_mascara_temporal(t_g, blocos, dt_sep)
    y = phi @ a_true + np.random.default_rng(7).normal(0.0, SIGMA_RUIDO, len(t_g))
    a_hat = resolver_tikhonov(phi[obs], y[obs], reg_lambda=SIGMA_RUIDO**2)
    out = {"psnr_global_db": float(20 * np.log10(1 / np.sqrt(np.mean((a_hat - a_true) ** 2)))), "a_hat": a_hat}
    if blocos:
        oc = [i for b in blocos for i in b]
        rmse = np.sqrt(np.mean((a_hat[oc] - a_true[oc]) ** 2))
        out["rmse_oculto_normalizado"] = float(rmse / np.sqrt(np.mean(a_true[oc] ** 2)))
        b = blocos[len(blocos) // 2]
        snr = np.linalg.svd(phi[obs][:, b], compute_uv=False) / SIGMA_RUIDO
        out["snr_direcoes"] = [float(v) for v in snr]
        out["direcoes_observaveis"] = int(np.sum(snr >= LIMIAR_SNR))
    return out


# ---------------------------------------------------------------- esquema da topologia
def desenhar_topologias(ax):
    ax.set_xlim(0, 10.4)
    ax.set_ylim(-0.2, 6.4)
    ax.axis("off")

    def corda(x0, y0, x1, y1, **kw):
        ax.plot([x0, x1], [y0, y1], color=kw.get("cor", "0.25"), lw=kw.get("lw", 2.0), zorder=1)

    # (a) Y original
    ax.text(0.1, 6.15, "(a) Y original: transporte e memória no MESMO vértice", fontsize=9, fontweight="bold")
    corda(0.4, 4.6, 2.6, 4.6)
    corda(2.6, 4.6, 4.6, 4.6)
    corda(2.6, 4.6, 3.8, 5.6)
    ax.scatter([2.6], [4.6], s=260, color="C0", zorder=3, edgecolor="k")
    ax.text(2.6, 4.05, "m, k\n(2 graus de lib.)", ha="center", va="top", fontsize=7.5)
    ax.annotate("", xy=(1.6, 4.85), xytext=(0.6, 4.85), arrowprops=dict(arrowstyle="->", color="C3"))
    ax.text(0.5, 5.0, "pulsos", fontsize=7.5, color="C3")
    ax.scatter([4.1], [4.6], marker="v", s=80, color="k", zorder=3)
    ax.text(4.1, 4.3, "sensor", ha="center", va="top", fontsize=7.5)
    ax.text(3.95, 5.65, "ramo 3 (perde energia)", fontsize=7, color="0.4")

    # (b) estrela com hastes ressonantes
    ax.text(5.3, 6.15, "(b) Estrela: transporte em J, memória nas hastes", fontsize=9, fontweight="bold")
    yj = 4.0
    corda(5.4, yj, 7.6, yj)
    corda(7.6, yj, 9.9, yj)
    ax.scatter([7.6], [yj], s=90, color="white", edgecolor="k", zorder=3)
    ax.text(7.6, yj - 0.3, "J (passiva)", ha="center", va="top", fontsize=7.5)
    ax.annotate("", xy=(6.6, yj + 0.25), xytext=(5.6, yj + 0.25), arrowprops=dict(arrowstyle="->", color="C3"))
    ax.text(5.5, yj + 0.4, "pulsos", fontsize=7.5, color="C3")
    ax.scatter([9.1], [yj], marker="v", s=80, color="k", zorder=3)
    ax.text(9.1, yj - 0.3, "sensor", ha="center", va="top", fontsize=7.5)
    cores = ["C1", "C2", "C4"]
    for i, ang in enumerate((125, 90, 55)):
        x1 = 7.6 + 1.3 * np.cos(np.radians(ang))
        y1 = yj + 1.3 * np.sin(np.radians(ang))
        corda(7.6, yj, x1, y1, cor=cores[i], lw=2.4)
        ax.scatter([x1], [y1], s=200, color=cores[i], edgecolor="k", zorder=3)
        ax.text(x1, y1 + 0.28, f"R{i + 1}", ha="center", fontsize=8)
    ax.text(8.5, 5.55, "haste ℓ = acoplamento\nmassa = memória", fontsize=7.5)

    # Equações
    ax.text(0.1, 2.5,
            "Y original:  polos = raízes de  m s² + 3Z s + k = 0   →  1 par de polos  →  posto ≤ 2\n"
            "Estrela:      polos = raízes de  D(s) = 2Z + Σ_v Z_in,v(s) = 0   →  N_v pares  →  posto ≤ 2N_v\n"
            "                  Z_in,v(s) = Z·(Z_R,v + Z·tanh(s·l/c)) / (Z + Z_R,v·tanh(s·l/c)),   Z_R,v = m_v s + γ_v + k_v/s\n"
            "Sensor:        U(s) = 2Z·F(s) / D(s)   →  cada polo é excitado pelo pulso E visto pelo sensor\n"
            "                  (a mesma junção J dá entrada e saída da memória: controlabilidade = observabilidade)",
            fontsize=8, family="monospace", va="top")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 9.5, "axes.labelsize": 9.5})
    img = gerar_digito_5_16x16()
    a_true = img.ravel()

    ell_proj = 0.4
    ms_p, ks_p = projetar_estrela(ell_proj)
    ms_i, ks_i = projetar_ingenuo()
    topologias = {
        "Y_passivo": ("Y passivo", grafo_y(0.0, 0.0), None),
        "Y_m4": ("Y dinâmico (m=4)", grafo_y(4.0, 144.0), None),
        "estrela_ingenua": ("Estrela ingênua", grafo_estrela(ms_i, ks_i, ell_proj), (ms_i, ks_i)),
        "estrela_projetada": ("Estrela projetada", grafo_estrela(ms_p, ks_p, ell_proj), (ms_p, ks_p)),
    }

    resultados = {
        "alvo": {"alpha": ALPHA_ALVO, "omega_d": OMEGA_ALVO.tolist(), "ell_m": ell_proj},
        "topologias": {},
    }
    respostas, recs = {}, {}
    for chave, (rotulo, g, params) in topologias.items():
        t_h, h = resposta_edp(g)
        respostas[chave] = (t_h, h)
        info = {"rotulo": rotulo, "cenarios": {}}
        if params is not None:
            info["m_v"] = params[0].tolist()
            info["k_v"] = params[1].tolist()
            p = polos_edp(t_h, h)
            info["polos_edp"] = [[float(v.real), float(v.imag)] for v in p]
        for cen, dts, rot in CENARIOS:
            r = avaliar(t_h, h, a_true, cen, dts)
            recs[(chave, rot)] = r.pop("a_hat")
            info["cenarios"][rot] = r
        resultados["topologias"][chave] = info
        txt = " | ".join(
            f"{rot}: " + (f"{c['psnr_global_db']:.1f} dB" if rot == "A"
                          else f"{c['rmse_oculto_normalizado']:.2f} ({c['direcoes_observaveis']} dir)")
            for rot, c in info["cenarios"].items()
        )
        print(f"[{rotulo}] {txt}")
        if "polos_edp" in info:
            print("   polos EDP:", np.round([complex(*v) for v in info["polos_edp"]], 3))

    # Varredura do comprimento da haste
    ells = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8]
    var = {"ell": [], "psnr_A": [], "rmse_C2": [], "snr_min_C2": [], "m_v": [], "k_v": []}
    for ell in ells:
        try:
            ms, ks = projetar_estrela(ell)
        except RuntimeError:
            continue
        t_h, h = resposta_edp(grafo_estrela(ms, ks, ell))
        rA = avaliar(t_h, h, a_true, "A_completo", DT_SEP)
        rC = avaliar(t_h, h, a_true, "C2_apagao_5px_longo", DT_SEP)
        var["ell"].append(ell)
        var["psnr_A"].append(rA["psnr_global_db"])
        var["rmse_C2"].append(rC["rmse_oculto_normalizado"])
        var["snr_min_C2"].append(min(rC["snr_direcoes"]))
        var["m_v"].append(ms.tolist())
        var["k_v"].append(ks.tolist())
        print(f"[ℓ={ell}] A {rA['psnr_global_db']:.1f} dB | C2 {rC['rmse_oculto_normalizado']:.3f} "
              f"| s_min {min(rC['snr_direcoes']):.1f} | m={np.round(ms, 2)}")
    resultados["varredura_ell"] = var

    with open(RES_DIR / "metricas_topologia_estrela.json", "w", encoding="utf-8") as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)

    # ---------------------------------------------------------------- Figura 10
    fig = plt.figure(figsize=(13.2, 13.6), constrained_layout=True)
    gs = fig.add_gridspec(4, 4, height_ratios=[1.25, 0.95, 1.0, 1.0])
    desenhar_topologias(fig.add_subplot(gs[0, :]))

    # Resposta a um pixel
    ax_h = fig.add_subplot(gs[1, :2])
    for chave, cor in (("Y_passivo", "0.3"), ("Y_m4", "C0"), ("estrela_projetada", "C3")):
        t_h, h = respostas[chave]
        sel = (t_h >= 1.8) & (t_h <= 14)
        ax_h.plot(t_h[sel] - 2.5, h[sel], color=cor, lw=1.1, label=topologias[chave][0])
    ax_h.set(xlabel="t − chegada do pulso (s)", ylabel="Sinal no sensor (pixel a=1)",
             title="Resposta a um pixel: a estrela preserva o pulso direto E deixa cauda longa")
    ax_h.legend(fontsize=8)
    ax_h.grid(True, alpha=0.3)

    # Polos no plano complexo
    ax_p = fig.add_subplot(gs[1, 2])
    ax_p.scatter(-ALPHA_ALVO * np.ones(3), OMEGA_ALVO, marker="x", s=90, color="k", label="alvo (projeto)", zorder=4)
    for chave, cor, mk in (("estrela_projetada", "C3", "o"), ("estrela_ingenua", "C2", "s")):
        p = np.array([complex(*v) for v in resultados["topologias"][chave]["polos_edp"]])
        ax_p.scatter(p.real, p.imag, color=cor, marker=mk, s=40, alpha=0.8, label=f"EDP: {topologias[chave][0].lower()}")
    ax_p.scatter([-0.75], [5.953], marker="^", color="C0", s=50, label="Y dinâmico (1 par)")
    ax_p.set(xlabel="Re(λ)  (−α)", ylabel="Im(λ)  (ω_d, rad/s)", title="Polos da rede", xlim=(-0.85, 0.02))
    ax_p.legend(fontsize=7, loc="lower left")
    ax_p.grid(True, alpha=0.3)

    # Varredura de ℓ
    ax_l = fig.add_subplot(gs[1, 3])
    ax_l.plot(var["ell"], var["psnr_A"], "o-", color="C0", label="PSNR cenário A (dB)")
    ax_l.axhline(resultados["topologias"]["Y_passivo"]["cenarios"]["A"]["psnr_global_db"], color="0.3", ls=":",
                 lw=1, label="Y passivo (A)")
    ax_l.axhline(resultados["topologias"]["Y_m4"]["cenarios"]["A"]["psnr_global_db"], color="C0", ls=":",
                 lw=1, label="Y dinâmico (A)")
    ax_l.set(xlabel="Comprimento da haste ℓ (m)", ylabel="PSNR no registro completo (dB)",
             title="Haste: acoplamento × transparência")
    ax_l2 = ax_l.twinx()
    ax_l2.plot(var["ell"], np.array(var["rmse_C2"]) * 100, "s--", color="C3", ms=4, label="C2: RMSE_oc (% trivial)")
    ax_l2.set_ylabel("C2: RMSE_oc (% do trivial)", color="C3")
    ax_l2.set_ylim(0, max(10, 1.3 * max(var["rmse_C2"]) * 100))
    h1, l1 = ax_l.get_legend_handles_labels()
    h2, l2 = ax_l2.get_legend_handles_labels()
    ax_l.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower right")
    ax_l.grid(True, alpha=0.3)

    # Barras: todos os cenários
    ax_b = fig.add_subplot(gs[2, :2])
    rots = ["B1", "B2", "C1", "C2"]
    x = np.arange(len(rots))
    w = 0.2
    for i, (chave, cor) in enumerate((("Y_passivo", "0.3"), ("Y_m4", "C0"), ("estrela_ingenua", "C2"),
                                      ("estrela_projetada", "C3"))):
        vals = [resultados["topologias"][chave]["cenarios"][r]["rmse_oculto_normalizado"] for r in rots]
        ax_b.bar(x + (i - 1.5) * w, vals, w, color=cor, label=topologias[chave][0])
    ax_b.axhline(1.0, color="crimson", ls="--", lw=1, label="sem informação")
    ax_b.set_xticks(x, ["B1 (1 px)", "B2 (2 px)", "C1 (2 px, Δt=1,05)", "C2 (5 px)"])
    ax_b.set(ylabel="RMSE_oc / trivial", ylim=(0, 1.25), title="Erro nos pixels ocultos (EDP completa)")
    ax_b.legend(fontsize=7.5, ncol=3, loc="upper left")
    ax_b.grid(True, axis="y", alpha=0.3)

    # PSNR cenário A
    ax_a = fig.add_subplot(gs[2, 2])
    nomes = ["Y_passivo", "Y_m4", "estrela_ingenua", "estrela_projetada"]
    vals = [resultados["topologias"][k]["cenarios"]["A"]["psnr_global_db"] for k in nomes]
    ax_a.bar(range(4), vals, color=["0.3", "C0", "C2", "C3"])
    for i, v in enumerate(vals):
        ax_a.text(i, v + 0.5, f"{v:.1f}", ha="center", fontsize=8)
    ax_a.set_xticks(range(4), ["Y\npassivo", "Y\ndinâmico", "Estrela\ningênua", "Estrela\nprojetada"])
    ax_a.set(ylabel="PSNR (dB)", ylim=(0, 55), title="Cenário A: registro completo\n(custo da memória)")
    ax_a.grid(True, axis="y", alpha=0.3)

    # SNR C2
    ax_s = fig.add_subplot(gs[2, 3])
    for i, (chave, cor) in enumerate((("Y_passivo", "0.3"), ("Y_m4", "C0"), ("estrela_ingenua", "C2"),
                                      ("estrela_projetada", "C3"))):
        snr = np.maximum(resultados["topologias"][chave]["cenarios"]["C2"]["snr_direcoes"], 1e-2)
        ax_s.scatter(i + np.linspace(-0.15, 0.15, len(snr)), snr, color=cor, s=30, zorder=3)
    ax_s.axhline(LIMIAR_SNR, color="crimson", ls="--", lw=1)
    ax_s.set_yscale("log")
    ax_s.set_xticks(range(4), ["Y\npassivo", "Y\ndinâmico", "Estrela\ningênua", "Estrela\nprojetada"])
    ax_s.set(ylabel="s_i / σ (log)", title="C2: SNR das 5 direções", ylim=(5e-3, 400))
    ax_s.grid(True, axis="y", alpha=0.3)

    # Reconstruções C2
    blocos = blocos_ocultos_cenario("C2_apagao_5px_longo")
    for j, chave in enumerate(nomes):
        ax = fig.add_subplot(gs[3, j])
        ax.imshow(np.clip(recs[(chave, "C2")].reshape(img.shape), 0, 1), cmap="gray", vmin=0, vmax=1,
                  interpolation="nearest")
        for b in blocos:
            r_, c0 = divmod(b[0], img.shape[1])
            ax.add_patch(plt.Rectangle((c0 - 0.5, r_ - 0.5), len(b), 1, fill=False, edgecolor="red", lw=1.0))
        cc = resultados["topologias"][chave]["cenarios"]["C2"]
        ax.set_title(f"C2 — {topologias[chave][0]}\n{cc['direcoes_observaveis']}/5 direções | "
                     f"{100 * cc['rmse_oculto_normalizado']:.0f}% do trivial", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("Topologia em estrela com hastes ressonantes — validação na EDP completa do grafo",
                 fontweight="bold")
    fig.savefig(FIG_DIR / "10_topologia_estrela_edp.png", dpi=170)
    plt.close(fig)
    print("Figura 10 salva.")


if __name__ == "__main__":
    main()
