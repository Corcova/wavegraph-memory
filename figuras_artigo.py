"""Figuras do manuscrito no formato IEEE (vetoriais, largura de coluna ou de página).

Fig. 1: esquemas das topologias comparadas (Y com um ressonador e estrela com hastes ressonantes).
Fig. 2: reconstrução da imagem no cenário C2 (apagão de cinco símbolos) pelas quatro redes,
        recalculada na EDP completa com a mesma semente de `validacao_topologia_estrela.avaliar`.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from exemplo_transmissao_imagem import blocos_ocultos_cenario, gerar_digito_5_16x16
from validacao_topologia_estrela import (
    DT_SEP,
    SIGMA_RUIDO,
    avaliar,
    grafo_estrela,
    grafo_y,
    projetar_estrela,
    projetar_ingenuo,
    resposta_edp,
)

FIG_DIR = Path(__file__).resolve().parent / "figuras"
COL_W = 3.5     # largura de coluna IEEE (pol.)
PAGE_W = 7.16   # largura de página IEEE (pol.)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "pdf.fonttype": 42,
})

CORDA = "0.2"
CORES_R = ["#d95f02", "#1b9e77", "#7570b3"]


def _terminal(ax, x, y):
    """Terminal absorvente: pequeno traço hachurado."""
    ax.plot([x, x], [y - 0.12, y + 0.12], color=CORDA, lw=1.2)
    for dy in (-0.1, -0.03, 0.04, 0.11):
        ax.plot([x, x + 0.08], [y + dy, y + dy - 0.06], color=CORDA, lw=0.6)


def _sensor(ax, x, y):
    ax.plot(x, y + 0.13, marker="v", ms=5, color="k", zorder=4)
    ax.text(x, y - 0.22, "sensor", ha="center", va="top")


def _pulsos(ax, x0, y):
    ax.annotate("", xy=(x0 + 0.7, y + 0.18), xytext=(x0, y + 0.18),
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9))
    ax.text(x0 + 0.35, y + 0.27, "sinal", ha="center", va="bottom", color="#c0392b")


def figura_topologias() -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(COL_W, 1.35))
    for ax in (ax_a, ax_b):
        ax.set_xlim(-0.15, 3.2)
        ax.set_ylim(-0.55, 1.45)
        ax.set_aspect("equal")
        ax.axis("off")

    # (a) Y com um ressonador na junção
    y0, xj = 0.0, 1.45
    ax_a.plot([0.0, 3.0], [y0, y0], color=CORDA, lw=1.1)
    ax_a.plot([xj, xj + 0.85], [y0, y0 + 1.0], color=CORDA, lw=1.1)
    _terminal(ax_a, 0.0, y0)
    _terminal(ax_a, 3.0, y0)
    ax_a.plot([xj + 0.85, xj + 0.97], [y0 + 1.0, y0 + 1.0], color=CORDA, lw=1.2)
    ax_a.add_patch(plt.Circle((xj, y0), 0.13, color="#2c7fb8", ec="k", lw=0.6, zorder=3))
    ax_a.text(xj - 0.05, y0 - 0.2, r"$J$: $(m,\gamma,k)$", ha="center", va="top")
    _pulsos(ax_a, 0.25, y0)
    _sensor(ax_a, 2.45, y0)
    ax_a.text(-0.1, 1.4, "(a)", fontweight="bold", va="top")

    # (b) Estrela com junção passiva e três hastes ressonantes
    ax_b.plot([0.0, 3.0], [y0, y0], color=CORDA, lw=1.1)
    _terminal(ax_b, 0.0, y0)
    _terminal(ax_b, 3.0, y0)
    for i, ang in enumerate((130, 90, 50)):
        x1 = xj + 0.95 * np.cos(np.radians(ang))
        y1 = y0 + 0.95 * np.sin(np.radians(ang))
        ax_b.plot([xj, x1], [y0, y1], color=CORES_R[i], lw=1.3)
        ax_b.add_patch(plt.Circle((x1, y1), 0.11, color=CORES_R[i], ec="k", lw=0.6, zorder=3))
        ax_b.text(x1 + (0.0 if i == 1 else (-0.2 if i == 0 else 0.2)), y1 + 0.16,
                  rf"$R_{i + 1}$", ha="center", va="bottom")
    ax_b.add_patch(plt.Circle((xj, y0), 0.07, color="white", ec="k", lw=0.7, zorder=3))
    ax_b.text(xj, y0 - 0.2, r"$J$ (passiva)", ha="center", va="top")
    ax_b.text(xj + 0.5, y0 + 0.35, r"$\ell$", ha="left", va="center")
    _pulsos(ax_b, 0.25, y0)
    _sensor(ax_b, 2.45, y0)
    ax_b.text(-0.1, 1.4, "(b)", fontweight="bold", va="top")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01, wspace=0.05)
    fig.savefig(FIG_DIR / "artigo_fig1_topologias.pdf")
    plt.close(fig)


def figura_reconstrucao_c2() -> dict:
    """Fig. S1: uma realização do ruído (primeira semente pareada), com a mediana de ε em 30
    realizações e o N_obs efetivo lidos de resultados/metricas_etapa2.json."""
    import json
    from exemplo_transmissao_imagem import blocos_para_mascara_temporal, construir_matriz_imagem
    from recalculo_etapa2 import SEEDS, tik_aumentado

    est = json.loads((FIG_DIR.parent / "resultados" / "metricas_etapa2.json").read_text(encoding="utf-8"))
    est = est["cenarios"]["C2"]
    a_true = gerar_digito_5_16x16().ravel()
    ms_p, ks_p = projetar_estrela(0.4)
    ms_i, ks_i = projetar_ingenuo()
    redes = [
        ("passive Y", "Y_passivo", grafo_y(0.0, 0.0)),
        ("dynamic Y", "Y_m4", grafo_y(4.0, 144.0)),
        ("naive star", "estrela_ingenua", grafo_estrela(ms_i, ks_i, 0.4)),
        ("designed star", "estrela_dimensionada", grafo_estrela(ms_p, ks_p, 0.4)),
    ]
    blocos = blocos_ocultos_cenario("C2_apagao_5px_longo")
    paineis = [("original", a_true, None)]
    metricas = {}
    for nome, chave, g in redes:
        t_h, h = resposta_edp(g)
        t_g, phi = construir_matriz_imagem(t_h, h, a_true.size, DT_SEP)
        phi = np.nan_to_num(phi)
        obs, _ = blocos_para_mascara_temporal(t_g, blocos, DT_SEP)
        y = phi @ a_true + np.random.default_rng(int(SEEDS[0])).normal(0.0, SIGMA_RUIDO, len(t_g))
        a_hat = tik_aumentado(phi[obs], y[obs][:, None], SIGMA_RUIDO**2)[:, 0]
        r = {"eps": est[chave]["eps_K"]["mediana"], "nobs": est[chave]["n_obs_efetivo"]}
        paineis.append((nome, a_hat, r))
        metricas[nome] = r
        print(f"[{nome}] eps mediana = {r['eps']:.3f}, N_obs efetivo = {r['nobs']}/5")

    fig, axes = plt.subplots(1, 5, figsize=(PAGE_W, 1.75))
    for i, (ax, (nome, img, r)) in enumerate(zip(axes, paineis)):
        ax.imshow(np.clip(img.reshape(16, 16), 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        for b in blocos:
            lin, col = divmod(b[0], 16)
            ax.add_patch(Rectangle((col - 0.5, lin - 0.5), len(b), 1, fill=False, ec="#e41a1c", lw=0.9))
        ax.set_xticks([])
        ax.set_yticks([])
        rotulo = f"({chr(ord('a') + i)}) {nome}"
        rotulo += ("\n" + rf"$\varepsilon_\mathcal{{K}}={r['eps']:.3f}$, $N_{{\rm obs}}={r['nobs']}/5$") if r else "\n "
        ax.set_title(rotulo, pad=3)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.80, bottom=0.01, wspace=0.06)
    fig.savefig(FIG_DIR / "artigo_fig2_reconstrucao_c2.pdf")
    plt.close(fig)
    return metricas


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    figura_topologias()
    figura_reconstrucao_c2()
    print("Figuras salvas em", FIG_DIR)


if __name__ == "__main__":
    main()
