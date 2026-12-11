"""Problem-setup figure for the manuscript (one IEEE column, 300 dpi, English labels).

(a) 16x16 image read row by row; the hidden block K (C2 central block) is outlined.
(b) Sensor response to each hidden pulse in the passive Y: nothing is left after t_r.
(c) Measurement matrix of the star around K: blackout rows removed (grey) and the
    block Phi_OK (late response of the hidden pulses) outlined.
(d) Same as (b) for the designed star: the late response persists after the sensor resumes.

Uses the same simulator, design and blackout window as `figuras_artigo.py`.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from exemplo_transmissao_imagem import (
    blocos_ocultos_cenario,
    blocos_para_mascara_temporal,
    construir_matriz_imagem,
    gerar_digito_5_16x16,
)
from validacao_topologia_estrela import DT_SEP, grafo_estrela, grafo_y, projetar_estrela, resposta_edp

FIG_DIR = Path(__file__).resolve().parent / "figuras"
COL_W = 3.5

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
})

SHADE = "#f4c7c3"
HID = "#e41a1c"


def main() -> None:
    a_true = gerar_digito_5_16x16().ravel()
    blocos = blocos_ocultos_cenario("C2_apagao_5px_longo")
    K = blocos[len(blocos) // 2]          # central block (row 9), the one used for N_obs
    B = len(K)

    ms, ks = projetar_estrela(0.4)
    redes = {"passive": grafo_y(0.0, 0.0), "star": grafo_estrela(ms, ks, 0.4)}
    phis = {}
    for nome, g in redes.items():
        t_h, h = resposta_edp(g)
        t_g, phi = construir_matriz_imagem(t_h, h, a_true.size, DT_SEP)
        phis[nome] = np.nan_to_num(phi)
    _, janelas = blocos_para_mascara_temporal(t_g, [K], DT_SEP)
    t_ini, t_r = janelas[0]
    x = t_g - t_r

    fig = plt.figure(figsize=(COL_W, 3.1))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.55], hspace=0.38, wspace=0.42,
                          left=0.10, right=0.98, top=0.95, bottom=0.11)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_d = fig.add_subplot(gs[1, 0])  # labelled (c)
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1], sharex=ax_b, sharey=ax_b)  # labelled (d)

    # (a) image and hidden block
    ax_a.imshow(a_true.reshape(16, 16), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    lin, col = divmod(K[0], 16)
    ax_a.add_patch(Rectangle((col - 0.5, lin - 0.5), B, 1, fill=False, ec=HID, lw=1.0))
    ax_a.text(col + B + 0.3, lin, r"$\mathcal{K}$", color=HID, va="center", ha="left", fontsize=9)
    ax_a.set_xticks([])
    ax_a.set_yticks([])
    ax_a.set_xlabel(r"pixels $\rightarrow$ amplitudes $a_k$", labelpad=2)

    # (b), (c) sensor response to each hidden pulse
    cores = plt.cm.viridis(np.linspace(0.0, 0.85, B))
    sel = (x > -4.6) & (x < 8.0)
    for ax, nome, rot in ((ax_b, "passive", "passive Y"), (ax_c, "star", "designed star")):
        ax.axvspan(t_ini - t_r, 0.0, color=SHADE, lw=0)
        ax.axvline(0.0, color=HID, lw=0.7)
        for j, k in enumerate(K):
            ax.plot(x[sel], phis[nome][sel, k], color=cores[j], lw=0.8,
                    label=rf"$k_0{'+' + str(j) if j else ''}$")
        ax.axhline(0.0, color="0.6", lw=0.4)
        ax.text(0.98, 0.93, rot, transform=ax.transAxes, ha="right", va="top")
        ax.set_ylabel(r"$h(t-k\Delta t)$")
    ax_b.text((t_ini - t_r) / 2, 0.06, r"$\mathcal{W}_{\mathcal{K}}$", transform=ax_b.get_xaxis_transform(),
              ha="center", va="bottom", color=HID)
    ax_b.text(0.15, 0.06, r"$t_r$", transform=ax_b.get_xaxis_transform(), ha="left", va="bottom", color=HID)
    plt.setp(ax_b.get_xticklabels(), visible=False)
    ax_c.set_xlabel(r"$t-t_r$ (s)")
    ax_b.legend(ncol=2, loc="upper right", bbox_to_anchor=(1.0, 0.84), frameon=False, handlelength=1.2, columnspacing=0.8,
                borderaxespad=0.2)

    # (d) measurement matrix of the star around K
    c0, c1 = K[0] - 3, K[-1] + 4
    rows = (x > -6.0) & (x < 8.0)
    sub = phis["star"][rows][:, c0:c1]
    xr = x[rows]
    v = np.max(np.abs(sub))
    ext = (c0 - 0.5 - K[0], c1 - 0.5 - K[0], xr[-1], xr[0])
    ax_d.imshow(sub, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto", extent=ext, interpolation="nearest")
    ax_d.axhspan(t_ini - t_r, 0.0, color="0.55", alpha=0.85, lw=0)
    ax_d.add_patch(Rectangle((-0.5, 0.0), B, xr[-1], fill=False, ec="k", lw=1.0))
    ax_d.text(B / 2 - 0.5, xr[-1] * 0.55, r"$\mathbf{\Phi}_{\mathcal{O}\mathcal{K}}$", ha="center", va="center",
              fontsize=8, bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5))
    ax_d.set_xticks([0, B - 1])
    ax_d.set_xticklabels([r"$k_0$", rf"$k_0+{B - 1}$"])
    ax_d.set_ylabel(r"$t-t_r$ (s)")
    ax_d.set_xlabel("column $k$", labelpad=1)

    for ax, lab in ((ax_a, "(a)"), (ax_b, "(b)"), (ax_d, "(c)"), (ax_c, "(d)")):
        ax.text(-0.02, 1.02, lab, transform=ax.transAxes, ha="right", va="bottom", fontweight="bold")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "artigo_fig0_problema.png", dpi=300)
    plt.close(fig)
    print("saved", FIG_DIR / "artigo_fig0_problema.png")


if __name__ == "__main__":
    main()
