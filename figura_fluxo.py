"""Overview figure: how the method works on an image, from transmission to mitigation
(IEEE page width, 300 dpi, English labels, no title).

The same transmitted signal follows two independent paths:
(a) original 16x16 image with the hidden blocks of scenario C2;
(b) pulse amplitudes a_k around one hidden block (hidden pulses in red);
top row, passive Y (no memory):     (c) network, (d) sensor record, (e) reconstruction;
bottom row, designed star (memory): (f) network, (g) sensor record, (h) reconstruction.

All data come from the PDE simulator, with the same design, noise seed and estimator used
in `figuras_artigo.py` (Tikhonov, lambda = sigma^2).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from exemplo_transmissao_imagem import (
    blocos_ocultos_cenario,
    blocos_para_mascara_temporal,
    construir_matriz_imagem,
    gerar_digito_5_16x16,
)
from validacao_topologia_estrela import (
    DT_SEP,
    SIGMA_RUIDO,
    avaliar,
    grafo_estrela,
    grafo_y,
    projetar_estrela,
    resposta_edp,
)

FIG_DIR = Path(__file__).resolve().parent / "figuras"
PAGE_W = 7.16
CEN = "C2_apagao_5px_longo"
HID = "#e41a1c"
STAR = ["#d95f02", "#1b9e77", "#7570b3"]
SHADE = "#f4c7c3"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
})


def show_image(ax, img, blocos):
    ax.imshow(np.clip(img.reshape(16, 16), 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    for b in blocos:
        lin, col = divmod(b[0], 16)
        ax.add_patch(Rectangle((col - 0.5, lin - 0.5), len(b), 1, fill=False, ec=HID, lw=1.2))
    ax.set_xticks([])
    ax.set_yticks([])


def _line_io(ax, xj):
    ax.plot([0.1, 2.9], [0, 0], color="0.25", lw=1.1)
    ax.add_patch(Circle((xj, 0), 0.07, color="white", ec="k", lw=0.7, zorder=3))
    ax.text(xj, -0.14, r"$J$", ha="center", va="top")
    ax.plot(2.4, 0.13, marker="v", ms=5, color="k", zorder=4)
    ax.text(2.4, -0.14, "sensor", ha="center", va="top")
    ax.annotate("", xy=(0.8, 0.2), xytext=(0.15, 0.2), arrowprops=dict(arrowstyle="->", color=HID, lw=0.9))
    ax.text(0.45, -0.14, "input", ha="center", va="top")


def _setup(ax):
    ax.set_xlim(0, 3.0)
    ax.set_ylim(-0.65, 1.2)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_passive_y(ax):
    _setup(ax)
    xj = 1.35
    _line_io(ax, xj)
    x1, y1 = xj + 0.85 * np.cos(np.radians(70)), 0.85 * np.sin(np.radians(70))
    ax.plot([xj, x1], [0, y1], color="0.25", lw=1.1)
    ax.plot([x1 - 0.12, x1 + 0.12], [y1, y1], color="0.25", lw=1.2)
    ax.text(x1 + 0.2, y1 + 0.02, "absorbing", ha="left", va="center", fontsize=6.5)


def draw_star(ax):
    _setup(ax)
    xj = 1.35
    _line_io(ax, xj)
    for i, ang in enumerate((135, 90, 45)):
        x1, y1 = xj + 0.8 * np.cos(np.radians(ang)), 0.8 * np.sin(np.radians(ang))
        ax.plot([xj, x1], [0, y1], color=STAR[i], lw=1.3)
        ax.add_patch(Circle((x1, y1), 0.11, color=STAR[i], ec="k", lw=0.5, zorder=3))
    ax.text(xj + 0.72, 0.98, "resonators", ha="left", va="center", fontsize=6.5)


def record(ax, t_h, h, a, blocos, ylim):
    t_g, phi = construir_matriz_imagem(t_h, h, a.size, DT_SEP)
    phi = np.nan_to_num(phi)
    y = phi @ a + np.random.default_rng(7).normal(0.0, SIGMA_RUIDO, len(t_g))
    obs, janelas = blocos_para_mascara_temporal(t_g, blocos, DT_SEP)
    w0, w1 = janelas[0]
    sel = (t_g > w0 - 3.5) & (t_g < w1 + 6.0)
    ts, ys, os_ = t_g[sel] - w1, y[sel], obs[sel]
    ax.axvspan(w0 - w1, 0.0, color=SHADE, lw=0)
    ax.plot(ts, np.where(os_, ys, np.nan), color="k", lw=0.6)
    ax.plot(ts, np.where(~os_, ys, np.nan), color="0.7", lw=0.5, ls=":")
    ax.set_ylim(*ylim)
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)


def arrow(fig, p0, p1, rad=0.0):
    fig.patches.append(FancyArrowPatch(p0, p1, transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=9, color="#2c6fbb", lw=1.3,
                                       connectionstyle=f"arc3,rad={rad}"))


def main() -> None:
    a = gerar_digito_5_16x16().ravel()
    blocos = blocos_ocultos_cenario(CEN)
    K = blocos[0]  # top bar of the digit: bright hidden pixels

    ms, ks = projetar_estrela(0.4)
    t_hp, hp = resposta_edp(grafo_y(0.0, 0.0))
    t_hs, hs = resposta_edp(grafo_estrela(ms, ks, 0.4))
    # uma realização ilustrativa: primeira semente pareada e solver aumentado do protocolo
    from recalculo_etapa2 import SEEDS, tik_aumentado

    def reconstruir(t_h, h):
        t_g, phi = construir_matriz_imagem(t_h, h, a.size, DT_SEP)
        phi = np.nan_to_num(phi)
        obs, _ = blocos_para_mascara_temporal(t_g, blocos, DT_SEP)
        y = phi @ a + np.random.default_rng(int(SEEDS[0])).normal(0.0, SIGMA_RUIDO, len(t_g))
        a_hat = tik_aumentado(phi[obs], y[obs][:, None], SIGMA_RUIDO**2)[:, 0]
        oc = [i for bl in blocos for i in bl]
        eps = float(np.linalg.norm(a_hat[oc] - a[oc]) / np.linalg.norm(a[oc]))
        return {"a_hat": a_hat, "rmse_oculto_normalizado": eps}

    rp = reconstruir(t_hp, hp)
    rs = reconstruir(t_hs, hs)

    fig = plt.figure(figsize=(PAGE_W, 2.75))
    gs = fig.add_gridspec(2, 5, width_ratios=[1.15, 1.2, 1.25, 1.55, 0.85], wspace=0.5, hspace=0.45,
                          left=0.012, right=0.99, top=0.86, bottom=0.12)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[:, 1])
    ax_c, ax_d, ax_e = (fig.add_subplot(gs[0, i]) for i in (2, 3, 4))
    ax_f, ax_g, ax_h = (fig.add_subplot(gs[1, i]) for i in (2, 3, 4))

    show_image(ax_a, a, blocos)

    ks_ = np.arange(K[0] - 5, K[-1] + 6)
    hid = np.isin(ks_, K)
    for m, col in ((~hid, "0.35"), (hid, HID)):
        ax_b.vlines(ks_[m], 0, a[ks_[m]], color=col, lw=1.0)
        ax_b.plot(ks_[m], a[ks_[m]], "o", ms=2.2, color=col)
    ax_b.set_ylim(-0.05, 1.12)
    ax_b.set_yticks([0, 1])
    ax_b.set_xticks([K[0], K[-1]])
    ax_b.set_xticklabels([r"$k_0$", rf"$k_0{{+}}{len(K) - 1}$"])
    for s in ("top", "right"):
        ax_b.spines[s].set_visible(False)
    bb = ax_b.get_position()
    ax_b.set_position([bb.x0, bb.y0 + 0.2 * bb.height, bb.width, 0.6 * bb.height])

    draw_passive_y(ax_c)
    draw_star(ax_f)
    ylim = (-0.45, 0.75)
    record(ax_d, t_hp, hp, a, blocos, ylim)
    record(ax_g, t_hs, hs, a, blocos, ylim)
    ax_d.text(-2.0, -0.43, "blackout", ha="center", va="bottom", color=HID, fontsize=6.5)
    ax_d.text(0.4, 0.74, "no late response", ha="left", va="top", fontsize=6.5)
    ax_g.text(0.4, 0.74, "late response", ha="left", va="top", fontsize=6.5)
    ax_d.set_xticklabels([])
    ax_g.set_xlabel(r"$t-t_r$ (s)", labelpad=1)

    show_image(ax_e, rp["a_hat"], blocos)
    ax_e.set_xlabel(rf"$\varepsilon_\mathcal{{K}}={rp['rmse_oculto_normalizado']:.2f}$", labelpad=2)
    show_image(ax_h, rs["a_hat"], blocos)
    ax_h.set_xlabel(rf"$\varepsilon_\mathcal{{K}}={rs['rmse_oculto_normalizado']:.3f}$", labelpad=2)

    # column headers
    heads = [(ax_a, "original image"), (ax_b, r"pulse amplitudes $a_k$"), (ax_c, "network"),
             (ax_d, r"sensor record $y_n$"), (ax_e, "reconstruction")]
    for ax, tt in heads:
        p = ax.get_position()
        fig.text((p.x0 + p.x1) / 2, 0.95, tt, ha="center", va="center")
    # row labels and panel letters of the two paths
    for ax, tt in ((ax_c, "passive Y, no memory"), (ax_f, "designed star, memory")):
        p = ax.get_position()
        fig.text(p.x0, p.y1 + 0.015, tt, ha="left", va="bottom", fontweight="bold", fontsize=7)

    # arrows: a -> b, then b branches to both paths, then left-to-right in each row
    pa, pb = ax_a.get_position(), ax_b.get_position()
    ymid = (pa.y0 + pa.y1) / 2
    arrow(fig, (pa.x1 + 0.004, ymid), (pb.x0 - 0.012, ymid))
    for row_ax in (ax_c, ax_f):
        pr = row_ax.get_position()
        arrow(fig, (pb.x1 + 0.006, ymid), (pr.x0 + 0.005, (pr.y0 + pr.y1) / 2),
              rad=0.0)
    for left, right in ((ax_c, ax_d), (ax_d, ax_e), (ax_f, ax_g), (ax_g, ax_h)):
        p0, p1 = left.get_position(), right.get_position()
        yy = (p0.y0 + p0.y1) / 2
        arrow(fig, (p0.x1 + 0.004, yy), (p1.x0 - 0.006, yy))

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "artigo_fig_fluxo.png", dpi=300)
    plt.close(fig)
    print(f"passive eps={rp['rmse_oculto_normalizado']:.3f}  star eps={rs['rmse_oculto_normalizado']:.3f}")


if __name__ == "__main__":
    main()
