"""Design-mechanism figure: nodes z_j = exp(lambda_j * Delta t) of the Vandermonde factor W
on the unit circle (one IEEE column, 300 dpi, English labels, no title).

(a) Dynamic Y (m=4, k=144, gamma=0): only 2 nodes for B=5 (R1 fails); at Delta t=1.05 s the
    pair collapses onto the real axis (theta ~ 2*pi, R2 fails, scenario C1).
(b) Three resonators with distinct frequencies (3.27, 4.58, 5.89 rad/s, m_v=4) at Delta t=0.80 s:
    phase aliasing merges two pairs, leaving 4 distinct nodes (R2 fails).
(c) Designed star: 6 equispaced memory nodes on the circle of radius r = exp(-alpha* Delta t)
    (R1-R3), plus the fast pair near the origin.

Also writes the node coordinates to `resultados/nos_vandermonde.csv` for redrawing in TikZ.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from validacao_topologia_estrela import ALPHA_ALVO, DT_SEP, LAMBDA_ALVO, Z

BASE = Path(__file__).resolve().parent
FIG_DIR = BASE / "figuras"
RES_DIR = BASE / "resultados"
COL_W = 3.5

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "legend.fontsize": 6.5,
})

LAMBDA_FAST = -3.67 + 8.15j   # fast pair of the star (junction loading), from the PDE


def y_pole(m: float, k: float, gamma: float = 0.0) -> complex:
    alpha = (gamma + 3 * Z) / (2 * m)
    return -alpha + 1j * np.sqrt(k / m - alpha**2)


def nodes(lams, dt) -> np.ndarray:
    lams = np.asarray(lams, dtype=complex)
    return np.exp(np.concatenate([lams, lams.conj()]) * dt)


def circle(ax, r=1.0, **kw):
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(r * np.cos(t), r * np.sin(t), **kw)


def base_axes(ax):
    circle(ax, 1.0, color="0.3", lw=0.7)
    ax.axhline(0, color="0.8", lw=0.4, zorder=0)
    ax.axvline(0, color="0.8", lw=0.4, zorder=0)
    ax.set_xlim(-1.18, 1.18)
    ax.set_ylim(-1.18, 1.18)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def main() -> None:
    rows = []

    # (a) dynamic Y
    lam_y = y_pole(4.0, 144.0)
    z_c2 = nodes([lam_y], DT_SEP)
    z_c1 = nodes([lam_y], 1.05)
    # (b) aliasing: three resonators of the reduced model with m_v = 4
    lam_al = [y_pole(4.0, 4.0 * (w**2 + (3 * Z / 8) ** 2)) for w in (3.27, 4.58, 5.89)]
    z_al = nodes(lam_al, DT_SEP)
    # (c) designed star
    z_st = nodes(LAMBDA_ALVO, DT_SEP)
    z_f = nodes([LAMBDA_FAST], DT_SEP)
    r_st = np.exp(-ALPHA_ALVO * DT_SEP)

    fig, axs = plt.subplots(1, 3, figsize=(COL_W, 1.55))
    for ax in axs:
        base_axes(ax)

    ax = axs[0]
    ax.plot(z_c2.real, z_c2.imag, "o", ms=4.5, color="#2c7fb8", label=r"$\Delta t=0.80$ s")
    ax.plot(z_c1.real, z_c1.imag, "^", ms=4.5, mfc="none", mec="#d95f02", mew=0.9,
            label=r"$\Delta t=1.05$ s")
    ax.annotate(r"$0.80$ s", xy=(z_c2[1].real, z_c2[1].imag), xytext=(0.22, 0.86),
                fontsize=6.5, color="#2c7fb8", arrowprops=dict(arrowstyle="-", color="#2c7fb8", lw=0.5))
    ax.annotate(r"$1.05$ s", xy=(z_c1[0].real, z_c1[0].imag), xytext=(0.62, 0.42),
                fontsize=6.5, color="#d95f02", arrowprops=dict(arrowstyle="-", color="#d95f02", lw=0.5))
    ax.text(0.5, -0.12, "2 nodes", transform=ax.transAxes, ha="center", va="top")

    ax = axs[1]
    ax.plot(z_al.real, z_al.imag, "o", ms=4.5, mfc="none", mec="#7570b3", mew=0.9)
    ax.text(0.5, -0.12, "4 distinct nodes", transform=ax.transAxes, ha="center", va="top")

    ax = axs[2]
    circle(ax, r_st, color="#1b9e77", lw=0.6, ls="--")
    ax.plot(z_st.real, z_st.imag, "o", ms=4.5, color="#1b9e77")
    ax.plot(z_f.real, z_f.imag, "x", ms=4, color="k", mew=0.8)
    ax.text(0.5, -0.12, r"6 nodes, $r=e^{-\alpha^{\ast}\Delta t}$", transform=ax.transAxes,
            ha="center", va="top")

    for ax, lab in zip(axs, ("(a)", "(b)", "(c)")):
        ax.text(0.0, 1.0, lab, transform=ax.transAxes, ha="left", va="top", fontweight="bold")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.17, wspace=0.08)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "artigo_fig_nos_vandermonde.png", dpi=300)
    plt.close(fig)

    for panel, label, zs in (("a", "Y, dt=0.80", z_c2), ("a", "Y, dt=1.05", z_c1),
                             ("b", "aliasing, dt=0.80", z_al), ("c", "star memory, dt=0.80", z_st),
                             ("c", "star fast pair, dt=0.80", z_f)):
        for z in zs:
            rows.append([panel, label, f"{z.real:.4f}", f"{z.imag:.4f}", f"{abs(z):.4f}",
                         f"{np.degrees(np.angle(z)):.2f}"])
    RES_DIR.mkdir(parents=True, exist_ok=True)
    with open(RES_DIR / "nos_vandermonde.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["panel", "set", "re", "im", "radius", "angle_deg"])
        w.writerows(rows)
    print(f"r_star = {r_st:.4f}; saved figure and CSV")


if __name__ == "__main__":
    main()
