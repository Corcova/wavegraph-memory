"""Figura de resultados do artigo: saídas do Algoritmo 1 para o Y e a estrela.

(a) regras no modelo reduzido: s_i/sigma em C2 a cada regra aplicada
(b) varredura da massa: s_min/sigma simulado versus previsão s_min(W)/sqrt(2 alpha)
(c) resposta h(t) na EDP: Y passiva, Y dinâmica, estrela dimensionada
(d) s_i/sigma do bloco central de C2 na EDP, quatro redes
(e) erro nas amostras ocultas ao ampliar o bloco
(f) PSNR sem apagão versus comprimento das hastes

Lê resultados/metricas_reduzido_efetivo.json, metricas_topologia_estrela.json e
metricas_estresse_modelo.json; simula h(t) na EDP. Salva
figuras/artigo_fig_resultados.png (300 dpi).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from validacao_topologia_estrela import SIGMA_RUIDO, grafo_estrela, grafo_y, projetar_estrela, resposta_edp

AQUI = Path(__file__).resolve().parent
RES = AQUI / "resultados"
FIG = AQUI / "figuras"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "legend.fontsize": 6.3,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "axes.linewidth": 0.6,
})

COR = {"Y_passivo": "0.55", "Y_m4": "#e08214", "estrela_ingenua": "#80b1d3", "estrela_projetada": "#1f4e9c"}
ROT = {"Y_passivo": "passive Y", "Y_m4": "dynamic Y", "estrela_ingenua": "naive star",
       "estrela_projetada": "designed star"}
LIMIAR = 3.0


def carregar(nome: str) -> dict:
    return json.loads((RES / nome).read_text(encoding="utf-8"))


def letra(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="right", va="bottom")


def main() -> None:
    c2 = carregar("metricas_reduzido_efetivo.json")
    topo = carregar("metricas_topologia_estrela.json")
    est = carregar("metricas_estresse_modelo.json")["E2_apagao"]
    e2 = carregar("metricas_etapa2.json")
    e2b = carregar("metricas_etapa2b.json")
    CH2 = {"estrela_projetada": "estrela_dimensionada"}

    fig, axs = plt.subplots(2, 3, figsize=(7.16, 4.0))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.95, bottom=0.10, wspace=0.34, hspace=0.50)
    idx = np.arange(1, 6)

    # (a) regras no modelo reduzido
    ax = axs[0, 0]
    passos = [("ref", "1 res.", "#e08214", "o"),
              ("ingenua", "3 res., same phase", "#bdbdbd", "s"),
              ("projetada", "3 res., spread phases", "#6baed6", "^"),
              ("projetada_m", "+ decay rule", "#1f4e9c", "D")]
    for chave, rot, cor, mk in passos:
        s = np.sort(c2["configuracoes"][chave]["snr_efetivo"])[::-1]
        ax.semilogy(idx, s, marker=mk, ms=3.2, lw=1.0, color=cor, label=rot)
    ax.axhline(LIMIAR, color="k", ls="--", lw=0.7)
    ax.text(0.9, LIMIAR * 0.8, "threshold", fontsize=6, ha="left", va="top")
    ax.set_xticks(idx)
    ax.set_xlim(0.7, 5.3)
    ax.set_xlabel("direction $i$")
    ax.set_ylabel(r"$s_i/\sigma$")
    ax.set_ylim(1e-2, 1e6)
    ax.legend(loc="upper left", frameon=False, handlelength=1.1, borderaxespad=0.1, ncol=2,
              columnspacing=0.4, handletextpad=0.4, fontsize=5.4)
    letra(ax, "(a)")

    # (b) varredura da massa: simulação versus previsão
    ax = axs[0, 1]
    vm = c2["varredura_m"]
    m = np.array(vm["m"])
    sim = np.array(vm["snr_min"])
    prev = np.array(vm["prev"])
    esc = np.median(sim / prev)
    ax.loglog(m, sim, "o", ms=3.2, color="#1f4e9c", label="simulation")
    ax.loglog(m, esc * prev, ":", lw=1.2, color="k", label=r"prediction $\propto s_{\min}(\mathbf{CW})/\sqrt{2\alpha}$")
    ax.axvline(c2["m_otimo"], color="#e41a1c", lw=0.8)
    ax.text(c2["m_otimo"] * 0.92, 2.0, r"$m^{\ast}$", color="#e41a1c", fontsize=7, ha="right")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([2, 5, 10, 20, 50])
    ax.set_xticklabels(["2", "5", "10", "20", "50"])
    ax.axhline(LIMIAR, color="k", ls="--", lw=0.7)
    ax.set_xlabel("resonator mass $m_v$")
    ax.set_ylabel(r"$s_{\min}/\sigma$")
    ax.legend(loc="lower right", frameon=False, handlelength=1.6, borderaxespad=0.2)
    letra(ax, "(b)")

    # (c) resposta h(t) na EDP
    ax = axs[0, 2]
    ms, ks = projetar_estrela(0.4)
    redes = [("Y_passivo", grafo_y(0.0, 0.0)), ("Y_m4", grafo_y(4.0, 144.0)),
             ("estrela_projetada", grafo_estrela(ms, ks, 0.4))]
    for chave, g in redes:
        t, h = resposta_edp(g)
        sel = t <= 30.0
        ax.semilogy(t[sel], np.maximum(np.abs(h[sel]), 1e-7), lw=0.7, color=COR[chave], label=ROT[chave])
    ax.axhline(SIGMA_RUIDO, color="k", ls="--", lw=0.7, label=r"noise $\sigma$")
    ax.set_xlim(0, 30)
    ax.set_ylim(1e-6, 1e4)
    ax.set_xlabel("time $t$ (s)")
    ax.set_ylabel(r"$|h(t)|$")
    ax.legend(loc="upper right", frameon=False, handlelength=1.4, borderaxespad=0.1, ncol=2,
              columnspacing=0.6, fontsize=5.6)
    letra(ax, "(c)")

    # (d) s_i/sigma em C2 na EDP
    ax = axs[1, 0]
    for chave in ("Y_passivo", "Y_m4", "estrela_ingenua", "estrela_projetada"):
        s = np.sort(e2["cenarios"]["C2"][CH2.get(chave, chave)]["snr_efetivo"])[::-1]
        ax.semilogy(idx, s, marker="o", ms=3.0, lw=1.0, color=COR[chave], label=ROT[chave])
    ax.axhline(LIMIAR, color="k", ls="--", lw=0.7)
    ax.text(5.25, LIMIAR * 1.3, "threshold", fontsize=6, ha="right", va="bottom")
    ax.set_xticks(idx)
    ax.set_xlim(0.7, 5.3)
    ax.set_xlabel("direction $i$")
    ax.set_ylabel(r"$s_i/\sigma$")
    ax.set_ylim(1e-2, 1e6)
    ax.legend(loc="upper center", frameon=False, handlelength=1.4, borderaxespad=0.1, ncol=2,
              columnspacing=0.6, fontsize=5.6)
    letra(ax, "(d)")

    # (e) ampliando o bloco
    ax = axs[1, 1]
    B = np.array(est["B"])
    for chave, rot in (("Y_m4", "Y_m4"), ("estrela_param", "estrela_projetada")):
        e = [r["rmse_C2"] for r in est[chave]]
        ax.plot(B, e, marker="o", ms=3.0, lw=1.0, color=COR[rot], label=ROT[rot])
    ax.axvline(6, color="k", ls=":", lw=0.8)
    ax.text(6.15, 0.62, "$2N_v$", fontsize=6.5, va="top")
    ax.set_xticks(B)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("hidden block length $B$")
    ax.set_ylabel(r"$\varepsilon_{\mathcal{K}}$")
    ax.legend(loc="center left", frameon=False, handlelength=1.4, borderaxespad=0.2)
    letra(ax, "(e)")

    # (f) PSNR sem apagão versus comprimento das hastes
    ax = axs[1, 2]
    ve = e2b["varredura_ell"]
    med = np.array([p["mediana"] for p in ve["psnr_A"]])
    iqr = np.array([[p["mediana"] - p["q1"] for p in ve["psnr_A"]], [p["q3"] - p["mediana"] for p in ve["psnr_A"]]])
    ax.errorbar(ve["ell"], med, yerr=iqr, marker="o", ms=3.0, lw=1.0, capsize=1.5, color=COR["estrela_projetada"],
                label=ROT["estrela_projetada"])
    for chave in ("Y_passivo", "Y_m4"):
        ax.axhline(e2["cenarios"]["A"][chave]["psnr_global_db"]["mediana"], color=COR[chave], lw=1.0,
                   ls="--", label=ROT[chave])
    ax.set_xlabel(r"stub length $\ell$ (m)")
    ax.set_ylabel("PSNR without blackout (dB)")
    ax.set_ylim(30, 49)
    ax.legend(loc="lower right", frameon=False, handlelength=1.6, borderaxespad=0.2, ncol=1)
    letra(ax, "(f)")

    FIG.mkdir(exist_ok=True)
    saida = FIG / "artigo_fig_resultados.png"
    fig.savefig(saida, dpi=300)
    print("salvo:", saida)


if __name__ == "__main__":
    main()
