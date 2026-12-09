"""Calibração com vários pulsos de teste.

Para cada dispositivo fabricado (16 com ε = 5% e 16 com ε = 20%, os mesmos do teste de tolerância),
enviam-se K pulsos de teste iguais e faz-se a média das K medições (ruído σ/√K). Dois modos:
  - média crua:   Φ construída diretamente com a média medida;
  - paramétrico:  ajuste de D(s) à média (multi-início guiado pelo resíduo, ver estresse_modelo.calibrar).
Referência: resposta exata. Métricas: C2 (RMSE oculto / trivial), PSNR do cenário A e erro relativo
da resposta usada na reconstrução, ||h_modelo − h|| / ||h||.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from estresse_modelo import MAX_INICIOS, avaliar, blocos_c2, calibrar, tarefa_edp
from exemplo_transmissao_imagem import gerar_digito_5_16x16
from tolerancia_fabricacao import ELL_NOM
from validacao_topologia_estrela import SIGMA_RUIDO, projetar_estrela

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figuras"
RES_DIR = BASE_DIR / "resultados"
KS = [1, 4, 16, 64]
EPS = ["0.05", "0.2"]


def tarefa(args):
    h, p_nom, k, seed = args
    s = SIGMA_RUIDO / np.sqrt(k)
    h_med = h + np.random.default_rng(seed).normal(0.0, s, h.shape)
    h_par, custo, n = calibrar(h_med, *p_nom, s, MAX_INICIOS, seed)
    a = gerar_digito_5_16x16().ravel()
    bl = blocos_c2(5)
    out = {"K": k, "custo/piso": custo, "inicios": n}
    for modo, hm in (("crua", h_med), ("parametrico", h_par), ("exato", h)):
        r = avaliar(h, hm, a, bl)[0]
        out[modo] = {"rmse_C2": r["rmse_C2"], "psnr_A": r["psnr_A"],
                     "erro_h": float(np.linalg.norm(hm - h) / np.linalg.norm(h))}
    return out


def main() -> None:
    ms0, ks0 = projetar_estrela(ELL_NOM)
    p_nom = (ms0, ks0, np.full(3, ELL_NOM))
    tol = json.loads((RES_DIR / "metricas_tolerancia_fabricacao.json").read_text(encoding="utf-8"))
    devs = [(e, d) for e in EPS for d in tol["dispositivos"][e]]
    n_proc = max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(max_workers=n_proc) as ex:
        hs = list(ex.map(tarefa_edp, [("E", np.array(d["m"]), np.array(d["k"]), np.array(d["ell"])) for _, d in devs]))
        jobs = [(h, p_nom, k, 1000 * i + k) for i, h in enumerate(hs) for k in KS]
        saidas = list(ex.map(tarefa, jobs))

    R = {e: {str(k): [] for k in KS} for e in EPS}
    for (i, k), out in zip([(i, k) for i in range(len(hs)) for k in KS], saidas):
        R[devs[i][0]][str(k)].append(out)
    resumo = {}
    for e in EPS:
        resumo[e] = {}
        for k in KS:
            lst = R[e][str(k)]
            resumo[e][str(k)] = {
                modo: {met: [float(np.percentile([r[modo][met] for r in lst], q)) for q in (10, 50, 90)] + [
                    float(np.max([r[modo][met] for r in lst]) if met != "psnr_A" else np.min([r[modo][met] for r in lst]))]
                       for met in ("rmse_C2", "psnr_A", "erro_h")}
                for modo in ("crua", "parametrico", "exato")}
            q = resumo[e][str(k)]
            print(f"ε={float(e) * 100:4.0f}% K={k:3d} | crua C2 {q['crua']['rmse_C2'][1]:.3f} (pior {q['crua']['rmse_C2'][3]:.3f}) "
                  f"A {q['crua']['psnr_A'][1]:.1f} erro_h {q['crua']['erro_h'][1]:.4f} | param C2 {q['parametrico']['rmse_C2'][1]:.3f} "
                  f"(pior {q['parametrico']['rmse_C2'][3]:.3f}) A {q['parametrico']['psnr_A'][1]:.1f} erro_h {q['parametrico']['erro_h'][1]:.4f} "
                  f"| exato C2 {q['exato']['rmse_C2'][1]:.3f} (pior {q['exato']['rmse_C2'][3]:.3f})", flush=True)
    with open(RES_DIR / "metricas_calibracao_multipulso.json", "w", encoding="utf-8") as f:
        json.dump({"K": KS, "resumo": resumo, "dispositivos": R}, f, indent=2, ensure_ascii=False)

    # ---------------- Figura 13
    AZUL, LARANJA = "#257de0", "#f47230"
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "lines.linewidth": 2})
    fig, axs = plt.subplots(2, 3, figsize=(14, 8.2), constrained_layout=True)
    k = np.array(KS)
    for lin, e in enumerate(EPS):
        for col, (met, ylab, log) in enumerate((("rmse_C2", "C2: erro nos pixels ocultos / erro de não saber nada", True),
                                                ("psnr_A", "Cenário A: PSNR (dB, maior = melhor)", False),
                                                ("erro_h", "Erro da resposta usada na reconstrução (relativo)", True))):
            ax = axs[lin, col]
            for modo, cor, mk, nome in (("crua", LARANJA, "^", "Média crua dos K pulsos"),
                                        ("parametrico", AZUL, "o", "Ajuste do modelo físico à média")):
                q = np.array([resumo[e][str(kk)][modo][met] for kk in KS])
                ax.plot(k, q[:, 1], mk + "-", color=cor, ms=7, label=f"{nome} (mediana)")
                ax.fill_between(k, q[:, 0], q[:, 2], color=cor, alpha=0.15)
                ax.plot(k, q[:, 3], mk + ":", color=cor, ms=5, mfc="white", lw=1.2, label=f"{nome} (pior dispositivo)")
            if met != "erro_h":
                q = np.array([resumo[e][str(kk)]["exato"][met] for kk in KS])
                ax.plot(k, q[:, 1], "-", color="#222222", lw=1.2, label="Resposta exata (limite, mediana)")
            if met == "rmse_C2":
                ax.axhline(1.0, color="crimson", ls="--", lw=1, label="sem informação (= 1)")
            ax.set_xscale("log")
            if log:
                ax.set_yscale("log")
            ax.set_xticks(k, [str(v) for v in KS])
            ax.set(xlabel="Número de pulsos de teste K", ylabel=ylab,
                   title=f"Erro de fabricação {float(e) * 100:g}% (16 dispositivos, EDP)")
            ax.grid(True, which="both", alpha=0.25)
            ax.legend(fontsize=7, loc="best")
    fig.suptitle("Calibração com vários pulsos de teste: média crua vs. ajuste do modelo físico", fontweight="bold")
    fig.savefig(FIG_DIR / "13_calibracao_multipulso.png", dpi=160)
    print("Figura 13 salva.")


if __name__ == "__main__":
    main()
