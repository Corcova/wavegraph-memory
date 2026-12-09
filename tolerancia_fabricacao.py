"""Teste de tolerância de fabricação da estrela com hastes ressonantes (EDP completa).

Cada dispositivo fabricado tem erros multiplicativos gaussianos independentes em m_v, k_v e ℓ_v
(9 grandezas), com desvio relativo ε. Cada dispositivo é reconstruído de três modos:
  - nominal:   Φ construído com a resposta do projeto (sem calibração);
  - calibrado: Φ construído com a resposta medida com UM pulso de teste, com ruído σ = 0,01;
  - media100:  idem, com a média de 100 pulsos de teste (ruído σ/10);
  - parametrico: ajusta (m_v, k_v, ℓ_v, γ_v) ao MESMO pulso ruidoso usando o modelo exato
               U(s) = 2Z F(s) / D(s) e constrói Φ com a resposta ajustada;
  - exato:     Φ construído com a resposta verdadeira (isola a observabilidade).
Também avalia perdas internas γ_v (resistência dos ressonadores) com calibração.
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
from scipy.optimize import least_squares

from exemplo_transmissao_imagem import (
    blocos_ocultos_cenario,
    blocos_para_mascara_temporal,
    construir_matriz_imagem,
    gerar_digito_5_16x16,
)
from grafo_geral import Grafo, simular
from validacao_topologia_estrela import (
    ALPHA_ALVO,
    DT_SEP,
    LIMIAR_SNR,
    OMEGA_ALVO,
    SIGMA_RUIDO,
    T_MAX,
    polos_edp,
    projetar_estrela,
    z_in,
)
from wavegraph_sim import resolver_tikhonov

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figuras"
RES_DIR = BASE_DIR / "resultados"

ELL_NOM = 0.4
EPS_NIVEIS = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20]
N_AMOSTRAS = 16
GAMMAS = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]


N_AMOSTRAS_T = 3001
N_FFT = 8192
_W = 2 * np.pi * np.fft.rfftfreq(N_FFT, 0.02)
_W[0] = 1e-6


def h_frequencia(ms, ks, ells, gammas) -> np.ndarray:
    """Resposta no sensor pelo modelo exato U(s) = 2Z F(s)/D(s) (amostrada a cada 0,02 s)."""
    s = 1j * _W
    d = 2 * 2.0 + sum(z_in(s, m, k, l, g) for m, k, l, g in zip(ms, ks, ells, gammas))
    sig = 0.15
    f = sig * np.sqrt(2 * np.pi) * np.exp(-0.5 * (sig * _W) ** 2) * np.exp(-1j * _W * 2.5)
    return np.fft.irfft(2 * 2.0 * f / d / 0.02, N_FFT)[:N_AMOSTRAS_T]


def calibrar_parametrico(h_medido, ms0, ks0, ells0) -> np.ndarray:
    """Ajusta 12 grandezas (m, k, ℓ multiplicativos; γ aditivo ≥ 0) a um único pulso de teste ruidoso."""
    p0 = np.concatenate([ms0, ks0, ells0])

    def res(q):
        pm = p0 * q[:9]
        return h_frequencia(pm[:3], pm[3:6], pm[6:9], q[9:]) - h_medido[:N_AMOSTRAS_T]

    x0 = np.concatenate([np.ones(9), np.full(3, 1e-3)])
    lb = np.concatenate([np.full(9, 0.5), np.zeros(3)])
    ub = np.concatenate([np.full(9, 1.5), np.full(3, 5.0)])
    sol = least_squares(res, x0, bounds=(lb, ub))
    pm = p0 * sol.x[:9]
    h = h_frequencia(pm[:3], pm[3:6], pm[6:9], sol.x[9:])
    out = np.zeros_like(h_medido)
    out[:N_AMOSTRAS_T] = h
    return out


def grafo_estrela_geral(ms, ks, ells, gammas=(0.0, 0.0, 0.0)) -> Grafo:
    g = Grafo()
    g.add_v("J")
    for e in ("in", "out"):
        g.add_v(e, absorvente=True)
        g.add_a("J", e, 10.0, e)
    for v in range(3):
        g.add_v(f"R{v}", m=float(ms[v]), k=float(ks[v]), gamma=float(gammas[v]))
        g.add_a("J", f"R{v}", float(ells[v]), f"haste{v}")
    return g


def resposta(ms, ks, ells, gammas=(0.0, 0.0, 0.0)):
    r = simular(grafo_estrela_geral(ms, ks, ells, gammas), T_MAX,
                {"aresta": "in", "xc": 3.0, "sigma_x": 0.3}, ("out", 2.0))
    passo = int(round(0.02 / r["dt"]))
    return r["tempo"][::passo], r["sinal"][::passo]


def matriz(t_h, h, n_pix):
    t_g, phi = construir_matriz_imagem(t_h, h, n_pix, DT_SEP)
    return t_g, np.nan_to_num(phi)


def reconstruir(phi_verdade, phi_modelo, t_g, a_true, cenario, seed):
    blocos = blocos_ocultos_cenario(cenario)
    obs, _ = blocos_para_mascara_temporal(t_g, blocos, DT_SEP)
    y = phi_verdade @ a_true + np.random.default_rng(seed).normal(0.0, SIGMA_RUIDO, len(t_g))
    a_hat = resolver_tikhonov(phi_modelo[obs], y[obs], reg_lambda=SIGMA_RUIDO**2)
    out = {"psnr": float(20 * np.log10(1 / np.sqrt(np.mean((a_hat - a_true) ** 2))))}
    if blocos:
        oc = [i for b in blocos for i in b]
        out["rmse_norm"] = float(np.sqrt(np.mean((a_hat[oc] - a_true[oc]) ** 2)) / np.sqrt(np.mean(a_true[oc] ** 2)))
    return out, a_hat


def avaliar_dispositivo(args):
    """Simula um dispositivo e reconstrói nos três modos. Retorna métricas (e imagens C2)."""
    ms, ks, ells, gammas, seed, h_nom, p_nom = args
    a_true = gerar_digito_5_16x16().ravel()
    t_h, h = resposta(ms, ks, ells, gammas)
    rng = np.random.default_rng(10_000 + seed)
    h_cal = h + rng.normal(0.0, SIGMA_RUIDO, h.shape)        # 1 pulso de teste, mesmo ruído do canal
    h_med100 = h + rng.normal(0.0, SIGMA_RUIDO / 10.0, h.shape)  # média de 100 pulsos de teste
    h_par = calibrar_parametrico(h_cal, *p_nom)

    t_g, phi_v = matriz(t_h, h, a_true.size)
    modelos = {"exato": phi_v, "calibrado": matriz(t_h, h_cal, a_true.size)[1],
               "nominal": matriz(t_h, h_nom, a_true.size)[1],
               "media100": matriz(t_h, h_med100, a_true.size)[1],
               "parametrico": matriz(t_h, h_par, a_true.size)[1]}
    res_h = {"erro_h_" + k: float(np.linalg.norm(v - h) / np.linalg.norm(h))
             for k, v in (("calibrado", h_cal), ("media100", h_med100), ("parametrico", h_par), ("nominal", h_nom))}
    res = {"m": list(map(float, ms)), "k": list(map(float, ks)), "ell": list(map(float, ells)),
           "gamma": list(map(float, gammas)), **res_h}
    imgs = {}
    for modo, phi_m in modelos.items():
        rA, _ = reconstruir(phi_v, phi_m, t_g, a_true, "A_completo", seed)
        rC, a_hat = reconstruir(phi_v, phi_m, t_g, a_true, "C2_apagao_5px_longo", seed)
        res[modo] = {"psnr_A": rA["psnr"], "rmse_C2": rC["rmse_norm"]}
        imgs[modo] = a_hat
    # Observabilidade verdadeira do bloco central de C2
    blocos = blocos_ocultos_cenario("C2_apagao_5px_longo")
    obs, _ = blocos_para_mascara_temporal(t_g, blocos, DT_SEP)
    snr = np.linalg.svd(phi_v[obs][:, blocos[len(blocos) // 2]], compute_uv=False) / SIGMA_RUIDO
    res["snr_min"] = float(snr.min())
    res["direcoes"] = int(np.sum(snr >= LIMIAR_SNR))
    p = polos_edp(t_h, h)
    res["polos"] = [[float(v.real), float(v.imag)] for v in p]
    return res, imgs


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 9.5, "axes.labelsize": 9.5})

    ms0, ks0 = projetar_estrela(ELL_NOM)
    ells0 = np.full(3, ELL_NOM)
    _, h_nom = resposta(ms0, ks0, ells0)

    tarefas, rotulos = [], []
    rng = np.random.default_rng(2026)
    for eps in EPS_NIVEIS:
        for i in range(N_AMOSTRAS):
            f = 1.0 + eps * rng.standard_normal(9)
            tarefas.append((ms0 * f[:3], ks0 * f[3:6], ells0 * f[6:], (0.0, 0.0, 0.0), len(tarefas), h_nom, (ms0, ks0, ells0)))
            rotulos.append(("eps", eps))
    for gm in GAMMAS:
        tarefas.append((ms0, ks0, ells0, (gm, gm, gm), len(tarefas), h_nom, (ms0, ks0, ells0)))
        rotulos.append(("gamma", gm))

    n_proc = max(1, min(len(tarefas), (os.cpu_count() or 2) - 1))
    print(f"[tolerância] {len(tarefas)} dispositivos em {n_proc} processos...")
    with ProcessPoolExecutor(max_workers=n_proc) as ex:
        saidas = list(ex.map(avaliar_dispositivo, tarefas))

    por_eps = {eps: [] for eps in EPS_NIVEIS}
    por_gamma = {}
    imgs_exemplo = {}
    for (tipo, val), (res, imgs) in zip(rotulos, saidas):
        if tipo == "eps":
            por_eps[val].append(res)
            if val not in imgs_exemplo:
                imgs_exemplo[val] = imgs
        else:
            por_gamma[val] = res

    modos = ("nominal", "calibrado", "media100", "parametrico", "exato")
    resumo = {"eps": EPS_NIVEIS, "n_amostras": N_AMOSTRAS, "por_modo": {}, "observabilidade": {}, "polos": {}}
    for modo in modos:
        resumo["por_modo"][modo] = {
            met: {q: [float(np.percentile([r[modo][met] for r in por_eps[e]], q)) for e in EPS_NIVEIS]
                  for q in (10, 50, 90)}
            for met in ("rmse_C2", "psnr_A")
        }
    resumo["observabilidade"] = {
        "snr_min_p10": [float(np.percentile([r["snr_min"] for r in por_eps[e]], 10)) for e in EPS_NIVEIS],
        "snr_min_mediana": [float(np.median([r["snr_min"] for r in por_eps[e]])) for e in EPS_NIVEIS],
        "frac_5de5": [float(np.mean([r["direcoes"] == 5 for r in por_eps[e]])) for e in EPS_NIVEIS],
    }
    # Deslocamento de fase dos nós θ_v = ω_v Δt (graus) e da taxa α
    dth, dal = [], []
    for e in EPS_NIVEIS:
        d_t, d_a = [], []
        for r in por_eps[e]:
            p = np.array([complex(*v) for v in r["polos"]])
            if len(p) == 3:
                d_t.append(np.degrees(np.max(np.abs(p.imag - OMEGA_ALVO)) * DT_SEP))
                d_a.append(float(np.max(np.abs(-p.real - ALPHA_ALVO)) / ALPHA_ALVO))
        dth.append(float(np.median(d_t)) if d_t else float("nan"))
        dal.append(float(np.median(d_a)) if d_a else float("nan"))
    resumo["polos"] = {"desvio_fase_max_graus_mediana": dth, "desvio_alpha_rel_mediana": dal}
    resumo["perdas_gamma"] = {str(g): por_gamma[g] for g in GAMMAS}

    for i, e in enumerate(EPS_NIVEIS):
        txt = " | ".join(f"{m}: C2 {resumo['por_modo'][m]['rmse_C2'][50][i]:.3f}, "
                         f"A {resumo['por_modo'][m]['psnr_A'][50][i]:.1f} dB" for m in modos)
        print(f"[ε={100 * e:4.1f}%] Δθ≈{dth[i]:5.1f}° | 5/5 em {100 * resumo['observabilidade']['frac_5de5'][i]:.0f}% "
              f"| s_min p10 {resumo['observabilidade']['snr_min_p10'][i]:.1f} | {txt}")
    for g in GAMMAS:
        r = por_gamma[g]
        print(f"[γ={g}] s_min {r['snr_min']:.1f} | " + " | ".join(
            f"{m}: C2 {r[m]['rmse_C2']:.3f}, A {r[m]['psnr_A']:.1f} dB" for m in modos))

    with open(RES_DIR / "metricas_tolerancia_fabricacao.json", "w", encoding="utf-8") as f:
        json.dump({"resumo": resumo, "dispositivos": {str(e): por_eps[e] for e in EPS_NIVEIS}}, f,
                  indent=2, ensure_ascii=False)

    # ---------------------------------------------------------------- Figura 11
    cores = {"nominal": "C3", "calibrado": "C1", "media100": "C0", "parametrico": "C2", "exato": "0.25"}
    nomes = {"nominal": "Sem calibração (modelo nominal)", "calibrado": "Calibração crua (1 pulso)",
             "media100": "Calibração crua (média de 100 pulsos)",
             "parametrico": "Calibração paramétrica (1 pulso, ajuste de D(s))",
             "exato": "Resposta exata (limite)"}
    x = np.array(EPS_NIVEIS) * 100
    fig = plt.figure(figsize=(13.0, 10.4), constrained_layout=True)
    gs = fig.add_gridspec(3, 4)

    ax1 = fig.add_subplot(gs[0, :2])
    for m in modos:
        q = resumo["por_modo"][m]["rmse_C2"]
        ax1.plot(x, q[50], "o-", color=cores[m], label=nomes[m])
        ax1.fill_between(x, q[10], q[90], color=cores[m], alpha=0.15)
    ax1.axhline(1.0, color="crimson", ls="--", lw=1, label="sem informação")
    ax1.axhline(0.82, color="C1", ls=":", lw=1.2, label="Y dinâmico atual (0,82)")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set(xlabel="Erro de fabricação ε (% , desvio padrão em m, k, ℓ)", ylabel="C2: RMSE_oc / trivial (log)",
            title="C2 — mediana e faixa 10–90% de 16 dispositivos por nível")
    ax1.set_xticks(x, [f"{v:g}" for v in x])
    ax1.legend(fontsize=7.5, loc="lower right")
    ax1.grid(True, which="both", alpha=0.25)

    ax2 = fig.add_subplot(gs[0, 2:])
    for m in modos:
        q = resumo["por_modo"][m]["psnr_A"]
        ax2.plot(x, q[50], "o-", color=cores[m], label=nomes[m])
        ax2.fill_between(x, q[10], q[90], color=cores[m], alpha=0.15)
    ax2.axhline(47.6, color="0.5", ls=":", lw=1, label="Y passivo (47,6 dB)")
    ax2.axhline(38.0, color="C1", ls=":", lw=1, label="Y dinâmico (38,0 dB)")
    ax2.set_xscale("log")
    ax2.set_xticks(x, [f"{v:g}" for v in x])
    ax2.set(xlabel="Erro de fabricação ε (%)", ylabel="PSNR (dB)", title="Cenário A (registro completo)")
    ax2.legend(fontsize=7.5, loc="lower left")
    ax2.grid(True, alpha=0.25)

    ax3 = fig.add_subplot(gs[1, :2])
    ax3.plot(x, resumo["observabilidade"]["snr_min_mediana"], "o-", color="0.25", label="menor s/σ (mediana)")
    ax3.plot(x, resumo["observabilidade"]["snr_min_p10"], "s--", color="0.55", label="menor s/σ (pior 10%)")
    ax3.axhline(LIMIAR_SNR, color="crimson", ls="--", lw=1, label="limiar 3")
    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.set_xticks(x, [f"{v:g}" for v in x])
    ax3.set(xlabel="Erro de fabricação ε (%)", ylabel="menor s_i/σ do bloco C2",
            title="Observabilidade: o dispositivo fabricado continua com 5/5 direções?")
    ax3b = ax3.twinx()
    ax3b.plot(x, np.array(resumo["polos"]["desvio_fase_max_graus_mediana"]), "^:", color="C4",
              label="desvio de fase dos nós Δθ (°)")
    ax3b.set_ylabel("Δθ = |Δω|·Δt (graus)", color="C4")
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3b.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="lower left")
    ax3.grid(True, which="both", alpha=0.25)

    ax4 = fig.add_subplot(gs[1, 2])
    ax4.scatter(-ALPHA_ALVO * np.ones(3), OMEGA_ALVO, marker="x", s=90, color="k", zorder=5, label="projeto")
    for e, cor in ((0.02, "C2"), (0.05, "C0"), (0.20, "C3")):
        pts = np.array([complex(*v) for r in por_eps[e] for v in r["polos"]])
        ax4.scatter(pts.real, pts.imag, s=10, color=cor, alpha=0.6, label=f"ε = {100 * e:g}%")
    ax4.set(xlabel="Re(λ)", ylabel="Im(λ) (rad/s)", title="Polos dos dispositivos fabricados")
    ax4.legend(fontsize=7.5)
    ax4.grid(True, alpha=0.25)

    ax5 = fig.add_subplot(gs[1, 3])
    gg = np.array(GAMMAS)
    for m, mk in (("nominal", "s--"), ("parametrico", "o-"), ("exato", "d-")):
        ax5.plot(gg, [por_gamma[g][m]["rmse_C2"] for g in GAMMAS], mk, color=cores[m], label=f"C2 {m}")
    ax5.set(xlabel="Perda interna γ_v (N·s/m)", ylabel="C2: RMSE_oc / trivial", title="Perdas nos ressonadores",
            ylim=(0, 1.1))
    ax5b = ax5.twinx()
    ax5b.plot(gg, [por_gamma[g]["snr_min"] for g in GAMMAS], "^:", color="0.4", label="menor s/σ")
    ax5b.set_ylabel("menor s_i/σ", color="0.4")
    h1, l1 = ax5.get_legend_handles_labels()
    h2, l2 = ax5b.get_legend_handles_labels()
    ax5.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="center right")
    ax5.grid(True, alpha=0.25)

    img = gerar_digito_5_16x16()
    blocos = blocos_ocultos_cenario("C2_apagao_5px_longo")
    exemplos = [(0.05, "nominal"), (0.05, "calibrado"), (0.05, "parametrico"), (0.20, "parametrico")]
    for j, (e, modo) in enumerate(exemplos):
        ax = fig.add_subplot(gs[2, j])
        ax.imshow(np.clip(imgs_exemplo[e][modo].reshape(img.shape), 0, 1), cmap="gray", vmin=0, vmax=1,
                  interpolation="nearest")
        for b in blocos:
            r_, c0 = divmod(b[0], img.shape[1])
            ax.add_patch(plt.Rectangle((c0 - 0.5, r_ - 0.5), len(b), 1, fill=False, edgecolor="red", lw=1.0))
        val = por_eps[e][0][modo]["rmse_C2"]
        ax.set_title(f"ε = {100 * e:g}% — {nomes[modo].split(' (')[0].lower()}\n"
                     f"C2: {100 * val:.0f}% do trivial", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("Tolerância de fabricação da estrela com hastes ressonantes (EDP completa, C2 e cenário A)",
                 fontweight="bold")
    fig.savefig(FIG_DIR / "11_tolerancia_fabricacao.png", dpi=170)
    plt.close(fig)
    print("Figura 11 salva.")


if __name__ == "__main__":
    main()
