"""Bateria de estresse da proposta "estrela com hastes ressonantes + calibração paramétrica de D(s)".

Cada teste empurra UMA hipótese do modelo para fora do ponto de projeto e mede C2 (RMSE oculto /
trivial) e o cenário A (PSNR do registro completo). Comparação com a junção Y dinâmica (m = 4).

  E1 Ruído do canal           σ ∈ [0,001; 0,1]          (calibração com o mesmo σ)
  E2 Comprimento do apagão    B = 1…9                    (limite R1: B ≤ 2N_v = 6)
  E3 Δt de operação ≠ projeto Δt ∈ [0,4; 1,2] s          (condição R2 é sobre ω·Δt)
  E4 Jitter dos instantes     σ_j ∈ [0; 50] ms           (transmissor; receptor supõe instantes nominais)
  E5 Largura do pulso         σ_t dos dados ≠ σ_t do pulso de teste
  E6 Deriva pós-calibração    modo comum em k_v (térmica) e aleatória em (m, k, ℓ)   — EDP
  E7 Calibração a ε = 20%     ajuste único vs multi-início com critério de resíduo   — EDP
  E8 Conteúdo da imagem       6 imagens de estatísticas diferentes

A "verdade" é a EDP completa (grafo_geral.simular) sempre que o dispositivo muda (E1–E4, E6–E8).
E5 usa o modelo exato em frequência U = 2Z F/D (concorda com a EDP a 0,4%) para verdade e modelo,
porque só ele permite trocar a forma do pulso sem mudar o resto.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares

from exemplo_transmissao_imagem import blocos_para_mascara_temporal, gerar_digito_5_16x16
from tolerancia_fabricacao import ELL_NOM, resposta
from validacao_topologia_estrela import (
    DT_SEP,
    LIMIAR_SNR,
    SIGMA_RUIDO,
    grafo_y,
    projetar_estrela,
    resposta_edp,
    z_in,
)
from wavegraph_sim import resolver_tikhonov

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figuras"
RES_DIR = BASE_DIR / "resultados"

N_T = 3001
N_FFT = 8192
DT_S = 0.02
_W = 2 * np.pi * np.fft.rfftfreq(N_FFT, DT_S)
_W[0] = 1e-6
SIG_T = 0.15
LIMIAR_CUSTO = 1.0 + 4.0 * np.sqrt(2.0 / N_T)
MAX_INICIOS = 20

SIGMAS = [0.001, 0.003, 0.01, 0.03, 0.1]
BS = list(range(1, 10))
DTS = np.round(np.arange(0.40, 1.2001, 0.02), 2)
JITTERS = [0.0, 0.002, 0.005, 0.01, 0.02, 0.05]
LARGURAS = [-0.20, -0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10, 0.20]
DERIVAS = [0.001, 0.003, 0.01, 0.03]
N_DERIVA = 8
N_SEEDS = 4


# ---------------------------------------------------------------- modelo em frequência e calibração
def h_freq(ms, ks, ells, gammas, sig=SIG_T) -> np.ndarray:
    s = 1j * _W
    d = 4.0 + sum(z_in(s, m, k, l, g) for m, k, l, g in zip(ms, ks, ells, gammas))
    f = sig * np.sqrt(2 * np.pi) * np.exp(-0.5 * (sig * _W) ** 2) * np.exp(-1j * _W * 2.5)
    return np.fft.irfft(4.0 * f / d / DT_S, N_FFT)[:N_T]


def ajustar(h_med, p0, q0):
    lb = np.concatenate([np.full(9, 0.5), np.zeros(3)])
    ub = np.concatenate([np.full(9, 1.5), np.full(3, 5.0)])

    def res(q):
        pm = p0 * q[:9]
        return h_freq(pm[:3], pm[3:6], pm[6:9], q[9:]) - h_med[:N_T]

    return least_squares(res, np.clip(q0, lb + 1e-9, ub - 1e-9), bounds=(lb, ub))


def calibrar(h_med, ms0, ks0, ells0, sigma, multi=0, seed=0):
    """Calibração paramétrica. multi > 0: reinicia de pontos aleatórios até o resíduo atingir
    o piso de ruído (custo/piso ≤ LIMIAR_CUSTO = 1 + 4√(2/N) ≈ 1,10, pois χ²/N ≈ 1 ± √(2/N)) ou esgotar `multi` reinícios. Retorna (h, custo/piso, n_inícios)."""
    p0 = np.concatenate([ms0, ks0, ells0])
    piso = 0.5 * N_T * sigma**2
    melhor = ajustar(h_med, p0, np.concatenate([np.ones(9), np.full(3, 1e-3)]))
    n = 1
    rng = np.random.default_rng(seed)
    while multi and melhor.cost > LIMIAR_CUSTO * piso and n <= multi:
        q0 = np.concatenate([rng.uniform(0.7, 1.3, 9), rng.uniform(0, 0.3, 3)])
        sol = ajustar(h_med, p0, q0)
        n += 1
        if sol.cost < melhor.cost:
            melhor = sol
    pm = p0 * melhor.x[:9]
    h = np.zeros_like(h_med)
    h[:N_T] = h_freq(pm[:3], pm[3:6], pm[6:9], melhor.x[9:])
    return h, float(melhor.cost / piso), n


# ---------------------------------------------------------------- matriz, blocos e reconstrução
def matriz(h, n_pix, dt_sep, tempos=None):
    """Φ com pulso k emitido em tempos[k] (padrão k·Δt), interpolação cúbica da resposta."""
    t_h = np.arange(len(h)) * DT_S
    tempos = np.arange(n_pix) * dt_sep if tempos is None else tempos
    t_g = np.arange(int(round((2.5 + (n_pix - 1) * dt_sep + 8.5) / DT_S)) + 1) * DT_S
    sp = CubicSpline(t_h, h)
    phi = np.zeros((len(t_g), n_pix))
    for k, t0 in enumerate(tempos):
        m = (t_g >= t0) & (t_g <= t0 + t_h[-1])
        phi[m, k] = sp(t_g[m] - t0)
    return t_g, phi


def blocos_c2(b, n_col=16):
    c0 = 7 - (b - 1) // 2
    return [[lin * n_col + c0 + j for j in range(b)] for lin in (3, 6, 9, 12)]


def reconstruir(phi_v, phi_m, t_g, a, blocos, dt_sep, sigma=SIGMA_RUIDO, seeds=N_SEEDS):
    obs, _ = blocos_para_mascara_temporal(t_g, blocos, dt_sep)
    oc = [i for b in blocos for i in b]
    r, p = [], []
    for s in range(seeds):
        y = phi_v @ a + np.random.default_rng(100 + s).normal(0.0, sigma, len(t_g))
        a_hat = resolver_tikhonov(phi_m[obs], y[obs], reg_lambda=sigma**2)
        p.append(20 * np.log10(1 / np.sqrt(np.mean((a_hat - a) ** 2))))
        if oc:
            r.append(np.sqrt(np.mean((a_hat[oc] - a[oc]) ** 2)) / np.sqrt(np.mean(a[oc] ** 2)))
    out = {"psnr": float(np.median(p))}
    if oc:
        out["rmse"] = float(np.median(r))
        snr = np.linalg.svd(phi_v[obs][:, blocos[len(blocos) // 2]], compute_uv=False) / sigma
        out["dir"] = int(np.sum(snr >= LIMIAR_SNR))
        out["snr_min"] = float(snr.min())
    return out, a_hat


def avaliar(h_v, h_m, a, blocos, dt_sep=DT_SEP, sigma=SIGMA_RUIDO, tempos_v=None):
    t_g, phi_v = matriz(h_v, a.size, dt_sep, tempos_v)
    _, phi_m = matriz(h_m, a.size, dt_sep)
    rC, img = reconstruir(phi_v, phi_m, t_g, a, blocos, dt_sep, sigma)
    rA, _ = reconstruir(phi_v, phi_m, t_g, a, [], dt_sep, sigma)
    return {"rmse_C2": rC["rmse"], "dir": rC["dir"], "snr_min": rC["snr_min"], "psnr_A": rA["psnr"]}, img


# ---------------------------------------------------------------- tarefas paralelas (EDP)
def tarefa_edp(args):
    tipo, ms, ks, ells = args
    if tipo == "Y":
        return resposta_edp(grafo_y(4.0, 144.0))[1]
    return resposta(ms, ks, ells)[1]


def tarefa_calib(args):
    h_med, ms0, ks0, ells0, sigma, multi, seed = args
    t0 = time.time()
    h, c, n = calibrar(h_med, ms0, ks0, ells0, sigma, multi, seed)
    return h, c, n, time.time() - t0


def imagens_teste() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(5)
    suave = gaussian_filter(rng.normal(size=(16, 16)), 2.0)
    suave = (suave - suave.min()) / (suave.max() - suave.min())
    yy, xx = np.mgrid[0:16, 0:16]
    return {
        "dígito 5": gerar_digito_5_16x16(),
        "binária aleatória": (rng.random((16, 16)) < 0.5).astype(float),
        "cinza aleatório": rng.random((16, 16)),
        "campo suave": suave,
        "xadrez 1 px": ((xx + yy) % 2).astype(float),
        "gradiente": (xx + yy) / 30.0,
    }


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    t_ini = time.time()
    a = gerar_digito_5_16x16().ravel()
    ms0, ks0 = projetar_estrela(ELL_NOM)
    ells0 = np.full(3, ELL_NOM)
    p_nom = (ms0, ks0, ells0)
    bl5 = blocos_c2(5)
    n_proc = max(1, (os.cpu_count() or 2) - 1)
    R = {}

    # ---------- dispositivos para a EDP
    rng = np.random.default_rng(77)
    base = [(ms0 * f[:3], ks0 * f[3:6], ells0 * f[6:]) for f in 1 + 0.05 * rng.standard_normal((N_DERIVA, 9))]
    derivados = []  # (i_base, tipo, δ, ms, ks, ells)
    for i, (m_, k_, l_) in enumerate(base):
        for d in DERIVAS:
            derivados.append((i, "modo comum (k)", d, m_, k_ * (1 + d), l_))
            g = 1 + d * rng.standard_normal(9)
            derivados.append((i, "aleatória (m,k,ℓ)", d, m_ * g[:3], k_ * g[3:6], l_ * g[6:]))
    tol = json.loads((RES_DIR / "metricas_tolerancia_fabricacao.json").read_text(encoding="utf-8"))
    dev20 = tol["dispositivos"]["0.2"]

    tarefas = [("Y", None, None, None), ("E", ms0, ks0, ells0)]
    tarefas += [("E", *b) for b in base]
    tarefas += [("E", d[3], d[4], d[5]) for d in derivados]
    tarefas += [("E", np.array(d["m"]), np.array(d["k"]), np.array(d["ell"])) for d in dev20]
    print(f"[estresse] {len(tarefas)} simulações de EDP em {n_proc} processos...", flush=True)
    with ProcessPoolExecutor(max_workers=n_proc) as ex:
        hs = list(ex.map(tarefa_edp, tarefas))
    h_y, h_e = hs[0], hs[1]
    h_base = hs[2:2 + N_DERIVA]
    h_der = hs[2 + N_DERIVA:2 + N_DERIVA + len(derivados)]
    h_20 = hs[2 + N_DERIVA + len(derivados):]
    print(f"  EDP pronta em {time.time() - t_ini:.0f} s", flush=True)

    # ---------- calibrações (paralelas)
    ruido = lambda h, s, seed: h + np.random.default_rng(seed).normal(0.0, s, h.shape)
    cal_jobs = []
    cal_jobs += [(ruido(h_e, s, 1), *p_nom, s, 0, 0) for s in SIGMAS]                          # E1
    cal_jobs += [(ruido(h, SIGMA_RUIDO, 20 + i), *p_nom, SIGMA_RUIDO, 0, 0) for i, h in enumerate(h_base)]  # E6 t0
    cal_jobs += [(ruido(h, SIGMA_RUIDO, 40 + i), *p_nom, SIGMA_RUIDO, 0, 0) for i, h in enumerate(h_der)]   # E6 recal
    cal_jobs += [(ruido(h, SIGMA_RUIDO, 90 + i), *p_nom, SIGMA_RUIDO, 0, 0) for i, h in enumerate(h_20)]    # E7 único
    cal_jobs += [(ruido(h, SIGMA_RUIDO, 90 + i), *p_nom, SIGMA_RUIDO, MAX_INICIOS, i) for i, h in enumerate(h_20)]   # E7 multi
    print(f"[estresse] {len(cal_jobs)} calibrações paramétricas...", flush=True)
    with ProcessPoolExecutor(max_workers=n_proc) as ex:
        cals = list(ex.map(tarefa_calib, cal_jobs))
    print(f"  calibrações prontas em {time.time() - t_ini:.0f} s", flush=True)
    i0 = 0
    cal_e1 = cals[i0:i0 + len(SIGMAS)]; i0 += len(SIGMAS)
    cal_base = cals[i0:i0 + N_DERIVA]; i0 += N_DERIVA
    cal_der = cals[i0:i0 + len(derivados)]; i0 += len(derivados)
    cal_20u = cals[i0:i0 + len(h_20)]; i0 += len(h_20)
    cal_20m = cals[i0:i0 + len(h_20)]
    h_par = cal_e1[SIGMAS.index(SIGMA_RUIDO)][0]   # calibração de referência do dispositivo nominal

    # ---------- E1 ruído
    R["E1_ruido"] = {"sigma": SIGMAS, "estrela_exata": [], "estrela_param": [], "Y_m4": []}
    for s, (hp, c, _, _) in zip(SIGMAS, cal_e1):
        R["E1_ruido"]["estrela_exata"].append(avaliar(h_e, h_e, a, bl5, sigma=s)[0])
        R["E1_ruido"]["estrela_param"].append({**avaliar(h_e, hp, a, bl5, sigma=s)[0], "custo/piso": c})
        R["E1_ruido"]["Y_m4"].append(avaliar(h_y, h_y, a, bl5, sigma=s)[0])
    # ---------- E2 comprimento do apagão
    R["E2_apagao"] = {"B": BS, "estrela_param": [], "Y_m4": []}
    for b in BS:
        R["E2_apagao"]["estrela_param"].append(avaliar(h_e, h_par, a, blocos_c2(b))[0])
        R["E2_apagao"]["Y_m4"].append(avaliar(h_y, h_y, a, blocos_c2(b))[0])
    # ---------- E3 Δt de operação
    R["E3_dt"] = {"dt": DTS.tolist(), "estrela_param": [], "Y_m4": []}
    for dt in DTS:
        R["E3_dt"]["estrela_param"].append(avaliar(h_e, h_par, a, bl5, dt_sep=dt)[0])
        R["E3_dt"]["Y_m4"].append(avaliar(h_y, h_y, a, bl5, dt_sep=dt)[0])
    # ---------- E4 jitter
    R["E4_jitter"] = {"sigma_j": JITTERS, "estrela_param": [], "Y_m4": []}
    for sj in JITTERS:
        for chave, hv, hm in (("estrela_param", h_e, h_par), ("Y_m4", h_y, h_y)):
            rs = []
            for rep in range(6):
                tj = np.arange(a.size) * DT_SEP + np.random.default_rng(500 + rep).normal(0, sj, a.size)
                rs.append(avaliar(hv, hm, a, bl5, tempos_v=tj)[0])
            R["E4_jitter"][chave].append({k: float(np.median([r[k] for r in rs])) for k in ("rmse_C2", "psnr_A")})
    # ---------- E5 largura do pulso (modelo em frequência como verdade e como modelo)
    g0 = np.zeros(3)
    h_m5 = np.zeros_like(h_e); h_m5[:N_T] = h_freq(ms0, ks0, ells0, g0)
    R["E5_largura"] = {"delta": LARGURAS, "estrela_param": []}
    for dl in LARGURAS:
        hv = np.zeros_like(h_e); hv[:N_T] = h_freq(ms0, ks0, ells0, g0, sig=SIG_T * (1 + dl))
        R["E5_largura"]["estrela_param"].append(avaliar(hv, h_m5, a, bl5)[0])
    # ---------- E6 deriva pós-calibração
    R["E6_deriva"] = {"delta": DERIVAS, "por_tipo": {}}
    for tipo in ("modo comum (k)", "aleatória (m,k,ℓ)"):
        lin = {"sem_recal": [], "recal": []}
        for d in DERIVAS:
            sr, rc = [], []
            for j, dv in enumerate(derivados):
                if dv[1] != tipo or dv[2] != d:
                    continue
                sr.append(avaliar(h_der[j], cal_base[dv[0]][0], a, bl5)[0])
                rc.append(avaliar(h_der[j], cal_der[j][0], a, bl5)[0])
            for nome, lst in (("sem_recal", sr), ("recal", rc)):
                lin[nome].append({k: [float(np.percentile([r[k] for r in lst], q)) for q in (10, 50, 90)]
                                  for k in ("rmse_C2", "psnr_A")})
        R["E6_deriva"]["por_tipo"][tipo] = lin
    # ---------- E7 calibração a 20 %
    e7 = []
    for i, h in enumerate(h_20):
        e7.append({"unico": {**avaliar(h, cal_20u[i][0], a, bl5)[0], "custo/piso": cal_20u[i][1]},
                   "multi": {**avaliar(h, cal_20m[i][0], a, bl5)[0], "custo/piso": cal_20m[i][1],
                             "inicios": cal_20m[i][2]},
                   "exato": avaliar(h, h, a, bl5)[0]})
    R["E7_calib20"] = e7
    # ---------- E8 imagens
    R["E8_imagens"] = {}
    imgs8 = {}
    for nome, im in imagens_teste().items():
        ai = im.ravel()
        r_e, img_e = avaliar(h_e, h_par, ai, bl5)
        r_y, _ = avaliar(h_y, h_y, ai, bl5)
        R["E8_imagens"][nome] = {"estrela_param": r_e, "Y_m4": r_y}
        imgs8[nome] = (im, img_e)

    R["tempo_s"] = time.time() - t_ini
    with open(RES_DIR / "metricas_estresse_modelo.json", "w", encoding="utf-8") as f:
        json.dump(R, f, indent=2, ensure_ascii=False)

    # ---------- relatório
    f3 = lambda v: f"{v:.3f}"
    print("\nE1 ruído σ | estrela exata C2 | estrela param C2 (custo/piso) | Y C2 | dir estrela/Y | A param/Y")
    for i, s in enumerate(SIGMAS):
        e, p, y = (R["E1_ruido"][k][i] for k in ("estrela_exata", "estrela_param", "Y_m4"))
        print(f"  {s:<6} {f3(e['rmse_C2'])}  {f3(p['rmse_C2'])} ({p['custo/piso']:.2f})  {f3(y['rmse_C2'])}  "
              f"{e['dir']}/{y['dir']}  {p['psnr_A']:.1f}/{y['psnr_A']:.1f}")
    print("E2 B | estrela C2 dir snr_min | Y C2 dir")
    for i, b in enumerate(BS):
        e, y = R["E2_apagao"]["estrela_param"][i], R["E2_apagao"]["Y_m4"][i]
        print(f"  {b} {f3(e['rmse_C2'])} {e['dir']}/{b} {e['snr_min']:.1f} | {f3(y['rmse_C2'])} {y['dir']}/{b}")
    print("E3 Δt | estrela C2 dir | Y C2 dir")
    for i, dt in enumerate(DTS):
        e, y = R["E3_dt"]["estrela_param"][i], R["E3_dt"]["Y_m4"][i]
        print(f"  {dt:.2f} {f3(e['rmse_C2'])} {e['dir']} | {f3(y['rmse_C2'])} {y['dir']}")
    print("E4 jitter | estrela C2 A | Y C2 A")
    for i, sj in enumerate(JITTERS):
        e, y = R["E4_jitter"]["estrela_param"][i], R["E4_jitter"]["Y_m4"][i]
        print(f"  {1000 * sj:4.0f} ms {f3(e['rmse_C2'])} {e['psnr_A']:.1f} | {f3(y['rmse_C2'])} {y['psnr_A']:.1f}")
    print("E5 largura δ | C2 A")
    for dl, e in zip(LARGURAS, R["E5_largura"]["estrela_param"]):
        print(f"  {100 * dl:+5.0f}% {f3(e['rmse_C2'])} {e['psnr_A']:.1f}")
    print("E6 deriva | tipo | sem recal C2 (p10/50/90) A | recal C2 A")
    for tipo, lin in R["E6_deriva"]["por_tipo"].items():
        for i, d in enumerate(DERIVAS):
            s_, r_ = lin["sem_recal"][i], lin["recal"][i]
            print(f"  {100 * d:4.1f}% {tipo:20s} {s_['rmse_C2'][0]:.3f}/{s_['rmse_C2'][1]:.3f}/{s_['rmse_C2'][2]:.3f} "
                  f"{s_['psnr_A'][1]:.1f} | {r_['rmse_C2'][1]:.3f} {r_['psnr_A'][1]:.1f}")
    print("E7 dispositivo | único C2 custo | multi C2 custo inícios | exato C2")
    for i, r in enumerate(e7):
        print(f"  {i:2d} {f3(r['unico']['rmse_C2'])} {r['unico']['custo/piso']:.2f} | {f3(r['multi']['rmse_C2'])} "
              f"{r['multi']['custo/piso']:.2f} {r['multi']['inicios']} | {f3(r['exato']['rmse_C2'])}")
    for k in ("unico", "multi", "exato"):
        print(f"  mediana {k}: C2 {np.median([r[k]['rmse_C2'] for r in e7]):.3f}, "
              f"pior {np.max([r[k]['rmse_C2'] for r in e7]):.3f}, A {np.median([r[k]['psnr_A'] for r in e7]):.1f}")
    print("E8 imagem | estrela C2 A | Y C2 A")
    for nome, r in R["E8_imagens"].items():
        print(f"  {nome:18s} {f3(r['estrela_param']['rmse_C2'])} {r['estrela_param']['psnr_A']:.1f} | "
              f"{f3(r['Y_m4']['rmse_C2'])} {r['Y_m4']['psnr_A']:.1f}")

    desenhar(R, imgs8)
    print(f"Figura 12 salva. Tempo total {time.time() - t_ini:.0f} s")


# ---------------------------------------------------------------- Figura 12
AZUL, LARANJA, VERDE, CINZA = "#257de0", "#f47230", "#00b894", "#555555"


def _ref(ax):
    ax.axhline(1.0, color="crimson", ls="--", lw=1, label="sem informação (= 1)")
    ax.grid(True, which="both", alpha=0.25)


def desenhar(R, imgs8):
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "lines.linewidth": 2})
    fig = plt.figure(figsize=(14, 13.5), constrained_layout=True)
    gs = fig.add_gridspec(4, 3, height_ratios=[1, 1, 1, 0.9])
    rot_e, rot_y = "Estrela + calibração paramétrica", "Y dinâmico (m = 4), resposta exata"

    # E1
    ax = fig.add_subplot(gs[0, 0])
    s = np.array(R["E1_ruido"]["sigma"])
    ax.loglog(s, [r["rmse_C2"] for r in R["E1_ruido"]["estrela_param"]], "o-", color=AZUL, ms=7, label=rot_e)
    ax.loglog(s, [r["rmse_C2"] for r in R["E1_ruido"]["estrela_exata"]], "s:", color=VERDE, ms=7,
              label="Estrela, resposta exata")
    ax.loglog(s, [r["rmse_C2"] for r in R["E1_ruido"]["Y_m4"]], "^-", color=LARANJA, ms=7, label=rot_y)
    ax.axvline(SIGMA_RUIDO, color=CINZA, lw=1, ls=":")
    ax.set(xlabel="σ do ruído (canal e pulso de teste)", ylabel="C2: RMSE oculto / trivial",
           title="E1 · Ruído: C2 em função de σ")
    _ref(ax)
    ax.legend(fontsize=7.5, loc="lower right")

    # E2
    ax = fig.add_subplot(gs[0, 1])
    B = np.array(R["E2_apagao"]["B"])
    ax.semilogy(B, [r["rmse_C2"] for r in R["E2_apagao"]["estrela_param"]], "o-", color=AZUL, ms=7, label=rot_e)
    ax.semilogy(B, [r["rmse_C2"] for r in R["E2_apagao"]["Y_m4"]], "^-", color=LARANJA, ms=7, label=rot_y)
    ax.axvline(6.5, color=AZUL, lw=1, ls="--")
    ax.axvline(2.5, color=LARANJA, lw=1, ls="--")
    tr = ax.get_xaxis_transform()
    ax.text(6.6, 0.03, "B = 2N_v = 6\n(estrela)", color=CINZA, fontsize=7.5, transform=tr)
    ax.text(2.6, 0.03, "B = 2\n(Y)", color=CINZA, fontsize=7.5, transform=tr)
    for x, r in zip(B, R["E2_apagao"]["estrela_param"]):
        ax.annotate(f"{r['dir']}/{x}", (x, r["rmse_C2"]), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=7, color="#222222")
    ax.set(xlabel="Pixels consecutivos perdidos B", ylabel="C2: RMSE oculto / trivial",
           title="E2 · Apagão mais longo (rótulos: direções observáveis da estrela)")
    _ref(ax)
    ax.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(0.0, 0.6))

    # E3
    ax = fig.add_subplot(gs[0, 2])
    dt = np.array(R["E3_dt"]["dt"])
    ax.semilogy(dt, [r["rmse_C2"] for r in R["E3_dt"]["estrela_param"]], "o-", color=AZUL, ms=5, label=rot_e)
    ax.semilogy(dt, [r["rmse_C2"] for r in R["E3_dt"]["Y_m4"]], "^-", color=LARANJA, ms=5, label=rot_y)
    ax.axvline(DT_SEP, color=CINZA, lw=1, ls=":")
    ax.text(DT_SEP, 0.03, " Δt de projeto", color=CINZA, fontsize=7.5, transform=ax.get_xaxis_transform())
    ax.set(xlabel="Δt de operação (s)", ylabel="C2: RMSE oculto / trivial",
           title="E3 · Taxa de símbolos diferente da de projeto")
    _ref(ax)
    ax.set_ylim(0.03, 5)
    ax.legend(fontsize=7.5, loc="upper right")

    # E4
    ax = fig.add_subplot(gs[1, 0])
    sj = np.array(R["E4_jitter"]["sigma_j"]) * 1000
    xj = np.where(sj == 0, 0.5, sj)
    ax.loglog(xj, [r["rmse_C2"] for r in R["E4_jitter"]["estrela_param"]], "o-", color=AZUL, ms=7, label=rot_e)
    ax.loglog(xj, [r["rmse_C2"] for r in R["E4_jitter"]["Y_m4"]], "^-", color=LARANJA, ms=7, label=rot_y)
    ax.set_xticks(xj, ["0"] + [f"{v:g}" for v in sj[1:]])
    ax.set(xlabel="Jitter σ_j dos instantes de emissão (ms)", ylabel="C2: RMSE oculto / trivial",
           title="E4 · Jitter do transmissor (receptor supõe k·Δt)")
    _ref(ax)
    ax.legend(fontsize=7.5, loc="center left")

    # E5
    ax = fig.add_subplot(gs[1, 1])
    dl = np.array(R["E5_largura"]["delta"]) * 100
    ax.semilogy(dl, [r["rmse_C2"] for r in R["E5_largura"]["estrela_param"]], "o-", color=AZUL, ms=7,
                label="C2 (estrela, modelo com σ_t do pulso de teste)")
    ax.set(xlabel="Largura do pulso de dados − largura do pulso de teste (%)", ylabel="C2: RMSE oculto / trivial",
           title="E5 · Forma do pulso diferente da calibração")
    _ref(ax)
    ax.legend(fontsize=7.5, loc="upper center")

    # E6
    ax = fig.add_subplot(gs[1, 2])
    d = np.array(R["E6_deriva"]["delta"]) * 100
    for tipo, cor, mk in (("modo comum (k)", AZUL, "o"), ("aleatória (m,k,ℓ)", LARANJA, "^")):
        lin = R["E6_deriva"]["por_tipo"][tipo]
        q = np.array([v["rmse_C2"] for v in lin["sem_recal"]])
        ax.loglog(d, q[:, 1], mk + "-", color=cor, ms=7, label=f"Deriva {tipo.replace('ℓ', 'l')}, sem recalibrar")
        ax.fill_between(d, q[:, 0], q[:, 2], color=cor, alpha=0.15)
        qr = np.array([v["rmse_C2"] for v in lin["recal"]])
        ax.loglog(d, qr[:, 1], mk + ":", color=cor, ms=6, mfc="white", label=f"Deriva {tipo.replace('ℓ', 'l')}, recalibrado")
    ax.set_xticks(d, [f"{v:g}" for v in d])
    ax.set(xlabel="Deriva dos parâmetros após calibrar (%)", ylabel="C2: RMSE oculto / trivial",
           title="E6 · Deriva entre calibração e transmissão (EDP, 8 disp.)")
    _ref(ax)
    ax.set_ylim(0.04, 30)
    ax.legend(fontsize=7, loc="upper left")

    # E7
    ax = fig.add_subplot(gs[2, 0])
    e7 = R["E7_calib20"]
    u = np.array([r["unico"]["rmse_C2"] for r in e7])
    m = np.array([r["multi"]["rmse_C2"] for r in e7])
    ex = np.array([r["exato"]["rmse_C2"] for r in e7])
    ordem = np.argsort(u)
    x = np.arange(len(e7))
    ax.semilogy(x, u[ordem], "o", color=LARANJA, ms=8, label="Ajuste único")
    ax.semilogy(x, m[ordem], "s", color=AZUL, ms=8, label="Multi-início até o piso de ruído")
    ax.semilogy(x, ex[ordem], "_", color="#222222", ms=12, mew=2, label="Resposta exata (limite)")
    ax.set_xticks(x, [str(i) for i in ordem], fontsize=7)
    ax.set(xlabel="Dispositivo (ordenado pelo ajuste único)", ylabel="C2: RMSE oculto / trivial",
           title="E7 · Calibração com 20% de erro de fabricação (EDP, 16 disp.)")
    _ref(ax)
    ax.legend(fontsize=7.5, loc="upper left")

    # E7b custo/piso como diagnóstico
    ax = fig.add_subplot(gs[2, 1])
    cu = np.array([r["unico"]["custo/piso"] for r in e7])
    cm = np.array([r["multi"]["custo/piso"] for r in e7])
    ax.loglog(cu, u, "o", color=LARANJA, ms=8, label="Ajuste único")
    ax.loglog(cm, m, "s", color=AZUL, ms=8, label="Multi-início")
    ax.axvline(LIMIAR_CUSTO, color=CINZA, lw=1, ls="--")
    ax.text(LIMIAR_CUSTO * 1.01, 0.03, f"critério de parada\n1 + 4√(2/N) = {LIMIAR_CUSTO:.2f}",
            color=CINZA, fontsize=7.5, transform=ax.get_xaxis_transform())
    ax.set(xlabel="Resíduo do ajuste / piso de ruído (N·σ²/2)", ylabel="C2: RMSE oculto / trivial",
           title="E7 · O resíduo denuncia o ajuste ruim")
    _ref(ax)
    ax.legend(fontsize=7.5, loc="lower right")

    # E8
    ax = fig.add_subplot(gs[2, 2])
    nomes = list(R["E8_imagens"])
    y = np.arange(len(nomes))
    ve = [R["E8_imagens"][n]["estrela_param"]["rmse_C2"] for n in nomes]
    vy = [R["E8_imagens"][n]["Y_m4"]["rmse_C2"] for n in nomes]
    ax.barh(y - 0.2, vy, height=0.38, color=LARANJA, label=rot_y)
    ax.barh(y + 0.2, ve, height=0.38, color=AZUL, label=rot_e)
    for yi, v in zip(y, ve):
        ax.text(v + 0.01, yi + 0.2, f"{v:.2f}", va="center", fontsize=7.5)
    for yi, v in zip(y, vy):
        ax.text(v + 0.01, yi - 0.2, f"{v:.2f}", va="center", fontsize=7.5)
    ax.axvline(1.0, color="crimson", ls="--", lw=1)
    ax.set_yticks(y, nomes)
    ax.invert_yaxis()
    ax.set(xlabel="C2: RMSE oculto / trivial", title="E8 · Conteúdo da imagem", xlim=(0, 1.15))
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.grid(True, axis="x", alpha=0.25)

    # imagens de E8
    sub = gs[3, :].subgridspec(2, 6, height_ratios=[1, 1])
    blocos = blocos_c2(5)
    for j, nome in enumerate(nomes):
        for i, (im, tit) in enumerate(((imgs8[nome][0], nome), (imgs8[nome][1].reshape(16, 16), "estrela, C2"))):
            ax = fig.add_subplot(sub[i, j])
            ax.imshow(np.clip(im, 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            for b in blocos:
                r_, c0 = divmod(b[0], 16)
                ax.add_patch(plt.Rectangle((c0 - 0.5, r_ - 0.5), len(b), 1, fill=False, edgecolor="red", lw=0.9))
            ax.set_title(tit, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("Estresse da proposta (estrela com hastes ressonantes + calibração paramétrica de D(s)) — "
                 "cenário C2, B = 5, Δt = 0,8 s", fontweight="bold")
    fig.savefig(FIG_DIR / "12_estresse_modelo.png", dpi=160)
    plt.close(fig)


def refazer_e7() -> None:
    """Refaz só E7 (e E8, para as imagens da figura) sobre o JSON existente."""
    t_ini = time.time()
    R = json.loads((RES_DIR / "metricas_estresse_modelo.json").read_text(encoding="utf-8"))
    ms0, ks0 = projetar_estrela(ELL_NOM)
    ells0 = np.full(3, ELL_NOM)
    p_nom = (ms0, ks0, ells0)
    bl5 = blocos_c2(5)
    tol = json.loads((RES_DIR / "metricas_tolerancia_fabricacao.json").read_text(encoding="utf-8"))
    dev20 = tol["dispositivos"]["0.2"]
    n_proc = max(1, (os.cpu_count() or 2) - 1)
    tarefas = [("Y", None, None, None), ("E", ms0, ks0, ells0)]
    tarefas += [("E", np.array(d["m"]), np.array(d["k"]), np.array(d["ell"])) for d in dev20]
    with ProcessPoolExecutor(max_workers=n_proc) as ex:
        hs = list(ex.map(tarefa_edp, tarefas))
    h_y, h_e, h_20 = hs[0], hs[1], hs[2:]
    ruido = lambda h, s, seed: h + np.random.default_rng(seed).normal(0.0, s, h.shape)
    jobs = [(ruido(h_e, SIGMA_RUIDO, 1), *p_nom, SIGMA_RUIDO, 0, 0)]
    jobs += [(ruido(h, SIGMA_RUIDO, 90 + i), *p_nom, SIGMA_RUIDO, 0, 0) for i, h in enumerate(h_20)]
    jobs += [(ruido(h, SIGMA_RUIDO, 90 + i), *p_nom, SIGMA_RUIDO, MAX_INICIOS, i) for i, h in enumerate(h_20)]
    with ProcessPoolExecutor(max_workers=n_proc) as ex:
        cals = list(ex.map(tarefa_calib, jobs))
    h_par = cals[0][0]
    cu, cm = cals[1:1 + len(h_20)], cals[1 + len(h_20):]
    e7 = []
    for i, h in enumerate(h_20):
        e7.append({"unico": {**avaliar(h, cu[i][0], a := gerar_digito_5_16x16().ravel(), bl5)[0], "custo/piso": cu[i][1]},
                   "multi": {**avaliar(h, cm[i][0], a, bl5)[0], "custo/piso": cm[i][1], "inicios": cm[i][2],
                             "tempo_s": cm[i][3]},
                   "exato": avaliar(h, h, a, bl5)[0]})
        print(f"  {i:2d} único {e7[-1]['unico']['rmse_C2']:.3f} ({cu[i][1]:.2f}) | multi {e7[-1]['multi']['rmse_C2']:.3f} "
              f"({cm[i][1]:.2f}, {cm[i][2]} inícios) | exato {e7[-1]['exato']['rmse_C2']:.3f}", flush=True)
    for k in ("unico", "multi", "exato"):
        print(f"  mediana {k}: C2 {np.median([r[k]['rmse_C2'] for r in e7]):.3f}, "
              f"pior {np.max([r[k]['rmse_C2'] for r in e7]):.3f}, A {np.median([r[k]['psnr_A'] for r in e7]):.1f}")
    R["E7_calib20"] = e7
    R["E7_limiar_custo"] = LIMIAR_CUSTO
    imgs8 = {}
    for nome, im in imagens_teste().items():
        imgs8[nome] = (im, avaliar(h_e, h_par, im.ravel(), bl5)[1])
    with open(RES_DIR / "metricas_estresse_modelo.json", "w", encoding="utf-8") as f:
        json.dump(R, f, indent=2, ensure_ascii=False)
    desenhar(R, imgs8)
    print(f"Figura 12 salva. {time.time() - t_ini:.0f} s")


def refazer_figura() -> None:
    """Redesenha a Figura 12 a partir do JSON (recalcula só as reconstruções de E8, para as imagens)."""
    R = json.loads((RES_DIR / "metricas_estresse_modelo.json").read_text(encoding="utf-8"))
    ms0, ks0 = projetar_estrela(ELL_NOM)
    ells0 = np.full(3, ELL_NOM)
    h_e = tarefa_edp(("E", ms0, ks0, ells0))
    h_med = h_e + np.random.default_rng(1).normal(0.0, SIGMA_RUIDO, h_e.shape)
    h_par = calibrar(h_med, ms0, ks0, ells0, SIGMA_RUIDO)[0]
    imgs8 = {n: (im, avaliar(h_e, h_par, im.ravel(), blocos_c2(5))[1]) for n, im in imagens_teste().items()}
    desenhar(R, imgs8)
    print("Figura 12 redesenhada.")


if __name__ == "__main__":
    import sys
    if "--so-e7" in sys.argv:
        refazer_e7()
    elif "--so-figura" in sys.argv:
        refazer_figura()
    else:
        main()
