"""Etapa 3 (E4/MC-06): tolerância de fabricação com 50 dispositivos por nível.

Unidade amostral: o dispositivo. Cada dispositivo tem erros multiplicativos gaussianos
independentes nas 9 grandezas (m_v, k_v, ℓ_v) e uma realização própria do ruído.
Solver: Tikhonov por mínimos quadrados no sistema aumentado. Observabilidade: operador efetivo.

Saída: resultados/metricas_fabricacao_50.json
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from exemplo_transmissao_imagem import blocos_ocultos_cenario, blocos_para_mascara_temporal, gerar_digito_5_16x16
from recalculo_etapa2 import RES, sv_efetivos, tik_aumentado
from tolerancia_fabricacao import calibrar_parametrico, matriz, resposta
from validacao_topologia_estrela import (
    ALPHA_ALVO, DT_SEP, LIMIAR_SNR, OMEGA_ALVO, SIGMA_RUIDO, polos_edp, projetar_estrela,
)

ELL = 0.4
EPS = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20]
N_DISP = 50
GAMMAS = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]
MODOS = ("nominal", "calibrado", "parametrico", "exato")


def erro(phi_v, phi_m, t_g, a, blocos, seed):
    obs, _ = blocos_para_mascara_temporal(t_g, blocos, DT_SEP)
    y = phi_v @ a + np.random.default_rng(seed).normal(0.0, SIGMA_RUIDO, len(t_g))
    a_hat = tik_aumentado(phi_m[obs], y[obs][:, None], SIGMA_RUIDO**2)[:, 0]
    if not blocos:
        return float(20 * np.log10(1 / np.sqrt(np.mean((a_hat - a) ** 2))))
    oc = [i for b in blocos for i in b]
    return float(np.linalg.norm(a_hat[oc] - a[oc]) / np.linalg.norm(a[oc]))


def dispositivo(args):
    ms, ks, ells, gammas, seed, h_nom, p_nom = args
    a = gerar_digito_5_16x16().ravel()
    t_h, h = resposta(ms, ks, ells, gammas)
    rng = np.random.default_rng(10_000 + seed)
    h_cal = h + rng.normal(0.0, SIGMA_RUIDO, h.shape)
    h_par = calibrar_parametrico(h_cal, *p_nom)
    t_g, phi_v = matriz(t_h, h, a.size)
    modelos = {"exato": phi_v, "calibrado": matriz(t_h, h_cal, a.size)[1],
               "nominal": matriz(t_h, h_nom, a.size)[1], "parametrico": matriz(t_h, h_par, a.size)[1]}
    c2 = blocos_ocultos_cenario("C2_apagao_5px_longo")
    r = {"erro_h_parametrico": float(np.linalg.norm(h_par - h) / np.linalg.norm(h))}
    for modo, phi_m in modelos.items():
        r[modo] = {"psnr_A": erro(phi_v, phi_m, t_g, a, [], seed), "eps_C2": erro(phi_v, phi_m, t_g, a, c2, seed)}
    obs, _ = blocos_para_mascara_temporal(t_g, c2, DT_SEP)
    s = sv_efetivos(phi_v[obs], c2[len(c2) // 2], a.size) / SIGMA_RUIDO
    r["snr_min_efetivo"] = float(s.min())
    r["n_obs_efetivo"] = int(np.sum(s >= LIMIAR_SNR))
    p = polos_edp(t_h, h)
    r["dtheta_max_graus"] = (float(np.degrees(np.max(np.abs(p.imag - OMEGA_ALVO)) * DT_SEP))
                             if len(p) == 3 else None)
    return r


def q(v):
    v = np.asarray([x for x in v if x is not None], float)
    return {f"p{k}": float(np.percentile(v, k)) for k in (10, 25, 50, 75, 90)}


def main():
    ms0, ks0 = projetar_estrela(ELL)
    e0 = np.full(3, ELL)
    _, h_nom = resposta(ms0, ks0, e0)
    rng = np.random.default_rng(2026)
    tarefas, rot = [], []
    for eps in EPS:
        for _ in range(N_DISP):
            f = 1.0 + eps * rng.standard_normal(9)
            tarefas.append((ms0 * f[:3], ks0 * f[3:6], e0 * f[6:], (0.0,) * 3, len(tarefas), h_nom, (ms0, ks0, e0)))
            rot.append(("eps", eps))
    for g in GAMMAS:
        tarefas.append((ms0, ks0, e0, (g,) * 3, len(tarefas), h_nom, (ms0, ks0, e0)))
        rot.append(("gamma", g))
    n = max(1, (os.cpu_count() or 2) - 1)
    print(f"{len(tarefas)} dispositivos em {n} processos", flush=True)
    with ProcessPoolExecutor(max_workers=n) as ex:
        out = list(ex.map(dispositivo, tarefas, chunksize=2))

    R = {"n_dispositivos": N_DISP, "eps": EPS, "por_nivel": {}, "gamma": {}, "dispositivos": {}}
    for (tipo, val), r in zip(rot, out):
        if tipo == "gamma":
            R["gamma"][str(val)] = r
        else:
            R["dispositivos"].setdefault(str(val), []).append(r)
    for eps in EPS:
        L = R["dispositivos"][str(eps)]
        R["por_nivel"][str(eps)] = {
            **{m: {"eps_C2": q([r[m]["eps_C2"] for r in L]), "psnr_A": q([r[m]["psnr_A"] for r in L])} for m in MODOS},
            "snr_min_efetivo": q([r["snr_min_efetivo"] for r in L]),
            "frac_5de5": float(np.mean([r["n_obs_efetivo"] == 5 for r in L])),
            "dtheta": q([r["dtheta_max_graus"] for r in L]),
            "erro_h_parametrico": q([r["erro_h_parametrico"] for r in L]),
            "falhas_param_eps_gt_0p2": int(sum(r["parametrico"]["eps_C2"] > 0.2 for r in L)),
        }
        P = R["por_nivel"][str(eps)]
        print(f"eps={eps}: dθ {P['dtheta']['p50']:.1f} | 5/5 {P['frac_5de5']:.2f} | smin p10 "
              f"{P['snr_min_efetivo']['p10']:.1f} | " + " ".join(
                  f"{m} {P[m]['eps_C2']['p50']:.3f}[{P[m]['eps_C2']['p25']:.3f},{P[m]['eps_C2']['p75']:.3f}]"
                  for m in MODOS) + f" | falhas {P['falhas_param_eps_gt_0p2']}", flush=True)
    for g in GAMMAS:
        r = R["gamma"][str(g)]
        print(f"gamma={g}: smin {r['snr_min_efetivo']:.1f} | " +
              " ".join(f"{m} {r[m]['eps_C2']:.3f}" for m in MODOS), flush=True)
    (RES / "metricas_fabricacao_50.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
    print("ok")


if __name__ == "__main__":
    main()
