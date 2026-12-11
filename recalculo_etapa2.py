"""Etapa 2 da revisão: observabilidade efetiva, solver por mínimos quadrados aumentado,
30 realizações de ruído e ablação estrela ingênua vs estrela dimensionada.

Saída: resultados/metricas_etapa2.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from exemplo_transmissao_imagem import (
    blocos_ocultos_cenario,
    blocos_para_mascara_temporal,
    construir_matriz_imagem,
    gerar_digito_5_16x16,
)
from validacao_topologia_estrela import (
    CENARIOS, DT_SEP, LIMIAR_SNR, SIGMA_RUIDO,
    grafo_estrela, grafo_y, projetar_estrela, projetar_ingenuo, resposta_edp,
)
from wavegraph_sim import resolver_tikhonov

RES = Path(__file__).resolve().parent / "resultados"
N_REAL = 30
SEEDS = np.arange(1000, 1000 + N_REAL)   # sementes pareadas entre redes
ELL = 0.4


def tik_aumentado(P, Y, lam):
    """Tikhonov via mínimos quadrados no sistema aumentado [P; sqrt(lam) I] a = [Y; 0]."""
    n = P.shape[1]
    A = np.vstack([P, np.sqrt(lam) * np.eye(n)])
    B = np.vstack([Y, np.zeros((n, Y.shape[1]))])
    return np.linalg.lstsq(A, B, rcond=None)[0]


def sv_efetivos(P, cols, n_tot):
    """Valores singulares de P[:,cols] projetado no complemento ortogonal das demais colunas."""
    A = P[:, cols]
    resto = np.setdiff1d(np.arange(n_tot), cols)
    U, s, _ = np.linalg.svd(P[:, resto], full_matrices=False)
    U = U[:, s > s[0] * 1e-12]
    return np.linalg.svd(A - U @ (U.T @ A), compute_uv=False)


def estat(v):
    v = np.asarray(v, float)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return {"mediana": float(med), "q1": float(q1), "q3": float(q3)}


def avaliar_cenario(t_h, h, a, blocos, dt, sigma, comparar_ne=False):
    t_g, phi = construir_matriz_imagem(t_h, h, a.size, dt)
    phi = np.nan_to_num(phi)
    obs, _ = blocos_para_mascara_temporal(t_g, blocos, dt)
    P = phi[obs]
    Yl = (phi @ a)[:, None] + np.stack(
        [np.random.default_rng(s).normal(0, sigma, len(t_g)) for s in SEEDS], axis=1)
    Y = Yl[obs]
    Ahat = tik_aumentado(P, Y, sigma**2)
    out = {}
    if comparar_ne:
        a_ne = np.stack([resolver_tikhonov(P, Y[:, j], sigma**2) for j in range(N_REAL)], 1)
        out["dif_rel_max_ne_vs_lstsq"] = float(
            np.max(np.linalg.norm(a_ne - Ahat, axis=0) / np.linalg.norm(Ahat, axis=0)))
    psnr = 20 * np.log10(1 / np.sqrt(np.mean((Ahat - a[:, None]) ** 2, axis=0)))
    out["psnr_global_db"] = estat(psnr)
    if blocos:
        oc = np.array([i for b in blocos for i in b])
        eps = np.sqrt(np.mean((Ahat[oc] - a[oc, None]) ** 2, axis=0)) / np.sqrt(np.mean(a[oc] ** 2))
        out["eps_K"] = estat(eps)
        K = blocos[len(blocos) // 2]
        bruto = np.linalg.svd(P[:, K], compute_uv=False) / sigma
        efet = sv_efetivos(P, K, a.size) / sigma
        uniao = sv_efetivos(P, oc, a.size) / sigma
        out.update({
            "snr_bruto": bruto.tolist(), "n_obs_bruto": int(np.sum(bruto >= LIMIAR_SNR)),
            "snr_efetivo": efet.tolist(), "n_obs_efetivo": int(np.sum(efet >= LIMIAR_SNR)),
            "snr_uniao_min": float(uniao.min()), "n_obs_uniao": int(np.sum(uniao >= LIMIAR_SNR)),
            "n_uniao": int(oc.size),
        })
    return out


def blocos_c2(b, n_col=16):
    c0 = 7 - (b - 1) // 2
    return [[lin * n_col + c0 + j for j in range(b)] for lin in (3, 6, 9, 12)]


def main():
    a = gerar_digito_5_16x16().ravel()
    ms_p, ks_p = projetar_estrela(ELL)
    ms_i, ks_i = projetar_ingenuo()
    redes = {
        "Y_passivo": grafo_y(0.0, 0.0),
        "Y_m4": grafo_y(4.0, 144.0),
        "estrela_ingenua": grafo_estrela(ms_i, ks_i, ELL),
        "estrela_dimensionada": grafo_estrela(ms_p, ks_p, ELL),
    }
    resp = {k: resposta_edp(g) for k, g in redes.items()}
    R = {"n_realizacoes": N_REAL, "sigma": SIGMA_RUIDO, "limiar": LIMIAR_SNR,
         "solver": "lstsq no sistema aumentado", "cenarios": {}, "ablacao": {}}

    for cen, dt, rot in CENARIOS:
        blocos = blocos_ocultos_cenario(cen)
        R["cenarios"][rot] = {}
        for k, (t_h, h) in resp.items():
            r = avaliar_cenario(t_h, h, a, blocos, dt, SIGMA_RUIDO, comparar_ne=True)
            R["cenarios"][rot][k] = r
            txt = f"PSNR {r['psnr_global_db']['mediana']:.1f}"
            if blocos:
                txt = (f"eps {r['eps_K']['mediana']:.3f} [{r['eps_K']['q1']:.3f},{r['eps_K']['q3']:.3f}] "
                       f"Nobs bruto/efet {r['n_obs_bruto']}/{r['n_obs_efetivo']} "
                       f"uniao {r['n_obs_uniao']}/{r['n_uniao']} min {r['snr_uniao_min']:.2f}")
            print(f"[{rot}] {k:22s} {txt} | ne-lstsq {r['dif_rel_max_ne_vs_lstsq']:.1e}", flush=True)

    for sigma in (0.001, 0.01, 0.1):
        R["ablacao"][str(sigma)] = {}
        for k in ("estrela_ingenua", "estrela_dimensionada"):
            t_h, h = resp[k]
            lin = []
            for b in range(1, 10):
                r = avaliar_cenario(t_h, h, a, blocos_c2(b), DT_SEP, sigma)
                lin.append({"B": b, "eps_K": r["eps_K"], "n_obs_efetivo": r["n_obs_efetivo"],
                            "snr_uniao_min": r["snr_uniao_min"], "n_obs_uniao": r["n_obs_uniao"]})
            R["ablacao"][str(sigma)][k] = lin
            print(f"[abl sigma={sigma}] {k:22s} eps:",
                  " ".join(f"{x['eps_K']['mediana']:.3f}" for x in lin),
                  "| Nobs:", " ".join(str(x["n_obs_efetivo"]) for x in lin), flush=True)

    (RES / "metricas_etapa2.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
    print("ok")


if __name__ == "__main__":
    main()
