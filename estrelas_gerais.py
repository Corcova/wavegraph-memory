"""Etapa 3 (E2/MC-05): dimensionamento de estrelas para (N_v, B) = (2,3), (3,5) e (4,7).

Para cada configuração aplica as regras do artigo com Δt = 0,80 s e ℓ = 0,4 m:
  (R1) N_v = ceil(B/2); (R2)/(eq. optphase) θ_v = (2v-1)π/(2N_v), representante θ_v + π;
  (R3) α* = 1/(2 T_B), T_B = (B-1)Δt + 0,45 s; e resolve D(λ_v) = 0 para (m_v, k_v).
Depois simula a EDP, mede os polos (matrix pencil de ordem 2N_v) e avalia blocos B = 1..9
com 30 realizações do ruído e observabilidade efetiva.

Saída: resultados/metricas_estrela_<N_v>_<B>.json (uso: python estrelas_gerais.py 2,3 4,7)
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.optimize import least_squares

from exemplo_transmissao_imagem import gerar_digito_5_16x16
from recalculo_etapa2 import RES, avaliar_cenario, blocos_c2
from validacao_topologia_estrela import (
    DT_SEP, SIGMA_RUIDO, d_rede, grafo_estrela, matrix_pencil, resposta_edp,
)

ELL = 0.4
SIGMA_T = 0.15
CONFIGS = [(2, 3), (3, 5), (4, 7)]


def alvo(n_v, b, dt=DT_SEP):
    theta = (2 * np.arange(1, n_v + 1) - 1) * np.pi / (2 * n_v) + np.pi
    omega = theta / dt
    t_b = (b - 1) * dt + 0.45
    alpha = 1 / (2 * t_b)
    return -alpha + 1j * omega, alpha, omega, t_b


def projetar(lam, ell):
    n = len(lam)
    ells = [ell] * n

    def res(p):
        d = np.array([d_rede(l, p[:n], p[n:], ells) for l in lam])
        return np.concatenate([d.real, d.imag])

    x0 = np.concatenate([np.full(n, 2.0), 2.0 * lam.imag**2])
    sol = least_squares(res, x0, bounds=(1e-3, np.inf), xtol=1e-14, ftol=1e-14, max_nfev=20000)
    return sol.x[:n], sol.x[n:], float(sol.cost), float(np.max(np.abs(sol.fun)))


def main():
    a = gerar_digito_5_16x16().ravel()
    R = {"ell": ELL, "dt": DT_SEP, "configs": {}}
    cfgs = [tuple(map(int, x.split(','))) for x in sys.argv[1:]] or CONFIGS
    for n_v, b_proj in cfgs:
        lam, alpha, omega, t_b = alvo(n_v, b_proj)
        ms, ks, cost, resid = projetar(lam, ELL)
        viavel = cost < 1e-10
        c = {"N_v": n_v, "B_projeto": b_proj, "T_B": t_b, "alpha_alvo": alpha, "omega_alvo": omega.tolist(),
             "sigma_t_omega_max": float(SIGMA_T * omega.max()), "m_v": ms.tolist(), "k_v": ks.tolist(),
             "custo": cost, "residuo_max": resid, "viavel": viavel}
        print(f"(N_v={n_v}, B={b_proj}) alpha {alpha:.3f} omega {np.round(omega, 2)} | m {np.round(ms, 2)} "
              f"k {np.round(ks, 1)} | custo {cost:.1e} viável {viavel}", flush=True)
        if viavel:
            t_h, h = resposta_edp(grafo_estrela(ms, ks, ELL))
            sel = (t_h > 4.5) & (t_h < 30.0)
            p = matrix_pencil(h[sel][::5], 5 * (t_h[1] - t_h[0]), 2 * n_v)
            # associa cada polo-alvo ao polo medido mais próximo
            med = [p[np.argmin(np.abs(p - l))] for l in lam] if len(p) else []
            c["polos_medidos"] = [[float(z.real), float(z.imag)] for z in med]
            c["erro_fase_graus"] = [float(np.degrees(abs(z.imag - l.imag) * DT_SEP)) for z, l in zip(med, lam)]
            c["erro_alpha_rel"] = [float(abs(-z.real - alpha) / alpha) for z in med]
            rA = avaliar_cenario(t_h, h, a, [], DT_SEP, SIGMA_RUIDO)
            c["psnr_A"] = rA["psnr_global_db"]
            lin = []
            for b in range(1, 10):
                r = avaliar_cenario(t_h, h, a, blocos_c2(b), DT_SEP, SIGMA_RUIDO)
                lin.append({"B": b, "eps_K": r["eps_K"], "n_obs_efetivo": r["n_obs_efetivo"],
                            "snr_min_efetivo": min(r["snr_efetivo"]), "n_obs_uniao": r["n_obs_uniao"],
                            "n_uniao": r["n_uniao"]})
            c["crescimento"] = lin
            print(f"   polos {np.round(med, 3)} | dθ {np.round(c['erro_fase_graus'], 1)} | PSNR A "
                  f"{rA['psnr_global_db']['mediana']:.1f}", flush=True)
            print("   eps:", " ".join(f"{x['eps_K']['mediana']:.3f}" for x in lin), flush=True)
            print("   Nobs:", " ".join(str(x["n_obs_efetivo"]) for x in lin),
                  "| smin:", " ".join(f"{x['snr_min_efetivo']:.1f}" for x in lin), flush=True)
        R["configs"][f"{n_v}_{b_proj}"] = c
        (RES / f"metricas_estrela_{n_v}_{b_proj}.json").write_text(json.dumps(c, indent=1), encoding="utf-8")

    print("ok")


if __name__ == "__main__":
    main()
