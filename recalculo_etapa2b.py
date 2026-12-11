"""Etapa 2 (complemento): varredura de ℓ com 30 realizações e direções efetivas
no crescimento do bloco (B = 1..9) para Y dinâmica e estrela dimensionada.

Saída: resultados/metricas_etapa2b.json
"""
from __future__ import annotations

import json

import numpy as np

from exemplo_transmissao_imagem import (
    blocos_ocultos_cenario, blocos_para_mascara_temporal, construir_matriz_imagem, gerar_digito_5_16x16,
)
from recalculo_etapa2 import RES, avaliar_cenario, blocos_c2, sv_efetivos
from validacao_topologia_estrela import (
    DT_SEP, LIMIAR_SNR, SIGMA_RUIDO, grafo_estrela, grafo_y, projetar_estrela, resposta_edp,
)


def direcoes_efetivas(t_h, h, n, blocos):
    t_g, phi = construir_matriz_imagem(t_h, h, n, DT_SEP)
    phi = np.nan_to_num(phi)
    obs, _ = blocos_para_mascara_temporal(t_g, blocos, DT_SEP)
    K = blocos[len(blocos) // 2]
    s = sv_efetivos(phi[obs], K, n) / SIGMA_RUIDO
    return s


def main():
    a = gerar_digito_5_16x16().ravel()
    R = {"varredura_ell": {"ell": [], "psnr_A": [], "eps_C2": [], "snr_min_efetivo_C2": []},
         "crescimento": {}}
    c2 = blocos_ocultos_cenario("C2_apagao_5px_longo")
    for ell in (0.2, 0.3, 0.4, 0.5, 0.6, 0.8):
        try:
            ms, ks = projetar_estrela(ell)
        except RuntimeError:
            continue
        t_h, h = resposta_edp(grafo_estrela(ms, ks, ell))
        rA = avaliar_cenario(t_h, h, a, [], DT_SEP, SIGMA_RUIDO)
        rC = avaliar_cenario(t_h, h, a, c2, DT_SEP, SIGMA_RUIDO)
        v = R["varredura_ell"]
        v["ell"].append(ell)
        v["psnr_A"].append(rA["psnr_global_db"])
        v["eps_C2"].append(rC["eps_K"])
        v["snr_min_efetivo_C2"].append(min(rC["snr_efetivo"]))
        print(f"ell={ell}: PSNR {rA['psnr_global_db']['mediana']:.1f} eps {rC['eps_K']['mediana']:.3f} "
              f"smin {min(rC['snr_efetivo']):.1f}", flush=True)

    ms, ks = projetar_estrela(0.4)
    for k, g in (("Y_m4", grafo_y(4.0, 144.0)), ("estrela_dimensionada", grafo_estrela(ms, ks, 0.4))):
        t_h, h = resposta_edp(g)
        lin = []
        for b in range(1, 10):
            s = direcoes_efetivas(t_h, h, a.size, blocos_c2(b))
            lin.append({"B": b, "n_obs_efetivo": int(np.sum(s >= LIMIAR_SNR)), "snr_efetivo": s.tolist()})
        R["crescimento"][k] = lin
        print(k, [(x["n_obs_efetivo"], round(min(x["snr_efetivo"]), 1)) for x in lin], flush=True)

    (RES / "metricas_etapa2b.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
    print("ok")


if __name__ == "__main__":
    main()
