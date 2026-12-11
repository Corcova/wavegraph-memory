"""Etapa 3 (E4/m06): convergência da EDP para a Y dinâmica e a estrela dimensionada.

Refinamento acoplado Δx = 0,04; 0,02; 0,01 m com Courant 0,5 e c = 2 m/s
(Δt = 10; 5; 2,5 ms). A leitura do sensor é sempre reamostrada a cada 0,02 s.
Referência: a malha mais fina (Δx = 0,01 m). Também varia Δt isoladamente (Courant 0,25)
na malha Δx = 0,02 m.

Saída: resultados/metricas_convergencia_edp.json
"""
from __future__ import annotations

import json

import numpy as np

from exemplo_transmissao_imagem import blocos_ocultos_cenario, gerar_digito_5_16x16
from grafo_geral import simular
from recalculo_etapa2 import RES, avaliar_cenario
from validacao_topologia_estrela import (
    DT_SEP, SIGMA_RUIDO, T_MAX, grafo_estrela, grafo_y, matrix_pencil, projetar_estrela,
)

MALHAS = [(0.04, 0.5), (0.02, 0.5), (0.01, 0.5), (0.02, 0.25)]


def resposta(g, dx, cfl):
    r = simular(g, T_MAX, {"aresta": "in", "xc": 3.0, "sigma_x": 0.3}, ("out", 2.0), dx=dx, cfl=cfl)
    passo = int(round(0.02 / r["dt"]))
    return r["tempo"][::passo], r["sinal"][::passo]


def main():
    a = gerar_digito_5_16x16().ravel()
    c2 = blocos_ocultos_cenario("C2_apagao_5px_longo")
    ms, ks = projetar_estrela(0.4)
    redes = {"Y_m4": (grafo_y(4.0, 144.0), 2), "estrela_dimensionada": (grafo_estrela(ms, ks, 0.4), 6)}
    R = {}
    for nome, (g, ordem) in redes.items():
        hs, R[nome] = {}, {}
        for dx, cfl in MALHAS:
            t, h = resposta(g, dx, cfl)
            hs[(dx, cfl)] = (t, h)
        t_ref, h_ref = hs[(0.01, 0.5)]
        for (dx, cfl), (t, h) in hs.items():
            n = min(len(h), len(h_ref))
            sel = (t > 4.5) & (t < 30.0)
            p = matrix_pencil(h[sel][::5], 5 * (t[1] - t[0]), ordem)
            rA = avaliar_cenario(t, h, a, [], DT_SEP, SIGMA_RUIDO)
            rC = avaliar_cenario(t, h, a, c2, DT_SEP, SIGMA_RUIDO)
            chave = f"dx={dx},cfl={cfl}"
            R[nome][chave] = {
                "dt_ms": 1000 * cfl * dx / 2.0,
                "erro_rel_h": float(np.linalg.norm(h[:n] - h_ref[:n]) / np.linalg.norm(h_ref[:n])),
                "erro_rel_h_cauda": float(np.linalg.norm((h[:n] - h_ref[:n])[t[:n] > 4.5])
                                          / np.linalg.norm(h_ref[:n][t[:n] > 4.5])),
                "polos": [[float(z.real), float(z.imag)] for z in p],
                "psnr_A": rA["psnr_global_db"]["mediana"],
                "eps_C2": rC["eps_K"]["mediana"],
                "snr_min_efetivo_C2": float(min(rC["snr_efetivo"])),
                "n_obs_efetivo_C2": rC["n_obs_efetivo"],
            }
            x = R[nome][chave]
            print(f"{nome:22s} {chave:16s} dt {x['dt_ms']:.2f} ms | erro h {x['erro_rel_h']:.2e} "
                  f"(cauda {x['erro_rel_h_cauda']:.2e}) | polos {np.round(p, 4)} | PSNR {x['psnr_A']:.2f} "
                  f"| eps {x['eps_C2']:.4f} | smin {x['snr_min_efetivo_C2']:.2f}", flush=True)
    (RES / "metricas_convergencia_edp.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
    print("ok")


if __name__ == "__main__":
    main()
