"""Deriva pós-calibração (E6) refeita com o protocolo final do artigo.

Mesmos dispositivos de estresse_modelo.py (semente 77, 8 dispositivos com 5 % de erro de
fabricação), mesmas derivas e mesmas calibrações, mas a reconstrução usa as 30 sementes
pareadas (1000–1029) e o Tikhonov por mínimos quadrados aumentado de recalculo_etapa2.py.
Para cada dispositivo toma-se a mediana sobre as 30 realizações; entre dispositivos
reportam-se p10/mediana/p90. Também se reporta a mediana agregada de todas as
realizações e a referência sem deriva (dispositivo nominal e dispositivos-base calibrados).

Saída: resultados/metricas_deriva_30.json
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from estresse_modelo import (
    DERIVAS, N_DERIVA, RES_DIR, blocos_c2, matriz, tarefa_calib, tarefa_edp,
)
from exemplo_transmissao_imagem import blocos_para_mascara_temporal, gerar_digito_5_16x16
from recalculo_etapa2 import SEEDS, tik_aumentado
from tolerancia_fabricacao import ELL_NOM
from validacao_topologia_estrela import DT_SEP, SIGMA_RUIDO, projetar_estrela


def eps_c2(h_v, h_m, a, blocos, sigma=SIGMA_RUIDO):
    """ε_K em C2 para as 30 sementes pareadas (verdade h_v, modelo h_m)."""
    t_g, phi_v = matriz(h_v, a.size, DT_SEP)
    _, phi_m = matriz(h_m, a.size, DT_SEP)
    obs, _ = blocos_para_mascara_temporal(t_g, blocos, DT_SEP)
    Y = (phi_v @ a)[:, None] + np.stack(
        [np.random.default_rng(s).normal(0.0, sigma, len(t_g)) for s in SEEDS], axis=1)
    A = tik_aumentado(phi_m[obs], Y[obs], sigma**2)
    oc = np.array([i for b in blocos for i in b])
    return np.sqrt(np.mean((A[oc] - a[oc, None]) ** 2, axis=0)) / np.sqrt(np.mean(a[oc] ** 2))


def resumo(lista):
    """lista: um vetor de 30 ε por dispositivo."""
    por_disp = [float(np.median(v)) for v in lista]
    tudo = np.concatenate(lista)
    return {"p10_50_90_dispositivos": [float(np.percentile(por_disp, q)) for q in (10, 50, 90)],
            "mediana_agregada": float(np.median(tudo)),
            "q1_q3_agregado": [float(np.percentile(tudo, 25)), float(np.percentile(tudo, 75))],
            "por_dispositivo": por_disp}


def main() -> None:
    t0 = time.time()
    a = gerar_digito_5_16x16().ravel()
    ms0, ks0 = projetar_estrela(ELL_NOM)
    ells0 = np.full(3, ELL_NOM)
    p_nom = (ms0, ks0, ells0)
    bl5 = blocos_c2(5)
    n_proc = max(1, (os.cpu_count() or 2) - 1)

    # dispositivos idênticos aos de estresse_modelo.py
    rng = np.random.default_rng(77)
    base = [(ms0 * f[:3], ks0 * f[3:6], ells0 * f[6:]) for f in 1 + 0.05 * rng.standard_normal((N_DERIVA, 9))]
    derivados = []
    for i, (m_, k_, l_) in enumerate(base):
        for d in DERIVAS:
            derivados.append((i, "modo comum (k)", d, m_, k_ * (1 + d), l_))
            g = 1 + d * rng.standard_normal(9)
            derivados.append((i, "aleatória (m,k,ℓ)", d, m_ * g[:3], k_ * g[3:6], l_ * g[6:]))

    tarefas = [("E", ms0, ks0, ells0)] + [("E", *b) for b in base] + [("E", d[3], d[4], d[5]) for d in derivados]
    print(f"[deriva30] {len(tarefas)} simulações de EDP em {n_proc} processos...", flush=True)
    with ProcessPoolExecutor(max_workers=n_proc) as ex:
        hs = list(ex.map(tarefa_edp, tarefas))
    h_e, h_base, h_der = hs[0], hs[1:1 + N_DERIVA], hs[1 + N_DERIVA:]
    print(f"  EDP pronta em {time.time() - t0:.0f} s", flush=True)

    ruido = lambda h, s, seed: h + np.random.default_rng(seed).normal(0.0, s, h.shape)
    jobs = [(ruido(h_e, SIGMA_RUIDO, 1), *p_nom, SIGMA_RUIDO, 0, 0)]
    jobs += [(ruido(h, SIGMA_RUIDO, 20 + i), *p_nom, SIGMA_RUIDO, 0, 0) for i, h in enumerate(h_base)]
    jobs += [(ruido(h, SIGMA_RUIDO, 40 + i), *p_nom, SIGMA_RUIDO, 0, 0) for i, h in enumerate(h_der)]
    print(f"[deriva30] {len(jobs)} calibrações...", flush=True)
    with ProcessPoolExecutor(max_workers=n_proc) as ex:
        cals = list(ex.map(tarefa_calib, jobs))
    print(f"  calibrações prontas em {time.time() - t0:.0f} s", flush=True)
    cal_e, cal_base, cal_der = cals[0], cals[1:1 + N_DERIVA], cals[1 + N_DERIVA:]

    R = {"protocolo": {"sementes": [int(SEEDS[0]), int(SEEDS[-1])], "n_real": len(SEEDS),
                       "solver": "lstsq aumentado", "n_dispositivos": N_DERIVA,
                       "erro_fabricacao_base": 0.05, "sigma": SIGMA_RUIDO},
         "delta": DERIVAS}
    R["sem_deriva"] = {
        "nominal_calibrado": resumo([eps_c2(h_e, cal_e[0], a, bl5)]),
        "base_calibrados": resumo([eps_c2(h, c[0], a, bl5) for h, c in zip(h_base, cal_base)]),
    }
    R["por_tipo"] = {}
    for tipo in ("modo comum (k)", "aleatória (m,k,ℓ)"):
        lin = {"sem_recal": [], "recal": []}
        for d in DERIVAS:
            sr, rc = [], []
            for j, dv in enumerate(derivados):
                if dv[1] != tipo or dv[2] != d:
                    continue
                sr.append(eps_c2(h_der[j], cal_base[dv[0]][0], a, bl5))
                rc.append(eps_c2(h_der[j], cal_der[j][0], a, bl5))
            lin["sem_recal"].append(resumo(sr))
            lin["recal"].append(resumo(rc))
        R["por_tipo"][tipo] = lin
    R["tempo_s"] = time.time() - t0
    (RES_DIR / "metricas_deriva_30.json").write_text(json.dumps(R, indent=2, ensure_ascii=False), encoding="utf-8")

    print("sem deriva: nominal", round(R["sem_deriva"]["nominal_calibrado"]["mediana_agregada"], 4),
          "| base p10/50/90", [round(x, 4) for x in R["sem_deriva"]["base_calibrados"]["p10_50_90_dispositivos"]])
    for tipo, lin in R["por_tipo"].items():
        for i, d in enumerate(DERIVAS):
            print(f"{tipo:20s} δ={d:<6} sem recal {[round(x, 3) for x in lin['sem_recal'][i]['p10_50_90_dispositivos']]}"
                  f" agreg {lin['sem_recal'][i]['mediana_agregada']:.3f} | recal "
                  f"{[round(x, 3) for x in lin['recal'][i]['p10_50_90_dispositivos']]}", flush=True)
    print(f"tempo total {R['tempo_s']:.0f} s")


if __name__ == "__main__":
    main()
