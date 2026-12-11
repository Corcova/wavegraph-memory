"""Etapa 3: modelo reduzido com observabilidade efetiva e 30 realizações do ruído.

Recalcula as quatro configurações da Fig. 4(a) e as varreduras de m_v e Δt da Fig. 4(b)
com o operador efetivo (complemento ortogonal das demais colunas) e o solver aumentado.

Saída: resultados/metricas_reduzido_efetivo.json
"""
from __future__ import annotations

import json

import numpy as np

from exemplo_transmissao_imagem import (
    blocos_ocultos_cenario, blocos_para_mascara_temporal, construir_matriz_imagem, gerar_digito_5_16x16,
)
from recalculo_etapa2 import RES, avaliar_cenario, sv_efetivos
from simulacao_c2_multivertice import (
    SIGMA_RUIDO, T_ARR_0, Z, parametros_modais, resposta_banco, sigma_min_vandermonde, vertice_por_omega_d,
)

C2 = blocos_ocultos_cenario("C2_apagao_5px_longo")


def avaliar(verts, dt, a):
    taus = [parametros_modais(*v)["tau"] for v in verts]
    t_h, h = resposta_banco(verts, t_max=max(11.0, T_ARR_0 + 8.0 * max(taus)))
    r = avaliar_cenario(t_h, h, a, C2, dt, SIGMA_RUIDO)
    t_g, phi = construir_matriz_imagem(t_h, h, a.size, dt)
    phi = np.nan_to_num(phi)
    obs, _ = blocos_para_mascara_temporal(t_g, C2, dt)
    bruto = np.linalg.svd(phi[obs][:, C2[2]], compute_uv=False) / SIGMA_RUIDO
    return {"eps_K": r["eps_K"], "snr_efetivo": r["snr_efetivo"], "snr_bruto": bruto.tolist(),
            "n_obs_efetivo": r["n_obs_efetivo"]}


def main():
    a = gerar_digito_5_16x16().ravel()
    dt, B = 0.80, 5
    m_ot = 3.0 * Z * ((B - 1) * dt + 0.45)
    w_proj = [(2 * np.pi - 5 * np.pi / 6) / dt, (2 * np.pi - np.pi / 2) / dt, (2 * np.pi - np.pi / 6) / dt]
    w_ing = [(5 * np.pi / 6) / dt, (2 * np.pi - 5 * np.pi / 6) / dt, (2 * np.pi - np.pi / 2) / dt]
    configs = {
        "ref": [(4.0, 0.0, 144.0)],
        "ingenua": [vertice_por_omega_d(w, 4.0) for w in w_ing],
        "projetada": [vertice_por_omega_d(w, 4.0) for w in w_proj],
        "projetada_m": [vertice_por_omega_d(w, m_ot) for w in w_proj],
    }
    R = {"m_otimo": m_ot, "configuracoes": {}}
    for k, v in configs.items():
        R["configuracoes"][k] = avaliar(v, dt, a)
        x = R["configuracoes"][k]
        print(k, "efetivo", np.round(x["snr_efetivo"], 2), "bruto", np.round(x["snr_bruto"], 2),
              "eps", round(x["eps_K"]["mediana"], 3), flush=True)

    m_grid = np.array([1.5, 2, 3, 4, 6, 8, 11, 15, 20, 26, 34, 45, 60])
    vm = {"m": m_grid.tolist(), "snr_min": [], "eps": [], "prev": []}
    for m in m_grid:
        verts = [vertice_por_omega_d(w, m) for w in w_proj]
        r = avaliar(verts, dt, a)
        al = parametros_modais(*verts[0])["alpha"]
        vm["snr_min"].append(min(r["snr_efetivo"]))
        vm["eps"].append(r["eps_K"]["mediana"])
        vm["prev"].append(sigma_min_vandermonde(verts, dt, B) / np.sqrt(2 * al))
    R["varredura_m"] = vm
    dt_grid = np.round(np.arange(0.50, 1.31, 0.04), 2)
    vd = {"dt": dt_grid.tolist(), "snr_min": [], "prev": []}
    verts = [vertice_por_omega_d(w, m_ot) for w in w_proj]
    for d in dt_grid:
        r = avaliar(verts, float(d), a)
        vd["snr_min"].append(min(r["snr_efetivo"]))
        vd["prev"].append(sigma_min_vandermonde(verts, float(d), B))
    R["varredura_dt"] = vd
    R["correlacao_log"] = {
        "m": float(np.corrcoef(np.log(vm["prev"]), np.log(vm["snr_min"]))[0, 1]),
        "dt": float(np.corrcoef(np.log(vd["prev"]), np.log(vd["snr_min"]))[0, 1]),
    }
    i = int(np.argmax(vm["snr_min"]))
    print("varredura m:", np.round(vm["snr_min"], 2), "max em m =", m_grid[i], "| m* =", round(m_ot, 1))
    print("correlações", R["correlacao_log"])
    (RES / "metricas_reduzido_efetivo.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
    print("ok")


if __name__ == "__main__":
    main()
