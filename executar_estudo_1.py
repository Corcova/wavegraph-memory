"""Script principal reproduzível do Estudo 1 do WaveGraph-Memory (Semanas 1 a 8)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wavegraph_sim import (
    ParametrosCorda,
    ParametrosVertice,
    avaliar_monte_carlo,
    construir_matriz_resposta,
    normalizar_energia_inicial,
    numero_condicionamento,
    pulso_gabor,
    resolver_tikhonov,
    simular_corda_1d_com_energia,
    simular_grafo_y,
    solucao_analitica_vertice_dinamico,
)

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figuras"
RES_DIR = BASE_DIR / "resultados"


def configurar_estilo() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.titlesize": 12,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def etapa_semana_1() -> dict:
    """Semana 1: equação da onda 1D, atraso entre sensores e conservação de energia."""
    print("[Semana 1] Simulando corda 1D com energia...")
    res_400 = simular_corda_1d_com_energia(intervalos=400)
    res_800 = simular_corda_1d_com_energia(intervalos=800)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)

    # Painel 1: perfis espaciais
    ax = axes[0]
    for t_inst, perfil in res_800["perfis"].items():
        ax.plot(res_800["x"], perfil, label=f"t = {t_inst:.2f} s")
    for pos in res_800["sensores"]:
        ax.axvline(pos, color="0.45", ls="--", lw=1.0)
    ax.set(
        xlabel="Posição x (m)",
        ylabel="Deslocamento u (mm)",
        title="Propagação do pulso na corda (N = 800)",
    )
    ax.legend(loc="upper right")

    # Painel 2: sensores
    ax = axes[1]
    for col, pos in enumerate(res_800["sensores"]):
        ax.plot(res_800["tempo"], res_800["registros"][:, col], label=f"Sensor em x = {pos:g} m")
    ax.annotate(
        f"Δt = {res_800['atraso_medido']:.3f} s\n(Δx/c = {res_800['atraso_teorico']:.3f} s)",
        xy=(0.5 * (res_800["t_chegada"][0] + res_800["t_chegada"][1]), 0.72),
        ha="center",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7"),
    )
    ax.set(
        xlabel="Tempo t (s)",
        ylabel="Deslocamento u (mm)",
        title="Sinal nos dois sensores (c = 2.0 m/s)",
    )
    ax.legend(loc="upper right")

    # Painel 3: balanço de energia
    ax = axes[2]
    te = res_800["tempo_energia"]
    ax.plot(te, res_800["energia_cinetica"], label="Cinética", ls="--")
    ax.plot(te, res_800["energia_potencial"], label="Potencial", ls=":")
    ax.plot(te, res_800["energia_total"], label="Total", lw=2.0, color="black")
    ax.set(
        xlabel="Tempo t (s)",
        ylabel="Energia discreta (u.a.)",
        title=f"Conservação (drift rel. = {res_800['drift_energia_rel']:.2e})",
    )
    ax.legend(loc="center right")

    fig.suptitle("Semana 1 — Onda 1D em corda, atraso Δx/c e balanço energético", fontweight="bold")
    fig.savefig(FIG_DIR / "01_semana1_corda_energia.png", dpi=180)
    plt.close(fig)

    return {
        "N400": {
            "dx": res_400["dx"],
            "dt": res_400["dt"],
            "atraso_medido": res_400["atraso_medido"],
            "atraso_teorico": res_400["atraso_teorico"],
            "erro_max": res_400["erro_max"],
            "drift_energia_rel": res_400["drift_energia_rel"],
        },
        "N800": {
            "dx": res_800["dx"],
            "dt": res_800["dt"],
            "atraso_medido": res_800["atraso_medido"],
            "atraso_teorico": res_800["atraso_teorico"],
            "erro_max": res_800["erro_max"],
            "drift_energia_rel": res_800["drift_energia_rel"],
        },
    }


def etapa_semanas_2_e_3() -> dict:
    """Semanas 2 e 3 (Marco 1): validação da junção em Y passiva e refinamento de malha."""
    print("[Semanas 2-3] Validando junção em Y passiva (Marco 1)...")
    params_c = ParametrosCorda(rho=1.0, tensao=4.0)
    params_v = ParametrosVertice(m=0.0, gamma=0.0, k=0.0)
    malhas = [200, 400, 800, 1600]
    pulsos = [{"xc": 4.0, "sigma_x": 0.25, "amplitude": 1.0, "tipo": "gaussiano"}]
    sensores = {0: [2.0], 1: [2.0, 7.0], 2: [2.0]}

    tabela = []
    res_ref = None
    for n_int in malhas:
        res = simular_grafo_y(
            comprimento=10.0,
            intervalos=n_int,
            t_max=10.0,
            cfl=0.5,
            params_corda=params_c,
            params_vertice=params_v,
            pulsos=pulsos,
            sensores=sensores,
            rastrear_energia=True,
        )
        t = res["tempo"]
        u0_s = res["registros"][0][:, 0]
        u1_s = res["registros"][1][:, 0]
        u2_s = res["registros"][2][:, 0]

        mask_inc = (t >= 0.2) & (t <= 1.8)
        mask_scat = (t >= 2.2) & (t <= 5.5)

        amp_inc = float(np.max(u0_s[mask_inc]))
        r_med = float(np.min(u0_s[mask_scat]) / amp_inc)
        t1_med = float(np.max(u1_s[mask_scat]) / amp_inc)
        t2_med = float(np.max(u2_s[mask_scat]) / amp_inc)

        err_r = abs(r_med - (-1.0 / 3.0))
        err_t1 = abs(t1_med - (2.0 / 3.0))
        err_t2 = abs(t2_med - (2.0 / 3.0))

        tabela.append(
            {
                "N": n_int,
                "dx": res["dx"],
                "dt": res["dt"],
                "amp_inc": amp_inc,
                "R": r_med,
                "T1": t1_med,
                "T2": t2_med,
                "erro_R": err_r,
                "erro_T1": err_t1,
                "erro_T2": err_t2,
                "drift_energia_rel": res["drift_energia_rel"],
            }
        )
        if n_int == 1600:
            res_ref = res

    # Ordem empírica de convergência
    for i in range(1, len(tabela)):
        e_prev = tabela[i - 1]["erro_R"]
        e_curr = tabela[i]["erro_R"]
        tabela[i]["ordem_R"] = float(np.log2(e_prev / e_curr)) if e_curr > 0 else np.nan
        et_prev = tabela[i - 1]["erro_T1"]
        et_curr = tabela[i]["erro_T1"]
        tabela[i]["ordem_T1"] = float(np.log2(et_prev / et_curr)) if et_curr > 0 else np.nan
    tabela[0]["ordem_R"] = None
    tabela[0]["ordem_T1"] = None

    # Salvar referência do Marco 1
    assert res_ref is not None
    np.savez_compressed(
        RES_DIR / "referencia_juncao_Y_passiva.npz",
        tempo=res_ref["tempo"],
        qv=res_ref["qv"],
        u0_2m=res_ref["registros"][0][:, 0],
        u1_2m=res_ref["registros"][1][:, 0],
        u1_7m=res_ref["registros"][1][:, 1],
        u2_2m=res_ref["registros"][2][:, 0],
        tempo_energia=res_ref["tempo_energia"],
        e_ramos=res_ref["e_ramos"],
        e_total=res_ref["e_total"],
    )

    # Salvar CSV do refinamento
    with open(RES_DIR / "validacao_juncao_Y_passiva.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(tabela[0].keys()))
        writer.writeheader()
        writer.writerows(tabela)

    # Figura 2
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)

    # Painel 1: sinais nos sensores em x=2m (e chegada de eco em x1=7m)
    ax = axes[0]
    t = res_ref["tempo"]
    ax.plot(t, res_ref["registros"][0][:, 0], label="Ramo 0 (x=2 m): inc. e ref.", lw=1.6)
    ax.plot(t, res_ref["registros"][1][:, 0], label="Ramo 1 (x=2 m): transm.", lw=1.6)
    ax.plot(t, res_ref["registros"][2][:, 0], label="Ramo 2 (x=2 m): transm.", ls="--", lw=1.4)
    ax.plot(t, res_ref["registros"][1][:, 1], label="Ramo 1 (x=7 m): pulso + eco", lw=1.3, alpha=0.85)
    ax.axhline(-1.0 / 3.0, color="C0", ls=":", lw=1.0)
    ax.axhline(2.0 / 3.0, color="C1", ls=":", lw=1.0)
    ax.axvspan(6.0, 10.0, color="0.88", alpha=0.5, label="Janela de ecos externos")
    ax.set(
        xlabel="Tempo t (s)",
        ylabel="Deslocamento u",
        title="Espalhamento na junção em Y (N = 1600)",
    )
    ax.legend(loc="upper right", fontsize=7.5)

    # Painel 2: convergência com refinamento de malha
    ax = axes[1]
    dxs = np.array([row["dx"] for row in tabela])
    errs_r = np.array([row["erro_R"] for row in tabela])
    errs_t = np.array([row["erro_T1"] for row in tabela])
    from matplotlib.ticker import NullFormatter
    ax.loglog(dxs, errs_r, "o-", label="|R - (-1/3)|")
    ax.loglog(dxs, errs_t, "s-", label="|T1 - 2/3|")
    ref_line = errs_t[-1] * (dxs / dxs[-1]) ** 2
    ax.loglog(dxs, ref_line, "k--", lw=1.1, label="Inclinação O(Δx²)")
    ax.set_xticks(dxs)
    ax.set_xticklabels([f"{v:g}" for v in dxs])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.invert_xaxis()
    ax.set(
        xlabel="Passo espacial Δx (m)",
        ylabel="Erro absoluto no coeficiente",
        title="Convergência de 2ª ordem no vértice",
    )
    ax.legend(loc="lower left")

    # Painel 3: partição energética nos ramos
    ax = axes[2]
    te = res_ref["tempo_energia"]
    e0_ini = res_ref["e_total"][0]
    ax.plot(te, res_ref["e_ramos"][:, 0] / e0_ini, label="Ramo 0 (entrada/refletida)")
    ax.plot(te, res_ref["e_ramos"][:, 1] / e0_ini, label="Ramo 1 (transmitida)")
    ax.plot(te, res_ref["e_ramos"][:, 2] / e0_ini, ls="--", label="Ramo 2 (transmitida)")
    ax.plot(te, res_ref["e_total"] / e0_ini, color="black", lw=1.6, label="Total / E(0)")
    ax.axhline(1.0 / 9.0, color="C0", ls=":", lw=0.9, label="Teórico ref. (1/9)")
    ax.axhline(4.0 / 9.0, color="C1", ls=":", lw=0.9, label="Teórico trans. (4/9)")
    ax.set(
        xlabel="Tempo t (s)",
        ylabel="Energia normalizada E / E(0)",
        title=f"Balanço energético (drift = {res_ref['drift_energia_rel']:.2e})",
        ylim=(-0.03, 1.07),
    )
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.72), fontsize=7.5)

    fig.suptitle("Marco 1 (Semanas 2–3) — Validação da junção em Y passiva", fontweight="bold")
    fig.savefig(FIG_DIR / "02_semana3_validacao_Y_passiva.png", dpi=180)
    plt.close(fig)

    return {"refinamento": tabela}


def etapa_semana_4() -> dict:
    """Semana 4: vértice massa-mola-amortecedor, validação contra EDO e partição energética."""
    print("[Semana 4] Simulando vértice dinâmico e comparando com EDO analítica...")
    params_c = ParametrosCorda(rho=1.0, tensao=4.0)
    gammas = [0.0, 2.0, 6.0, 18.0, 48.0]
    m_v, k_v = 4.0, 144.0
    xc, sigma_x = 3.0, 0.30

    resultados_gamma = {}
    resumo = []

    res_passivo = simular_grafo_y(
        comprimento=20.0,
        intervalos=1000,
        t_max=11.0,
        cfl=0.5,
        params_corda=params_c,
        params_vertice=ParametrosVertice(0.0, 0.0, 0.0),
        pulsos=[{"xc": xc, "sigma_x": sigma_x, "amplitude": 1.0, "tipo": "gaussiano"}],
        sensores={1: [2.0]},
        rastrear_energia=True,
    )

    for g in gammas:
        pv = ParametrosVertice(m=m_v, gamma=g, k=k_v)
        res = simular_grafo_y(
            comprimento=20.0,
            intervalos=1000,
            t_max=11.0,
            cfl=0.5,
            params_corda=params_c,
            params_vertice=pv,
            pulsos=[{"xc": xc, "sigma_x": sigma_x, "amplitude": 1.0, "tipo": "gaussiano"}],
            sensores={1: [2.0]},
            rastrear_energia=True,
        )
        q_edo, _ = solucao_analitica_vertice_dinamico(
            res["tempo"], xc=xc, sigma_x=sigma_x, amplitude=1.0, params_corda=params_c, params_vertice=pv
        )
        err_edo = float(np.max(np.abs(res["qv"] - q_edo)))
        e0 = float(res["e_total"][0])
        frac_diss = float(res["e_diss"][-1] / e0)
        frac_saidas = float((res["e_ramos"][-1, 1] + res["e_ramos"][-1, 2]) / e0)
        frac_ramo0 = float(res["e_ramos"][-1, 0] / e0)
        frac_vert = float(res["e_vertice"][-1] / e0)

        # Energia do sinal no sensor após passagem direta (t >= 3.05 s)
        t = res["tempo"]
        mask_cauda = t >= 3.05
        energia_cauda = float(np.trapezoid(res["registros"][1][mask_cauda, 0] ** 2, t[mask_cauda]))

        resumo.append(
            {
                "gamma": g,
                "zeta_total": (g + 3.0 * params_c.impedancia) / (2.0 * np.sqrt(m_v * k_v)),
                "tau_decaimento_s": pv.taxa_decaimento(3.0 * params_c.impedancia) ** -1,
                "erro_max_edp_vs_edo": err_edo,
                "drift_energia_rel": res["drift_energia_rel"],
                "frac_ramo0_final": frac_ramo0,
                "frac_saidas_final": frac_saidas,
                "frac_vertice_final": frac_vert,
                "frac_diss_final": frac_diss,
                "energia_cauda_sensor": energia_cauda,
            }
        )
        resultados_gamma[g] = (res, q_edo)

    # Figura 3 (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), constrained_layout=True)

    # (0,0): q_v(t) EDP vs EDO
    ax = axes[0, 0]
    for g in [0.0, 2.0, 6.0, 18.0]:
        res, q_edo = resultados_gamma[g]
        line, = ax.plot(res["tempo"], res["qv"], lw=1.6, label=f"EDP γ={g:g}")
        ax.plot(res["tempo"], q_edo, ls=":", lw=1.4, color=line.get_color(), alpha=0.9)
    ax.plot([], [], "k:", label="EDO analítica (sobreposta)")
    ax.set(xlim=(0.8, 7.5), xlabel="Tempo t (s)", ylabel="Deslocamento q_v(t)", title="Deslocamento do vértice: EDP vs EDO")
    ax.legend(loc="upper right", ncol=2, fontsize=8)

    # (0,1): sinal no sensor x=2m
    ax = axes[0, 1]
    ax.plot(res_passivo["tempo"], res_passivo["registros"][1][:, 0], "k--", lw=1.4, label="Passivo")
    for g in [0.0, 2.0, 6.0, 18.0, 48.0]:
        res, _ = resultados_gamma[g]
        ax.plot(res["tempo"], res["registros"][1][:, 0], lw=1.3, label=f"γ={g:g}")
    ax.set(xlim=(1.8, 8.0), xlabel="Tempo t (s)", ylabel="u₁(x_s, t)", title="Sinal no sensor (x_s = 2 m) variando γ")
    ax.legend(loc="upper right", ncol=2, fontsize=8)

    # (1,0): balanço energético temporal para gamma = 2.0
    ax = axes[1, 0]
    res_g2, _ = resultados_gamma[2.0]
    te = res_g2["tempo_energia"]
    e0 = res_g2["e_total"][0]
    ax.plot(te, res_g2["e_ramos"][:, 0] / e0, label="Ramo 0 (entrada/refletida)")
    ax.plot(te, (res_g2["e_ramos"][:, 1] + res_g2["e_ramos"][:, 2]) / e0, label="Ramos 1+2 (devolvida às saídas)")
    ax.plot(te, res_g2["e_vertice"] / e0, label="Armazenada no vértice E_v(t)")
    ax.plot(te, res_g2["e_diss"] / e0, label="Dissipada no amortecedor E_diss(t)")
    ax.plot(te, res_g2["e_total"] / e0, "k-", lw=1.5, label="Total / E(0)")
    ax.set(xlim=(0.0, 7.5), xlabel="Tempo t (s)", ylabel="Fração de E(0)", title="Partição energética (m=4, k=144, γ=2)")
    ax.legend(loc="center right", fontsize=8)

    # (1,1): partição final em função de gamma
    ax = axes[1, 1]
    gs = [r["gamma"] for r in resumo]
    x_pos = np.arange(len(gs))
    saidas = [r["frac_saidas_final"] for r in resumo]
    r0 = [r["frac_ramo0_final"] for r in resumo]
    diss = [r["frac_diss_final"] for r in resumo]
    width = 0.26
    ax.bar(x_pos - width, saidas, width, label="Devolvida aos ramos 1+2")
    ax.bar(x_pos, r0, width, label="Refletida no ramo 0")
    ax.bar(x_pos + width, diss, width, label="Dissipada no amortecedor")
    ax.set_xticks(x_pos, [f"{g:g}" for g in gs])
    ax.set(xlabel="Amortecimento γ (N·s/m)", ylabel="Fração da energia inicial E(0)", title="Destino da energia em t = 11 s", ylim=(0.0, 1.12))
    ax.legend(loc="upper left", ncol=2, fontsize=7.8)

    fig.suptitle("Semana 4 — Vértice dinâmico massa–mola–amortecedor: validação e energia", fontweight="bold")
    fig.savefig(FIG_DIR / "03_semana4_vertice_dinamico.png", dpi=180)
    plt.close(fig)

    return {"resumo_gamma": resumo}


def etapa_semanas_5_e_6(respostas_unitarias: dict[str, dict]) -> dict:
    """Semanas 5 e 6: linearidade, reconstrução de 1 pulso e experimento decisivo de 2 pulsos."""
    print("[Semanas 5-6] Executando reconstrução de 1 e 2 pulsos (experimento decisivo)...")
    params_c = ParametrosCorda(rho=1.0, tensao=4.0)
    t_arr_1 = 2.50  # xc=3.0 / c=2.0 + xs=2.0 / c=2.0
    t_end = 10.50
    sigma_noise = 0.01
    n_mc = 200
    a_true_2 = np.array([1.0, 0.65])

    # 1) Validar superposição linear diretamente na EDP (dinâmico gamma=2, dt=0.80 s)
    delta_t_val = 0.80
    xc_2 = 3.0 + params_c.c * delta_t_val
    res_edp_2p = simular_grafo_y(
        comprimento=20.0,
        intervalos=1000,
        t_max=11.0,
        cfl=0.5,
        params_corda=params_c,
        params_vertice=ParametrosVertice(m=4.0, gamma=2.0, k=144.0),
        pulsos=[
            {"xc": 3.0, "sigma_x": 0.30, "amplitude": float(a_true_2[0]), "tipo": "gaussiano"},
            {"xc": xc_2, "sigma_x": 0.30, "amplitude": float(a_true_2[1]), "tipo": "gaussiano"},
        ],
        sensores={1: [2.0]},
        rastrear_energia=False,
    )
    tempo = respostas_unitarias["din_g2"]["tempo"]
    h_g2 = respostas_unitarias["din_g2"]["h"]
    _, phi_val = construir_matriz_resposta(tempo, h_g2, [0.0, delta_t_val], 0.0, 11.0)
    y_superp = phi_val @ a_true_2
    erro_superposicao = float(np.max(np.abs(res_edp_2p["registros"][1][:, 0] - y_superp)))

    # 2) Reconstrução de 1 pulso vs atraso (OLS vs Tikhonov)
    atrasos_1p = np.round(np.linspace(-1.0, 3.0, 41), 4)
    rng = np.random.default_rng(42)
    stats_1p = {chave: {"ols": [], "tik": []} for chave in ["passivo", "din_g0", "din_g2"]}
    for chave in ["passivo", "din_g0", "din_g2"]:
        h = respostas_unitarias[chave]["h"]
        for d in atrasos_1p:
            _, phi = construir_matriz_resposta(tempo, h, [0.0], t_arr_1 + d, t_end)
            stats_1p[chave]["ols"].append(
                avaliar_monte_carlo(phi, np.array([1.0]), sigma_noise, 0.0, n_mc=n_mc, rng=rng)["mediana"]
            )
            stats_1p[chave]["tik"].append(
                avaliar_monte_carlo(phi, np.array([1.0]), sigma_noise, sigma_noise**2, n_mc=n_mc, rng=rng)["mediana"]
            )

    # 3) Experimento decisivo de 2 pulsos: erro e condicionamento vs separação Delta t
    separacoes = np.round(np.arange(0.25, 2.55, 0.05), 4)
    regimes = {
        "completo": lambda dt_sep: t_arr_1 - 1.0,
        "tardio_intermediario": lambda dt_sep: t_arr_1 + 0.55,
        "tardio_profundo": lambda dt_sep: t_arr_1 + dt_sep + 0.50,
    }
    stats_2p: dict[str, dict[str, dict[str, list[float]]]] = {
        reg: {ch: {"mediana": [], "p25": [], "p75": [], "cond": []} for ch in ["passivo", "din_g0", "din_g2"]}
        for reg in regimes
    }

    for reg_nome, t_obs_fn in regimes.items():
        for ch in ["passivo", "din_g0", "din_g2"]:
            h = respostas_unitarias[ch]["h"]
            for dt_sep in separacoes:
                t_obs = t_obs_fn(float(dt_sep))
                _, phi = construir_matriz_resposta(tempo, h, [0.0, float(dt_sep)], t_obs, t_end)
                mc = avaliar_monte_carlo(phi, a_true_2, sigma_noise, sigma_noise**2, n_mc=n_mc, rng=rng)
                stats_2p[reg_nome][ch]["mediana"].append(mc["mediana"])
                stats_2p[reg_nome][ch]["p25"].append(mc["p25"])
                stats_2p[reg_nome][ch]["p75"].append(mc["p75"])
                stats_2p[reg_nome][ch]["cond"].append(mc["cond"])

    # Frequência amortecida teórica para marcação das linhas pi / omega_d
    pv_ref = ParametrosVertice(m=4.0, gamma=2.0, k=144.0)
    omega_d = pv_ref.frequencia_amortecida(3.0 * params_c.impedancia)
    colinear_dts = [n * np.pi / omega_d for n in range(1, 5)]
    quadratura_dts = [(n + 0.5) * np.pi / omega_d for n in range(0, 4)]

    # Figura 4 (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.4), constrained_layout=True)

    # (0,0): 1 pulso vs atraso
    ax = axes[0, 0]
    estilos = {"passivo": ("k", "Passivo"), "din_g0": ("C0", "Dinâmico γ=0"), "din_g2": ("C1", "Dinâmico γ=2")}
    for ch, (cor, nome) in estilos.items():
        ax.semilogy(atrasos_1p, stats_1p[ch]["tik"], color=cor, lw=1.8, label=f"{nome} (Tikhonov)")
        ax.semilogy(atrasos_1p, stats_1p[ch]["ols"], color=cor, lw=1.1, ls="--", alpha=0.65, label=f"{nome} (OLS)")
    ax.axvline(0.0, color="0.5", ls=":", lw=1.0)
    ax.set(
        xlabel="Atraso de observação δ = t_obs - t_arr,1 (s)",
        ylabel="Erro relativo mediano (1 pulso)",
        title="1 pulso: OLS vs Tikhonov (σ_ruído = 0.01)",
        ylim=(1e-3, 8.0),
    )
    ax.legend(loc="upper left", ncol=2, fontsize=7.5)

    # (0,1): 2 pulsos - tardio intermediário
    ax = axes[0, 1]
    for ch, (cor, nome) in estilos.items():
        med = stats_2p["tardio_intermediario"][ch]["mediana"]
        ax.semilogy(separacoes, med, color=cor, lw=1.8, label=nome)
    ax.semilogy(separacoes, stats_2p["completo"]["passivo"]["mediana"], "k:", lw=1.2, label="Passivo (completo)")
    ax.set(
        xlabel="Separação entre pulsos Δt (s)",
        ylabel="Erro relativo mediano ||â - a|| / ||a||",
        title="2 pulsos — Registro tardio intermediário (δ = +0.55 s)",
        ylim=(1.5e-3, 3.0),
    )
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.52), fontsize=8)

    # (1,0): 2 pulsos - tardio profundo (após ambos os pulsos)
    ax = axes[1, 0]
    for ch, (cor, nome) in estilos.items():
        med = stats_2p["tardio_profundo"][ch]["mediana"]
        ax.semilogy(separacoes, med, color=cor, lw=1.8, label=nome)
    for dt_c in colinear_dts:
        if 0.25 <= dt_c <= 2.50:
            ax.axvline(dt_c, color="crimson", ls="--", lw=0.9, alpha=0.65)
    for dt_q in quadratura_dts:
        if 0.25 <= dt_q <= 2.50:
            ax.axvline(dt_q, color="seagreen", ls=":", lw=1.0, alpha=0.75)
    ax.plot([], [], color="crimson", ls="--", lw=0.9, label="ω_d·Δt = nπ (colinearidade)")
    ax.plot([], [], color="seagreen", ls=":", lw=1.0, label="ω_d·Δt = (n+½)π (quadratura)")
    ax.set(
        xlabel="Separação entre pulsos Δt (s)",
        ylabel="Erro relativo mediano ||â - a|| / ||a||",
        title="2 pulsos — Registro tardio profundo (após ambos pulsos)",
        ylim=(5e-3, 6.0),
    )
    ax.legend(loc="upper left", ncol=2, fontsize=7.5)

    # (1,1): condicionamento kappa(Phi) no tardio profundo
    ax = axes[1, 1]
    for ch, (cor, nome) in estilos.items():
        ax.semilogy(separacoes, stats_2p["tardio_profundo"][ch]["cond"], color=cor, lw=1.8, label=nome)
    for dt_c in colinear_dts:
        if 0.25 <= dt_c <= 2.50:
            ax.axvline(dt_c, color="crimson", ls="--", lw=0.9, alpha=0.65)
    ax.set(
        xlabel="Separação entre pulsos Δt (s)",
        ylabel="Número de condicionamento κ(Φ)",
        title="Condicionamento no registro tardio profundo",
        ylim=(1.0, 2e3),
    )
    ax.legend(loc="upper right", fontsize=8)

    fig.suptitle("Semanas 5–6 — Reconstrução de 1 e 2 pulsos (experimento decisivo)", fontweight="bold")
    fig.savefig(FIG_DIR / "04_semanas5_6_reconstrucao_1e2_pulsos.png", dpi=180)
    plt.close(fig)

    return {
        "erro_superposicao_edp_vs_matriz": erro_superposicao,
        "omega_d_rad_s": omega_d,
        "colinear_dts_s": colinear_dts,
        "quadratura_dts_s": quadratura_dts,
        "atrasos_1p": atrasos_1p.tolist(),
        "stats_1p": stats_1p,
        "separacoes_2p": separacoes.tolist(),
        "stats_2p": stats_2p,
    }


def etapa_semanas_7_e_8(respostas_unitarias: dict[str, dict]) -> dict:
    """Semanas 7 e 8: teste de hipótese com Monte Carlo (atraso, ruído, frequência, janela)."""
    print("[Semanas 7-8] Executando teste de hipótese com Monte Carlo...")
    params_c = ParametrosCorda(rho=1.0, tensao=4.0)
    t_arr_1 = 2.50
    t_end = 10.50
    tempo = respostas_unitarias["din_g2"]["tempo"]
    a_true_2 = np.array([1.0, 0.65])
    n_mc = 200
    rng = np.random.default_rng(42)

    # 1) Erro vs atraso de observação para 3 níveis de ruído e 2 separações
    atrasos = np.round(np.linspace(-1.0, 2.6, 37), 3)
    niveis_ruido = [0.002, 0.01, 0.03]
    separacoes_teste = [0.80, 1.05]

    mc_atraso_ruido: dict[str, dict] = {}
    for dt_sep in separacoes_teste:
        key_sep = f"dt_{dt_sep:.2f}"
        mc_atraso_ruido[key_sep] = {}
        for sigma in niveis_ruido:
            key_sig = f"sigma_{sigma:.3f}"
            mc_atraso_ruido[key_sep][key_sig] = {
                ch: {"mediana": [], "p25": [], "p75": []} for ch in ["passivo", "din_g0", "din_g2"]
            }
            for ch in ["passivo", "din_g0", "din_g2"]:
                h = respostas_unitarias[ch]["h"]
                for d in atrasos:
                    _, phi = construir_matriz_resposta(tempo, h, [0.0, dt_sep], t_arr_1 + d, t_end)
                    mc = avaliar_monte_carlo(phi, a_true_2, sigma, sigma**2, n_mc=n_mc, rng=rng)
                    mc_atraso_ruido[key_sep][key_sig][ch]["mediana"].append(mc["mediana"])
                    mc_atraso_ruido[key_sep][key_sig][ch]["p25"].append(mc["p25"])
                    mc_atraso_ruido[key_sep][key_sig][ch]["p75"].append(mc["p75"])

    # Figura 5: Erro vs atraso de observação (2 x 3)
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.6), constrained_layout=True, sharex=True, sharey=True)
    estilos = {"passivo": ("k", "Passivo"), "din_g0": ("C0", "Dinâmico γ=0"), "din_g2": ("C1", "Dinâmico γ=2")}

    for row, dt_sep in enumerate(separacoes_teste):
        key_sep = f"dt_{dt_sep:.2f}"
        for col, sigma in enumerate(niveis_ruido):
            ax = axes[row, col]
            key_sig = f"sigma_{sigma:.3f}"
            for ch, (cor, nome) in estilos.items():
                d_ch = mc_atraso_ruido[key_sep][key_sig][ch]
                med = np.array(d_ch["mediana"])
                p25 = np.array(d_ch["p25"])
                p75 = np.array(d_ch["p75"])
                ax.semilogy(atrasos, med, color=cor, lw=1.7, label=nome)
                ax.fill_between(atrasos, p25, p75, color=cor, alpha=0.14)
            ax.axvline(0.0, color="0.45", ls=":", lw=1.0)
            ax.axvline(dt_sep, color="0.45", ls="--", lw=1.0)
            if row == 0:
                ax.set_title(f"Ruído σ = {sigma:g}")
            if col == 0:
                ax.set_ylabel(f"Δt = {dt_sep:.2f} s\nErro relativo ||â-a||/||a||")
            if row == 1:
                ax.set_xlabel("Atraso δ = t_obs - t_arr,1 (s)")
            ax.set_ylim(1e-3, 1.8)
            if row == 0 and col == 2:
                ax.legend(loc="lower right", fontsize=8)

    fig.suptitle(
        "Semanas 7–8 — Erro de reconstrução de 2 pulsos em função do atraso (mediana e P25–P75, 200 MC)",
        fontweight="bold",
    )
    fig.savefig(FIG_DIR / "05_semanas7_8_teste_hipotese_atraso_ruido.png", dpi=180)
    plt.close(fig)

    # 2) Efeito da frequência do sinal (pacotes de Gabor com mesma energia inicial E_ref)
    freqs_hz = [0.30, 0.60, 0.95, 1.40, 2.00]
    sigma_x_gabor = 0.45
    energia_ref = 1.0
    dt_sep_freq = 0.80
    sigma_f = 0.01

    freq_resultados = {
        reg: {ch: {"mediana": [], "p25": [], "p75": []} for ch in ["passivo", "din_g0", "din_g2"]}
        for reg in ["completo", "tardio"]
    }
    modelos_v = {
        "passivo": ParametrosVertice(0.0, 0.0, 0.0),
        "din_g0": ParametrosVertice(4.0, 0.0, 144.0),
        "din_g2": ParametrosVertice(4.0, 2.0, 144.0),
    }

    for fc in freqs_hz:
        def _ci_gabor(x_arr: np.ndarray, pc: ParametrosCorda, freq=fc) -> tuple[np.ndarray, np.ndarray]:
            u_raw, v_raw = pulso_gabor(x_arr, 3.0, sigma_x_gabor, freq, amplitude=1.0, c=pc.c, direcao=-1)
            u_norm, v_norm, _ = normalizar_energia_inicial(u_raw, v_raw, x_arr, pc, energia_ref)
            return u_norm, v_norm

        for ch, pv in modelos_v.items():
            res_f = simular_grafo_y(
                comprimento=20.0,
                intervalos=1000,
                t_max=11.0,
                cfl=0.5,
                params_corda=params_c,
                params_vertice=pv,
                sensores={1: [2.0]},
                condicao_inicial_fn=_ci_gabor,
                rastrear_energia=False,
            )
            h_f = res_f["registros"][1][:, 0]
            t_f = res_f["tempo"]
            for reg_nome, d_obs in [("completo", -1.0), ("tardio", 0.65)]:
                _, phi = construir_matriz_resposta(t_f, h_f, [0.0, dt_sep_freq], t_arr_1 + d_obs, t_end)
                mc = avaliar_monte_carlo(phi, a_true_2, sigma_f, sigma_f**2, n_mc=n_mc, rng=rng)
                freq_resultados[reg_nome][ch]["mediana"].append(mc["mediana"])
                freq_resultados[reg_nome][ch]["p25"].append(mc["p25"])
                freq_resultados[reg_nome][ch]["p75"].append(mc["p75"])

    # 3) Efeito da duração da janela de observação W = t_end - t_obs (a partir de delta = +0.60 s)
    janelas_w = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0]
    t_obs_w = t_arr_1 + 0.60
    janela_resultados = {ch: {"mediana": [], "p25": [], "p75": []} for ch in ["passivo", "din_g0", "din_g2"]}
    for ch in ["passivo", "din_g0", "din_g2"]:
        h = respostas_unitarias[ch]["h"]
        for w_dur in janelas_w:
            _, phi = construir_matriz_resposta(tempo, h, [0.0, 0.80], t_obs_w, t_obs_w + w_dur)
            mc = avaliar_monte_carlo(phi, a_true_2, sigma_f, sigma_f**2, n_mc=n_mc, rng=rng)
            janela_resultados[ch]["mediana"].append(mc["mediana"])
            janela_resultados[ch]["p25"].append(mc["p25"])
            janela_resultados[ch]["p75"].append(mc["p75"])

    # Figura 6 (1x2): Frequência e Janela
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4), constrained_layout=True)

    ax = axes[0]
    for ch, (cor, nome) in estilos.items():
        ax.semilogy(freqs_hz, freq_resultados["tardio"][ch]["mediana"], "o-", color=cor, lw=1.8, label=f"{nome} (tardio δ=+0.65 s)")
        ax.semilogy(freqs_hz, freq_resultados["completo"][ch]["mediana"], "s--", color=cor, lw=1.2, alpha=0.65, label=f"{nome} (completo)")
    ax.axvline(6.0 / (2.0 * np.pi), color="crimson", ls=":", lw=1.2, label="f₀ = ω₀/(2π) ≈ 0.955 Hz")
    ax.set(
        xlabel="Frequência portadora f_c (Hz)",
        ylabel="Erro relativo mediano",
        title="Efeito da frequência (pacotes de Gabor com mesma E(0))",
        ylim=(3e-3, 8.0),
    )
    ax.legend(loc="upper right", ncol=2, fontsize=7.2)

    ax = axes[1]
    for ch, (cor, nome) in estilos.items():
        med = np.array(janela_resultados[ch]["mediana"])
        p25 = np.array(janela_resultados[ch]["p25"])
        p75 = np.array(janela_resultados[ch]["p75"])
        ax.semilogy(janelas_w, med, "o-", color=cor, lw=1.8, label=nome)
        ax.fill_between(janelas_w, p25, p75, color=cor, alpha=0.14)
    ax.set(
        xlabel="Duração da janela de observação W (s)",
        ylabel="Erro relativo mediano",
        title="Efeito da janela no registro tardio (δ = +0.60 s, Δt = 0.80 s)",
        ylim=(5e-3, 1.5),
    )
    ax.legend(loc="upper right", fontsize=8)

    fig.suptitle("Semanas 7–8 — Sensibilidade à frequência portadora e à duração da janela", fontweight="bold")
    fig.savefig(FIG_DIR / "06_semanas7_8_frequencia_e_janela.png", dpi=180)
    plt.close(fig)

    return {
        "atrasos": atrasos.tolist(),
        "niveis_ruido": niveis_ruido,
        "separacoes_teste": separacoes_teste,
        "mc_atraso_ruido": mc_atraso_ruido,
        "freqs_hz": freqs_hz,
        "freq_resultados": freq_resultados,
        "janelas_w": janelas_w,
        "janela_resultados": janela_resultados,
    }


def gerar_respostas_unitarias_referencia() -> dict[str, dict]:
    """Simula a resposta impulsiva (pulso gaussiano unitário) nos três modelos de junção (L=20m)."""
    params_c = ParametrosCorda(rho=1.0, tensao=4.0)
    modelos = {
        "passivo": ParametrosVertice(0.0, 0.0, 0.0),
        "din_g0": ParametrosVertice(4.0, 0.0, 144.0),
        "din_g2": ParametrosVertice(4.0, 2.0, 144.0),
    }
    out = {}
    for ch, pv in modelos.items():
        res = simular_grafo_y(
            comprimento=20.0,
            intervalos=1000,
            t_max=11.0,
            cfl=0.5,
            params_corda=params_c,
            params_vertice=pv,
            pulsos=[{"xc": 3.0, "sigma_x": 0.30, "amplitude": 1.0, "tipo": "gaussiano"}],
            sensores={1: [2.0]},
            rastrear_energia=False,
        )
        out[ch] = {"tempo": res["tempo"], "h": res["registros"][1][:, 0]}
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    configurar_estilo()

    m_sem1 = etapa_semana_1()
    m_sem23 = etapa_semanas_2_e_3()
    m_sem4 = etapa_semana_4()

    respostas_unitarias = gerar_respostas_unitarias_referencia()
    m_sem56 = etapa_semanas_5_e_6(respostas_unitarias)
    m_sem78 = etapa_semanas_7_e_8(respostas_unitarias)

    metricas = {
        "semana_1": m_sem1,
        "semanas_2_3": m_sem23,
        "semana_4": m_sem4,
        "semanas_5_6": m_sem56,
        "semanas_7_8": m_sem78,
    }

    with open(RES_DIR / "metricas_estudo_1.json", "w", encoding="utf-8") as f:
        json.dump(metricas, f, indent=2, ensure_ascii=False)

    print("Estudo 1 concluído! Resultados e figuras gravados em:", BASE_DIR)


if __name__ == "__main__":
    main()
