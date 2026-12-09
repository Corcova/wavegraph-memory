"""Cenário C2 (apagões de 5 px) com memória de N_v vértices ressonantes — modelo matemático reduzido.

Cada vértice obedece à EDO de junção obtida do balanço de forças no grafo em Y:
    m_v q'' + (γ_v + 3Z) q' + k_v q = 2Z f'(t),
em que f(t) é a onda incidente. O sinal no sensor é a soma ponderada das saídas dos vértices
(banco paralelo com divisão igual de energia, w_v = 1/sqrt(N_v)). Para N_v = 1, este modelo
reproduz a EDP completa com erro relativo de 0,2%.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from exemplo_transmissao_imagem import (
    blocos_ocultos_cenario,
    blocos_para_mascara_temporal,
    construir_matriz_imagem,
    gerar_digito_5_16x16,
    simular_respostas_impulsivas,
)
from wavegraph_sim import resolver_tikhonov

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figuras"
RES_DIR = BASE_DIR / "resultados"

Z = 2.0
SIGMA_T = 0.15        # largura temporal do pulso: σ_x / c = 0,30 / 2,0
T_ARR_0 = 2.50        # chegada do pixel 0 ao sensor
SIGMA_RUIDO = 0.01
DT_SENSOR = 0.02
LIMIAR_SNR = 3.0


def parametros_modais(m: float, gamma: float, k: float) -> dict[str, float]:
    alpha = (gamma + 3.0 * Z) / (2.0 * m)
    w0 = np.sqrt(k / m)
    wd = np.sqrt(max(w0**2 - alpha**2, 1e-12))
    amp = (2.0 * Z / m) * (w0 / wd) * SIGMA_T * np.sqrt(2.0 * np.pi) * np.exp(-SIGMA_T**2 * (wd**2 - alpha**2) / 2.0)
    return {"alpha": alpha, "tau": 1.0 / alpha, "omega_0": w0, "omega_d": wd, "C": amp}


def vertice_por_omega_d(omega_d: float, m: float, gamma: float = 0.0) -> tuple[float, float, float]:
    """Retorna (m, γ, k) que produz a frequência amortecida ω_d desejada."""
    alpha = (gamma + 3.0 * Z) / (2.0 * m)
    return (m, gamma, m * (omega_d**2 + alpha**2))


def resposta_banco(vertices: list[tuple[float, float, float]], t_max: float) -> tuple[np.ndarray, np.ndarray]:
    """Resposta no sensor a um pixel de amplitude 1 (pulso chega em T_ARR_0)."""
    t_fino = np.arange(0.0, t_max + 1e-9, 0.002)
    f = np.exp(-0.5 * ((t_fino - T_ARR_0) / SIGMA_T) ** 2)
    w_v = 1.0 / np.sqrt(len(vertices))
    y = np.zeros_like(t_fino)
    for m, g, k in vertices:
        _, q, _ = signal.lsim(signal.lti([2.0 * Z, 0.0], [m, g + 3.0 * Z, k]), f, t_fino)
        y += w_v * q
    passo = int(round(DT_SENSOR / 0.002))
    return t_fino[::passo], y[::passo]


def avaliar_c2(vertices, dt_sep: float, a_true: np.ndarray, rng_seed: int = 7) -> dict:
    """Reconstrói a imagem no cenário C2 e mede o erro e a SNR por direção do bloco central."""
    taus = [parametros_modais(*v)["tau"] for v in vertices]
    t_h, h = resposta_banco(vertices, t_max=max(11.0, T_ARR_0 + 8.0 * max(taus)))
    n_pix = a_true.size
    t_g, phi = construir_matriz_imagem(t_h, h, n_pix, dt_sep)
    phi = np.nan_to_num(phi)
    blocos = blocos_ocultos_cenario("C2_apagao_5px_longo")
    obs, _ = blocos_para_mascara_temporal(t_g, blocos, dt_sep)
    ocultos = np.array([i for b in blocos for i in b])

    rng = np.random.default_rng(rng_seed)
    y = phi @ a_true + rng.normal(0.0, SIGMA_RUIDO, size=len(t_g))
    a_hat = resolver_tikhonov(phi[obs], y[obs], reg_lambda=SIGMA_RUIDO**2)

    rmse_oc = float(np.sqrt(np.mean((a_hat[ocultos] - a_true[ocultos]) ** 2)))
    rmse_triv = float(np.sqrt(np.mean(a_true[ocultos] ** 2)))
    bloco_rep = blocos[len(blocos) // 2]
    snr = np.linalg.svd(phi[obs][:, bloco_rep], compute_uv=False) / SIGMA_RUIDO
    return {
        "rmse_oculto": rmse_oc,
        "rmse_oculto_normalizado": rmse_oc / rmse_triv,
        "snr_direcoes": [float(v) for v in snr],
        "direcoes_observaveis": int(np.sum(snr >= LIMIAR_SNR)),
        "a_hat": a_hat,
        "t_h": t_h,
        "h": h,
    }


def angulos_nos(vertices, dt_sep: float) -> list[float]:
    """Ângulos θ_v = ω_d,v·Δt (mod 2π, rebatidos para [0, π]) dos nós de Vandermonde."""
    out = []
    for v in vertices:
        th = (parametros_modais(*v)["omega_d"] * dt_sep) % (2.0 * np.pi)
        out.append(float(min(th, 2.0 * np.pi - th)))
    return out


def sigma_min_vandermonde(vertices, dt_sep: float, B: int = 5) -> float:
    """Menor valor singular da matriz modal V (2N_v x B), previsão analítica da observabilidade.

    V_{(v,±),k} = C_v · exp(-(α_v ∓ i ω_d,v)(B-1-k)Δt): cada pixel k do bloco deixa no modo (v,±)
    um coeficiente complexo que decai com a idade do pixel no instante do religamento.
    """
    linhas = []
    for v in vertices:
        p = parametros_modais(*v)
        for sgn in (1.0, -1.0):
            linhas.append([p["C"] * np.exp(-(p["alpha"] - 1j * sgn * p["omega_d"]) * (B - 1 - k) * dt_sep)
                           for k in range(B)])
    return float(np.linalg.svd(np.array(linhas), compute_uv=False)[-1])


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 9.5, "axes.labelsize": 9.5})

    img = gerar_digito_5_16x16()
    a_true = img.ravel()
    dt_sep = 0.80
    B = 5
    t_bloco = (B - 1) * dt_sep + 0.45   # do pixel mais antigo do bloco até o religamento
    m_otimo = 3.0 * Z * t_bloco          # maximiza C·e^{-α T}/sqrt(2α) com γ=0  ->  τ* = 2T

    # Frequências projetadas: ±θ_v igualmente espaçados no círculo (θ = π/6, π/2, 5π/6)
    w_proj = [(2 * np.pi - 5 * np.pi / 6) / dt_sep, (2 * np.pi - np.pi / 2) / dt_sep, (2 * np.pi - np.pi / 6) / dt_sep]
    # Frequências ingênuas: distintas, mas 3,27 e 4,58 rad/s caem no mesmo nó (θ = 5π/6 e 7π/6 ≡ −5π/6)
    w_ingenua = [(5 * np.pi / 6) / dt_sep, (2 * np.pi - 5 * np.pi / 6) / dt_sep, (2 * np.pi - np.pi / 2) / dt_sep]

    configs = [
        ("ref", "N_v=1 (referência)", [(4.0, 0.0, 144.0)]),
        ("ingenua", "N_v=3, ω distintas sem projeto", [vertice_por_omega_d(w, 4.0) for w in w_ingenua]),
        ("projetada", "N_v=3, ω projetadas, m_v=4", [vertice_por_omega_d(w, 4.0) for w in w_proj]),
        ("projetada_m", f"N_v=3, ω projetadas, m_v={m_otimo:.0f}", [vertice_por_omega_d(w, m_otimo) for w in w_proj]),
    ]

    resultados = {"dt_sep": dt_sep, "B": B, "m_otimo": m_otimo, "configuracoes": {}}
    recs = {}
    for chave, rotulo, verts in configs:
        r = avaliar_c2(verts, dt_sep, a_true)
        modais = [parametros_modais(*v) for v in verts]
        resultados["configuracoes"][chave] = {
            "rotulo": rotulo,
            "vertices_m_gamma_k": [list(map(float, v)) for v in verts],
            "omega_d": [md["omega_d"] for md in modais],
            "tau": [md["tau"] for md in modais],
            "C": [md["C"] for md in modais],
            "theta_nos_rad": angulos_nos(verts, dt_sep),
            **{k: v for k, v in r.items() if k not in ("a_hat", "t_h", "h")},
        }
        recs[chave] = r
        print(f"[{chave}] direções {r['direcoes_observaveis']}/{B} | s/σ = "
              f"{np.round(r['snr_direcoes'], 1)} | RMSE_oc/trivial = {r['rmse_oculto_normalizado']:.3f}")

    # Validação do modelo reduzido contra a EDP (N_v = 1)
    resp_edp = simular_respostas_impulsivas(DT_SENSOR)["din_g0"]
    t_red, h_red = resposta_banco([(4.0, 0.0, 144.0)], t_max=float(resp_edp["t_h"][-1]))
    erro_val = float(np.linalg.norm(h_red - resp_edp["h"]) / np.linalg.norm(resp_edp["h"]))
    resultados["validacao_modelo_reduzido_erro_rel"] = erro_val
    print(f"[validação] erro relativo modelo reduzido vs EDP (N_v=1): {erro_val:.4f}")

    # Varredura 1: massa m_v (ω projetadas fixas)
    m_grid = np.array([1.5, 2, 3, 4, 6, 8, 11, 15, 20, 26, 34, 45, 60])
    var_m = {"m": m_grid.tolist(), "rmse_norm": [], "snr_min": [], "dirs": [], "sigma_min_V_sobre_raiz_2alpha": []}
    for m in m_grid:
        verts_m = [vertice_por_omega_d(w, m) for w in w_proj]
        r = avaliar_c2(verts_m, dt_sep, a_true)
        alpha_m = parametros_modais(*verts_m[0])["alpha"]
        var_m["sigma_min_V_sobre_raiz_2alpha"].append(sigma_min_vandermonde(verts_m, dt_sep, B) / np.sqrt(2 * alpha_m))
        var_m["rmse_norm"].append(r["rmse_oculto_normalizado"])
        var_m["snr_min"].append(min(r["snr_direcoes"]))
        var_m["dirs"].append(r["direcoes_observaveis"])
    resultados["varredura_m"] = var_m

    # Varredura 2: Δt (ω projetadas para Δt=0,80 s, m = m_otimo)
    dt_grid = np.round(np.arange(0.50, 1.31, 0.04), 2)  # múltiplos de Δt_s: deslocamento exato
    var_dt = {"dt": dt_grid.tolist(), "rmse_norm": [], "snr_min": [], "dirs": [], "sigma_min_V": []}
    verts_dt = [vertice_por_omega_d(w, m_otimo) for w in w_proj]
    for dts in dt_grid:
        r = avaliar_c2(verts_dt, float(dts), a_true)
        var_dt["rmse_norm"].append(r["rmse_oculto_normalizado"])
        var_dt["snr_min"].append(min(r["snr_direcoes"]))
        var_dt["dirs"].append(r["direcoes_observaveis"])
        var_dt["sigma_min_V"].append(sigma_min_vandermonde(verts_dt, float(dts), B))
    resultados["varredura_dt"] = var_dt
    # Concordância entre a previsão analítica e a SNR mínima simulada (correlação em escala log)
    resultados["correlacao_log_previsao_vs_simulacao"] = {
        "varredura_dt": float(np.corrcoef(np.log(var_dt["sigma_min_V"]), np.log(var_dt["snr_min"]))[0, 1]),
        "varredura_m": float(np.corrcoef(np.log(var_m["sigma_min_V_sobre_raiz_2alpha"]), np.log(var_m["snr_min"]))[0, 1]),
    }
    print("[previsão analítica] correlação log:", resultados["correlacao_log_previsao_vs_simulacao"])

    with open(RES_DIR / "metricas_c2_multivertice.json", "w", encoding="utf-8") as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)

    # ---------------- Figura 9 ----------------
    fig = plt.figure(figsize=(13.0, 10.2), constrained_layout=True)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 1.0, 1.0])
    mask2d = np.zeros(a_true.size, dtype=bool)
    blocos = blocos_ocultos_cenario("C2_apagao_5px_longo")
    mask2d[[i for b in blocos for i in b]] = True
    mask2d = mask2d.reshape(img.shape)

    for j, (chave, rotulo, verts) in enumerate(configs):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(np.clip(recs[chave]["a_hat"].reshape(img.shape), 0, 1), cmap="gray", vmin=0, vmax=1,
                  interpolation="nearest")
        for b in blocos:
            r_, c0 = divmod(b[0], img.shape[1])
            ax.add_patch(plt.Rectangle((c0 - 0.5, r_ - 0.5), len(b), 1, fill=False, edgecolor="red", lw=1.0))
        res = resultados["configuracoes"][chave]
        ax.set_title(f"{rotulo}\nDireções {res['direcoes_observaveis']}/5 | "
                     f"RMSE_oc = {100 * res['rmse_oculto_normalizado']:.0f}% do trivial", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    # Nós de Vandermonde no círculo unitário
    ax_c = fig.add_subplot(gs[1, 0])
    circ = np.linspace(0, 2 * np.pi, 200)
    ax_c.plot(np.cos(circ), np.sin(circ), color="0.75", lw=1)
    estilos = {"ref": ("0.2", "o"), "ingenua": ("crimson", "s"), "projetada": ("C0", "^")}
    for chave in ("ref", "ingenua", "projetada"):
        cor, mk = estilos[chave]
        th = np.array(resultados["configuracoes"][chave]["theta_nos_rad"])
        nos = np.concatenate([th, -th])
        ax_c.scatter(np.cos(nos), np.sin(nos), color=cor, marker=mk, s=55, alpha=0.85,
                     label={"ref": "N_v=1", "ingenua": "sem projeto", "projetada": "projetadas"}[chave])
    ax_c.annotate("2 nós sobrepostos\n(sem projeto)", xy=(-0.87, 0.5), xytext=(-0.2, 0.05), fontsize=7.5,
                  color="crimson", arrowprops=dict(arrowstyle="->", color="crimson", lw=0.8))
    ax_c.set_aspect("equal")
    ax_c.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3), title="Nós e^{±iω_d,v Δt} (Δt=0,80 s)")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=7.5, handletextpad=0.2, columnspacing=0.6)
    ax_c.set_xticks([])
    ax_c.set_yticks([])

    # SNR por direção
    ax_s = fig.add_subplot(gs[1, 1:3])
    for i_c, (chave, rotulo, _) in enumerate(configs):
        snr = np.maximum(resultados["configuracoes"][chave]["snr_direcoes"], 1e-2)
        ax_s.scatter(np.full(len(snr), i_c) + np.linspace(-0.12, 0.12, len(snr)), snr, s=40, zorder=3,
                     color=["0.2", "crimson", "C0", "C2"][i_c])
    ax_s.axhline(LIMIAR_SNR, color="crimson", ls="--", lw=1.0, label="Limiar s/σ = 3")
    ax_s.set_yscale("log")
    ax_s.set_xticks(range(len(configs)), ["N_v=1", "N_v=3\nsem projeto", "N_v=3\nprojetadas, m=4",
                                         f"N_v=3\nprojetadas, m={m_otimo:.0f}"])
    ax_s.set(ylabel="s_i / σ_ruído (log)", title="SNR das 5 direções do bloco oculto")
    ax_s.legend(loc="lower left", fontsize=8)
    ax_s.grid(True, axis="y", alpha=0.3)

    # Envelope das caudas (memória) para m=4 e m ótimo
    ax_e = fig.add_subplot(gs[1, 3])
    for chave, cor in (("projetada", "C0"), ("projetada_m", "C2")):
        th_ = recs[chave]["t_h"]
        hh = recs[chave]["h"]
        sel = (th_ >= T_ARR_0 - 0.5) & (th_ <= T_ARR_0 + 9)
        ax_e.plot(th_[sel] - T_ARR_0, hh[sel], color=cor, lw=1.0,
                  label=resultados["configuracoes"][chave]["rotulo"].replace("N_v=3, ω projetadas, ", ""))
    ax_e.axvspan(-0.40, t_bloco, color="crimson", alpha=0.10, label="sensor desligado")
    ax_e.axvline(t_bloco, color="crimson", lw=0.8)
    ax_e.set(xlabel="t − t_k (s)", ylabel="Resposta a 1 pixel", title="Resposta ao 1º pixel do bloco\n(sensor religa na linha vermelha)")
    ax_e.legend(fontsize=8)
    ax_e.grid(True, alpha=0.3)

    # Varredura m
    ax_m = fig.add_subplot(gs[2, :2])
    ax_m.plot(var_m["m"], var_m["rmse_norm"], "o-", color="C0", label="RMSE_oc / trivial")
    ax_m.set_xscale("log")
    ax_m.set(xlabel="Massa do vértice m_v (log)  →  τ_v = 2m_v/(3Z)", ylabel="RMSE_oc / trivial",
             title="Compromisso memória × amplitude (N_v=3, ω projetadas, Δt=0,80 s)", ylim=(0, 1.05))
    ax_m.axvline(m_otimo, color="C2", ls="--", lw=1.0, label=f"m* = 3Z·T = {m_otimo:.1f}  (τ* = 2T)")
    ax_m2 = ax_m.twinx()
    ax_m2.plot(var_m["m"], var_m["snr_min"], "s--", color="C3", ms=4, label="menor s/σ (simulado)")
    esc_m = np.median(np.array(var_m["snr_min"]) / np.array(var_m["sigma_min_V_sobre_raiz_2alpha"]))
    ax_m2.plot(var_m["m"], esc_m * np.array(var_m["sigma_min_V_sobre_raiz_2alpha"]), ":", color="k", lw=1.2,
               label="previsão σ_min(V)/√(2α) (escalada)")
    ax_m2.set_yscale("log")
    ax_m2.set_ylabel("menor s_i / σ (log)", color="C3")
    h1, l1 = ax_m.get_legend_handles_labels()
    h2, l2 = ax_m2.get_legend_handles_labels()
    ax_m.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
    ax_m.set_xticks([1.5, 2, 3, 4, 6, 8, 11, 15, 22, 34, 60], ["1,5", "2", "3", "4", "6", "8", "11", "15", "22", "34", "60"])
    ax_m.minorticks_off()
    ax_m.grid(True, alpha=0.3)

    # Varredura Δt
    ax_d = fig.add_subplot(gs[2, 2:])
    ax_d.plot(var_dt["dt"], var_dt["rmse_norm"], "o-", color="C0", label="RMSE_oc / trivial")
    ax_d.set(xlabel="Espaçamento entre pixels Δt (s)  [ω_d,v fixas, projetadas para 0,80 s]",
             ylabel="RMSE_oc / trivial", ylim=(0, 1.25),
             title=f"Condição de fase com 3 vértices (m_v = {m_otimo:.0f})")
    ax_d2 = ax_d.twinx()
    ax_d2.plot(var_dt["dt"], var_dt["snr_min"], "s--", color="C3", ms=4, label="menor s/σ (simulado)")
    esc_d = np.median(np.array(var_dt["snr_min"]) / np.array(var_dt["sigma_min_V"]))
    ax_d2.plot(var_dt["dt"], esc_d * np.array(var_dt["sigma_min_V"]), ":", color="k", lw=1.2,
               label="previsão σ_min(V) (escalada)")
    ax_d2.axhline(LIMIAR_SNR, color="crimson", ls="--", lw=0.9)
    ax_d2.set_yscale("log")
    ax_d2.set_ylabel("menor s_i / σ (log)", color="C3")
    ax_d.axvline(dt_sep, color="0.4", ls=":", lw=1.0)
    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
    ax_d.grid(True, alpha=0.3)

    fig.suptitle("Cenário C2 (apagões de 5 px) com memória de N_v vértices ressonantes — modelo matemático reduzido",
                 fontweight="bold")
    fig.savefig(FIG_DIR / "09_c2_multivertice.png", dpi=170)
    plt.close(fig)
    print("Figura 09 salva.")


if __name__ == "__main__":
    main()
