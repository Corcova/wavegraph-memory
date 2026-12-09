"""Exemplo concreto de transmissão e reconstrução de imagem 16x16 no WaveGraph-Memory."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline

from wavegraph_sim import (
    ParametrosCorda,
    ParametrosVertice,
    numero_condicionamento,
    resolver_tikhonov,
    simular_grafo_y,
)

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figuras"
RES_DIR = BASE_DIR / "resultados"


def gerar_digito_5_16x16() -> np.ndarray:
    """Gera uma imagem 16x16 suave (valores em [0, 1]) representando o dígito '5'."""
    yy, xx = np.mgrid[0:16, 0:16].astype(float)
    segmentos = [
        ((2.2, 4.0), (2.2, 11.5)),   # barra superior
        ((2.2, 4.0), (7.2, 4.0)),    # haste vertical esquerda
        ((7.2, 4.0), (7.2, 10.2)),   # barra central
        ((7.2, 10.2), (8.4, 11.8)),  # ombro direito da curva inferior
        ((8.4, 11.8), (11.6, 11.8)), # lateral direita inferior
        ((11.6, 11.8), (13.2, 10.0)),# canto inferior direito
        ((13.2, 10.0), (13.2, 4.5)), # base inferior
        ((13.2, 4.5), (12.0, 3.3)),  # gancho inferior esquerdo
    ]
    dist2_min = np.full((16, 16), np.inf, dtype=float)
    for (r0, c0), (r1, c1) in segmentos:
        dr, dc = r1 - r0, c1 - c0
        denom = dr * dr + dc * dc
        t = np.clip(((yy - r0) * dr + (xx - c0) * dc) / denom, 0.0, 1.0)
        pr = r0 + t * dr
        pc = c0 + t * dc
        d2 = (yy - pr) ** 2 + (xx - pc) ** 2
        dist2_min = np.minimum(dist2_min, d2)

    img = np.exp(-0.5 * dist2_min / (0.82**2))
    img[img < 0.02] = 0.0
    img = np.clip(img / np.max(img), 0.0, 1.0)
    return img


def simular_respostas_impulsivas(dt_sensor: float = 0.02) -> dict[str, dict]:
    """Obtém a resposta impulsiva unitária h(t) dos três modelos via EDP completa."""
    params_c = ParametrosCorda(rho=1.0, tensao=4.0)
    modelos = {
        "passivo": ParametrosVertice(0.0, 0.0, 0.0),
        "din_g0": ParametrosVertice(4.0, 0.0, 144.0),
        "din_g2": ParametrosVertice(4.0, 2.0, 144.0),
    }
    passo_sub = int(round(dt_sensor / 0.005))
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
        out[ch] = {
            "t_h": res["tempo"][::passo_sub],
            "h": res["registros"][1][::passo_sub, 0],
        }
    return out


def construir_matriz_imagem(
    t_h: np.ndarray,
    h: np.ndarray,
    n_pixels: int,
    dt_sep: float,
    t_arr_0: float = 2.50,
) -> tuple[np.ndarray, np.ndarray]:
    """Constrói Phi (M x P) para uma sequência de P pulsos separados por dt_sep."""
    dt_s = float(t_h[1] - t_h[0])
    t_total = t_arr_0 + (n_pixels - 1) * dt_sep + 8.5
    n_amostras = int(round(t_total / dt_s)) + 1
    t_global = np.arange(n_amostras) * dt_s
    phi = np.zeros((n_amostras, n_pixels), dtype=float)

    shift_exact = abs(dt_sep / dt_s - round(dt_sep / dt_s)) < 1e-9
    n_h = len(h)
    if shift_exact:
        step = int(round(dt_sep / dt_s))
        for k in range(n_pixels):
            i0 = k * step
            i1 = min(i0 + n_h, n_amostras)
            phi[i0:i1, k] = h[: i1 - i0]
    else:
        spline = CubicSpline(t_h, h, bc_type="natural", extrapolate=False)
        t_max_h = float(t_h[-1])
        for k in range(n_pixels):
            t0 = k * dt_sep
            mask = (t_global >= t0) & (t_global <= t0 + t_max_h)
            phi[mask, k] = spline(t_global[mask] - t0)
    return t_global, phi


def blocos_para_mascara_temporal(
    t_global: np.ndarray,
    blocos_ocultos: list[list[int]],
    dt_sep: float,
    t_arr_0: float = 2.50,
    pre_margem: float = 0.40,
    pos_margem: float = 0.45,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Retorna máscara booleana `observado` (True = sensor ligado) e lista de janelas de apagão."""
    observado = np.ones(len(t_global), dtype=bool)
    janelas: list[tuple[float, float]] = []
    for bloco in blocos_ocultos:
        t_ini = t_arr_0 + bloco[0] * dt_sep - pre_margem
        t_fim = t_arr_0 + bloco[-1] * dt_sep + pos_margem
        janelas.append((t_ini, t_fim))
        observado &= ~((t_global >= t_ini) & (t_global <= t_fim))
    return observado, janelas


def blocos_ocultos_cenario(nome: str, shape: tuple[int, int] = (16, 16)) -> list[list[int]]:
    """Define os blocos consecutivos de pixels ocultados para cada cenário."""
    n_lin, n_col = shape
    n_pix = n_lin * n_col
    if nome == "A_completo":
        return []
    if nome == "B1_apagao_1px":
        return [[k] for k in range(2, n_pix, 4)]
    if nome in ("B2_apagao_2px_quad", "C1_apagao_2px_colinear"):
        return [[k, k + 1] for k in range(3, n_pix, 8) if k + 1 < n_pix]
    if nome == "C2_apagao_5px_longo":
        blocos = []
        for lin in (3, 6, 9, 12):
            base = lin * n_col + 5
            blocos.append([base + j for j in range(5)])
        return blocos
    raise ValueError(f"Cenário desconhecido: {nome}")


def calcular_metricas_imagem(
    a_true: np.ndarray, a_hat: np.ndarray, mask_oculto: np.ndarray
) -> dict[str, float]:
    diff = a_hat - a_true
    rmse_global = float(np.sqrt(np.mean(diff**2)))
    psnr_global = float(20.0 * np.log10(1.0 / max(rmse_global, 1e-12)))
    if np.any(mask_oculto):
        rmse_oculto = float(np.sqrt(np.mean(diff[mask_oculto] ** 2)))
        psnr_oculto = float(20.0 * np.log10(1.0 / max(rmse_oculto, 1e-12)))
    else:
        rmse_oculto = 0.0
        psnr_oculto = float("inf")
    mask_obs = ~mask_oculto
    rmse_obs = float(np.sqrt(np.mean(diff[mask_obs] ** 2)))
    return {
        "rmse_global": rmse_global,
        "psnr_global_db": psnr_global,
        "rmse_oculto": rmse_oculto,
        "psnr_oculto_db": psnr_oculto if np.isfinite(psnr_oculto) else None,
        "rmse_observado": rmse_obs,
    }


def imagem_mascara(img: np.ndarray, mask_oculto_2d: np.ndarray) -> np.ndarray:
    """Cria imagem RGB mostrando o dígito e os pixels com apagão destacados em vermelho."""
    rgb = np.stack([img, img, img], axis=-1)
    vermelho = np.array([0.86, 0.22, 0.22])
    rgb[mask_oculto_2d] = 0.70 * vermelho + 0.30 * rgb[mask_oculto_2d]
    return np.clip(rgb, 0.0, 1.0)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9.5,
            "figure.titlesize": 11.5,
        }
    )

    img_true = gerar_digito_5_16x16()
    a_true = img_true.ravel()
    n_pix = len(a_true)
    sigma_noise = 0.01
    reg_lambda = sigma_noise**2
    rng = np.random.default_rng(42)

    print("[Imagem] Simulando respostas impulsivas unitárias...")
    respostas = simular_respostas_impulsivas(dt_sensor=0.02)

    # Pré-computar matrizes para dt = 0.80 s e dt = 1.05 s
    matrizes: dict[float, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    ruidos: dict[float, np.ndarray] = {}
    for dt_sep in (0.80, 1.05):
        matrizes[dt_sep] = {}
        for ch, d_resp in respostas.items():
            t_g, phi = construir_matriz_imagem(d_resp["t_h"], d_resp["h"], n_pix, dt_sep)
            matrizes[dt_sep][ch] = (t_g, phi)
        n_m = len(matrizes[dt_sep]["passivo"][0])
        ruidos[dt_sep] = rng.normal(0.0, sigma_noise, size=n_m)

    cenarios = [
        ("A_completo", 0.80, "Cenário A: Completo (0% oculto)"),
        ("B1_apagao_1px", 0.80, "Cenário B1: Apagões de 1 px (25% oculto)"),
        ("B2_apagao_2px_quad", 0.80, "Cenário B2: Apagões de 2 px (Δt=0,80 s)"),
        ("C1_apagao_2px_colinear", 1.05, "Cenário C1: Colinearidade (2 px, Δt=1,05 s)"),
        ("C2_apagao_5px_longo", 0.80, "Cenário C2: Apagões de 5 px (Δt=0,80 s)"),
    ]

    resultados_metricas: dict[str, dict] = {}
    imagens_reconstruidas: dict[str, dict[str, np.ndarray]] = {}
    caudas_bloco: dict[str, dict] = {}
    limiar_snr = 3.0  # direção do subespaço oculto considerada observável se s_i / σ_ruído >= 3

    for nome, dt_sep, desc in cenarios:
        blocos = blocos_ocultos_cenario(nome, img_true.shape)
        ocultos_idx = [idx for b in blocos for idx in b]
        mask_oculto = np.zeros(n_pix, dtype=bool)
        if ocultos_idx:
            mask_oculto[ocultos_idx] = True

        t_g = matrizes[dt_sep]["passivo"][0]
        obs_mask, janelas = blocos_para_mascara_temporal(t_g, blocos, dt_sep)
        frac_tempo_obs = float(np.mean(obs_mask))

        resultados_metricas[nome] = {
            "descricao": desc,
            "dt_sep_s": dt_sep,
            "n_pixels_ocultos": int(np.sum(mask_oculto)),
            "frac_tempo_observado": frac_tempo_obs,
            "modelos": {},
        }
        imagens_reconstruidas[nome] = {"mask_oculto_2d": mask_oculto.reshape(img_true.shape)}
        if ocultos_idx:
            # Linha de base trivial: estimar 0 nos pixels sem informação (o que Tikhonov faz)
            resultados_metricas[nome]["rmse_trivial_oculto"] = float(np.sqrt(np.mean(a_true[mask_oculto] ** 2)))
            i_rep = len(blocos) // 2  # bloco representativo (central)
            resultados_metricas[nome]["bloco_representativo"] = blocos[i_rep]
            caudas_bloco[nome] = {"t": t_g, "janela": janelas[i_rep], "bloco": blocos[i_rep], "blocos": blocos}

        noise_vec = ruidos[dt_sep]
        for ch in ("passivo", "din_g0", "din_g2"):
            _, phi = matrizes[dt_sep][ch]
            y_clean = phi @ a_true
            y_noisy = y_clean + noise_vec
            phi_obs = phi[obs_mask]
            y_obs = y_noisy[obs_mask]

            a_hat = resolver_tikhonov(phi_obs, y_obs, reg_lambda=reg_lambda)
            met = calcular_metricas_imagem(a_true, a_hat, mask_oculto)
            met["cond_phi_obs"] = numero_condicionamento(phi_obs)
            if ocultos_idx:
                met["rmse_oculto_normalizado"] = met["rmse_oculto"] / resultados_metricas[nome]["rmse_trivial_oculto"]
                bloco_rep = caudas_bloco[nome]["bloco"]
                # SNR de cada direção do subespaço do bloco oculto, usando só as amostras observadas
                s_bloco = np.linalg.svd(phi_obs[:, bloco_rep], compute_uv=False)
                snr_dir = s_bloco / sigma_noise
                met["snr_direcoes_bloco"] = [float(v) for v in snr_dir]
                met["direcoes_observaveis"] = int(np.sum(snr_dir >= limiar_snr))
                caudas_bloco[nome][ch] = phi[:, bloco_rep].copy()
            resultados_metricas[nome]["modelos"][ch] = met
            imagens_reconstruidas[nome][ch] = a_hat.reshape(img_true.shape)

        m_p = resultados_metricas[nome]["modelos"]["passivo"]
        m_0 = resultados_metricas[nome]["modelos"]["din_g0"]
        m_2 = resultados_metricas[nome]["modelos"]["din_g2"]
        print(
            f"[{nome}] RMSE oculto -> Passivo: {m_p['rmse_oculto']:.4f} | "
            f"Din γ=0: {m_0['rmse_oculto']:.4f} | Din γ=2: {m_2['rmse_oculto']:.4f} | "
            f"PSNR global -> P: {m_p['psnr_global_db']:.2f} dB, γ=0: {m_0['psnr_global_db']:.2f} dB, γ=2: {m_2['psnr_global_db']:.2f} dB"
        )

    # Salvar JSON de métricas
    with open(RES_DIR / "metricas_exemplo_imagem.json", "w", encoding="utf-8") as f:
        json.dump(resultados_metricas, f, indent=2, ensure_ascii=False)

    # Figura 7: Grade comparativa A, B1, B2
    fig, axes = plt.subplots(3, 4, figsize=(11.8, 8.6), constrained_layout=True)
    linhas_fig7 = [
        ("A_completo", "A — Registro completo\n(0% oculto)"),
        ("B1_apagao_1px", "B1 — Apagões de 1 px\n(25% oculto, Δt=0,80 s)"),
        ("B2_apagao_2px_quad", "B2 — Apagões de 2 px\n(25% oculto, Δt=0,80 s)"),
    ]
    cols_modelos = [("passivo", "Passivo"), ("din_g0", "Dinâmico γ=0"), ("din_g2", "Dinâmico γ=2")]

    for r_idx, (c_nome, rotulo_linha) in enumerate(linhas_fig7):
        ax0 = axes[r_idx, 0]
        if c_nome == "A_completo":
            ax0.imshow(img_true, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
            ax0.set_title("Original 16×16")
        else:
            ax0.imshow(
                imagem_mascara(img_true, imagens_reconstruidas[c_nome]["mask_oculto_2d"]),
                interpolation="nearest",
            )
            ax0.set_title("Máscara (vermelho = apagão)")
        ax0.set_ylabel(rotulo_linha, fontweight="bold")
        ax0.set_xticks([])
        ax0.set_yticks([])

        for c_idx, (ch, nome_m) in enumerate(cols_modelos, start=1):
            ax = axes[r_idx, c_idx]
            rec = np.clip(imagens_reconstruidas[c_nome][ch], 0.0, 1.0)
            met = resultados_metricas[c_nome]["modelos"][ch]
            ax.imshow(rec, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
            if c_nome == "A_completo":
                ax.set_title(f"{nome_m}\nPSNR {met['psnr_global_db']:.1f} dB | RMSE {met['rmse_global']:.3f}")
            else:
                ax.set_title(
                    f"{nome_m}\nPSNR {met['psnr_global_db']:.1f} dB | RMSE_oc {met['rmse_oculto']:.3f}"
                )
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "Exemplo de transmissão de imagem 16×16: junção em Y passiva vs dinâmica sob apagões do sensor",
        fontweight="bold",
    )
    fig.savefig(FIG_DIR / "07_exemplo_imagem_passivo_vs_dinamico.png", dpi=180)
    plt.close(fig)

    # Figura 8: comparação lado a lado de B1, B2, C1 e C2 com a mesma estrutura
    from matplotlib.patches import Rectangle

    cen_fig8 = [
        ("B1_apagao_1px", "B1 — 1 px, Δt=0,80 s\n(memória suficiente)"),
        ("B2_apagao_2px_quad", "B2 — 2 px, Δt=0,80 s\n(quadratura)"),
        ("C1_apagao_2px_colinear", "C1 — 2 px, Δt=1,05 s\n(colinear: limite de fase)"),
        ("C2_apagao_5px_longo", "C2 — 5 px, Δt=0,80 s\n(limite de 2 graus de liberdade)"),
    ]
    n_c = len(cen_fig8)
    fig = plt.figure(figsize=(13.2, 14.2), constrained_layout=True)
    gs = fig.add_gridspec(5, n_c, height_ratios=[0.95, 1.0, 1.0, 1.0, 1.15])
    n_lin_img, n_col_img = img_true.shape
    cores_px = plt.cm.viridis(np.linspace(0.0, 0.85, 5))

    def contornar_blocos(ax, blocos, bloco_rep):
        for b in blocos:
            r, c0 = divmod(b[0], n_col_img)
            destaque = b == bloco_rep
            ax.add_patch(
                Rectangle(
                    (c0 - 0.5, r - 0.5), len(b), 1.0, fill=False,
                    edgecolor="gold" if destaque else "red", lw=2.0 if destaque else 0.7,
                    alpha=1.0 if destaque else 0.75,
                )
            )

    ax_tail_ref = None
    for j, (c_nome, rotulo) in enumerate(cen_fig8):
        dados = caudas_bloco[c_nome]
        met_c = resultados_metricas[c_nome]
        t_c = dados["t"]
        j0, j1 = dados["janela"]
        bloco = dados["bloco"]
        B = len(bloco)

        # Linha 0: resposta de cada pixel oculto (amplitude unitária) em torno do religamento
        ax_t = fig.add_subplot(gs[0, j], sharey=ax_tail_ref) if ax_tail_ref else fig.add_subplot(gs[0, j])
        ax_tail_ref = ax_tail_ref or ax_t
        tau = t_c - j1
        m_z = (tau >= (j0 - j1) - 0.3) & (tau <= 3.0)
        ax_t.axvspan((j0 - j1), 0.0, color="crimson", alpha=0.12, label="Sensor desligado")
        for i_px in range(B):
            ax_t.plot(tau[m_z], dados["din_g0"][m_z, i_px], color=cores_px[i_px], lw=1.4,
                      label=f"px {i_px + 1} (din. γ=0)")
        ax_t.plot(tau[m_z], dados["passivo"][m_z].sum(axis=1), "k--", lw=1.1, label="Passivo (soma)")
        ax_t.axvline(0.0, color="crimson", lw=0.8)
        r_obs = met_c["modelos"]["din_g0"]["direcoes_observaveis"]
        ax_t.set_title(f"{rotulo}\nDirecões observáveis: {r_obs} de {B}", fontsize=9.5)
        ax_t.set_xlabel("t − t_religar (s)")
        if j == 0:
            ax_t.set_ylabel("Resposta no sensor a\num pixel oculto (a=1)")
        ax_t.grid(True, alpha=0.28)
        ax_t.spines["top"].set_visible(False)
        ax_t.spines["right"].set_visible(False)
        ax_t.set_ylim(-0.24, 1.08)
        ax_t.legend(loc="upper right", ncol=2, fontsize=6.8, framealpha=0.9)

        # Linhas 1-3: máscara, passivo, dinâmico γ=0 (mesma escala de cinza)
        linhas_img = [
            (None, "Original + máscara"),
            ("passivo", "Passivo"),
            ("din_g0", "Dinâmico γ=0"),
        ]
        for r_i, (ch, nome_m) in enumerate(linhas_img, start=1):
            ax_i = fig.add_subplot(gs[r_i, j])
            if ch is None:
                ax_i.imshow(imagem_mascara(img_true, imagens_reconstruidas[c_nome]["mask_oculto_2d"]),
                            interpolation="nearest")
                ax_i.set_title(f"{met_c['n_pixels_ocultos']} px ocultos\n"
                               f"(RMSE trivial {met_c['rmse_trivial_oculto']:.3f})", fontsize=9)
            else:
                met_m = met_c["modelos"][ch]
                ax_i.imshow(np.clip(imagens_reconstruidas[c_nome][ch], 0.0, 1.0), cmap="gray",
                            vmin=0.0, vmax=1.0, interpolation="nearest")
                contornar_blocos(ax_i, dados["blocos"], bloco)
                ax_i.set_title(f"{nome_m}: RMSE_oc {met_m['rmse_oculto']:.3f}\n"
                               f"= {100 * met_m['rmse_oculto_normalizado']:.0f}% do trivial", fontsize=9)
            if j == 0:
                ax_i.set_ylabel(nome_m, fontweight="bold")
            ax_i.set_xticks([])
            ax_i.set_yticks([])

    # Linha 4a: RMSE oculto normalizado pela linha de base trivial
    ax_bar = fig.add_subplot(gs[4, :2])
    x_pos = np.arange(n_c)
    w = 0.26
    modelos_bar = [("passivo", "0.2", "Passivo"), ("din_g0", "C0", "Dinâmico γ=0"), ("din_g2", "C1", "Dinâmico γ=2")]
    for i_m, (ch, cor, nome_m) in enumerate(modelos_bar):
        vals = [resultados_metricas[c]["modelos"][ch]["rmse_oculto_normalizado"] for c, _ in cen_fig8]
        ax_bar.bar(x_pos + (i_m - 1) * w, vals, w, color=cor, label=nome_m)
    ax_bar.axhline(1.0, color="crimson", ls="--", lw=1.1, label="Sem informação (estimar 0)")
    ax_bar.set_xticks(x_pos, [c.split("_")[0] for c, _ in cen_fig8])
    ax_bar.set(ylabel="RMSE_oc / RMSE trivial", ylim=(0.0, 1.45),
               title="Erro nos pixels ocultos, normalizado (comparável entre cenários)")
    ax_bar.legend(loc="upper left", ncol=2, fontsize=8)
    ax_bar.grid(True, axis="y", alpha=0.28)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    # Linha 4b: SNR de cada direção do subespaço do bloco representativo
    ax_snr = fig.add_subplot(gs[4, 2:])
    marcadores = [("passivo", "0.2", "x", "Passivo"), ("din_g0", "C0", "o", "Dinâmico γ=0"),
                  ("din_g2", "C1", "s", "Dinâmico γ=2")]
    for i_m, (ch, cor, mk, nome_m) in enumerate(marcadores):
        for i_c, (c_nome, _) in enumerate(cen_fig8):
            snr = np.maximum(resultados_metricas[c_nome]["modelos"][ch]["snr_direcoes_bloco"], 1e-2)
            xs = i_c + (i_m - 1) * 0.24 + np.linspace(-0.07, 0.07, len(snr)) * (len(snr) > 1)
            ax_snr.scatter(xs, snr, color=cor, marker=mk, s=26, label=nome_m if i_c == 0 else None, zorder=3)
    ax_snr.axhline(limiar_snr, color="crimson", ls="--", lw=1.1, label=f"Limiar s/σ = {limiar_snr:.0f}")
    ax_snr.set_yscale("log")
    ax_snr.set_xticks(x_pos, [c.split("_")[0] for c, _ in cen_fig8])
    ax_snr.set(ylabel="s_i / σ_ruído (log; piso 10⁻²)", ylim=(5e-3, 400),
               title="SNR de cada direção do bloco oculto destacado (dourado)")
    ax_snr.legend(loc="lower left", ncol=2, fontsize=8)
    ax_snr.grid(True, axis="y", which="major", alpha=0.28)
    ax_snr.spines["top"].set_visible(False)
    ax_snr.spines["right"].set_visible(False)

    fig.suptitle(
        "Mecanismo de memória e limites físicos da junção dinâmica: cenários com a mesma estrutura de comparação",
        fontweight="bold",
    )
    fig.savefig(FIG_DIR / "08_exemplo_imagem_sinal_e_limites.png", dpi=180)
    plt.close(fig)

    print("Exemplo de imagem concluído com sucesso!")


if __name__ == "__main__":
    main()
