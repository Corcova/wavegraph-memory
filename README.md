# WaveGraph-Memory

Code and data for the study *Designing resonant wave networks so that a single
sensor can recover symbols lost to a blackout* (manuscript in preparation).

A stream of Gaussian pulses travels through a network of strings (a metric
graph). A single sensor on the output edge is switched off during a block of
`B` consecutive symbols. The question is how to design the network so that the
hidden symbols can still be reconstructed from what the sensor records after it
is switched back on. The answer studied here is a star: a passive junction that
transports the signal, plus `N_v` short stubs ending in mass–spring resonators
that store it.

## Requirements

The manuscript results were produced with Python 3.11.0, NumPy 2.4.6,
SciPy 1.17.1 and Matplotlib 3.11.0, pinned in `requirements.txt`:

```
pip install -r requirements.txt
```

Comments and console messages in the code are in Portuguese.

## Scripts

| Script | What it does | Main outputs |
|---|---|---|
| `wavegraph_sim.py` | Finite-difference solver for the string and for the Y junction with a dynamic (mass–spring–damper) vertex; Tikhonov solver. | library |
| `grafo_geral.py` | Finite-difference (leapfrog) solver for an arbitrary metric graph with dynamic vertices and absorbing (Mur) terminals. | library |
| `executar_estudo_1.py` | Baseline study of the Y junction: energy checks, passive vs dynamic junction, two-pulse separability, phase and noise tests. | `resultados/metricas_estudo_1.json`, figures 01–06 |
| `exemplo_transmissao_imagem.py` | 16×16 image transmitted through the Y junction; blackout scenarios A, B1, B2, C1, C2. | `resultados/metricas_exemplo_imagem.json`, figures 07–08 |
| `simulacao_c2_multivertice.py` | Reduced model (bank of resonators): capacity, phase and decay rules for a 5-symbol blackout. | `resultados/metricas_c2_multivertice.json`, figure 09 |
| `validacao_topologia_estrela.py` | Star design from `D(s) = 0` and validation on the full PDE; comparison of the four networks; stub-length sweep. | `resultados/metricas_topologia_estrela.json`, figure 10 |
| `tolerancia_fabricacao.py` | Fabrication tolerance (96 devices) and calibration modes; internal losses. | `resultados/metricas_tolerancia_fabricacao.json`, figure 11 |
| `estresse_modelo.py` | Stress tests E1–E8: noise, blackout length, symbol period, jitter, pulse width, drift, calibration restarts, image content. | `resultados/metricas_estresse_modelo.json`, figure 12 |
| `calibracao_multipulso.py` | Calibration with K averaged test pulses. | `resultados/metricas_calibracao_multipulso.json`, figure 13 |
| `recalculo_etapa2.py` | Final protocol: Tikhonov solved as an augmented least-squares system, effective operator `P⊥ Φ_OK` for `N_obs`, 30 paired noise seeds (1000–1029), median and IQR, union of C2 blocks, ablation. | `resultados/metricas_etapa2.json` |
| `recalculo_etapa2b.py` | Stub-length sweep and decay-rate sweep under the final protocol. | `resultados/metricas_etapa2b.json` |
| `fabricacao_50.py` | Fabrication tolerance with 50 devices per level and calibration modes. | `resultados/metricas_fabricacao_50.json` |
| `estrelas_gerais.py` | Stars with `(N_v, B)` = (2,3), (3,5), (4,7): design, PDE check and block sweep. Configurations can be passed as arguments, e.g. `python estrelas_gerais.py 2,3 4,7`; each is saved separately. | `resultados/metricas_estrela_{N}_{B}.json` |
| `deriva_30.py` | Post-calibration drift (common-mode in `k_v` and random in `m, k, ℓ`) on 8 devices with 5% fabrication error, under the final protocol (30 paired seeds, augmented solver). | `resultados/metricas_deriva_30.json` |
| `convergencia_edp.py` | Mesh convergence (Δx = 0.04, 0.02, 0.01 m). | `resultados/metricas_convergencia_edp.json` |
| `reduzido_efetivo.py` | Reduced modal model evaluated on the effective operator (prediction vs observed margin). | `resultados/metricas_reduzido_efetivo.json` |
| `figuras_artigo.py` | Network schematics and C2 reconstructions (supplement Fig. S1). | `figuras/artigo_fig1_topologias.pdf`, `figuras/artigo_fig2_reconstrucao_c2.pdf` |
| `figura_problema.py`, `figura_nos.py`, `figura_fluxo.py`, `figura_resultados.py` | Manuscript figures (problem setup, Vandermonde nodes, method overview, results). | `figuras/artigo_fig*.png` |

## Reproducing the results

Run from this folder, in this order (later scripts read the JSON written by
earlier ones):

```
python executar_estudo_1.py
python exemplo_transmissao_imagem.py
python simulacao_c2_multivertice.py
python validacao_topologia_estrela.py
python tolerancia_fabricacao.py
python estresse_modelo.py
python calibracao_multipulso.py
python recalculo_etapa2.py
python recalculo_etapa2b.py
python fabricacao_50.py
python estrelas_gerais.py
python deriva_30.py
python convergencia_edp.py
python reduzido_efetivo.py
python figuras_artigo.py
python figura_problema.py
python figura_nos.py
python figura_fluxo.py
python figura_resultados.py
```

All random draws use fixed seeds, so the metrics are deterministic. The noise
realizations of the final protocol use the paired seeds 1000–1029, and the
illustrative figures use the first of them. The PDE scripts run many
simulations in parallel and take from several minutes to about an hour on a
desktop machine; `estrelas_gerais.py` is faster when its three configurations
are run as separate processes.

Results are written to `resultados/` (JSON) and figures to `figuras/` (PNG).
The files in this repository are the outputs used in the manuscript.

## License

MIT. See `LICENSE`.
