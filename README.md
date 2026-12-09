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

Python 3.11 or later, with the packages in `requirements.txt`:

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
| `figuras_artigo.py` | Manuscript figures (IEEE format): network schematics and C2 reconstructions recomputed on the PDE. | `figuras/artigo_fig1_topologias.pdf`, `figuras/artigo_fig2_reconstrucao_c2.pdf` |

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
python figuras_artigo.py
```

All random draws use fixed seeds, so the metrics are deterministic. The last
three scripts run many PDE simulations in parallel and take from several
minutes to about half an hour on a desktop machine.

Results are written to `resultados/` (JSON) and figures to `figuras/` (PNG).
The files in this repository are the outputs used in the manuscript.

## License

MIT. See `LICENSE`.
