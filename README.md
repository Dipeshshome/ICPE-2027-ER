# Reproduction package

This package regenerates every number and figure in the submission *Energy Accounting for Agentic AI Systems: How KV-Cache Residency and Serving Concurrency Shape Where the Energy Goes (Work In Progress Paper)*. It runs from the parameter files and the measurement records included here.

## Run

    python reproduce.py --outdir out          # add --emit to dump numbers.json
    python batch_sensitivity.py --outdir out  # Table 4: batch-dependent per-token energy
    python wip_figures.py --results out --outdir out   # Figures 2-6 of the paper

You need Python 3.10 or later, plus numpy, pandas and matplotlib. Nothing else is required, and the run needs no network access. It takes about 90 seconds, plus a one-time matplotlib font-cache build on a fresh machine.

The script prints a CHECKS table. The table compares each regenerated value with the value the analysis reports, and the script exits non-zero if any check fails. A clean run ends with `95/95 checks reproduce the manuscript`. `final_run_log.txt` is a copy of such a run.

The CHECKS table covers the full analysis behind the paper. The six-page paper quotes a subset of these values, and every number it quotes is among the checked values.

**These checks show that the code agrees with the paper. That is reproducibility, not validity.** The measurement campaign in `measurements/` tests the model's functional form and anchors one of its parameters. No agent trajectory has been measured, so nothing in this package tests the component-level attribution against a measurement.

## Contents

| File | What it is |
|---|---|
| `agent_energy.py` | The accounting model: Equations (2) and (3) of the paper, the residency predicates and the sensitivity routines. |
| `parameters.csv` | Table 3 of the paper. Each parameter has a value, basis, anchor, status and caveat. |
| `patterns.csv` | Structural token counts for each agent pattern: steps, branches, agents, and decode and tool tokens per step. All are marked ASSUMED. |
| `calibration_anchors.csv` | 81 published values, each with units, hardware, method, a measured-or-estimated flag, source and caveat. Only two rows (ET-01, ET-02) enter the fit. The rest form an evidence table. |
| `reproduce.py` | Driver: runs the calibration and produces all results, figures and checks. |
| `batch_sensitivity.py` | Concurrency sweep with per-token energy that rises as the batch shrinks, bounded by the batching gains in anchors ET-04 and AG-05 (Table 4 and the dashed and dotted lines of Figure 3). It checks the crossover values quoted in the paper and exits non-zero if any differs. |
| `wip_figures.py` | Draws Figures 2 to 6 of the paper from the result files, using plain matplotlib. |
| `figures.py`, `figstyle.py` | The full analysis's own figures (`fig1`--`fig5`) and their style. |
| `measured.py` | Ingests the measurement campaign and fits E = F + m*n per session. It also computes the idle power and the frozen-predictor comparison. |
| `configurations.csv` | The reference configuration (H200 with Llama-3.2-1B, calibrated from the literature) and the measured configuration (T4 with Qwen2.5-1.5B). |
| `measurements/` | The raw measurement campaign (described below). |
| `final_run_log.txt` | Output of a clean run. |

## Correspondence with the paper

| Paper | Output of `reproduce.py` |
|---|---|
| Figure 1 (T4 measurements) | `fig5_measurement.*`, `results_measured_fits.csv`, `results_frozen_test.csv` |
| Figure 2 (cost decomposition) | `fig_wip2_decomposition.pdf`, `results_patterns.csv` |
| Figure 3 (concurrency) | `fig_wip3_concurrency.pdf`, `results_batch_sensitivity.csv` |
| Table 4 (batch dependence) | `results_batch_sensitivity.csv`; printed by `batch_sensitivity.py` |
| Figure 4 (growth with step count) | `fig_wip4_growth.pdf`, `results_scaling.csv` |
| Figure 5 (uncertainty, appendix) | `fig_wip5_uncertainty.pdf`, `results_sensitivity.csv`, `results_contour.csv`, `results_uncertainty.csv` |
| Figure 6 (strategies, appendix) | `fig_wip6_strategies.pdf`, `results_strategies.csv`, `results_breakeven.csv` |
| Section 3 boundary ladder | `results_boundaries.csv` |
| Calibration split phi | `results_phi.csv` |
| Measured-configuration estimates | `results_patterns_t4.csv` |

## Calibration

`calibrate()` reads anchors ET-01 and ET-02. They report energy per output token at 10 and at 512 output tokens for the same request configuration: Llama-3.2-1B on an H200, batch 16, 4K context. Writing total request energy as `F + m*n` gives a fixed cost `F = 68.74 J` per request and a marginal cost `m = 0.5857 J` per decode token. The prefill energy `e_p = (1-phi)*F/4096` is a nominal rate, not a measured per-token energy. `phi` sweeps the split between prefill and per-request setup, which two anchors at one context length cannot separate. Nothing else in the model is fitted.

The idle term is attributed at the calibration concurrency, `(1-u)*S*A*pi*t / B` with `B = 16`, because the per-token energies are already a per-request share of a device serving 16 requests. `B` is swept from 1 to 64.

## Limits

- **Every trajectory energy is an estimate.** Absolute magnitudes inherit a 1B-class model on an H200 at batch 16 and 4K context.
- **Four parameters have no anchor:** tool energy per call, stall time per step, KV-transfer energy and stall occupancy. Together they produce a 1.6x interval on energy per successful task, compared with 6.1x from model scale. Idle power is anchored by the T4 measurement and transferred to the reference accelerator by its fraction of TDP.
- **Group intervals are not nested.** Do not add them.
- **The headline is a regime statement.** At the reference configuration, the agent-specific sources exceed decode only for B <= 4 with per-token energy fixed at its batch-16 value. `batch_sensitivity.py` shows the crossover stays at B <= 4 with the calibration source's 1.17x batching gain at 4K context, moves to B = 1 with a 3.2x gain, and disappears with a 6.31x gain. Decode leads at B = 16 in every case. Over the declared (pi, t) ranges, they exceed decode in 8.7% of the box at OP-A with t log-spaced, 19.8% with t uniformly spaced, and nowhere at OP-B, OP-C or OP-D.
- **Which operating point and concurrency a deployment occupies is not measured.**
- **The calibration is extrapolated** up to about 9x beyond its 4K context, so prefill is understated at large step counts.

## Changing assumptions

The run reads every row of `parameters.csv` and `patterns.csv`. Every value the model consumes must have a row, and the run checks this in both directions. The checks compare results with the published configuration, so editing a row makes them fail. That failure is the intended signal that you have left the published configuration.

## Measurement campaign

`measurements/` holds the only data in this package that the authors produced. Everything else comes from the literature.

| File | What it is |
|---|---|
| `gpu_metadata.json` | Hardware, driver and library versions, seed, timestamp, design parameters, and the pre-registered predictor coefficients. |
| `gpu_idle_baseline.csv` | 126 power samples with the model resident and no work issued: 27.099 +/- 0.109 W, which is 38.7% of the T4's 70 W TDP. |
| `gpu_randomized_run_schedule.csv` | The randomised block schedule, generated before the runs. |
| `gpu_randomized_validation_run2.csv`, `..._run3.csv` | Two sessions of 60 generations each: 6 output lengths x 10 repeats, with order shuffled within each block. |
| `gpu_telemetry_samples_run2.csv`, `..._run3.csv` | The power, clock and temperature traces that the energies were integrated from. |
| `gpu_randomized_validation_summary.csv` | Per-length aggregates. |
| `gpu_loaded_warmup_summary.csv`, `gpu_loaded_warmup_telemetry.csv` | Warm-up generations and their stability criteria. |

Two earlier campaigns of 40 runs each are summarised from the campaign log. Their raw records are not included.

**Design.** Qwen2.5-1.5B-Instruct ran on one NVIDIA Tesla T4 at batch 1, with a fixed 4096-token prompt and explicit float16. Each session had 10 randomised blocks of 6 output lengths (64, 128, 192, 256, 320 and 512 tokens). The two sessions ran independently, about 30 minutes apart, after a warm-up. Board power was read from device telemetry and integrated by the trapezoidal rule over the recorded timestamps. The declared sampling interval was 0.2 s; the observed median is 0.247 s. All energies are device-only (boundary B1).

**What the campaign shows.**
1. E = F + m*n holds with R^2 = 0.9994 and 0.9998 over an eight-fold range of output length.
2. The slope replicates across the two sessions to within 0.1%.
3. The intercept of a frozen predictor from an earlier pilot is 2.41x too high, while its slope transfers to within 2.7%. The pilot did not record its numerical precision, so this comparison spans a protocol change. It is not a clean test of the two-point method.
4. Idle board power is 27.099 +/- 0.109 W.

**What it does not show.** The campaign covers one accelerator, one model, batch 1, the device boundary and single calls. It includes no agent trajectory, tool stall, cache hit or host total.
