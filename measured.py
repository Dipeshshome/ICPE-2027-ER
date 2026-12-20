"""Ingest the T4 measurement campaign and fit its energy model.

This is the ONLY place in the package where a per-token energy is obtained from
our own hardware rather than from the literature. Everything here is a
device-level (boundary B1) figure: GPU-reported power sampled at 5 Hz and
integrated by the trapezoidal rule, NOT whole-system wall energy. The host
term alpha remains unanchored by this campaign.

Design: 10 randomised blocks x 6 output lengths (64...512) x 1 run each, order
shuffled within block, 4096-token prompt held fixed, two independent
confirmatory sessions. Temperature and mean power are flat across lengths, so
the intercept is not contaminated by a thermal ramp.
"""
from __future__ import annotations
import json, os
import numpy as np, pandas as pd

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "measurements")
T4_TDP_W = 70.0          # Tesla T4 board TDP
H200_TDP_W = 700.0       # reference-configuration accelerator


def _p(f): return os.path.join(HERE, f)


def metadata() -> dict:
    with open(_p("gpu_metadata.json")) as fh:
        return json.load(fh)


def idle_power() -> dict:
    """Measured idle/static board power with the model resident and no work."""
    d = pd.read_csv(_p("gpu_idle_baseline.csv"))
    return {"mean_w": float(d.power_w.mean()), "sd_w": float(d.power_w.std()),
            "n": int(len(d)), "seconds": float(d.t_rel_s.max()),
            "sm_clock_mhz": float(d.sm_clock_mhz.iloc[0]),
            "utilisation_pct": float(d.utilization_gpu_pct.mean()),
            "fraction_of_tdp": float(d.power_w.mean() / T4_TDP_W)}


def run_frame(run: str) -> pd.DataFrame:
    """Per-generation records of one confirmatory session, with tidy names."""
    d = pd.read_csv(_p(f"gpu_randomized_validation_{run}.csv"))
    return d.rename(columns={"actual_output_tokens": "output_tokens",
                             "measured_gpu_energy_j": "energy_j",
                             "mean_sampled_gpu_power_w": "mean_power_w",
                             "mean_temperature_c": "temperature_c"})


def idle_frame() -> pd.DataFrame:
    return pd.read_csv(_p("gpu_idle_baseline.csv"))


def fit_run(run: str) -> dict:
    """OLS fit of E = F + m*n for one confirmatory session."""
    d = pd.read_csv(_p(f"gpu_randomized_validation_{run}.csv"))
    n = d.actual_output_tokens.values.astype(float)
    E = d.measured_gpu_energy_j.values.astype(float)
    A = np.vstack([np.ones_like(n), n]).T
    (F, m), *_ = np.linalg.lstsq(A, E, rcond=None)
    pred = F + m * n
    resid = E - pred
    dof = len(n) - 2
    se = np.sqrt((resid ** 2).sum() / dof * np.linalg.inv(A.T @ A).diagonal())
    r2 = 1 - (resid ** 2).sum() / ((E - E.mean()) ** 2).sum()
    return {"run": run, "F_j": float(F), "F_se": float(se[0]),
            "m_j_per_token": float(m), "m_se": float(se[1]), "r2": float(r2),
            "n_runs": int(len(d)), "lengths": sorted(d.requested_output_tokens.unique().tolist()),
            "mean_power_w": float(d.mean_sampled_gpu_power_w.mean()),
            "temp_min_c": float(d.mean_temperature_c.min()),
            "temp_max_c": float(d.mean_temperature_c.max())}


def telemetry_interval(run: str) -> dict:
    """Nominal vs observed telemetry sampling interval.

    The metadata declares 0.2 s. The observed median is ~0.247 s. Energies are
    unaffected (the trapezoidal integration uses the recorded timestamps, not
    the nominal interval), but the discrepancy is reported because a nominal
    rate is what a reader would otherwise assume.
    """
    t = pd.read_csv(_p(f"gpu_telemetry_samples_{run}.csv"))
    d = np.diff(t.t_rel_s.values)
    d = d[(d > 0) & (d < 5)]
    return {"run": run, "nominal_s": float(metadata()["sample_interval_seconds"]),
            "observed_median_s": float(np.median(d)),
            "observed_mean_s": float(d.mean()), "n_intervals": int(len(d))}


def campaign_log() -> pd.DataFrame:
    """All four randomised campaigns.

    R3 and R4 are recomputed from the raw per-generation records in
    measurements/. R1 and R2 are RECORDED VALUES ONLY: their raw files are not
    part of this package, so their MAPE is reproduced from the campaign log and
    is NOT recomputed here. The `recomputed` column says which is which.
    """
    rows = [{"campaign": "R1", "runs": 40, "lengths": "192-512 (4 levels)",
             "warmup": "2 short warm-ups", "mape_pct": 18.06, "recomputed": False},
            {"campaign": "R2", "runs": 40, "lengths": "192-512 (4 levels)",
             "warmup": "2 short warm-ups", "mape_pct": 18.37, "recomputed": False}]
    for camp, run, warm in (("R3", "run2", "5 short warm-ups, idle-state check"),
                            ("R4", "run3", "repeated 512-token loaded warm-ups, "
                                           "loaded-state criterion")):
        d = run_frame(run)
        pred = (metadata()["frozen_intercept_j"]
                + metadata()["frozen_slope_j_per_token"] * d.output_tokens)
        rows.append({"campaign": camp, "runs": int(len(d)),
                     "lengths": "64-512 (6 levels)", "warmup": warm,
                     "mape_pct": float((100 * (pred - d.energy_j).abs()
                                        / d.energy_j).mean()), "recomputed": True})
    return pd.DataFrame(rows)


def frozen_predictor_test() -> dict:
    """Compare the pre-registered pilot predictor against the FP16 campaigns.

    IMPORTANT, and the reason this is not called a validation: the frozen
    coefficients come from a pilot run under `torch_dtype="auto"`, with the
    resulting precision never recorded. Every campaign in this package loads
    the model with an explicit `torch_dtype=torch.float16`. The comparison
    therefore spans a documented protocol change and confounds calibration
    transfer with a precision change; it does not isolate either. Within its
    own protocol the pilot predicted a held-out 256-token condition to 0.30%.
    """
    """Pre-registered coefficients vs what the confirmatory sessions measure.

    The notebooks froze (F, m) BEFORE these sessions and explicitly forbade
    refitting them ("do NOT replace the frozen coefficients"). This is the
    result of that pre-registered test. The slope passes; the intercept does
    not, and the failure is large enough to be physically impossible for the
    sessions it was tested against.
    """
    md = metadata()
    F_frozen = float(md["frozen_intercept_j"])
    m_frozen = float(md["frozen_slope_j_per_token"])
    fits = [fit_run("run2"), fit_run("run3")]
    F_meas = float(np.mean([f["F_j"] for f in fits]))
    m_meas = float(np.mean([f["m_j_per_token"] for f in fits]))
    P = float(np.mean([f["mean_power_w"] for f in fits]))
    d = pd.read_csv(_p("gpu_randomized_validation_run3.csv"))
    dur64 = float(d[d.requested_output_tokens == 64].duration_seconds.mean())
    return {"same_precision_configuration": False,
            "pilot_dtype": "auto (precision not recorded)",
            "campaign_dtype": "torch.float16 (explicit)",
            "pilot_heldout_error_pct": 0.30,
            "F_frozen_j": F_frozen, "m_frozen_j_per_token": m_frozen,
            "F_measured_j": F_meas, "m_measured_j_per_token": m_meas,
            "F_ratio": F_frozen / F_meas, "m_ratio": m_frozen / m_meas,
            "mean_power_w": P,
            "frozen_implied_prefill_s": F_frozen / P,
            "measured_implied_prefill_s": F_meas / P,
            "measured_duration_64tok_s": dur64,
            # The decisive consistency check. A 64-token generation must take
            # at least (F + 64m)/P seconds at the measured mean power. With the
            # frozen intercept that lower bound EXCEEDS the measured duration,
            # so the frozen intercept cannot describe these sessions at all.
            "frozen_implied_total_64tok_s": (F_frozen + 64 * m_meas) / P,
            "measured_implied_total_64tok_s": (F_meas + 64 * m_meas) / P,
            "frozen_describes_these_runs":
                bool((F_frozen + 64 * m_meas) / P <= dur64)}


def t4_configuration() -> dict:
    """A fully self-consistent reference configuration in which e_p, e_d and
    pi are ALL measured here, at the concurrency they were measured at."""
    md = metadata()
    fits = [fit_run("run2"), fit_run("run3")]
    F = float(np.mean([f["F_j"] for f in fits]))
    m = float(np.mean([f["m_j_per_token"] for f in fits]))
    ctx = int(md["context_tokens"])
    return {"name": "T4/Qwen2.5-1.5B", "gpu": md["gpu_name"], "model": md["model_id"],
            "context_tokens": ctx, "concurrency": 1.0,
            "f_fixed_j": F, "e_prefill": F / ctx, "e_decode": m,
            "p_idle_w": idle_power()["mean_w"]}


def transferred_idle_power_w() -> float:
    """Idle power for the H200 reference, transferred from our T4 measurement
    by TDP fraction. THIS IS A TRANSFER ASSUMPTION, not a measurement of an
    H200: idle draw is dominated by static leakage and memory refresh, and an
    H200 carries far more HBM than a T4. It replaces an unsourced assumption
    with a measurement plus one stated extrapolation, which is weaker than a
    direct measurement and stronger than what the model had before."""
    return idle_power()["fraction_of_tdp"] * H200_TDP_W
