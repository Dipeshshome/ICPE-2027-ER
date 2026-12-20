#!/usr/bin/env python3
"""Concurrency sweep with batch-dependent per-token energy.

    python batch_sensitivity.py [--outdir DIR]

The main model holds e_prefill and e_decode at their batch-16 calibration values
while the attribution concurrency B is swept. Real per-token energy rises as the
batch shrinks. This script bounds that effect with the batching gains reported in
calibration_anchors.csv:

  ET-04  batch-16 vs batch-1 per-token gain, same source as the calibration:
         1.17x at 4K context (the reference context), 6.31x at 512 context
  AG-05  full-stack efficiency gain from continuous batching, 1 -> 16 req/s: 3.2x

Per-token energies (and the per-request fixed cost F) are multiplied by
g(B) = G ** ((ln 16 - ln B) / ln 16) for B < 16, and by 1 for B >= 16
(no further gain above the calibration batch; conservative for the crossover).
Writes results_batch_sensitivity.csv and checks the values quoted in the paper.
"""
import argparse, os, sys, dataclasses as dcs
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import agent_energy as ae
import reproduce as rp

HERE = os.path.dirname(os.path.abspath(__file__))
SCENARIOS = [("constant (paper reference)", 1.0),
             ("ET-04, 4K context", 1.17),
             ("AG-05, full system", 3.2),
             ("ET-04, 512 context", 6.31)]
BS = [1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64]


def gain(B, G):
    return 1.0 if B >= 16 else G ** ((np.log(16) - np.log(B)) / np.log(16))


def sweep():
    P = rp.Params(os.path.join(HERE, "parameters.csv"))
    anchors = pd.read_csv(os.path.join(HERE, "calibration_anchors.csv"))
    e_d, F = rp.calibrate(anchors)
    CTX = P.ints("kv_context_tokens")
    KV = ae.kv_mb_per_sequence(P.ints("kv_layers"), P.ints("kv_heads"),
                               P.ints("kv_head_dim"), CTX, P.ints("kv_dtype_bytes"))
    PAT = rp.load_patterns(os.path.join(HERE, "patterns.csv"), P)
    h, u = P.pair("op_cache_hit"), P.pair("op_occupancy")
    pat = dcs.replace(PAT["ReAct loop (12)"], cache_hit=h[0], residency="hbm", kv_mb=KV)
    rows = []
    for label, G in SCENARIOS:
        for B in BS:
            m = gain(B, G)
            sv = ae.Serving(name="ref", e_prefill=m * F / CTX, e_decode=m * e_d,
                            alpha_host=P.scalar("alpha_host"), p_idle_w=P.scalar("p_idle_w"),
                            pue=P.scalar("PUE"), sigma=P.scalar("sigma"), occupancy=u[0],
                            concurrency=B, setup_frac=P.scalar("setup_frac"), f_fixed_j=m * F,
                            e_transfer_j_per_mb=P.scalar("tau_j_per_mb"))
            r = ae.trajectory_energy(pat, sv)
            E = r["E_attempt"]
            rows.append(dict(scenario=label, gain_b1_vs_b16=G, B=B, E_attempt_J=E,
                             decode_pct=100 * r["E_decode"] / E,
                             agent_pct=100 * (r["E_prefill"] + r["E_idle"]) / E,
                             idle_pct=100 * r["E_idle"] / E))
    return pd.DataFrame(rows)


def crossover(df):
    out = {}
    for label, _ in SCENARIOS:
        s = df[df.scenario == label]
        hold = s[s.agent_pct > s.decode_pct]
        out[label] = int(hold.B.max()) if len(hold) else 0
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--outdir", default=".")
    a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)
    df = sweep()
    df.to_csv(os.path.join(a.outdir, "results_batch_sensitivity.csv"), index=False)
    bstar = crossover(df)
    expected = {"constant (paper reference)": 4, "ET-04, 4K context": 4,
                "AG-05, full system": 1, "ET-04, 512 context": 0}
    ok = True
    print(f"{'scenario':32s} {'largest B where agent > decode':>32s}  paper")
    for k, v in bstar.items():
        flag = "ok" if v == expected[k] else "FAIL"; ok &= flag == "ok"
        print(f"{k:32s} {v:>32d}  {expected[k]}  {flag}")
    b1 = df[df.B == 1].set_index("scenario")[["agent_pct", "decode_pct"]].round(1)
    print("\nAt B = 1 (agent-specific vs decode, %):"); print(b1.to_string())
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
