#!/usr/bin/env python3
"""Regenerate every number and figure in the paper from parameters.csv.

    python reproduce.py [--outdir DIR] [--emit]

Prints a CHECKS table against the figures quoted in the manuscript and exits
non-zero if any disagrees. --emit additionally dumps every regenerated value
to numbers.json. Requires numpy, pandas, matplotlib. No network.
"""
import argparse, json, os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, dataclasses as dcs
import matplotlib; matplotlib.use("Agg")
import agent_energy as ae
import measured

COMP = ['E_prefill','E_decode','E_host','E_tool','E_idle','E_facility']
ORD  = ['Single turn','Chain of thought','Extended thinking','Self-consistency 8',
        'Multi-agent (2x3)','ReAct loop (12)','Reflexion (24)']
OPS  = ['A','B','C','D']
OPLBL = {'A':'dedicated, state on accelerator', 'B':'shared, state evicted',
         'C':'shared, state offloaded',         'D':'shared, state retained'}


class Params:
    """parameters.csv reader that tracks consumption in BOTH directions."""
    def __init__(self, path="parameters.csv"):
        self.df = pd.read_csv(path); self._used = set()
    def _raw(self, s):
        hit = self.df.loc[self.df.symbol == s, "value"]
        if hit.empty:
            raise KeyError(f"parameters.csv has no row for {s!r} -- every value the "
                           f"model consumes must be declared with its provenance")
        self._used.add(s); return str(hit.iloc[0]).strip()
    def scalar(self, s): return float(self._raw(s))
    def ints(self, s):   return int(float(self._raw(s)))
    def pair(self, s):   return [float(x) for x in self._raw(s).split(';')]
    def assert_all_consumed(self):
        unused = sorted(set(self.df.symbol) - self._used)
        if unused:
            raise AssertionError("parameters.csv rows never read: " + ", ".join(unused))


def load_patterns(path, P):
    """Build Pattern objects from patterns.csv; no token count is hard-coded here."""
    pt = pd.read_csv(path)
    sysT, taskT = P.ints("sys_tokens"), P.ints("task_tokens")
    TOOL_J, STALL = P.scalar("tool_energy_j"), P.scalar("stall_s_per_step")
    out = {}
    for _, r in pt.iterrows():
        out[r["pattern"]] = ae.Pattern(
            r["pattern"], steps=int(r.steps), branches=int(r.branches),
            agents=int(r.agents), sys_tokens=sysT, task_tokens=taskT,
            decode_per_step=int(r.decode_per_step),
            tool_tokens_per_step=int(r.tool_tokens_per_step),
            tool_calls_per_step=float(r.tool_calls_per_step),
            tool_energy_j=TOOL_J if int(r.stalls) else 0.0,
            stall_s_per_step=STALL if int(r.stalls) else 0.0)
    return out


def calibrate(anchors):
    """Two-point fit of total request energy E = F + m*n at one request shape."""
    v = lambda a: float(str(anchors.loc[anchors.anchor_id == a, "value"].iloc[0]).strip())
    n1, n2, j1, j2 = 10, 512, v("ET-01"), v("ET-02")
    m = (n2*j2 - n1*j1) / (n2 - n1)
    F = n1*j1 - m*n1
    return m, F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="."); ap.add_argument("--emit", action="store_true")
    a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)
    out = lambda f: os.path.join(a.outdir, f)
    P = Params("parameters.csv")
    anchors = pd.read_csv("calibration_anchors.csv")
    e_d, F = calibrate(anchors)
    CTX  = P.ints("kv_context_tokens")
    PHI  = P.scalar("setup_frac")
    BATCH = P.scalar("concurrency")
    assert abs(P.scalar("e_prefill") - F/CTX) < 5e-4
    assert abs(P.scalar("e_decode")  - e_d) < 5e-4

    KV_MB = ae.kv_mb_per_sequence(P.ints("kv_layers"), P.ints("kv_heads"),
                                  P.ints("kv_head_dim"), CTX, P.ints("kv_dtype_bytes"))
    TAU = P.scalar("tau_j_per_mb")

    def mk(u, phi=PHI, B=BATCH, **kw):
        d = dict(name="ref", e_prefill=F/CTX, e_decode=e_d,
                 alpha_host=P.scalar("alpha_host"), p_idle_w=P.scalar("p_idle_w"),
                 pue=P.scalar("PUE"), sigma=P.scalar("sigma"), occupancy=u,
                 concurrency=B, setup_frac=phi, f_fixed_j=F,
                 e_transfer_j_per_mb=TAU)
        d.update(kw); return ae.Serving(**d)

    PAT = load_patterns("patterns.csv", P)
    _h, _u = P.pair("op_cache_hit"), P.pair("op_occupancy")
    RLOC = {'A':'hbm', 'B':'evicted', 'C':'offload', 'D':'hbm'}
    OP = {o: (_h[i], _u[i], RLOC[o]) for i, o in enumerate(OPS)}
    cfg = lambda p, o: dcs.replace(p, cache_hit=OP[o][0], residency=OP[o][2], kv_mb=KV_MB)

    # ---- patterns at every operating point --------------------------------
    rows = []
    for op in OPS:
        h, u, rloc = OP[op]; sv = mk(u)
        for k in ORD:
            pp = cfg(PAT[k], op)
            assert ae.residency_is_feasible(pp, sv), f"{op}/{k} infeasible residency"
            assert not ae.residency_is_dominated(pp, sv), f"{op}/{k} dominated"
            r = ae.trajectory_energy(pp, sv)
            rows.append({'op': op, 'pattern': k, **{c: r[c] for c in COMP},
                         'E_attempt': r['E_attempt']})
    res = pd.DataFrame(rows)
    for op in OPS:
        s = res[res.op == op]
        res.loc[res.op == op, 'x_single'] = (s.E_attempt/s.E_attempt.iloc[0]).values
    assert (res[COMP].sum(axis=1) - res.E_attempt).abs().max() < 1e-6
    res.to_csv(out("results_patterns.csv"), index=False)
    sh = {op: 100*res[res.op==op].set_index('pattern')[COMP]
                 .div(res[res.op==op].set_index('pattern').E_attempt, axis=0) for op in OPS}
    g = lambda op, pat, c: sh[op].loc[pat, c]
    E = lambda op, pat: res[(res.op==op)&(res.pattern==pat)].E_attempt.iloc[0]
    X = lambda op, pat: res[(res.op==op)&(res.pattern==pat)].x_single.iloc[0]
    agent_src = lambda op, pat: g(op,pat,'E_prefill') + g(op,pat,'E_idle')

    # ---- residency predicate behaviour ------------------------------------
    _mid = dcs.replace(PAT['ReAct loop (12)'], cache_hit=0.0, residency='evicted')
    assert ae.residency_is_feasible(_mid, mk(0.0))          # an operator can do it
    assert ae.residency_is_dominated(_mid, mk(0.0))         # but never should
    _off = cfg(PAT['ReAct loop (12)'], 'C')
    assert ae.residency_is_consistent(_off, mk(0.9))        # the old test rejected this
    _opd = cfg(PAT['ReAct loop (12)'], 'D')
    assert ae.residency_is_consistent(_opd, mk(0.9))        # shared fleet, state retained

    # ---- accounting-boundary ladder (Section 3.2) -------------------------
    lad = ae.boundary_ladder(cfg(PAT['ReAct loop (12)'], 'A'), mk(OP['A'][1]))
    pd.DataFrame([{'boundary': k, 'kJ': v/1e3} for k, v in lad.items()
                  if k != 'ratio_widest_narrowest']
                 + [{'boundary': 'ratio B1->B1_B5', 'kJ': lad['ratio_widest_narrowest']}]
                 ).to_csv(out("results_boundaries.csv"), index=False)

    # ---- step sweep -------------------------------------------------------
    Ss = np.arange(1, 41); sc = []
    for op in OPS:
        h, u, rloc = OP[op]; sv = mk(u)
        for S in Ss:
            r = ae.trajectory_energy(dcs.replace(cfg(PAT['ReAct loop (12)'], op),
                                                 steps=int(S)), sv)
            sc.append({'op': op, 'steps': int(S), 'E': r['E_attempt'],
                       'prefill_share': r['E_prefill']/r['E_attempt']})
    scal = pd.DataFrame(sc); scal.to_csv(out("results_scaling.csv"), index=False)
    expo = {op: np.polyfit(np.log(scal[(scal.op==op)&(scal.steps>=4)].steps),
                           np.log(scal[(scal.op==op)&(scal.steps>=4)].E), 1)[0] for op in OPS}

    # ---- concurrency sweep: the regime the headline describes -------------
    con = []
    for B in [1,2,3,4,6,8,12,16,24,32,48,64]:
        for op in OPS:
            h,u,rloc = OP[op]
            r = ae.trajectory_energy(cfg(PAT['ReAct loop (12)'], op), mk(u, B=B))
            con.append({'B': B, 'op': op, 'E_attempt': r['E_attempt'],
                        'idle_pct': 100*r['E_idle']/r['E_attempt'],
                        'decode_pct': 100*r['E_decode']/r['E_attempt'],
                        'agent_pct': 100*(r['E_prefill']+r['E_idle'])/r['E_attempt']})
    conc = pd.DataFrame(con); conc.to_csv(out("results_concurrency.csv"), index=False)
    # largest integer B at OP-A for which agent-specific sources still exceed decode
    _a = conc[conc.op=='A']
    _hold = _a[_a.agent_pct > _a.decode_pct]
    B_star = int(_hold.B.max()) if len(_hold) else 0

    # ---- what the OP-A -> OP-C saving is actually made of ------------------
    EA = E('A','ReAct loop (12)')
    E_occ_only = ae.trajectory_energy(cfg(PAT['ReAct loop (12)'], 'D'),
                                      mk(0.9))['E_attempt']   # hbm, u=0.9
    E_offload  = E('C','ReAct loop (12)')
    sav_total   = 100*(1 - E_offload/EA)
    sav_occ     = 100*(1 - E_occ_only/EA)
    sav_mech    = sav_total - sav_occ

    # ---- strategies at OP-A ------------------------------------------------
    base_p, base_sv = cfg(PAT['ReAct loop (12)'], 'A'), mk(OP['A'][1])
    E0 = ae.trajectory_energy(base_p, base_sv)['E_attempt']
    SPEC_RATIO = ((1.0 + P.scalar("spec_draft_per_pass")*P.scalar("spec_draft_cost_ratio"))
                  / P.scalar("spec_acceptance"))
    QX, DVFS = P.scalar("quant_decode_x"), P.scalar("dvfs_factor")
    RFRAC, SMALL_ED = P.scalar("route_frac"), P.scalar("small_model_e_decode")
    CEV, CTOK = P.ints("compact_every"), P.ints("compact_summary_tokens")
    nm = {'offload':'Release stalled capacity, offloading state',
          'release':'Release stalled capacity, evicting state',
          'compact':f'Transcript compaction (every {CEV})',
          'spec':f'Speculative decoding (energy ratio {SPEC_RATIO:.2f})',
          'quant':f'4-bit quantisation ({QX:g}x, decode only)',
          'dvfs':f'Kernel-level DVFS ({100*(1-DVFS):.1f}%)',
          'route':f'Route {RFRAC:.0%} of calls to a small model'}
    def apply(ss):
        p, sv, kw = base_p, base_sv, {}
        for s in ss:
            if s == 'offload':
                p  = dcs.replace(p, residency='offload'); sv = dcs.replace(sv, occupancy=0.9)
            elif s == 'release':
                p  = dcs.replace(p, cache_hit=0.0, residency='evicted')
                sv = dcs.replace(sv, occupancy=0.9)
            elif s == 'compact': p = dcs.replace(p, summarise_every=CEV, summary_tokens=CTOK)
            elif s == 'spec':  sv = dcs.replace(sv, e_decode=sv.e_decode*SPEC_RATIO)
            elif s == 'quant': sv = dcs.replace(sv, e_decode=sv.e_decode/QX)
            elif s == 'dvfs':  sv = dcs.replace(sv, e_prefill=sv.e_prefill*DVFS,
                                                e_decode=sv.e_decode*DVFS)
            elif s == 'route': kw = {'sv_small': dcs.replace(sv, e_decode=SMALL_ED),
                                     'small_frac': RFRAC}
        assert ae.residency_is_feasible(p, sv), ss
        assert not ae.residency_is_dominated(p, sv), ss
        return ae.trajectory_energy(p, sv, **kw)['E_attempt']
    srow, cum = [], []
    for s in ['offload','release','compact','spec','quant','dvfs','route']:
        ei = apply([s]); inc = (s != 'release')
        if inc: cum.append(s)
        srow.append({'strategy': nm[s], 'E_alone': ei, 'saving_alone_pct': 100*(1-ei/E0),
                     'in_cumulative': inc,
                     'saving_cumulative_pct': 100*(1-apply(cum)/E0) if inc else float('nan')})
    strat = pd.DataFrame(srow); strat.to_csv(out("results_strategies.csv"), index=False)
    cum_ev = []
    for s in ['release','compact','spec','quant','dvfs','route']:
        cum_ev.append(s)
    cum_evict_final = 100*(1-apply(cum_ev)/E0)
    f_i = strat.loc[strat.in_cumulative,'saving_alone_pct'].values/100.0
    sum_alone   = 100*f_i.sum()
    indep_null  = 100*(1 - np.prod(1 - f_i))      # the informative null
    delivered   = strat.saving_cumulative_pct.dropna().iloc[-1]
    tau_be = TAU; _Eev = apply(['release'])
    while ae.trajectory_energy(dcs.replace(base_p, residency='offload'),
                               dcs.replace(base_sv, occupancy=0.9,
                                           e_transfer_j_per_mb=tau_be))['E_attempt'] < _Eev:
        tau_be *= 1.01

    # ---- uncertainty -------------------------------------------------------
    ref_s = dcs.replace(cfg(PAT['ReAct loop (12)'], 'A'),
                        success_rate=P.scalar("success_rate"))
    SV_R = {'e_decode':(0.27,0.72,1,'Marginal decode energy'),
            'e_prefill':(0.0084,F/CTX,1,'Prefill energy per token'),
            'alpha_host':(0.695,0.818,0,'Host overhead share'),
            'pue':(1.08,1.29,0,'Facility PUE'),
            'sigma':(1.,8.6,1,'Model-scale multiplier'),
            'p_idle_w':(27.1,400.,1,'Idle reserved power (measured + transfer)'),
            'e_transfer_j_per_mb':(0.0,2.32,0,'KV transfer energy (unanchored)'),
            'occupancy':(0.0,1.0,0,'Stall occupancy (unanchored)'),
            'concurrency':(1.,64.,1,'Concurrency'),
            'setup_frac':(0.0,1.0,0,'Setup/prefill split of F')}
    PT_R = {'tool_energy_j':(2.,200.,1,'Tool energy per call (unanchored)'),
            'stall_s_per_step':(0.5,10.,1,'Stall per step (unanchored)')}
    unc = ([ae.Unc(k,v[0],v[1],v[3],bool(v[2])) for k,v in SV_R.items()]
           + [ae.Unc(k,v[0],v[1],v[3],bool(v[2])) for k,v in PT_R.items()])
    sens = pd.DataFrame(ae.oat(ref_s, mk(OP['A'][1]), unc, pat_fields=tuple(PT_R)))
    sens.to_csv(out("results_sensitivity.csv"), index=False)

    ALLK = list(SV_R) + list(PT_R)
    def mc(sv_keys, pt_keys, n=6000, seed=13):
        # Common random numbers: each parameter draws from its OWN generator,
        # so the draws for a parameter are identical in every subset and the
        # analyses are properly nested. A shared stream makes a subset's
        # interval depend on how many other parameters were drawn before it.
        def dr(key, lo, hi, lg):
            rg = np.random.default_rng(seed + 1000*ALLK.index(key))
            return (np.exp(rg.uniform(np.log(max(lo,1e-12)), np.log(hi), n))
                    if lg else rg.uniform(lo, hi, n))
        ds = {k: dr(k, *SV_R[k][:3]) for k in sv_keys}
        dp = {k: dr(k, *PT_R[k][:3]) for k in pt_keys}
        o = np.empty(n)
        for i in range(n):
            pp = dcs.replace(ref_s, **{k: float(v[i]) for k,v in dp.items()})
            ss = dcs.replace(mk(OP['A'][1]), **{k: float(v[i]) for k,v in ds.items()})
            # the cache hit rate is NOT sampled: it is set by the residency
            # location, and every draw must satisfy the residency constraint
            assert ae.residency_is_feasible(pp, ss)
            o[i] = ae.epst(pp, ss)
        q = np.percentile(o,[5,50,95]); return o, q, q[2]/q[0]
    # pi moved from UNAN to ANCH in this revision: it is no longer an
    # assumption with no source but a transfer of our own measurement.
    ANCH = ['e_decode','e_prefill','alpha_host','pue','sigma','p_idle_w']
    UNAN = ['e_transfer_j_per_mb','occupancy']
    STRU = ['concurrency','setup_frac']
    mc_all, q_all, r_all = mc(ANCH+UNAN+STRU, list(PT_R))
    _,_, r_unan = mc(UNAN, list(PT_R))
    _,_, r_sig  = mc(['sigma'], [])
    _,_, r_conc = mc(['concurrency'], [])
    pd.DataFrame([{'analysis':'all twelve','p5_kJ':q_all[0]/1e3,'median_kJ':q_all[1]/1e3,
                   'p95_kJ':q_all[2]/1e3,'p95_over_p5':r_all},
                  {'analysis':'NOTE','p95_over_p5':float('nan'),
                   'note':'Group intervals are NOT nested: the reference configuration '
                          'sits at an endpoint of several declared ranges (sigma=1 is the '
                          'minimum, B=16 is near the maximum), so adding a group can raise '
                          'the 5th percentile and narrow the ratio.'},
                  {'analysis':'four unanchored alone','p95_over_p5':r_unan},
                  {'analysis':'model scale alone','p95_over_p5':r_sig},
                  {'analysis':'concurrency alone','p95_over_p5':r_conc}]
                 ).to_csv(out("results_uncertainty.csv"), index=False)

    # ---- (pi, t) region, over the DECLARED ranges, both sampling measures --
    PI_LO, PI_HI, T_LO, T_HI, NG = 27.1, 400.0, 0.5, 10.0, 24
    grid, hold = [], {}
    for measure in ('log','linear'):
        tgrid = (np.logspace(np.log10(T_LO), np.log10(T_HI), NG) if measure=='log'
                 else np.linspace(T_LO, T_HI, NG))
        for op in OPS:
            h,u,rloc = OP[op]; m = []
            for pi in np.linspace(PI_LO, PI_HI, NG):
                for t in tgrid:
                    r = ae.trajectory_energy(
                        dcs.replace(cfg(PAT['ReAct loop (12)'], op), stall_s_per_step=float(t)),
                        mk(u, p_idle_w=float(pi)))
                    mg = 100*(r['E_prefill']+r['E_idle']-r['E_decode'])/r['E_attempt']
                    m.append(mg > 0)
                    if measure=='log':
                        grid.append({'op':op,'pi':pi,'t':t,'margin':mg})
            hold[(op,measure)] = 100*np.mean(m)
    gr = pd.DataFrame(grid); gr.to_csv(out("results_contour.csv"), index=False)

    # ---- break-even --------------------------------------------------------
    p_agent = P.scalar("success_rate")
    be = []
    for op in OPS:
        h,u,rloc = OP[op]; sv = mk(u)
        e1 = ae.trajectory_energy(cfg(PAT['Single turn'], op), sv)['E_attempt']
        for k in ORD:
            if k == 'Single turn': continue
            be.append({'op':op,'pattern':k,
                       'k_x': ae.trajectory_energy(cfg(PAT[k], op), sv)['E_attempt']/e1})
    bed = pd.DataFrame(be); bed.to_csv(out("results_breakeven.csv"), index=False)
    kx = lambda op,pat: bed[(bed.op==op)&(bed.pattern==pat)].k_x.iloc[0]
    # Rather than assume a single-turn success rate -- which no source gives and
    # which an earlier version left as the unquantified phrase "approximately
    # zero" -- report the DERIVED threshold: the pattern improves energy per
    # successful task over a single turn exactly when the single turn's success
    # rate falls below p_agent / k. This is falsifiable against any future
    # measurement and needs no assumed parameter.
    bed['breakeven_p_single'] = p_agent / bed.k_x
    bed.to_csv(out("results_breakeven.csv"), index=False)
    bep = lambda op,pat: bed[(bed.op==op)&(bed.pattern==pat)].breakeven_p_single.iloc[0]

    # ---- multi-agent plausibility check: the grid search, made replayable --
    # Reported against the single turn, the "non-agentic baseline" the
    # comparison source uses. The 1x3 single-agent ratio is carried too so a
    # reader can see the figure under either baseline.
    base_ma = ae.trajectory_energy(cfg(PAT['Single turn'], 'A'), mk(OP['A'][1]))['E_attempt']
    base_1x3 = ae.trajectory_energy(cfg(PAT['Single-agent (1x3)'], 'A'),
                                    mk(OP['A'][1]))['E_attempt']
    ma_grid = []
    for A in (2,3,4):
        for R in (2,3,4,5):
            p = dcs.replace(PAT['Multi-agent (2x3)'], agents=A, steps=R)
            _e = ae.trajectory_energy(cfg(p,'A'), mk(OP['A'][1]))['E_attempt']
            ma_grid.append({'workers':A,'rounds':R,
                            'x_single_turn': _e/base_ma,
                            'x_single_agent_3step': _e/base_1x3})
    mag = pd.DataFrame(ma_grid); mag.to_csv(out("results_multiagent_grid.csv"), index=False)
    MA_TARGET = 6.36
    ma_sel = mag[(mag.workers==2)&(mag.rounds==3)].x_single_turn.iloc[0]
    ma_within25 = int((abs(mag.x_single_turn-MA_TARGET)/MA_TARGET <= 0.25).sum())

    # ---- phi sensitivity: component shares at both ends of the split -------
    phi_rows = []
    for phi in (0.0, 0.3, 1.0):
        r = ae.trajectory_energy(cfg(PAT['ReAct loop (12)'], 'A'), mk(OP['A'][1], phi=phi))
        phi_rows.append({'phi':phi,'E_attempt':r['E_attempt'],
                         'prefill_pct':100*r['E_prefill']/r['E_attempt'],
                         'decode_pct':100*r['E_decode']/r['E_attempt'],
                         'idle_pct':100*r['E_idle']/r['E_attempt']})
    phid = pd.DataFrame(phi_rows); phid.to_csv(out("results_phi.csv"), index=False)

    # ---- single-turn plausibility check ------------------------------------
    st = ae.Pattern("plausibility", steps=1, sys_tokens=1000, task_tokens=0,
                    decode_per_step=300)
    E_st = ae.trajectory_energy(st, mk(0.0))['E_attempt']
    wh_st = E_st/3600.0; prod_median = 0.24

    # ---- the measured configuration -----------------------------------------
    MEAS_IDLE = measured.idle_power()
    MEAS_FIT2, MEAS_FIT3 = measured.fit_run("run2"), measured.fit_run("run3")
    MEAS_FROZEN = measured.frozen_predictor_test()
    CAMPAIGNS = measured.campaign_log()
    TELINT = measured.telemetry_interval('run3')
    T4 = measured.t4_configuration()
    PI_TRANSFER = measured.transferred_idle_power_w()
    assert abs(P.scalar("p_idle_w") - PI_TRANSFER) < 1.0, \
        "parameters.csv p_idle_w must equal the TDP-fraction transfer of our T4 measurement"

    def mk_t4(u, B=None, **kw):
        d = dict(name="T4", e_prefill=T4["e_prefill"], e_decode=T4["e_decode"],
                 alpha_host=P.scalar("alpha_host"), p_idle_w=T4["p_idle_w"],
                 pue=P.scalar("PUE"), sigma=1.0, occupancy=u,
                 concurrency=T4["concurrency"] if B is None else float(B),
                 setup_frac=PHI, f_fixed_j=T4["f_fixed_j"], e_transfer_j_per_mb=TAU)
        d.update(kw); return ae.Serving(**d)

    t4rows = []
    for op in OPS:
        h, u, rloc = OP[op]; sv = mk_t4(u)
        for k in ORD:
            r = ae.trajectory_energy(cfg(PAT[k], op), sv)
            t4rows.append({'op': op, 'pattern': k, **{c: r[c] for c in COMP},
                           'E_attempt': r['E_attempt']})
    t4res = pd.DataFrame(t4rows)
    for op in OPS:
        s_ = t4res[t4res.op == op]
        t4res.loc[t4res.op == op, 'x_single'] = (s_.E_attempt/s_.E_attempt.iloc[0]).values
    t4res.to_csv(out("results_patterns_t4.csv"), index=False)
    t4sh = {op: 100*t4res[t4res.op==op].set_index('pattern')[COMP]
                  .div(t4res[t4res.op==op].set_index('pattern').E_attempt, axis=0) for op in OPS}
    gt4 = lambda op,pat,c: t4sh[op].loc[pat,c]
    Et4 = lambda op,pat: t4res[(t4res.op==op)&(t4res.pattern==pat)].E_attempt.iloc[0]

    # growth exponents on the measured configuration: do the STRUCTURAL results hold?
    t4sc = []
    for op in OPS:
        h,u,rloc = OP[op]; sv = mk_t4(u)
        for S in Ss:
            r = ae.trajectory_energy(dcs.replace(cfg(PAT['ReAct loop (12)'], op),
                                                 steps=int(S)), sv)
            t4sc.append({'op':op,'steps':int(S),'E':r['E_attempt']})
    t4scal = pd.DataFrame(t4sc)
    t4expo = {op: np.polyfit(np.log(t4scal[(t4scal.op==op)&(t4scal.steps>=4)].steps),
                             np.log(t4scal[(t4scal.op==op)&(t4scal.steps>=4)].E), 1)[0]
              for op in OPS}

    # regime boundary on both configurations
    def bstar(mkfn):
        best = 0
        for B in range(1, 65):
            r = ae.trajectory_energy(cfg(PAT['ReAct loop (12)'], 'A'), mkfn(OP['A'][1], B=B))
            if r['E_prefill'] + r['E_idle'] > r['E_decode']: best = B
        return best
    B_star_ref = bstar(lambda u, B: mk(u, B=float(B)))
    B_star_t4  = bstar(lambda u, B: mk_t4(u, B=B))
    # idle power that would be needed at B=16 for the agent sources to lead
    lo, hi = 1.0, 1e6
    for _ in range(80):
        mid = (lo+hi)/2
        r = ae.trajectory_energy(cfg(PAT['ReAct loop (12)'], 'A'), mk(OP['A'][1], p_idle_w=mid))
        if r['E_prefill']+r['E_idle'] > r['E_decode']: hi = mid
        else: lo = mid
    PI_NEEDED_AT_B16 = hi
    pd.DataFrame([{**MEAS_FIT2}, {**MEAS_FIT3}]).to_csv(out("results_measured_fits.csv"), index=False)
    pd.DataFrame([MEAS_FROZEN]).to_csv(out("results_frozen_test.csv"), index=False)
    CAMPAIGNS.to_csv(out("results_campaigns.csv"), index=False)

    P.assert_all_consumed()
    import figures; figures.make_all(a.outdir, res, scal, strat, sens, mc_all, q_all,
                                     gr, bed, expo, conc, OPS, OPLBL,
                                     pi_ref=P.scalar('p_idle_w'),
                                     t_ref=P.scalar('stall_s_per_step'))

    N = dict(F=F, e_p=F/CTX, e_d=e_d, ratio=e_d/(F/CTX), KV_MB=KV_MB,
             B_star=B_star, sav_total=sav_total, sav_occ=sav_occ, sav_mech=sav_mech,
             sum_alone=sum_alone, indep_null=indep_null, delivered=delivered,
             cum_evict=cum_evict_final, tau_be=tau_be, spec_ratio=SPEC_RATIO,
             r_all=r_all, p5=q_all[0]/1e3, p95=q_all[2]/1e3,
             r_unan=r_unan, r_sig=r_sig, r_conc=r_conc,
             hold={f"{o}_{m}": hold[(o,m)] for o in OPS for m in ('log','linear')},
             expo={o: expo[o] for o in OPS},
             E={o: {p: E(o,p) for p in ORD} for o in OPS},
             X={o: {p: X(o,p) for p in ORD} for o in OPS},
             shares={o: {p: {c: g(o,p,c) for c in COMP} for p in ORD} for o in OPS},
             agent_src={o: {p: agent_src(o,p) for p in ORD} for o in OPS},
             ladder={k: v for k,v in lad.items()},
             kx={o: {p: kx(o,p) for p in ORD if p!='Single turn'} for o in OPS},
             bep={o: {p: bep(o,p) for p in ORD if p!='Single turn'} for o in OPS},
             p_agent=p_agent,
             ma_sel=ma_sel, ma_min=float(mag.x_single_turn.min()),
             ma_max=float(mag.x_single_turn.max()), ma_within25=ma_within25,
             ma_npoints=len(mag), E_single_turn_Wh=wh_st,
             prod_ratio=prod_median/wh_st,
             sigma_match=prod_median/wh_st,
             phi=phid.to_dict('records'))
    if a.emit:
        with open(out("numbers.json"),"w") as f: json.dump(N, f, indent=1, default=float)

    checks = [
      # --- calibration -----------------------------------------------------
      ("fixed per-request energy F (J)", F, 68.74, 0.01),
      ("e_prefill at phi=0 (J/token)", F/CTX, 0.0168, 0.0005),
      ("e_decode (J/token)", e_d, 0.5857, 0.0005),
      ("decode:prefill per-token ratio", e_d/(F/CTX), 34.9, 0.1),
      ("KV state per sequence at 4K (MB)", KV_MB, 134.2, 0.1),
      # --- accounting-boundary ladder (Sec. 3.2) ---------------------------
      ("B1 only, ReAct(12) at OP-A (kJ)", lad['B1']/1e3, 2.08, 0.01),
      ("B1+B2 (kJ)", lad['B1_B2']/1e3, 3.52, 0.01),
      ("B1+B2+B3 (kJ)", lad['B1_B3']/1e3, 3.93, 0.01),
      ("B1-B5 (kJ)", lad['B1_B5']/1e3, 4.54, 0.01),
      ("boundary ladder widest/narrowest", lad['ratio_widest_narrowest'], 2.19, 0.01),
      # --- pattern decomposition -------------------------------------------
      ("OP-A ReAct(12) energy (kJ)", E('A','ReAct loop (12)')/1e3, 4.54, 0.01),
      ("OP-A ReAct(12) multiple of single turn", X('A','ReAct loop (12)'), 12.1, 0.1),
      ("OP-A ReAct(12) decode share (%)", g('A','ReAct loop (12)','E_decode'), 38.7, 0.1),
      ("OP-A ReAct(12) prefill share (%)", g('A','ReAct loop (12)','E_prefill'), 7.0, 0.1),
      ("OP-A ReAct(12) idle share (%)", g('A','ReAct loop (12)','E_idle'), 9.0, 0.1),
      ("OP-A ReAct(12) agent-specific C2+C5 (%)", agent_src('A','ReAct loop (12)'), 16.0, 0.1),
      ("OP-B ReAct(12) energy (kJ)", E('B','ReAct loop (12)')/1e3, 6.09, 0.01),
      ("OP-B ReAct(12) prefill share (%)", g('B','ReAct loop (12)','E_prefill'), 22.65, 0.1),
      ("OP-C ReAct(12) energy (kJ)", E('C','ReAct loop (12)')/1e3, 4.18, 0.01),
      ("OP-D ReAct(12) energy (kJ)", E('D','ReAct loop (12)')/1e3, 4.14, 0.01),
      ("OP-A Reflexion(24) energy (kJ)", E('A','Reflexion (24)')/1e3, 9.49, 0.01),
      ("OP-B Reflexion(24) energy (kJ)", E('B','Reflexion (24)')/1e3, 16.43, 0.02),
      # --- concurrency: the regime the headline describes -------------------
      ("largest integer B at which C2+C5 still exceed decode", float(B_star), 4.0, 0.0),
      ("OP-A ReAct(12) idle share at B=1 (%)",
       float(conc[(conc.op=='A')&(conc.B==1)].idle_pct.iloc[0]), 58.14, 0.1),
      ("OP-A ReAct(12) decode share at B=1 (%)",
       float(conc[(conc.op=='A')&(conc.B==1)].decode_pct.iloc[0]), 15.71, 0.1),
      # --- what the OP-A -> OP-C saving is made of --------------------------
      ("OP-A->OP-C saving, total (%)", sav_total, 8.01, 0.05),
      ("  attributable to occupancy (pp)", sav_occ, 8.78, 0.05),
      ("  attributable to the offload mechanism (pp)", sav_mech, -0.82, 0.05),
      # --- growth ------------------------------------------------------------
      ("growth exponent OP-A", expo['A'], 1.06, 0.01),
      ("growth exponent OP-B", expo['B'], 1.40, 0.01),
      ("growth exponent OP-C", expo['C'], 1.06, 0.01),
      ("growth exponent OP-D", expo['D'], 1.06, 0.01),
      ("OP-B prefill share at S=40 (%)", 100*scal[(scal.op=='B')&(scal.steps==40)].prefill_share.iloc[0], 36.7, 0.2),
      ("OP-A prefill share at S=40 (%)", 100*scal[(scal.op=='A')&(scal.steps==40)].prefill_share.iloc[0], 11.6, 0.2),
      # --- strategies ---------------------------------------------------------
      ("speculative decoding energy ratio (1+kc)/a", SPEC_RATIO, 0.70, 0.01),
      ("release by offloading state (%)", strat.saving_alone_pct.iloc[0], 8.01, 0.05),
      ("release by evicting state (%)", strat.saving_alone_pct.iloc[1], -34.1, 0.2),
      ("sum of individual savings (%)", sum_alone, 115.5, 0.2),
      ("independent-multiplicative null (%)", indep_null, 75.6, 0.2),
      ("delivered cumulative saving (%)", delivered, 57.2, 0.2),
      ("cumulative saving, evicting variant (%)", cum_evict_final, 38.3, 0.2),
      ("tau at which offload loses to evict (J/MB)", tau_be, 0.56, 0.02),
      # --- uncertainty ---------------------------------------------------------
      ("MC p5 (kJ)", q_all[0]/1e3, 32.5, 0.3),
      ("MC p95 (kJ)", q_all[2]/1e3, 239.9, 2.0),
      ("MC p95/p5, all twelve", r_all, 7.39, 0.05),
      ("interval from model scale alone", r_sig, 6.12, 0.05),
      ("interval from concurrency alone", r_conc, 2.36, 0.05),
      ("interval from the four unanchored alone", r_unan, 1.59, 0.02),
      ("headline holds in x% of declared (pi,t) box, OP-A, log-t", hold[('A','log')], 8.7, 0.1),
      ("headline holds in x% of declared (pi,t) box, OP-A, linear-t",
       hold[('A','linear')], 19.79, 0.1),
      ("headline holds in x% of declared box, OP-B", hold[('B','log')], 0.0, 0.1),
      ("headline holds in x% of declared box, OP-C", hold[('C','log')], 0.0, 0.1),
      # --- break-even -----------------------------------------------------------
      ("break-even multiple, ReAct(12) at OP-A", kx('A','ReAct loop (12)'), 12.13, 0.05),
      ("break-even multiple, Reflexion(24) at OP-A", kx('A','Reflexion (24)'), 25.35, 0.05),
      ("single-turn success below which ReAct(12) wins (%)",
       100*bep('A','ReAct loop (12)'), 1.19, 0.02),
      ("single-turn success below which Reflexion(24) wins (%)",
       100*bep('A','Reflexion (24)'), 0.57, 0.02),
      # --- phi: the unidentified setup/prefill split -----------------------------
      ("ReAct(12) at OP-A, phi=1 (kJ)", float(phid[phid.phi==1.0].E_attempt.iloc[0])/1e3, 5.48, 0.01),
      ("prefill share at phi=1 (%)", float(phid[phid.phi==1.0].prefill_pct.iloc[0]), 15.1, 0.1),
      # --- plausibility checks ----------------------------------------------------
      ("single-turn plausibility estimate (Wh)", wh_st, 0.0988, 0.002),
      ("ratio to the production median", prod_median/wh_st, 2.43, 0.02),
      ("multi-agent (2x3) multiple of a single turn", ma_sel, 12.28, 0.05),
      ("multi-agent grid span, low", float(mag.x_single_turn.min()), 8.22, 0.05),
      ("multi-agent grid span, high", float(mag.x_single_turn.max()), 34.81, 0.05),
      ("multi-agent grid points within 25% of the measured 6.36x",
       float(ma_within25), 0.0, 0.0),
      # --- OUR OWN MEASUREMENT CAMPAIGN (T4 / Qwen2.5-1.5B, batch 1) --------
      ("measured idle power, Tesla T4 (W)", MEAS_IDLE["mean_w"], 27.10, 0.05),
      ("measured idle, fraction of T4 TDP", MEAS_IDLE["fraction_of_tdp"], 0.387, 0.002),
      ("idle transferred to the H200 reference (W)", PI_TRANSFER, 271.0, 0.5),
      ("measured fit run2, intercept F (J)", MEAS_FIT2["F_j"], 136.85, 0.05),
      ("measured fit run2, slope m (J/token)", MEAS_FIT2["m_j_per_token"], 3.1999, 0.001),
      ("measured fit run2, R2", MEAS_FIT2["r2"], 0.99940, 0.0001),
      ("measured fit run3, intercept F (J)", MEAS_FIT3["F_j"], 140.94, 0.05),
      ("measured fit run3, slope m (J/token)", MEAS_FIT3["m_j_per_token"], 3.1962, 0.001),
      ("measured fit run3, R2", MEAS_FIT3["r2"], 0.99980, 0.0001),
      ("pilot/campaign intercept ratio (ACROSS a precision change)",
       MEAS_FROZEN["F_ratio"], 2.411, 0.005),
      ("pilot/campaign slope ratio (ACROSS a precision change)",
       MEAS_FROZEN["m_ratio"], 1.027, 0.005),
      ("pilot and campaigns share a precision configuration (1=yes)",
       float(MEAS_FROZEN["same_precision_configuration"]), 0.0, 0.0),
      ("pilot's own held-out 256-token error (%)",
       MEAS_FROZEN["pilot_heldout_error_pct"], 0.30, 0.01),
      ("pilot predictor implies this long for 64 tokens (s)",
       MEAS_FROZEN["frozen_implied_total_64tok_s"], 8.14, 0.02),
      ("measured duration for 64 tokens (s)",
       MEAS_FROZEN["measured_duration_64tok_s"], 5.30, 0.02),
      ("campaign R3 run-level error vs pilot predictor (%)",
       float(CAMPAIGNS.set_index("campaign").loc["R3","mape_pct"]), 30.25, 0.01),
      ("campaign R4 run-level error vs pilot predictor (%)",
       float(CAMPAIGNS.set_index("campaign").loc["R4","mape_pct"]), 29.42, 0.01),
      ("campaigns recomputed from raw data in this package",
       float(CAMPAIGNS.recomputed.sum()), 2.0, 0.0),
      ("campaigns reported from the log only (R1, R2)",
       float((~CAMPAIGNS.recomputed).sum()), 2.0, 0.0),
      ("telemetry interval, declared (s)", TELINT["nominal_s"], 0.200, 0.001),
      ("telemetry interval, observed median (s)",
       TELINT["observed_median_s"], 0.247, 0.001),
      # --- the measured configuration, end to end ---------------------------
      ("T4 config: ReAct(12) at OP-A (kJ)", Et4('A','ReAct loop (12)')/1e3, 19.89, 0.02),
      ("T4 config: decode share (%)", gt4('A','ReAct loop (12)','E_decode'), 48.2, 0.1),
      ("T4 config: idle share (%)", gt4('A','ReAct loop (12)','E_idle'), 3.27, 0.02),
      ("T4 config: agent-specific C2+C5 (%)",
       gt4('A','ReAct loop (12)','E_prefill')+gt4('A','ReAct loop (12)','E_idle'), 6.5, 0.1),
      ("T4 config: growth exponent OP-A", t4expo['A'], 1.028, 0.002),
      ("T4 config: growth exponent OP-B", t4expo['B'], 1.229, 0.002),
      ("regime boundary B*, reference configuration", float(B_star_ref), 4, 0.0),
      ("regime boundary B*, measured T4 configuration", float(B_star_t4), 0, 0.0),
      ("idle power needed at B=16 for agent sources to lead (W)", PI_NEEDED_AT_B16, 958, 1.0),
      ("  as a multiple of an H200 TDP", PI_NEEDED_AT_B16/700.0, 1.37, 0.02),
    ]
    print(f"\n{'CHECK':54s} {'regenerated':>12s} {'in paper':>10s}  status")
    print("-"*92); bad = 0
    for n_, got, want, tol in checks:
        ok = abs(got-want) <= tol; bad += (not ok)
        print(f"{n_:54s} {got:12.4f} {want:10.4f}  {'ok' if ok else 'MISMATCH'}")
    print("-"*92); print(f"{len(checks)-bad}/{len(checks)} checks reproduce the manuscript")
    return 1 if bad else 0

if __name__ == "__main__":
    sys.exit(main())
