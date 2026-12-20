"""
Trajectory-level energy accounting model for multi-step LLM agents.

ACCOUNTING BOUNDARY (see the paper's reporting standard):
  B1 accelerator (device) energy          included
  B2 host CPU/DRAM/NIC/chassis overhead   included, as alpha_host x B1
  B3 reserved-but-idle accelerator        included, switchable (charge_idle)
  B4 tool / environment execution         included, per tool call
  B5 facility overhead (PUE)              included, as a multiplier
  B6 network transit, client device       EXCLUDED
  B7 embodied / manufacturing             EXCLUDED

All outputs are ESTIMATES. Parameter provenance is in parameters.csv.

UNANCHORED PARAMETERS (no retrieved source supplies a value): p_idle_w,
tool_energy_j, stall_s_per_step, tau_j_per_mb, and occupancy. The first four
are swept in the uncertainty analysis; occupancy is additionally an operating
-point selector. The cache hit rate is NOT free: it is determined by the
residency location. See parameters.csv for the authoritative status of each.

CONCURRENCY. The per-token energies are fitted from a characterisation taken
at a batch of `concurrency` concurrent requests, so they are already a per
-request share of device power. The reserved-but-idle charge is therefore
also attributed as a 1/concurrency share of the reserved set (see
`idle_energy`). Charging one trajectory the whole device while crediting it
only 1/B of the device's active energy is the inconsistency this parameter
removes; set concurrency=1 to recover the earlier behaviour.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np


# -------------------------------------------------------------- KV state ---

def kv_mb_per_sequence(layers: int, kv_heads: int, head_dim: int,
                       context_tokens: int, dtype_bytes: int = 2) -> float:
    """MB of KV state held for ONE sequence at a given context length.

    2 (K and V) x layers x kv_heads x head_dim x dtype_bytes per token. For
    Llama-3.2-1B (16 layers, 8 KV heads under GQA, head dim 64, fp16) this is
    32 KiB per token, i.e. 134.2 MB at 4096 tokens -- NOT the 32 MB an earlier
    version of this model reported, which was a KiB-per-token figure with the
    unit dropped. The footprint is set by the attention architecture, so it
    does NOT scale with the per-token energy multiplier sigma: GQA and MLA
    sever the link between KV size and parameter count.
    """
    return 2 * layers * kv_heads * head_dim * dtype_bytes * context_tokens / 1e6


# ---------------------------------------------------------------- serving ---

@dataclass(frozen=True)
class Serving:
    """A serving configuration, expressed in energy per token."""
    name: str
    e_prefill: float      # J per prefill token at phi=0, device level, reference model
    e_decode: float       # J per decode token, device level, reference model
    alpha_host: float     # host energy as a fraction of device energy
    p_idle_w: float       # W drawn by the reserved accelerator set while stalled
    pue: float            # facility power usage effectiveness
    sigma: float = 1.0    # model-scale energy multiplier vs the reference model
    e_transfer_j_per_mb: float = 0.01  # J per MB to move KV state between HBM
                            # and host/remote memory. ASSUMED; deliberate upper
                            # bound, far above published DRAM/link per-bit energies.
    occupancy: float = 0.0  # fraction of a stall during which the reserved
                            # accelerators serve other tenants' work. 0 = no
                            # co-tenant work is admitted during the stall;
                            # 1 = a saturated fleet absorbs it entirely.
    concurrency: float = 16.0   # concurrent requests sharing the reserved
                            # accelerator set. MUST match the batch size of the
                            # characterisation e_prefill/e_decode were fitted
                            # at, or the active and idle terms attribute the
                            # same device on two different bases.
    setup_frac: float = 0.0  # phi: the fraction of the fitted per-request fixed
                            # cost F that is generation/scheduler setup rather
                            # than prefill-token work. Two anchors cannot
                            # identify this split; 0 reproduces the earlier
                            # all-prefill attribution, 1 charges all of F per
                            # call. Swept in the uncertainty analysis.
    f_fixed_j: float = 0.0   # F, the fitted per-request fixed energy (J).

    @property
    def ep(self) -> float:
        # e_prefill is the phi=0 rate: the WHOLE of F spread over the
        # calibration context. Raising phi moves energy out of the per-token
        # prefill rate and into the per-call setup term, so the two are one
        # parameter, not two. Sampling them independently would double-count.
        return self.sigma * (1.0 - self.setup_frac) * self.e_prefill

    @property
    def ed(self) -> float:
        return self.sigma * self.e_decode

    @property
    def e_setup_per_call(self) -> float:
        """Per-call setup energy, the phi share of F."""
        return self.sigma * self.setup_frac * self.f_fixed_j


# ---------------------------------------------------------------- pattern ---

@dataclass(frozen=True)
class Pattern:
    """One agent control-flow pattern, per attempt at a task."""
    name: str
    steps: int                      # sequential LLM calls per attempt
    branches: int = 1               # parallel samples drawn per step
    agents: int = 1                 # cooperating workers, each with its own context
    sys_tokens: int = 1200          # system prompt + tool schemas
    task_tokens: int = 400          # task statement
    decode_per_step: int = 400      # output tokens per call, incl. reasoning tokens
    tool_tokens_per_step: int = 0   # tokens of tool output appended to the context
    tool_calls_per_step: float = 0.0
    tool_energy_j: float = 0.0      # J per tool call
    stall_s_per_step: float = 0.0   # s stalled on a tool with capacity reserved
    cache_hit: float = 0.0          # prefix-cache hit rate on re-ingested context
    intra_batch_sharing: bool = True  # do parallel branches of ONE request share
                                    # their prefix by reference (paged/copy-on-
                                    # write KV, as in vLLM and SGLang)? If so the
                                    # shared prefix is prefilled once regardless
                                    # of the cross-step cache hit rate.
    residency: str = "hbm"          # where the trajectory's KV state sits during
                                    # a stall: "hbm" (on the accelerator),
                                    # "offload" (host or remote memory), or
                                    # "evicted".
    kv_mb: float = 134.2            # MB of KV state per worker at full context
    success_rate: float = 1.0       # P(task solved in one attempt)
    charge_idle: bool = True
    summarise_every: int = 0        # 0 = never; else compact every k steps
    summary_tokens: int = 500


# ------------------------------------------------------------- residency ---

def residency_is_feasible(p: Pattern, sv: Serving, tol: float = 0.25) -> bool:
    """Can this (residency location, cache hit, occupancy) triple exist?

    The residency location constrains the CACHE HIT RATE, because that is what
    it physically determines:

      "hbm"      state is on the accelerator, so the next prefix is a hit.
      "offload"  state is moved to host/remote memory and brought back, so the
                 prefix is still a hit, at a transfer cost.
      "evicted"  state is dropped, so the next step re-prefills.

    It does NOT constrain occupancy. In a paged-attention serving stack a
    stalled sequence's KV blocks occupy HBM *capacity*, not *compute*: the
    scheduler simply excludes that sequence from the running batch and every
    SM is available to co-tenants from the next iteration. Decoupling memory
    residency from compute occupancy is precisely what PagedAttention and
    iteration-level batching were built to achieve. An earlier version of this
    model required occupancy <= tol whenever residency == "hbm", which made
    shared-fleet-with-retained-state infeasible -- although that is the normal
    operating point of a multi-tenant continuous-batching deployment with
    prefix caching, and is the case our own C5 discussion describes in words.
    That clause has been removed and the configuration is reported as OP-D.
    """
    if p.stall_s_per_step <= 0 or not p.charge_idle:
        return True                      # no stall, nothing to reconcile
    if p.residency in ("hbm", "offload"):
        return p.cache_hit >= 1.0 - tol
    if p.residency == "evicted":
        return p.cache_hit <= tol
    raise ValueError(f"unknown residency {p.residency!r}")


def residency_is_dominated(p: Pattern, sv: Serving, tol: float = 0.25) -> bool:
    """Is this configuration strictly worse than a feasible alternative?

    Discarding the state (h low) while no co-tenant takes the capacity (u low)
    pays both the re-prefill and the full idle charge, and is beaten both by
    retaining the state and by releasing the capacity. It is not infeasible ---
    an operator can do this --- it is simply never the right choice.
    """
    if p.stall_s_per_step <= 0 or not p.charge_idle:
        return False
    return p.cache_hit <= tol and sv.occupancy <= tol


def residency_is_consistent(p: Pattern, sv: Serving, tol: float = 0.25) -> bool:
    """Feasible and not dominated."""
    return (residency_is_feasible(p, sv, tol)
            and not residency_is_dominated(p, sv, tol))


# ----------------------------------------------------------------- tokens ---

def context_tokens(p: Pattern) -> tuple[float, float, int]:
    """Billed prefill tokens, decode tokens, and model calls for ONE worker.

    Step s re-sends the accumulated transcript. Tokens appended since the
    previous call are new and always billed; the remainder is reused and billed
    at (1 - cache_hit).

    Parallel branches: each branch generates its OWN continuation, so appended
    tokens scale with k. The SHARED prefix is prefilled once when the stack
    forks branches from common KV blocks by reference (intra_batch_sharing),
    and otherwise once per branch net of the cross-step cache. An earlier
    version applied a single factor [1+(k-1)(1-h)] to the whole bracket, which
    both charged the shared prompt k-fold at h=0 and tied intra-request branch
    sharing to the cross-step cache hit rate -- two unrelated mechanisms.
    """
    ctx = p.sys_tokens + p.task_tokens
    new = ctx
    pf = dc = 0.0
    calls = 0
    for s in range(1, p.steps + 1):
        reused = ctx - new
        shared = (1.0 - p.cache_hit) * reused
        if not p.intra_batch_sharing:
            shared *= 1.0 + (p.branches - 1) * (1.0 - p.cache_hit)
        # each branch re-sends its own appended tokens
        pf += p.branches * new + shared
        dc += p.decode_per_step * p.branches
        calls += p.branches
        new = p.decode_per_step + p.tool_tokens_per_step
        ctx += new
        if p.summarise_every and s % p.summarise_every == 0:
            ctx = p.sys_tokens + p.task_tokens + p.summary_tokens
            new = ctx          # the compacted transcript is new to the cache
    return pf, dc, calls


# ----------------------------------------------------------------- energy ---

def idle_energy(p: Pattern, sv: Serving) -> float:
    """Reserved-but-idle accelerator energy attributed to this trajectory.

    (1 - u) * S * A * pi * t / B.

    A = p.agents, because A cooperating workers each hold their own reserved
    share across the same stalls -- the tool and transfer terms already scale
    with A, and an earlier version omitted it here alone.

    B = sv.concurrency, the number of concurrent requests sharing the reserved
    set. The per-token energies are a 1/B share of device power by
    construction, so the idle charge is attributed on the same basis.
    """
    stall = p.steps * p.stall_s_per_step
    if not (p.charge_idle and stall > 0):
        return 0.0
    return ((1.0 - sv.occupancy) * p.agents * sv.p_idle_w * stall
            / max(sv.concurrency, 1e-9))


def trajectory_energy(p: Pattern, sv: Serving, sv_small: Serving | None = None,
                      small_frac: float = 0.0) -> dict:
    """Energy of one attempt at the task, in joules, by cost source."""
    pf, dc, calls = context_tokens(p)

    if p.agents > 1:
        # workers run the pattern; a coordinator ingests every worker's output
        coord = replace(p, agents=1, branches=1,
                        tool_tokens_per_step=int(p.decode_per_step * p.agents),
                        stall_s_per_step=0.0)
        cpf, cdc, ccalls = context_tokens(coord)
        pf, dc = pf * p.agents + cpf, dc * p.agents + cdc
        calls = calls * p.agents + ccalls

    def blend(hi: float, lo: float) -> float:
        return hi if (sv_small is None or small_frac <= 0) else \
            (1.0 - small_frac) * hi + small_frac * lo

    ep = blend(sv.ep, sv_small.ep if sv_small else 0.0)
    ed = blend(sv.ed, sv_small.ed if sv_small else 0.0)
    es = blend(sv.e_setup_per_call,
               sv_small.e_setup_per_call if sv_small else 0.0)

    e_prefill = pf * ep + calls * es   # per-call setup rides with prefill: both
                                       # are the request's fixed cost, and phi
                                       # splits F between them
    e_decode = dc * ed
    e_device = e_prefill + e_decode
    e_host = sv.alpha_host * e_device
    if p.residency == "offload" and p.stall_s_per_step > 0 and p.charge_idle:
        # KV state leaves the accelerator and returns once per stall. The host
        # DRAM and interconnect that carry it are boundary B2, so the transfer
        # is charged to the host term rather than as a new component.
        e_host += p.steps * p.agents * 2.0 * p.kv_mb * sv.e_transfer_j_per_mb
    n_calls = p.steps * p.agents
    e_tool = n_calls * p.tool_calls_per_step * p.tool_energy_j
    e_idle = idle_energy(p, sv)

    e_it = e_device + e_host + e_tool + e_idle
    # components are reported at IT level; the facility term is the PUE
    # increment, so the six components sum exactly to E_attempt
    return {
        "prefill_tokens": pf, "decode_tokens": dc, "calls": calls,
        "E_prefill": e_prefill, "E_decode": e_decode,
        "E_host": e_host, "E_tool": e_tool,
        "E_idle": e_idle, "E_facility": e_it * (sv.pue - 1.0),
        "E_attempt": e_it * sv.pue,
        "E_per_success": e_it * sv.pue / max(p.success_rate, 1e-9),
    }


def boundary_ladder(p: Pattern, sv: Serving) -> dict:
    """Cumulative energy of one attempt as accounting boundaries are added."""
    r = trajectory_energy(p, sv)
    b1 = r["E_prefill"] + r["E_decode"]
    b12 = b1 + r["E_host"]
    b123 = b12 + r["E_idle"]
    b15 = r["E_attempt"]
    return {"B1": b1, "B1_B2": b12, "B1_B3": b123, "B1_B5": b15,
            "ratio_widest_narrowest": b15 / b1}


def epst(p: Pattern, sv: Serving, **kw) -> float:
    return trajectory_energy(p, sv, **kw)["E_per_success"]


# ------------------------------------------------------------ uncertainty ---

@dataclass
class Unc:
    field: str
    low: float
    high: float
    label: str = ""
    log: bool = True

    def draw(self, rng, n):
        if self.log:
            return np.exp(rng.uniform(np.log(self.low), np.log(self.high), n))
        return rng.uniform(self.low, self.high, n)


def oat(p: Pattern, sv: Serving, unc: list[Unc], pat_fields=(), **kw) -> list[dict]:
    """One-at-a-time sensitivity. Fields named in `pat_fields` are Pattern
    attributes; the rest are Serving attributes."""
    base = epst(p, sv, **kw)
    rows = []
    for u in unc:
        def at(v):
            if u.field in pat_fields:
                return epst(replace(p, **{u.field: v}), sv, **kw)
            return epst(p, replace(sv, **{u.field: v}), **kw)
        lo, hi = at(u.low), at(u.high)
        rows.append({"parameter": u.label or u.field, "low": min(lo, hi),
                     "high": max(lo, hi), "base": base,
                     "swing": (max(lo, hi) - min(lo, hi)) / base})
    return sorted(rows, key=lambda r: -r["swing"])
