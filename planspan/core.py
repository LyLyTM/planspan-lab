"""Exact toy Semi-MDP models of adaptive execution-horizon selection.

Inspired by the PlanSpan abstract (arXiv:2612.36206): a frozen VLA
proposes an action sequence and a horizon policy chooses how many
actions to execute before taking a new observation (one VLA query).
This lab does not reproduce PlanSpan, its Horizon Wager, or its
MetaWorld numbers. Every model below is defined explicitly here so
that all quantities can be enumerated exactly with ``Fraction``.

Model
-----
An episode is a list of segments ``(length, a, b)``. At step ``i``
(1-based) since the last observation, inside a segment with parameters
``(a, b)``, the step fails with hazard ``a + b * (i - 1)``: staleness
makes open-loop steps riskier. Executing a chunk of ``h`` actions
costs one query. Each *replan* (every chunk boundary except the end of
the episode) additionally fails with probability ``d`` -- the lab's
explicit encoding of the coordination loss the abstract attributes to
short horizons. With ``d = 0`` and ``b > 0`` short horizons always win
on success alone; the interesting trade-off needs ``d > 0`` or state
heterogeneity, which is exactly what the benchmarks measure.
"""

from fractions import Fraction
from math import comb

F = Fraction

# Canonical scenes used across benchmarks and tests.
CANONICAL = [(24, F(1, 200), F(1, 400))]          # one homogeneous phase
TWO_PHASE = [(16, F(1, 200), F(1, 1000)),          # stable, then volatile
             (8, F(1, 50), F(3, 100))]
TWO_PHASE_REVERSED = list(reversed(TWO_PHASE))
WAGER_STABLE = [(8, F(1, 200), F(1, 1000))]        # single 8-step decision
WAGER_VOLATILE = [(8, F(1, 50), F(3, 100))]


def steps_of(segments):
    """Expand segments to a per-step list of (a, b) hazard parameters."""
    steps = []
    for length, a, b in segments:
        steps += [(a, b)] * length
    return steps


def chunk_success(steps, pos, h):
    """Success probability of executing steps[pos:pos+h] open-loop."""
    p = F(1)
    for i in range(h):
        a, b = steps[pos + i]
        p *= 1 - (a + b * i)
    return p


def fixed_horizon(segments, h, d):
    """(success, queries) for re-querying every h actions."""
    steps = steps_of(segments)
    total, pos, p, queries = len(steps), 0, F(1), 0
    while pos < total:
        length = min(h, total - pos)
        p *= chunk_success(steps, pos, length)
        pos += length
        queries += 1
    return p * (1 - d) ** (queries - 1), queries


def best_fixed(segments, d):
    """(h, success, queries) of the success-optimal fixed horizon."""
    total = sum(length for length, _, _ in segments)
    best = None
    for h in range(1, total + 1):
        success, queries = fixed_horizon(segments, h, d)
        cand = (h, success, queries)
        if best is None or success > best[1] or (
                success == best[1] and queries < best[2]):
            best = cand
    return best


def optimal_policy(segments, d):
    """Exact Semi-MDP DP: (success, queries, horizons) maximising
    success, breaking ties toward fewer queries. The policy conditions
    on position, so it can use long horizons in stable phases and
    short ones in volatile phases."""
    steps = steps_of(segments)
    total = len(steps)
    memo = {}

    def value(pos):
        if pos >= total:
            return F(1), 0, ()
        if pos in memo:
            return memo[pos]
        best = None
        for h in range(1, total - pos + 1):
            rest, queries, horizons = value(pos + h)
            success = chunk_success(steps, pos, h) * rest
            if pos + h < total:
                success *= 1 - d
            cand = (success, queries + 1, (h,) + horizons)
            if best is None or cand[0] > best[0] or (
                    cand[0] == best[0] and cand[1] < best[1]):
                best = cand
        memo[pos] = best
        return best

    return value(0)


def success_by_queries(segments, d):
    """Dict queries -> best achievable success with exactly that many
    queries (exact DP over position and query count)."""
    steps = steps_of(segments)
    total = len(steps)
    memo = {}

    def value(pos):
        if pos >= total:
            return {0: F(1)}
        if pos in memo:
            return memo[pos]
        out = {}
        for h in range(1, total - pos + 1):
            for queries, rest in value(pos + h).items():
                success = chunk_success(steps, pos, h) * rest
                if pos + h < total:
                    success *= 1 - d
                key = queries + 1
                if key not in out or success > out[key]:
                    out[key] = success
        memo[pos] = out
        return out

    return value(0)


def wager(p_stable, d=F(1, 50), horizons=(1, 2, 4, 8)):
    """Single 8-step decision, regime stable with probability p_stable.
    Returns {h: (expected success, queries)} for fixed horizons."""
    out = {}
    for h in horizons:
        s_success, queries = fixed_horizon(WAGER_STABLE, h, d)
        v_success, _ = fixed_horizon(WAGER_VOLATILE, h, d)
        out[h] = (p_stable * s_success + (1 - p_stable) * v_success,
                  queries)
    return out


def wager_threshold(h_long, h_short, d=F(1, 50)):
    """Exact p_stable where h_long and h_short tie on success."""
    s_long, _ = fixed_horizon(WAGER_STABLE, h_long, d)
    s_short, _ = fixed_horizon(WAGER_STABLE, h_short, d)
    v_long, _ = fixed_horizon(WAGER_VOLATILE, h_long, d)
    v_short, _ = fixed_horizon(WAGER_VOLATILE, h_short, d)
    # p*s_long + (1-p)*v_long == p*s_short + (1-p)*v_short
    return (v_short - v_long) / ((s_long - s_short) - (v_long - v_short))


def cue_policy(sensitivity, specificity, p_volatile=F(1, 2), d=F(1, 50)):
    """Heuristic motion/visual cue on the wager: alarm -> h=1, else
    h=8. Returns (expected success, expected queries)."""
    s1, _ = fixed_horizon(WAGER_STABLE, 1, d)
    s8, _ = fixed_horizon(WAGER_STABLE, 8, d)
    v1, _ = fixed_horizon(WAGER_VOLATILE, 1, d)
    v8, _ = fixed_horizon(WAGER_VOLATILE, 8, d)
    success = (p_volatile * (sensitivity * v1 + (1 - sensitivity) * v8)
               + (1 - p_volatile)
               * ((1 - specificity) * s1 + specificity * s8))
    queries = (p_volatile * (sensitivity * 8 + (1 - sensitivity))
               + (1 - p_volatile)
               * ((1 - specificity) * 8 + specificity))
    return success, queries


def binomial_pmf(n, k, p):
    return F(comb(n, k)) * p ** k * (1 - p) ** (n - k)


def estimation_error(p_stable, n, d=F(1, 50)):
    """Learned horizon choice from finite data: estimate h=1 and h=8
    success from n episodes each on the wager, pick the higher
    empirical rate (ties -> h=1). Returns (P(pick wrong), regret)."""
    w = wager(p_stable, d, horizons=(1, 8))
    t1, t8 = w[1][0], w[8][0]
    wrong, regret = F(0), F(0)
    for k1 in range(n + 1):
        for k8 in range(n + 1):
            prob = binomial_pmf(n, k1, t1) * binomial_pmf(n, k8, t8)
            if (k8 > k1) != (t8 > t1):
                wrong += prob
                regret += prob * abs(t8 - t1)
    return wrong, regret
