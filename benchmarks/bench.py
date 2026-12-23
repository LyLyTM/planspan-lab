"""Eight exact tables for planspan-lab. Run: python3 -m benchmarks.bench"""

from collections import Counter
from fractions import Fraction as F

from planspan.core import (CANONICAL, TWO_PHASE, TWO_PHASE_REVERSED,
                           best_fixed, cue_policy, estimation_error,
                           fixed_horizon, optimal_policy,
                           success_by_queries, wager, wager_threshold)


def pct(p):
    return f"{float(p) * 100:.2f}%"


def table1():
    print("== 1. Canonical 24-step phase: replan disruption d vs horizon ==")
    for d in [F(0), F(1, 100), F(1, 50), F(3, 100), F(1, 20), F(1, 10)]:
        row = []
        for h in [1, 2, 3, 4, 6, 8, 12, 24]:
            s, q = fixed_horizon(CANONICAL, h, d)
            row.append(f"h={h}:{pct(s)}/{q}q")
        bh, bs, bq = best_fixed(CANONICAL, d)
        print(f"d={float(d):.2f} " + " ".join(row)
              + f"  best h={bh} {pct(bs)} {bq}q")


def table2():
    print("\n== 2. Census: optimal fixed h over staleness slope b x d ==")
    counts = Counter()
    for bi in range(11):            # b = 0 .. 1%
        for di in range(21):        # d = 0 .. 10%
            seg = [(24, F(1, 200), F(bi, 1000))]
            counts[best_fixed(seg, F(di, 200))[0]] += 1
    print("231 cells, optimal h distribution:",
          sorted(counts.items()))


def table3():
    print("\n== 3. Two-phase episode (16 stable + 8 volatile, d=3%) ==")
    for name, seg in [("stable-first", TWO_PHASE),
                      ("volatile-first", TWO_PHASE_REVERSED)]:
        bh, bs, bq = best_fixed(seg, F(3, 100))
        s, q, horizons = optimal_policy(seg, F(3, 100))
        print(f"{name}: best fixed h={bh} {pct(bs)} {bq}q | "
              f"adaptive DP {pct(s)} {q}q horizons={horizons} | "
              f"gain {float((s - bs) * 100):.2f}pp, "
              f"queries {bq}->{q}")
    s, q, horizons = optimal_policy(TWO_PHASE, F(0))
    print(f"two-phase with d=0: DP {pct(s)} {q}q (all h=1: "
          f"{all(h == 1 for h in horizons)})")


def table4():
    print("\n== 4. Census: adaptive DP vs best fixed (100 two-phase cells) ==")
    dominates = more_queries = equal = 0
    gains = []
    for bs_ in [F(0), F(1, 1000), F(1, 500), F(1, 200), F(1, 100)]:
        for bv in [F(1, 100), F(1, 50), F(3, 100), F(1, 20), F(2, 25)]:
            for d in [F(0), F(1, 100), F(3, 100), F(1, 20)]:
                seg = [(16, F(1, 200), bs_), (8, F(1, 50), bv)]
                _, fs, fq = best_fixed(seg, d)
                s, q, _ = optimal_policy(seg, d)
                gains.append(s - fs)
                if s >= fs and q <= fq and (s > fs or q < fq):
                    dominates += 1
                elif s > fs and q > fq:
                    more_queries += 1
                else:
                    equal += 1
    print(f"DP dominates best fixed on both metrics: {dominates}/100; "
          f"better success but more queries: {more_queries}/100; "
          f"equal: {equal}/100; mean gain "
          f"{float(sum(gains) / len(gains) * 100):.2f}pp")


def table5():
    print("\n== 5. Horizon wager: 8-step decision, P(stable)=p, d=2% ==")
    for p in [F(0), F(1, 4), F(1, 2), F(3, 4), F(1)]:
        w = wager(p)
        print(f"p={float(p):.2f} " + " ".join(
            f"h={h}:{pct(w[h][0])}/{w[h][1]}q" for h in [1, 2, 4, 8]))
    print(f"h=8 ties h=1 at p*={float(wager_threshold(8, 1)):.4f}")
    wins = Counter()
    for i in range(101):
        w = wager(F(i, 100))
        wins[max(w, key=lambda h: w[h][0])] += 1
    print("best h over p grid /100:", sorted(wins.items()))


def table6():
    print("\n== 6. Cue heuristic (alarm->h=1, else h=8) on wager p=1/2 ==")
    bf = max(wager(F(1, 2)).values(), key=lambda x: x[0])
    print(f"best fixed: {pct(bf[0])} {bf[1]}q")
    for x in [F(1, 2), F(3, 5), F(7, 10), F(4, 5), F(9, 10), F(1)]:
        s, q = cue_policy(x, x)
        print(f"sens=spec={float(x):.1f}: {pct(s)} {float(q):.1f}q")
    worse = sum(1 for si in range(11) for pi in range(11)
                if cue_policy(F(si, 10), F(pi, 10))[0] < bf[0])
    c0, _ = cue_policy(F(0), F(0))
    c1, _ = cue_policy(F(1), F(1))
    print(f"cue worse than best fixed in {worse}/121 (sens, spec) cells; "
          f"accuracy threshold sens=spec="
          f"{float((bf[0] - c0) / (c1 - c0)):.4f}; "
          f"perfect cue {pct(c1)}")


def table7():
    print("\n== 7. Query cost lambda and success-by-query-budget ==")
    vals = {h: fixed_horizon(CANONICAL, h, F(1, 50)) for h in range(1, 25)}
    for lam in [F(0), F(1, 200), F(1, 100), F(1, 50)]:
        bh = max(vals, key=lambda h: vals[h][0] - lam * vals[h][1])
        print(f"lambda={float(lam):.3f}: best h={bh} "
              f"{pct(vals[bh][0])} {vals[bh][1]}q")
    for h_from, h_to in [(4, 5), (5, 6), (6, 8)]:
        lam = ((vals[h_from][0] - vals[h_to][0])
               / (vals[h_from][1] - vals[h_to][1]))
        print(f"lambda threshold h={h_from}->h={h_to}: {float(lam):.5f}")
    par = success_by_queries(TWO_PHASE, F(3, 100))
    print("two-phase best success by exact query count:",
          [(q, pct(par[q])) for q in sorted(par) if q <= 14])


def table8():
    print("\n== 8. Finite-sample learning and regime shift ==")
    for p in [F(1, 2), F(3, 4)]:
        w = wager(p, horizons=(1, 8))
        print(f"p={float(p):.2f} true h=1 {pct(w[1][0])} vs "
              f"h=8 {pct(w[8][0])}")
        for n in [5, 10, 20, 40]:
            wrong, regret = estimation_error(p, n)
            print(f"  n={n}/horizon: P(pick wrong)={pct(wrong)} "
                  f"regret={float(regret * 100):.3f}pp")
    suboptimal = 0
    for ti in range(11):
        w_train = wager(F(ti, 10))
        h = max(w_train, key=lambda x: w_train[x][0])
        for ei in range(11):
            w_test = wager(F(ei, 10))
            if w_test[h][0] < max(v[0] for v in w_test.values()):
                suboptimal += 1
    print(f"horizon chosen at train p is suboptimal at test p in "
          f"{suboptimal}/121 (train, test) cells")
    print("best h by p:", [(i / 10, max(wager(F(i, 10)),
          key=lambda h: wager(F(i, 10))[h][0])) for i in range(11)])


if __name__ == "__main__":
    for table in [table1, table2, table3, table4, table5, table6,
                  table7, table8]:
        table()
