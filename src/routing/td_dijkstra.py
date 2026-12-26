"""Time-dependent Dijkstra and fixed-path replay (blueprint 13.5).

Travel times are piecewise constant in 5-minute slices: TT[k, e] = seconds to traverse edge e if it is ENTERED in
slice k, where k(t) = min(floor(t / 300 + 1/2), K - 1) and t is the elapsed time since departure. A static strategy
passes K = 1, which makes the search an ordinary Dijkstra. Parallel edges are handled by relaxing every edge, so the
fastest key wins. Entry-time rule (no speed change mid-edge): label-setting search is exact only under FIFO;
under piecewise-constant 5-minute slices, a sharp upward speed jump across a slice boundary can violate FIFO
and propagate beyond a single edge. Use `audit_fifo` to count edge inversions and `td_earliest_arrival`
for label-correcting earliest-arrival verification when FIFO violations occur.
"""
from __future__ import annotations

import heapq

import numpy as np

SLICE_S = 300.0


def slice_of(t: float, K: int) -> int:
    return min(int(t / SLICE_S + 0.5), K - 1)


class Net:
    """Adjacency of a routing graph: nodes -> list of (head, eid)."""

    def __init__(self, u: np.ndarray, v: np.ndarray):
        self.u, self.v = np.asarray(u), np.asarray(v)
        self.out: dict = {}
        for i, (a, b) in enumerate(zip(self.u, self.v)):
            self.out.setdefault(a, []).append((b, i))
            self.out.setdefault(b, [])


def td_dijkstra(net: Net, src, dst, TT: np.ndarray, closed: set | None = None):
    """Earliest arrival from src to dst departing at t = 0. Returns (arrival_s, [eid, ...]) or (inf, None)."""
    K = TT.shape[0]
    best = {src: 0.0}
    pred = {}
    heap = [(0.0, 0, src)]
    cnt = 1
    done = set()
    while heap:
        t, _, x = heapq.heappop(heap)
        if x in done:
            continue
        done.add(x)
        if x == dst:
            path = []
            while x != src:
                x, e = pred[x]
                path.append(e)
            return t, path[::-1]
        k = slice_of(t, K)
        for y, e in net.out[x]:
            if closed and e in closed:
                continue
            ty = t + TT[k, e]
            if ty < best.get(y, np.inf):
                best[y] = ty
                pred[y] = (x, e)
                heapq.heappush(heap, (ty, cnt, y))
                cnt += 1
    return np.inf, None


def replay(path: list[int], TT: np.ndarray):
    """Traverse a fixed path with the entry-time rule. Returns (total_s, per-edge (slice, seconds))."""
    K = TT.shape[0]
    t = 0.0
    legs = []
    for e in path:
        k = slice_of(t, K)
        dt = float(TT[k, e])
        legs.append((k, dt))
        t += dt
    return t, legs


def audit_fifo(net: Net, TT: np.ndarray) -> dict:
    """Count piecewise-constant entry-time FIFO inversions at slice boundaries: TT[k+1, e] < TT[k, e].

    Because slice_of(t) jumps from k to k+1 at t_b = SLICE_S * (k + 0.5), entering just before vs just after t_b
    yields arrivals t_b^- + TT[k, e] vs t_b + TT[k+1, e], so any strict travel-time drop across adjacent slices
    violates FIFO.
    """
    K, E = TT.shape
    if K < 2 or E == 0:
        return {"pairs_checked": 0, "violations": 0, "violation_pct": 0.0, "max_inversion_s": 0.0}
    inv = TT[:-1] - TT[1:]
    bad = inv > 1e-9
    n_bad = int(bad.sum())
    return {
        "pairs_checked": int(bad.size),
        "violations": n_bad,
        "violation_pct": round(100.0 * n_bad / max(bad.size, 1), 4),
        "max_inversion_s": round(float(inv.max()) if n_bad else 0.0, 3),
    }


def td_earliest_arrival(net: Net, src, dst, TT: np.ndarray, closed: set | None = None, max_pops: int = 200_000):
    """Time-expanded (node, slice) earliest-arrival search exact even under non-FIFO slice jumps."""
    import warnings
    K = TT.shape[0]
    s0 = (src, 0)
    best = {s0: 0.0}
    pred = {}
    heap = [(0.0, 0, src, 0)]
    cnt = 1
    pops = 0
    while heap and pops < max_pops:
        t, _, x, k = heapq.heappop(heap)
        pops += 1
        if t > best.get((x, k), np.inf) + 1e-9:
            continue
        if x == dst:
            path = []
            cur = (x, k)
            while cur != s0:
                cur, e = pred[cur]
                path.append(e)
            return t, path[::-1]
        for y, e in net.out[x]:
            if closed and e in closed:
                continue
            ty = t + TT[k, e]
            ky = slice_of(ty, K)
            st = (y, ky)
            if ty + 1e-9 < best.get(st, np.inf):
                best[st] = ty
                pred[st] = ((x, k), e)
                heapq.heappush(heap, (ty, cnt, y, ky))
                cnt += 1
    if heap and pops >= max_pops:
        warnings.warn(f"td_earliest_arrival hit max_pops={max_pops} before reaching dst={dst}", RuntimeWarning)
    return np.inf, None
