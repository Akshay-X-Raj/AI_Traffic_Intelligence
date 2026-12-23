"""Time-dependent Dijkstra and fixed-path replay (blueprint 13.5).

Travel times are piecewise constant in 5-minute slices: TT[k, e] = seconds to traverse edge e if it is ENTERED in
slice k, where k(t) = min(floor(t / 300 + 1/2), K - 1) and t is the elapsed time since departure. A static strategy
passes K = 1, which makes the search an ordinary Dijkstra. Parallel edges are handled by relaxing every edge, so the
fastest key wins. Entry-time rule (no speed change mid-edge): label-setting search is exact only under FIFO; freeway
edges take seconds to about a minute against 5-minute slices, so a violation is bounded by one edge's travel time.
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
