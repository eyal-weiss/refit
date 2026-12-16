# v1+notoolbox-S2-pibt-r1: program 1ed2e408a9772e18 (most-covering on validation: 1 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random
from collections import deque

STATE = {}


def generate(order, step, view):
    n, t, S = view.n_agents, step.time, STATE
    K = 16
    if S.get("n") != n or S.get("last_t") is None or t < S["last_t"]:
        S.clear()
        S.update(n=n, visits=[{} for _ in range(n)], best=[None] * n,
                 stuck=[0] * n, leader=None, cool={}, last_t=None,
                 cells={}, tunnel={}, esc={}, escset=[], lcells=set())
    fresh = S["last_t"] != t
    S["last_t"] = t
    visits, best, stuck, cool = S["visits"], S["best"], S["stuck"], S["cool"]
    ccache = S["cells"]
    rng = random.Random(t * 7919 + n * 104729 + 31)
    states = [step.state(i) for i in range(n)]
    pos = {a: k for k, a in enumerate(order)}

    def cells(i, p):
        key = (i, p)
        c = ccache.get(key)
        if c is None:
            c = tuple(view.cells(i, p))
            ccache[key] = c
        return c

    def lead_tunnel(L):
        p = step.pose(L)
        res = {}
        for c in cells(L, p):
            res[c] = 0
        d = view.dist(L, p)
        for k in range(1, K + 1):
            if d <= 0 or d >= view.INF:
                break
            nxt, nd = None, None
            for q in view.neighbours(L, p):
                if q == p:
                    continue
                dq = view.dist(L, q)
                if dq < d and view.fits(L, q):
                    if nxt is None or dq < nd or (dq == nd and q < nxt):
                        nxt, nd = q, dq
            if nxt is None:
                break
            p, d = nxt, nd
            for c in cells(L, p):
                if c not in res:
                    res[c] = k
        return res

    def escape_next(i, tunnel, lcells, occ, L):
        start = step.pose(i)
        par = {start: None}
        dq = deque([(start, 0)])
        bestp, bestc = None, None
        while dq and len(par) < 450:
            p, d = dq.popleft()
            if bestc is not None and d >= bestc:
                break
            cs = cells(i, p)
            if all(c not in tunnel for c in cs):
                others = set()
                for c in cs:
                    o = occ.get(c)
                    if o is not None and o != i and o != L:
                        others.add(o)
                cost = d + 2 * len(others)
                if bestc is None or cost < bestc:
                    bestp, bestc = p, cost
            if d >= 9:
                continue
            for q in view.neighbours(i, p):
                if q in par or not view.fits(i, q):
                    continue
                if any(c in lcells for c in cells(i, q)):
                    continue
                par[q] = p
                dq.append((q, d + 1))
        if bestp is None or bestp == start:
            return None
        p = bestp
        while par[p] is not None and par[p] != start:
            p = par[p]
        return p

    if fresh:
        for i, st in enumerate(states):
            if st["at_goal"]:
                stuck[i], best[i] = 0, 0
                continue
            if best[i] is None or st["dist"] < best[i]:
                best[i], stuck[i], visits[i] = st["dist"], 0, {}
            else:
                stuck[i] += 1
            visits[i][st["pose"]] = visits[i].get(st["pose"], 0) + 1

        L = S["leader"]
        if L is not None:
            if states[L]["at_goal"]:
                L = None
            elif stuck[L] > 40 + 10 * view.agents[L]["length"]:
                cool[L] = t + 60
                L = None
        if L is None:
            active = [i for i in range(n) if not states[i]["at_goal"]]
            cands = [i for i in active if cool.get(i, -1) <= t] or active
            if cands:
                L = min(cands, key=lambda i: (-stuck[i], -min(states[i]["elapsed"], 200),
                                              pos.get(i, n)))
        S["leader"] = L

        tunnel = lead_tunnel(L) if L is not None else {}
        lcells = set(cells(L, step.pose(L))) if L is not None else set()
        occ = {}
        for j in range(n):
            for c in cells(j, step.pose(j)):
                occ[c] = j
        inside = {}
        for c, k in tunnel.items():
            j = occ.get(c)
            if j is not None and j != L:
                if j not in inside or k < inside[j]:
                    inside[j] = k
        esc = {}
        for j in sorted(inside, key=lambda j: (inside[j], pos.get(j, n))):
            esc[j] = escape_next(j, tunnel, lcells, occ, L)
        S["tunnel"] = tunnel
        S["lcells"] = lcells
        S["esc"] = esc
        S["escset"] = sorted(inside, key=lambda j: (inside[j], pos.get(j, n)))

    L = S["leader"]
    tunnel = S["tunnel"]
    esc = S["esc"]
    escset = S["escset"]

    def sev(i, p):
        if not tunnel or i == L:
            return 0.0
        bk = None
        for c in cells(i, p):
            k = tunnel.get(c)
            if k is not None and (bk is None or k < bk):
                bk = k
        if bk is None:
            return 0.0
        return (K + 1 - bk) / (K + 1)

    def score(i, o, depth):
        p = o["pose"]
        bids = o["blocker_ids"]
        nb = len(bids)
        ng = sum(1 for b in bids if states[b]["at_goal"])
        v = visits[i].get(p, 0)
        d = o["dist"]
        if i == L:
            s = d + 0.3 * v + 0.05 * nb
        elif i in esc:
            tgt = esc[i]
            s = 4.0 * sev(i, p) + (0.0 if (tgt is not None and p == tgt) else 1.5)
            s += 0.15 * d + 0.5 * nb + 0.3 * ng + 0.1 * v
        elif depth > 0:
            s = 0.5 * d + nb + 0.6 * ng + 0.2 * v + 3.0 * sev(i, p)
        elif states[i]["at_goal"]:
            s = 0.6 * d + nb + 0.8 * ng + 3.0 * sev(i, p)
        else:
            s = d + 0.4 * v + 0.5 * nb + 0.7 * ng + 2.0 * sev(i, p)
        return s + (0.05 if o["turn"] else 0.0) + rng.random() * 0.1

    def ranked(i, opts, depth):
        res = [(score(i, o, depth), k) for k, o in enumerate(opts)
               if not (depth > 0 and o["wait"])]
        res.sort()
        return [opts[k] for _, k in res]

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        here_dist = states[i]["dist"]
        for o in ranked(i, step.options(i), depth):
            p = o["pose"]
            ok, blockers = step.check(i, p)
            if ok:
                m = step.mark()
                step.assign(i, p)
                if push_all(blockers, depth):
                    return True
                step.undo(m)
            elif (depth == 0 and o["turn"]
                  and (o["dist"] < here_dist or i == L or i in esc or stuck[i] > 3)
                  and step.sweepers(i, p)):
                m = step.mark()
                out = step.clear(i, p)
                if out is not None and push_all(out, 0):
                    return True
                step.undo(m)
        return False

    def push_all(agents, depth):
        for j in agents:
            if step.assigned(j) is None and not push(j, depth + 1):
                return False
        return True

    for i in step.constrained():
        if not push_all(step.blockers_of(i), 0):
            return

    first = ([L] if L is not None else []) + [j for j in escset if j != L]
    fs = set(first)
    rest = sorted((i for i in range(n) if i not in fs),
                  key=lambda i: (states[i]["at_goal"], pos.get(i, n)))
    for i in first + rest:
        if step.assigned(i) is None and not push(i, 0):
            here = step.pose(i)
            ok, blockers = step.check(i, here)
            if ok and not blockers:
                step.assign(i, here)
