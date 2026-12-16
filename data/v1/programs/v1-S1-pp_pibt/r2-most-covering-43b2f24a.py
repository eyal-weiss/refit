# v1-S1-pp_pibt-r2: program 43b2f24a9b7fa726 (most-covering on validation: 35 of 50 sets).
# Slot pp_pibt.replan of family pp_pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

_mem = {}


def replan(view, state):
    t = state["time"]
    n = view.n_agents
    poses = state["poses"]
    at_goal = state["at_goal"]
    agents = view.agents
    INF = view.INF
    order = list(state["order"])
    tu = state["time_used"]

    if t == 0 or "goal_owner" not in _mem:
        _mem.clear()
        gown = {}
        for a in range(n):
            g = agents[a]["goal"]
            s = agents[a]["start"]
            h = g[2] if g[2] is not None else s[2]
            gp = (g[0], g[1], h)
            for c in view.cells(a, gp):
                gown[c] = a
        _mem["goal_owner"] = gown
        _mem["fails"] = [0] * n
        _mem["last_sig"] = None
        _mem["trace"] = {}

    gown = _mem["goal_owner"]
    fails = _mem["fails"]
    tcache = _mem["trace"]

    def trace(a, pose, maxlen):
        key = (a, pose, maxlen)
        r = tcache.get(key)
        if r is not None:
            return r
        cur = pose
        d = view.dist(a, cur)
        out = [cur]
        if d >= INF:
            r = (out, INF)
            tcache[key] = r
            return r
        d0 = d
        while d > 0 and len(out) < maxlen:
            nxt = None
            for q in view.neighbours(a, cur):
                if q == cur:
                    continue
                dq = view.dist(a, q)
                if dq < d:
                    nxt, d = q, dq
                    break
            if nxt is None:
                break
            cur = nxt
            out.append(cur)
        r = (out, d0)
        if len(tcache) > 200000:
            tcache.clear()
        tcache[key] = r
        return r

    def cur_dist(a):
        p = poses[a]
        d = view.dist(a, (p[0], p[1], p[2]))
        return -1 if d >= INF else d

    def compute_order(maxlen, near):
        occ = {}
        for a in range(n):
            p = poses[a]
            for c in view.cells(a, (p[0], p[1], p[2])):
                occ[c] = a
        edges = {}
        dists = [0] * n
        for i in range(n):
            if at_goal[i]:
                dists[i] = 0
                continue
            p = poses[i]
            path, d0 = trace(i, (p[0], p[1], p[2]), maxlen)
            dists[i] = d0 if d0 < INF else -1
            seen_g = set()
            seen_b = set()
            for k, pose in enumerate(path):
                if k == 0:
                    continue
                for c in view.cells(i, pose):
                    g = gown.get(c)
                    if g is not None and g != i and g not in seen_g:
                        seen_g.add(g)
                        edges[(i, g)] = edges.get((i, g), 0) + 2
                    if k <= near:
                        b = occ.get(c)
                        if b is not None and b != i and b not in seen_b:
                            seen_b.add(b)
                            edges[(b, i)] = edges.get((b, i), 0) + 1
        inw = [0.0] * n
        outw = [0.0] * n
        adj_out = [[] for _ in range(n)]
        adj_in = [[] for _ in range(n)]
        for (u, v), w in edges.items():
            inw[v] += w
            outw[u] += w
            adj_out[u].append((v, w))
            adj_in[v].append((u, w))
        remaining = set(range(n))
        res = []

        def key(v):
            bonus = 2.0 * fails[v]
            unreach = 1 if dists[v] < 0 else 0
            return (unreach, inw[v] - outw[v] - bonus, 1 if at_goal[v] else 0,
                    -agents[v]["area"], -dists[v], v)

        while remaining:
            v = min(remaining, key=key)
            remaining.discard(v)
            res.append(v)
            for (x, w) in adj_out[v]:
                if x in remaining:
                    inw[x] -= w
            for (x, w) in adj_in[v]:
                if x in remaining:
                    outw[x] -= w
        return res

    if t == 0:
        new = compute_order(200, 15)
        if len(new) == n and len(set(new)) == n:
            _mem["last_sig"] = tuple(new)
            return {"order": new, "keep": False}
        return {"order": order, "keep": False}

    off = state["off_plan"]
    unplanned = state["unplanned"]
    retry = max(1, state["retry"])
    since = t - state["last_plan"]
    want_unp = bool(unplanned) and since >= retry
    if not off and not want_unp:
        return None

    if tu < 0.4:
        gap = 1
    elif tu < 0.6:
        gap = 2
    elif tu < 0.75:
        gap = 4
    elif tu < 0.9:
        gap = 8
    else:
        gap = 16
    if since < gap:
        return None

    if want_unp and tu < 0.7:
        for a in unplanned:
            if not at_goal[a]:
                fails[a] += 1
        maxlen = 80 if n <= 120 else 50
        new = compute_order(maxlen, 12)
        sig = tuple(new)
        if sig == _mem["last_sig"]:
            rng = random.Random(t * 7919 + n * 31 + state["replans"])
            k = min(len(new), max(2, n // 10))
            head = new[:k]
            rng.shuffle(head)
            new = head + new[k:]
        if len(new) == n and len(set(new)) == n:
            _mem["last_sig"] = tuple(new)
            return {"order": new, "keep": False}

    if want_unp:
        unp = set(unplanned)
        head = [a for a in order if a not in unp]
        tail = sorted((a for a in order if a in unp),
                      key=lambda a: (1 if at_goal[a] else 0, -fails[a],
                                     -agents[a]["area"], -cur_dist(a), a))
        return {"order": head + tail, "keep": False}
    return {"order": order, "keep": False}
