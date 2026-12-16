# v1-S3-pp_pibt-r2: program 02acd297187b7dd9 (chosen on validation: 23 of 50 sets).
# Slot pp_pibt.replan of family pp_pibt; recipe v1. Exported by scripts/export_v1_data.py.
import heapq
import random
import itertools

_mem = {}


def replan(view, state):
    t = state["time"]
    n = view.n_agents
    m = _mem
    if t == 0 or m.get("last_t", -1) > t or m.get("n") != n:
        m.clear()
        m.update(n=n, route={}, gowner=None, rank=None, best=None, last_improve=0,
                 last_full=0, last_base=0, fulls=0, shakes=0, repairs=0,
                 unpl_since={}, abest=[None] * n, aprog=[0] * n)
    m["last_t"] = t

    poses = state["poses"]
    at_goal = state["at_goal"]
    agents = view.agents
    INF = view.INF
    big = 10 * (view.width + view.height)
    retry = max(1, state["retry"])
    tu = state["time_used"]
    pos_in = {a: k for k, a in enumerate(state["order"])}

    dists = []
    for i in range(n):
        d = view.dist(i, tuple(poses[i]))
        dists.append(d if d < INF else big)
    abest, aprog = m["abest"], m["aprog"]
    for i in range(n):
        if at_goal[i] or abest[i] is None or dists[i] < abest[i]:
            abest[i] = dists[i]
            aprog[i] = t
    stuck = [0 if at_goal[i] else t - aprog[i] for i in range(n)]
    total = sum(dists[i] for i in range(n) if not at_goal[i])
    if m["best"] is None or total < m["best"]:
        m["best"] = total
        m["last_improve"] = t

    unpl = list(state["unplanned"])
    off = list(state["off_plan"])
    us = m["unpl_since"]
    uset = set(unpl)
    for i in list(us.keys()):
        if i not in uset:
            del us[i]
    for i in unpl:
        if i not in us:
            us[i] = t

    def age(i):
        return t - us.get(i, t)

    if m["gowner"] is None:
        gowner = {}
        for j in range(n):
            g = agents[j]["goal"]
            if g[2] is None:
                cs = set()
                for h in range(4):
                    if view.fits(j, (g[0], g[1], h)):
                        cs.update(view.cells(j, (g[0], g[1], h)))
            else:
                cs = set(view.cells(j, tuple(g)))
            for c in cs:
                gowner.setdefault(c, []).append(j)
        m["gowner"] = gowner
    gowner = m["gowner"]

    def route(i, p):
        cache = m["route"]
        if len(cache) > 6000:
            cache.clear()
        k0 = (i, p)
        if k0 in cache:
            return cache[k0]
        cells = set(view.cells(i, p))
        d = view.dist(i, p)
        steps = 0
        while d < INF and d > 0 and steps < 300:
            bq, bd = None, d
            for q in view.neighbours(i, p):
                dq = view.dist(i, q)
                if dq < bd:
                    bq, bd = q, dq
            if bq is None:
                break
            p, d = bq, bd
            steps += 1
            cells.update(view.cells(i, p))
        cache[k0] = cells
        return cells

    def skey(i):
        return (1 if at_goal[i] else 0, -agents[i]["area"], -dists[i], i)

    def dep_order(pref):
        pref = set(pref)
        succ = [set() for _ in range(n)]
        indeg = [0] * n
        for i in range(n):
            if at_goal[i]:
                continue
            for c in route(i, tuple(poses[i])):
                for j in gowner.get(c, ()):
                    if j != i and j not in succ[i]:
                        succ[i].add(j)
                        indeg[j] += 1

        def key(i, *mid):
            return (0 if i in pref else 1, 1 if at_goal[i] else 0, -min(stuck[i] // 10, 8),
                    *mid, -agents[i]["area"], -dists[i], i)

        done = [False] * n
        heap = [(key(i), i) for i in range(n) if indeg[i] == 0]
        heapq.heapify(heap)
        order = []
        while len(order) < n:
            if heap:
                _, i = heapq.heappop(heap)
                if done[i]:
                    continue
            else:
                i = min((x for x in range(n) if not done[x]), key=lambda x: key(x, indeg[x]))
            done[i] = True
            order.append(i)
            for j in succ[i]:
                if not done[j]:
                    indeg[j] -= 1
                    if indeg[j] == 0:
                        heapq.heappush(heap, (key(j), j))
        return order

    rng = random.Random(t * 7919 + 31 * m["shakes"] + n)

    def noisy_order(first, shakes):
        noise = 0.5 + 0.5 * min(shakes, 4)
        fs = set(first)
        scored = []
        for i in range(n):
            if i in fs:
                continue
            if at_goal[i]:
                scored.append((1, 0.0, i))
            else:
                s = -(dists[i] + 3 * agents[i]["area"]) * (1.0 + noise * rng.random())
                scored.append((0, s, i))
        scored.sort()
        return list(first) + [s[2] for s in scored]

    def search(seeds, first, budget):
        tb = view.toolbox
        cap = 20000 if n <= 12 else 8000
        hold_k = 2 * retry + 10
        used = [0]
        best = [None, None]

        def evaluate(order):
            table = tb.new_table()
            fails = []
            cost = 0
            for i in order:
                used[0] += 1
                p = tuple(poses[i])
                path = table.path(i, p, cap=cap)
                if path is None:
                    fails.append(i)
                    table.hold(i, p, hold_k)
                    cost += 3 * dists[i] + hold_k
                else:
                    table.add_path(i, path)
                    cost += len(path) - 1
            sc = (len(fails), cost)
            if best[1] is None or sc < best[1]:
                best[1] = sc
                best[0] = list(order)
            return sc, fails

        seen = set()
        try:
            last_fails = []
            for o in seeds:
                to = tuple(o)
                if to in seen:
                    continue
                if best[1] is not None and used[0] + n > budget:
                    break
                seen.add(to)
                sc, fl = evaluate(o)
                if best[0] == list(o):
                    last_fails = fl
            if best[1] is not None and best[1][0] > 0 and n > 4:
                fset = set(last_fails)
                cur = [i for i in best[0] if i in fset] + [i for i in best[0] if i not in fset]
                k = 0
                while used[0] + n <= budget:
                    tc = tuple(cur)
                    if tc in seen:
                        cur = noisy_order(first, m["shakes"] + k)
                        k += 1
                        tc = tuple(cur)
                        if tc in seen:
                            break
                    seen.add(tc)
                    sc, fails = evaluate(cur)
                    if sc[0] == 0:
                        break
                    fset = set(fails)
                    if rng.random() < 0.3:
                        cur = noisy_order([i for i in cur if i in fset], m["shakes"] + k)
                        k += 1
                    else:
                        cur = [i for i in cur if i in fset] + [i for i in cur if i not in fset]
        except Exception:
            pass
        res = best[0] if best[0] is not None else list(seeds[0])
        m["rank"] = {a: r for r, a in enumerate(res)}
        return res

    def budget_for(scale):
        b = max(3 * n, min(400, 10 * n)) if n > 4 else 120
        b = int(b * scale)
        if tu > 0.4:
            b //= 2
        if tu > 0.6:
            b = min(b, 2 * n)
        return max(n, b)

    def full_search(pref, scale):
        m["last_full"] = t
        m["last_base"] = t
        m["fulls"] += 1
        m["repairs"] = 0
        first = sorted(pref, key=lambda i: (-age(i), -stuck[i], skey(i)))
        fs = set(first)
        seeds = [dep_order(pref),
                 first + [i for i in sorted(range(n), key=skey) if i not in fs],
                 first + [i for i in state["order"] if i not in fs]]
        return {"order": search(seeds, first, budget_for(scale)), "keep": False}

    if t == 0:
        seeds = [dep_order(()), sorted(range(n), key=skey)]
        if n <= 4:
            for p in itertools.permutations(range(n)):
                seeds.append(list(p))
        m["last_full"] = 0
        m["last_base"] = 0
        return {"order": search(seeds, [], budget_for(1.0)), "keep": False}

    rank = m["rank"] or {}

    def rk(i):
        return (rank.get(i, n + pos_in.get(i, i)), i)

    if tu > 0.85:
        return {"order": sorted(set(off), key=rk), "keep": True} if off else None

    early = tu < 0.7
    needy = [i for i in unpl if not at_goal[i]]
    stuck_age = max([age(i) for i in needy] or [0])
    trouble_any = bool(off) or bool(needy)
    if not trouble_any:
        m["repairs"] = 0

    # Escalation 1: agents unplanned too long.
    if (early and needy and stuck_age >= 2 * retry + 2
            and t - m["last_full"] >= 3 * retry):
        m["shakes"] += 1
        m["last_improve"] = t
        m["best"] = total
        return full_search(needy, 1.0)

    # Escalation 2: global stagnation.
    window = max(20, 3 * retry) + 10 * min(m["fulls"], 5)
    if (early and not all(at_goal) and t - m["last_improve"] >= window
            and t - m["last_full"] >= window):
        m["shakes"] += 1
        m["last_improve"] = t
        m["best"] = total
        return full_search([i for i in range(n) if stuck[i] >= window // 2 or i in uset], 1.0)

    # Escalation 3: many off-plan -> quick searched full replan.
    if off and len(off) > max(3, n // 3) and early and t - m["last_full"] >= retry:
        return full_search(needy, 0.4)

    # Escalation 4: repeated failing local repairs -> baseline full replan, current order.
    if (trouble_any and tu < 0.75 and m["repairs"] >= 3 and
            t - m["last_base"] >= max(retry, 3)):
        m["last_base"] = t
        m["repairs"] = 0
        first = sorted(needy, key=lambda i: (-age(i), rk(i)))
        fs = set(first)
        return {"order": first + [i for i in state["order"] if i not in fs], "keep": False}

    trouble = set(off)
    if unpl and (off or t - state["last_plan"] >= retry):
        trouble.update(unpl)
    if not trouble:
        return None

    occ = None
    if tu < 0.6:
        occ = {}
        for j in range(n):
            for c in view.cells(j, tuple(poses[j])):
                occ[c] = j
    extra = set()
    for i in trouble:
        if at_goal[i]:
            continue
        for c in route(i, tuple(poses[i])):
            for j in gowner.get(c, ()):
                if j != i and j not in trouble and at_goal[j]:
                    extra.add(j)
            if occ is not None:
                j = occ.get(c)
                if j is not None and j != i and j not in trouble:
                    extra.add(j)
    ex = sorted(extra, key=rk)[:max(8, n // 3)]
    if early and len(trouble) + len(ex) > (2 * n) // 3 and t - m["last_full"] >= retry:
        return full_search([i for i in trouble if not at_goal[i]], 0.4)
    m["repairs"] += 1
    prim = sorted(trouble, key=lambda i: (-age(i), rk(i)))
    return {"order": prim + ex, "keep": True}
