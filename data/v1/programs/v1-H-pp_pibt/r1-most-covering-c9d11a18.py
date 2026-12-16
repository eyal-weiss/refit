# v1-H-pp_pibt-r1: program c9d11a18dfd8efd1 (most-covering on validation: 15 of 45 sets).
# Slot pp_pibt.replan of family pp_pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

MEM = {}


def replan(view, state):
    t = state["time"]
    n = view.n_agents
    if t == 0 or MEM.get("t", t) >= t:
        MEM.clear()
        MEM.update(best=None, goal_t=t, best_goal=-1, last_full=t, last_esc=t,
                   esc_k=0, bd=[10 ** 9] * n, imp=[t] * n, last_unpl=t)
    MEM["t"] = t
    poses = [tuple(p) for p in state["poses"]]
    at_goal = state["at_goal"]
    INF, tb, tu = view.INF, view.toolbox, state["time_used"]
    retry = max(1, int(state["retry"]))

    def valid(o):
        return o is not None and len(o) == n and len(set(o)) == n and all(0 <= a < n for a in o)

    cur = list(state["order"])
    if not valid(cur):
        cur = list(range(n))

    big = 10 * (view.width + view.height)
    bd, imp = MEM["bd"], MEM["imp"]
    for i in range(n):
        if at_goal[i]:
            bd[i] = 0
            imp[i] = t
            continue
        v = view.dist(i, poses[i])
        if v >= INF:
            v = big
        if v < bd[i]:
            bd[i] = v
            imp[i] = t

    cap = 5000

    def sim(order):
        table = tb.new_table()
        fails = []
        cost = 0
        for a in order:
            p = table.path(a, poses[a], cap)
            if p is None:
                fails.append(a)
                table.hold(a, poses[a], 64)
                d = view.dist(a, poses[a])
                cost += 64 + (d if d < INF else 1000)
            else:
                table.add_path(a, p)
                cost += len(p) - 1
        return (len(fails), cost), fails

    def budget():
        if tu < 0.25:
            b = 5
        elif tu < 0.45:
            b = 3
        elif tu < 0.6:
            b = 2
        elif tu < 0.72:
            b = 1
        else:
            b = 0
        if n > 60:
            b = min(b, 2)
        if n > 120:
            b = min(b, 1)
        return b

    def search(seeds, evals):
        best_sc, best_o, best_f = None, None, None
        used = 0
        for o in seeds:
            if not valid(o) or used >= max(1, evals):
                continue
            sc, f = sim(o)
            used += 1
            if best_sc is None or sc < best_sc:
                best_sc, best_o, best_f = sc, list(o), f
        if best_o is None:
            return None
        o, f = best_o, best_f
        while used < evals and f:
            fs = set(f)
            front = [a for a in o if a in fs]
            new = front + [a for a in o if a not in fs]
            sc, f2 = sim(new)
            used += 1
            if sc < best_sc:
                best_sc, best_o, best_f = sc, new, f2
                o, f = new, f2
            else:
                break
        return best_o

    def anchor():
        b = MEM["best"]
        return b if valid(b) else cur

    if t == 0:
        ev = budget()
        if ev > 0:
            area_o = sorted(range(n), key=lambda i: (-view.agents[i]["area"], -view.agents[i]["start_dist"], i))
            far_o = sorted(range(n), key=lambda i: (-view.agents[i]["start_dist"], i))
            near_o = sorted(range(n), key=lambda i: (view.agents[i]["start_dist"], i))
            o = search([cur, area_o, far_o, near_o], ev + 3)
            if valid(o):
                MEM["best"] = o
                MEM["last_full"] = t
                return {"order": o, "keep": False}
        MEM["best"] = cur
        return {"order": cur, "keep": False}

    ng = sum(1 for g in at_goal if g)
    if ng > MEM["best_goal"]:
        MEM.update(best_goal=ng, goal_t=t, esc_k=0)

    S = max(14, 3 * retry)
    if ng < n and tu < 0.8 and t - MEM["goal_t"] >= S and t - MEM["last_esc"] >= S:
        k = MEM["esc_k"]
        MEM.update(esc_k=k + 1, last_esc=t, last_full=t, last_unpl=t)
        base = anchor()
        rng = random.Random(t * 7919 + k * 104729 + n * 31)
        stalled = [i for i in range(n) if not at_goal[i] and t - imp[i] >= S]
        rng.shuffle(stalled)
        ss = set(stalled)
        st_o = stalled + [a for a in base if a not in ss]
        ngl = [i for i in range(n) if not at_goal[i]]
        gl = [i for i in range(n) if at_goal[i]]
        rng.shuffle(ngl)
        rnd_o = ngl + gl
        rev_o = list(reversed(base))
        seeds = [st_o, rnd_o, rev_o] if k % 2 == 0 else [rnd_o, st_o, rev_o]
        ev = max(1, budget())
        if tu >= 0.6:
            o = seeds[0]
        else:
            o = search(seeds, ev + 2)
        if valid(o):
            MEM["best"] = o
            return {"order": o, "keep": False}
        return {"order": cur, "keep": False}

    off = [i for i in state["off_plan"] if 0 <= i < n]
    unplanned = [i for i in state["unplanned"] if 0 <= i < n]
    need_unpl = bool(unplanned) and t - state["last_plan"] >= retry
    if not off and not need_unpl:
        return None

    gap = 2 if tu < 0.3 else (4 if tu < 0.6 else 10 ** 9)
    if tu < 0.7 and t - MEM["last_full"] >= gap:
        MEM["last_full"] = t
        MEM["last_unpl"] = t
        base = anchor()
        ev = budget()
        if ev >= 2:
            o = search([base, cur], ev)
        else:
            o = base
        if valid(o):
            MEM["best"] = o
            return {"order": o, "keep": False}
        return {"order": cur, "keep": False}

    troubled = set(off)
    ugap = retry if tu < 0.7 else (3 * retry if tu < 0.88 else 8 * retry)
    if unplanned and t - MEM["last_unpl"] >= ugap:
        troubled.update(unplanned)
        MEM["last_unpl"] = t
    if not troubled:
        return None
    pos = {a: k for k, a in enumerate(anchor())}
    order = sorted(troubled, key=lambda i: (at_goal[i], pos.get(i, n), i))
    return {"order": order, "keep": True}
