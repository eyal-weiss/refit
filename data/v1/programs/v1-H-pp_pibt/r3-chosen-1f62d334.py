# v1-H-pp_pibt-r3: program 1f62d3347409bb14 (chosen on validation: 10 of 45 sets).
# Slot pp_pibt.replan of family pp_pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

mem = {}


def replan(view, state):
    t = state["time"]
    n = view.n_agents
    if t == 0 or mem.get("last_t", -1) > t or mem.get("n") != n:
        mem.clear()
        mem["n"] = n
        mem["best_total"] = 10 ** 12
        mem["last_prog"] = 0
        mem["last_search"] = -1000
        mem["searches"] = 0
    mem["last_t"] = t

    poses = [tuple(p) for p in state["poses"]]
    at_goal = state["at_goal"]
    INF = view.INF
    order = list(state["order"])
    tu = state["time_used"]
    since = t - state["last_plan"]
    unpl = list(state["unplanned"])
    off = state["off_plan"]

    dists = []
    total = 0
    for i in range(n):
        if at_goal[i]:
            d = 0
        else:
            d = view.dist(i, poses[i])
            if d >= INF:
                d = 1000
        dists.append(d)
        total += d
    if total < mem["best_total"]:
        mem["best_total"] = total
        mem["last_prog"] = t

    def simulate(cand, cap):
        tb = view.toolbox
        table = tb.new_table()
        failed = []
        cost = 0
        for i in cand:
            p = table.path(i, poses[i], cap)
            if p is None:
                failed.append(i)
                cost += 3 * dists[i] + 50
            else:
                table.add_path(i, p)
                cost += len(p)
        return len(failed), cost, failed

    def promote(cand, failed):
        fs = set(failed)
        return [i for i in cand if i in fs] + [i for i in cand if i not in fs]

    def search(extra_random):
        rng = random.Random(t * 7919 + n * 131 + mem["searches"])
        mem["searches"] += 1
        if tu < 0.15:
            cap = 6000
        elif tu < 0.3:
            cap = 3000
        else:
            cap = 1500
        ng = [i for i in order if not at_goal[i]]
        ag = [i for i in order if at_goal[i]]
        cands = [order]
        unset = set(unpl)
        cands.append([i for i in order if i in unset] + [i for i in order if i not in unset])
        cands.append(sorted(ng, key=lambda i: (-view.agents[i]["area"], -dists[i])) + ag)
        cands.append(sorted(ng, key=lambda i: -dists[i]) + ag)
        for _ in range(extra_random):
            s = list(ng)
            rng.shuffle(s)
            cands.append(s + ag)
        seen = set()
        best = None
        for c in cands:
            key = tuple(c)
            if key in seen:
                continue
            seen.add(key)
            nf, cost, failed = simulate(c, cap)
            if best is None or (nf, cost) < (best[0], best[1]):
                best = (nf, cost, failed, c)
            if nf == 0 and cost <= sum(dists) + n:
                break
            if state["time_used"] > 0.5:
                break
        nf, cost, failed, c = best
        it = 0
        while failed and it < 2 and state["time_used"] < 0.5:
            c2 = promote(c, failed)
            nf2, cost2, failed2 = simulate(c2, cap)
            it += 1
            if (nf2, cost2) < (nf, cost):
                nf, cost, failed, c = nf2, cost2, failed2, c2
            else:
                break
        return c

    retry_due = bool(unpl) and since >= state["retry"]
    stalled = t - mem["last_prog"] >= 20 and t - mem["last_search"] >= 20

    can_search = tu < 0.45 and n <= 400
    if can_search and (t == 0 or stalled or (retry_due and t - mem["last_search"] >= 5)):
        mem["last_search"] = t
        if stalled:
            mem["last_prog"] = t
        c = search(3 if stalled else 1)
        if len(set(c)) == n and len(c) == n:
            return {"order": list(c), "keep": False}
        return {"order": order, "keep": False}

    if t == 0:
        return {"order": order, "keep": False}

    if tu < 0.5:
        gap = 1
    elif tu < 0.7:
        gap = 3
    elif tu < 0.85:
        gap = 6
    else:
        gap = 12
    if (off and since >= gap) or (unpl and since >= max(state["retry"], gap)):
        return {"order": order, "keep": False}
    return None
