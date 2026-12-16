# v1-S3-pp_pibt-r1: program f73e15e98950bf28 (most-covering on validation: 21 of 50 sets).
# Slot pp_pibt.replan of family pp_pibt; recipe v1. Exported by scripts/export_v1_data.py.
import itertools
import random

MEM = {"seen": {}}


def replan(view, state):
    t = state["time"]
    n = view.n_agents
    order = list(state["order"])
    unplanned = list(state["unplanned"])
    trigger = (t == 0 or bool(state["off_plan"]) or
               (bool(unplanned) and t - state["last_plan"] >= state["retry"]))
    if not trigger:
        return None
    base = {"order": order, "keep": False}

    # Cheap fallback for big instances or when time is short.
    if state["time_used"] > 0.75 or n > 40:
        if unplanned and state["replans"] % 2 == 1:
            us = set(unplanned)
            return {"order": unplanned + [a for a in order if a not in us], "keep": False}
        return base

    poses = [tuple(p) for p in state["poses"]]
    at_goal = list(state["at_goal"])
    tb = view.toolbox
    key = tuple(poses)
    cnt = MEM["seen"].get(key, 0)
    MEM["seen"][key] = cnt + 1
    rng = random.Random(t * 7919 + cnt * 104729 + n * 31 + state["replans"])

    dists = []
    for i in range(n):
        d = view.dist(i, poses[i])
        dists.append(d if d < view.INF else 10 ** 6)

    cands = []
    seen_orders = set()

    def add(o):
        o = list(o)
        tup = tuple(o)
        if len(o) == n and tup not in seen_orders:
            seen_orders.add(tup)
            cands.append(o)

    add(order)
    if n <= 5:
        for p in itertools.permutations(range(n)):
            add(p)
    else:
        us = set(unplanned)
        add(unplanned + [a for a in order if a not in us])
        add([a for a in order if not at_goal[a]] + [a for a in order if at_goal[a]])
        add(sorted(range(n), key=lambda a: (at_goal[a], -dists[a])))
        add(sorted(range(n), key=lambda a: (-view.agents[a]["area"], -dists[a])))
        add(sorted(range(n), key=lambda a: dists[a]))
        add(list(reversed(order)))
        budget = max(4, min(16, 160 // max(1, n)))
        tries = 0
        while len(cands) < budget and tries < budget * 3:
            tries += 1
            o = list(range(n))
            rng.shuffle(o)
            add(o)
        # keep the current order first, then a random selection for repeated states
        if cnt > 0:
            head = cands[:1]
            rest = cands[1:]
            rng.shuffle(rest)
            cands = head + rest

    cap = 4000 if n <= 8 else 2500

    def evaluate(o, best):
        table = tb.new_table()
        fails = 0
        cost = 0
        for i in o:
            p = table.path(i, poses[i], cap=cap)
            if p is None:
                fails += 1
                cost += 2 * min(dists[i], 1000) + 20
            else:
                table.add_path(i, [tuple(q) for q in p])
                cost += len(p) - 1
            if best is not None and (fails, cost) > best:
                return None
        return (fails, cost)

    best = None
    best_order = order
    try:
        for o in cands:
            r = evaluate(o, best)
            if r is not None and (best is None or r < best):
                best = r
                best_order = o
                if best == (0, sum(min(d, 10 ** 6) for d in dists)):
                    break
    except ValueError:
        return base
    return {"order": list(best_order), "keep": False}
