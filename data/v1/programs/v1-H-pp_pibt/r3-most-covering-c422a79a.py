# v1-H-pp_pibt-r3: program c422a79a47b7cf06 (most-covering on validation: 14 of 45 sets).
# Slot pp_pibt.replan of family pp_pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

mem = {}


def replan(view, state):
    t = state["time"]
    n = view.n_agents
    if t == 0 or mem.get("last_t", -1) > t or mem.get("n") != n:
        mem.clear()
        mem["n"] = n
        mem["best"] = [10 ** 9] * n
        mem["last_imp"] = [0] * n
        mem["fails"] = [0] * n
        mem["best_total"] = 10 ** 12
        mem["last_prog"] = 0
        mem["last_stall"] = 0
        mem["stalls"] = 0
        mem["prev_unpl"] = set()
    mem["last_t"] = t

    poses = state["poses"]
    at_goal = state["at_goal"]
    INF = view.INF
    order = list(state["order"])

    if t == 0:
        return {"order": order, "keep": False}

    # progress bookkeeping
    best = mem["best"]
    last_imp = mem["last_imp"]
    total = 0
    for i in range(n):
        if at_goal[i]:
            last_imp[i] = t
            d = 0
        else:
            d = view.dist(i, tuple(poses[i]))
            if d >= INF:
                d = 1000
        if d < best[i]:
            best[i] = d
            last_imp[i] = t
        total += d
    if total < mem["best_total"]:
        mem["best_total"] = total
        mem["last_prog"] = t

    unpl = set(state["unplanned"])
    fails = mem["fails"]
    if t - state["last_plan"] == 1:
        for i in unpl:
            if not at_goal[i]:
                fails[i] += 1
    mem["prev_unpl"] = unpl

    tu = state["time_used"]
    off = state["off_plan"]
    since = t - state["last_plan"]

    # stall -> full replan with re-prioritisation
    if tu < 0.35:
        stall_gap = 15
    elif tu < 0.65:
        stall_gap = 30
    else:
        stall_gap = 10 ** 9
    if t - mem["last_prog"] >= stall_gap and t - mem["last_stall"] >= stall_gap:
        mem["stalls"] += 1
        mem["last_stall"] = t
        mem["last_prog"] = t
        rng = random.Random(t * 7919 + n * 31 + mem["stalls"])
        pos = {a: k for k, a in enumerate(order)}
        ng = [i for i in order if not at_goal[i]]
        ag = [i for i in order if at_goal[i]]
        noise = {i: rng.random() for i in ng}
        ng.sort(key=lambda i: (-min(fails[i], 4),
                               -(1 if (t - last_imp[i]) >= stall_gap else 0),
                               noise[i] * 0.5 + pos[i] / max(1, n)))
        return {"order": ng + ag, "keep": False}

    # baseline triggers, throttled when time gets scarce
    if tu < 0.5:
        gap = 1
    elif tu < 0.7:
        gap = 3
    elif tu < 0.85:
        gap = 6
    else:
        gap = 12
    trigger = False
    if off and since >= gap:
        trigger = True
    if unpl and since >= max(state["retry"], gap):
        trigger = True
    if not trigger:
        return None
    return {"order": order, "keep": False}
