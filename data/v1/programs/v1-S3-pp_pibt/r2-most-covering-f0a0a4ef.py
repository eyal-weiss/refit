# v1-S3-pp_pibt-r2: program f0a0a4ef824fe318 (most-covering on validation: 23 of 50 sets).
# Slot pp_pibt.replan of family pp_pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

mem = {}


def replan(view, state):
    t = state["time"]
    n = view.n_agents
    big = 10 ** 6
    if t == 0 or mem.get("t", -1) >= t or "best" not in mem:
        mem.clear()
        mem["best"] = None
        mem["last_imp"] = t
        mem["last_shuffle"] = t
        mem["shuffles"] = 0
        mem["abest"] = [big + 1] * n
        mem["aimp"] = [t] * n
    mem["t"] = t

    poses = state["poses"]
    at_goal = state["at_goal"]
    if all(at_goal):
        return None

    abest = mem["abest"]
    aimp = mem["aimp"]
    dists = []
    total = 0
    for i in range(n):
        if at_goal[i]:
            d = 0
        else:
            d = view.dist(i, tuple(poses[i]))
            if d >= view.INF:
                d = big
        dists.append(d)
        total += d
        if d < abest[i]:
            abest[i] = d
            aimp[i] = t
    if mem["best"] is None or total < mem["best"]:
        mem["best"] = total
        mem["last_imp"] = t

    off_plan = list(state["off_plan"])
    unplanned = list(state["unplanned"])
    unplanned_set = set(unplanned)

    first_step = t == 0
    drifted = bool(off_plan)
    retry_due = bool(unplanned) and t - state["last_plan"] >= state["retry"]

    late = state["time_used"] > 0.85
    window = 10 + 2 * min(mem["shuffles"], 10)
    stuck = (not late and t - mem["last_imp"] >= window
             and t - mem["last_shuffle"] >= window)

    if not (first_step or drifted or retry_due or stuck):
        return None

    if late:
        return {"order": list(state["order"]), "keep": False}

    if first_step:
        order = sorted(range(n), key=lambda i: (
            at_goal[i], -view.agents[i]["area"], -dists[i], i))
        return {"order": order, "keep": False}

    if stuck:
        mem["shuffles"] += 1
        mem["last_shuffle"] = t
        rng = random.Random(t * 7919 + mem["shuffles"] * 104729 + n * 31)
        active = [i for i in range(n) if not at_goal[i]]
        done = [i for i in range(n) if at_goal[i]]
        rng.shuffle(done)
        if mem["shuffles"] % 2 == 1:
            stalled = [i for i in active if t - aimp[i] >= window]
            rest = [i for i in active if t - aimp[i] < window]
            rng.shuffle(stalled)
            rng.shuffle(rest)
            order = stalled + rest + done
        else:
            rng.shuffle(active)
            order = active + done
        return {"order": order, "keep": False}

    cur = list(state["order"])
    front = [i for i in cur if i in unplanned_set and not at_goal[i]]
    mid = [i for i in cur if i not in unplanned_set and not at_goal[i]]
    back = [i for i in cur if at_goal[i]]
    order = front + mid + back

    if n > 30 and not retry_due:
        off_set = set(off_plan)
        listed = [i for i in order if i in off_set or i in unplanned_set]
        if listed:
            return {"order": listed, "keep": True}
    return {"order": order, "keep": False}
