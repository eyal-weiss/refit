# v1-S2-pp_pibt-r1: program b0011b3ecf5a814d (chosen on validation: 25 of 50 sets).
# Slot pp_pibt.replan of family pp_pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

mem = {}


def replan(view, state):
    t = state["time"]
    n = view.n_agents
    if t == 0 or mem.get("n") != n or t < mem.get("t", -1):
        mem.clear()
        mem["n"] = n
        mem["best_total"] = None
        mem["best_goal"] = -1
        mem["last_prog"] = t
        mem["esc"] = 0
        mem["stalls"] = 0
        mem["bd"] = [None] * n
        mem["bt"] = [t] * n
    mem["t"] = t

    poses = [tuple(p) for p in state["poses"]]
    at_goal = state["at_goal"]
    used = state["time_used"]
    retry = max(1, int(state["retry"]))
    INF = view.INF
    cur_order = list(state["order"])
    bd = mem["bd"]
    bt = mem["bt"]

    def complete(order):
        seen = set()
        out = []
        for a in order:
            if 0 <= a < n and a not in seen:
                seen.add(a)
                out.append(a)
        for a in range(n):
            if a not in seen:
                out.append(a)
        return out

    # progress tracking
    total = 0
    ngoal = 0
    dists = [0] * n
    for i in range(n):
        if at_goal[i]:
            ngoal += 1
            bd[i] = 0
            bt[i] = t
            continue
        d = view.dist(i, poses[i])
        if d >= INF:
            d = 1000
        dists[i] = d
        if bd[i] is None or d < bd[i]:
            bd[i] = d
            bt[i] = t
        total += d
    improved = False
    if mem["best_total"] is None or total < mem["best_total"]:
        mem["best_total"] = total
        improved = True
    if ngoal > mem["best_goal"]:
        mem["best_goal"] = ngoal
        improved = True
    if improved:
        mem["last_prog"] = t
        if mem["esc"] > 0 and ngoal > mem.get("esc_goal", -1):
            mem["esc"] = max(0, mem["esc"] - 1)

    def evaluate(order, cap):
        tb = view.toolbox
        table = tb.new_table()
        fails = 0
        cost = 0
        for a in order:
            p = poses[a]
            path = table.path(a, p, cap)
            if path is None:
                fails += 1
                table.hold(a, p, 3)
                cost += 1000
            else:
                table.add_path(a, [tuple(q) for q in path])
                cost += len(path) - 1
        return (fails, cost)

    if t == 0:
        order = complete(cur_order)
        if n <= 30 and used < 0.3:
            try:
                cands = [order]
                big_first = sorted(range(n), key=lambda a: (-view.agents[a]["area"], -dists[a], a))
                far_first = sorted(range(n), key=lambda a: (-dists[a], -view.agents[a]["area"], a))
                near_first = sorted(range(n), key=lambda a: (dists[a], -view.agents[a]["area"], a))
                for c in (big_first, far_first, near_first):
                    if c not in cands:
                        cands.append(c)
                best = None
                best_sc = None
                cap = 4000 if n <= 15 else 2500
                for c in cands:
                    sc = evaluate(c, cap)
                    if best_sc is None or sc < best_sc:
                        best_sc = sc
                        best = c
                    if sc[0] == 0 and best is not None and len(cands) > 0 and c is not cands[0]:
                        pass
                    if state["time_used"] > 0.3:
                        break
                if best is not None:
                    order = best
            except ValueError:
                order = complete(cur_order)
        return {"order": order, "keep": False}

    if ngoal == n:
        return None

    # stall escape
    stall = t - mem["last_prog"]
    limit = max(12, 3 * retry) * (1 + mem["esc"])
    if stall >= limit and used < 0.75:
        mem["esc"] = min(mem["esc"] + 1, 4)
        mem["esc_goal"] = ngoal
        mem["stalls"] += 1
        mem["last_prog"] = t
        mem["best_total"] = total
        active = [i for i in cur_order if not at_goal[i]]
        done = [i for i in cur_order if at_goal[i]]
        if mem["stalls"] % 2 == 1:
            pos = {a: k for k, a in enumerate(cur_order)}
            active.sort(key=lambda i: (bt[i], pos[i]))
        else:
            rng = random.Random(t * 7919 + state["replans"] * 31 + n * 101 + 7)
            rng.shuffle(active)
        return {"order": complete(active + done), "keep": False}

    # baseline rule
    if state["off_plan"] or (state["unplanned"] and t - state["last_plan"] >= retry):
        return {"order": complete(cur_order), "keep": False}
    return None
