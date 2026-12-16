# v1-H-pp_pibt-r1: program 880d032441b09be2 (chosen on validation: 9 of 45 sets).
# Slot pp_pibt.replan of family pp_pibt; recipe v1. Exported by scripts/export_v1_data.py.
MEM = {}


def replan(view, state):
    t = state["time"]
    n = view.n_agents
    if t == 0 or "t" not in MEM or MEM["t"] >= t:
        MEM.clear()
        MEM.update(best_d=[10 ** 9] * n, imp_t=[t] * n, last_esc=t, esc_np=0,
                   best_goal=-1, goal_t=t, last_unpl=t)
    MEM["t"] = t
    order_cur = list(state["order"])
    if t == 0:
        return {"order": order_cur, "keep": False}

    poses = state["poses"]
    at_goal = state["at_goal"]
    INF = view.INF
    retry = max(1, int(state["retry"]))
    tu = state["time_used"]
    big = 10 * (view.width + view.height)

    best_d = MEM["best_d"]
    imp_t = MEM["imp_t"]
    for i in range(n):
        if at_goal[i]:
            best_d[i] = 0
            imp_t[i] = t
            continue
        v = view.dist(i, tuple(poses[i]))
        if v >= INF:
            v = big
        if v < best_d[i]:
            best_d[i] = v
            imp_t[i] = t

    ng = sum(1 for g in at_goal if g)
    if ng > MEM["best_goal"]:
        MEM["best_goal"] = ng
        MEM["goal_t"] = t
        MEM["esc_np"] = 0

    off = [i for i in state["off_plan"] if 0 <= i < n]
    unplanned = [i for i in state["unplanned"] if 0 <= i < n]

    # Conservative stagnation escalation: full replan with stuck agents first.
    S = max(20, 4 * retry)
    if ng < n and tu < 0.8 and t - MEM["goal_t"] >= S:
        stuck = [i for i in range(n) if not at_goal[i] and t - imp_t[i] >= S]
        gap = S * (1 + min(MEM["esc_np"], 6))
        if stuck and t - MEM["last_esc"] >= gap:
            MEM["last_esc"] = t
            MEM["esc_np"] += 1
            MEM["last_unpl"] = t
            stuck.sort(key=lambda i: (-(t - imp_t[i]), -view.agents[i]["area"], i))
            sset = set(stuck)
            order = stuck + [i for i in order_cur if i not in sset]
            return {"order": order, "keep": False}

    need_unpl = bool(unplanned) and t - state["last_plan"] >= retry
    if not off and not need_unpl:
        return None

    if tu < 0.7:
        # Baseline behaviour.
        MEM["last_unpl"] = t
        return {"order": order_cur, "keep": False}

    # Low time budget: cheaper local repairs.
    troubled = list(off)
    unpl_gap = 3 * retry if tu < 0.88 else 8 * retry
    if unplanned and t - MEM["last_unpl"] >= unpl_gap:
        troubled += [i for i in unplanned if i not in set(off)]
        MEM["last_unpl"] = t
    if not troubled:
        return None
    pos = {a: k for k, a in enumerate(order_cur)}
    troubled = sorted(set(troubled), key=lambda i: (at_goal[i], pos.get(i, n), i))
    return {"order": troubled, "keep": True}
