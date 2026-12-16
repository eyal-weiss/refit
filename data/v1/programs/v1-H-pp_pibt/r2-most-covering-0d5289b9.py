# v1-H-pp_pibt-r2: program 0d5289b947afca18 (most-covering on validation: 13 of 45 sets).
# Slot pp_pibt.replan of family pp_pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

_mem = {}


def replan(view, state):
    t = state["time"]
    used = state["time_used"]
    order = list(state["order"])
    off = list(state["off_plan"])
    unplanned = list(state["unplanned"])
    poses = state["poses"]
    at_goal = state["at_goal"]
    n = view.n_agents
    INF = view.INF
    since = t - state["last_plan"]
    retry_due = bool(unplanned) and since >= state["retry"]
    big = 10 ** 6

    def dists():
        out = []
        for i in range(n):
            d = view.dist(i, tuple(poses[i]))
            if d >= INF:
                d = big
            out.append(d)
        return out

    if t == 0 or "best_sum" not in _mem:
        _mem.clear()
        d = dists()
        _mem["best_sum"] = sum(d)
        _mem["best_goals"] = sum(1 for g in at_goal if g)
        _mem["last_improve"] = t
        _mem["agent_best"] = list(d)
        _mem["agent_last"] = [t] * n
        _mem["last_perturb"] = -10 ** 9
        _mem["perturbs"] = 0
        _mem["last_full"] = 0
        return {"order": order, "keep": False}

    d = dists()
    ab = _mem["agent_best"]
    al = _mem["agent_last"]
    for i in range(n):
        if d[i] < ab[i]:
            ab[i] = d[i]
            al[i] = t
        elif at_goal[i]:
            al[i] = t
    total = sum(d)
    goals = sum(1 for g in at_goal if g)
    if total < _mem["best_sum"] or goals > _mem["best_goals"]:
        _mem["best_sum"] = min(total, _mem["best_sum"])
        _mem["best_goals"] = max(goals, _mem["best_goals"])
        _mem["last_improve"] = t
    stall = t - _mem["last_improve"]

    occ_cache = []

    def occupancy():
        if occ_cache:
            return occ_cache[0]
        occ = {}
        for j in range(n):
            for c in view.cells(j, tuple(poses[j])):
                occ[(c[0], c[1])] = j
        occ_cache.append(occ)
        return occ

    def blockers(i, steps=20):
        occ = occupancy()
        pose = tuple(poses[i])
        dd = view.dist(i, pose)
        found = []
        seen = {i}
        for _ in range(steps):
            if dd <= 0 or dd >= INF:
                break
            best = None
            for q in view.neighbours(i, pose):
                q = tuple(q)
                dq = view.dist(i, q)
                if dq < dd and (best is None or dq < best[0]
                                or (dq == best[0] and q < best[1])):
                    best = (dq, q)
            if best is None:
                break
            dd, pose = best
            for c in view.cells(i, pose):
                j = occ.get((c[0], c[1]))
                if j is not None and j not in seen:
                    seen.add(j)
                    found.append(j)
        return found

    def blocker_repair(core):
        cand = []
        seen = set()
        for i in core:
            if i not in seen and 0 <= i < n:
                seen.add(i)
                cand.append(i)
        moving, parked = [], []
        for i in core:
            for j in blockers(i):
                if j in seen:
                    continue
                seen.add(j)
                (parked if at_goal[j] else moving).append(j)
        cand += moving + parked
        for i in off + unplanned:
            if i not in seen and 0 <= i < n:
                seen.add(i)
                cand.append(i)
        return cand

    # Long stall: perturb (rarely, so solved instances keep baseline behaviour).
    if stall >= 25 and goals < n and used < 0.9:
        gap = 10 if used < 0.5 else (20 if used < 0.75 else 40)
        if t - _mem["last_perturb"] >= gap:
            _mem["last_perturb"] = t
            _mem["perturbs"] += 1
            k = _mem["perturbs"]
            rng = random.Random(t * 7919 + k * 104729 + n)
            todo = [i for i in range(n) if not at_goal[i]]
            done = [i for i in order if 0 <= i < n and at_goal[i]]
            if k % 2 == 0:
                todo.sort(key=lambda i: (-(t - al[i]), -d[i], i))
                core = todo[:max(2, min(6, n // 8))]
                return {"order": blocker_repair(core), "keep": True}
            todo.sort(key=lambda i: (-(t - al[i]) + rng.random() * 4.0, i))
            rng.shuffle(done)
            new = todo + done
            seen = set(new)
            for i in range(n):
                if i not in seen:
                    new.append(i)
            _mem["last_full"] = t
            return {"order": new, "keep": False}

    drifted = bool(off)
    if not (drifted or retry_due):
        return None

    # Baseline behaviour while time is plentiful.
    if used < 0.5:
        _mem["last_full"] = t
        return {"order": order, "keep": False}

    # Throttle expensive full replans late in the budget.
    full_gap = 5 if used < 0.7 else (15 if used < 0.85 else 40)
    if t - _mem["last_full"] >= full_gap:
        _mem["last_full"] = t
        return {"order": order, "keep": False}
    pos = {a: k for k, a in enumerate(order)}
    lst = []
    seen = set()
    for a in sorted(off, key=lambda a: pos.get(a, n)):
        if a not in seen and 0 <= a < n:
            seen.add(a)
            lst.append(a)
    if retry_due:
        for a in sorted(unplanned, key=lambda a: pos.get(a, n)):
            if a not in seen and 0 <= a < n:
                seen.add(a)
                lst.append(a)
    if not lst:
        return None
    return {"order": lst, "keep": True}
