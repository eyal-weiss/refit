# v1-S1-pibt-r1: program e83237ef04d916b8 (chosen on validation: 20 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
STATE = {}


def generate(order, step, view):
    T = step.time
    n = view.n_agents
    INF = view.INF
    sig = (n, view.width, view.height,
           tuple(tuple(view.agents[i]["start"]) for i in range(n)),
           tuple(tuple(view.agents[i]["goal"]) if view.agents[i]["goal"] is not None else None
                 for i in range(n)))
    if STATE.get("sig") != sig or STATE.get("last") is None or T != STATE["last"] + 1:
        STATE.clear()
        STATE["sig"] = sig
        STATE["plans"] = {}
        STATE["fail"] = {}
        STATE["next_try"] = {}
        STATE["last_full"] = -10 ** 9
        STATE["first"] = True
        STATE["vis"] = {}
        STATE["best"] = {}
    STATE["last"] = T

    plans = STATE["plans"]
    fail = STATE["fail"]
    next_try = STATE["next_try"]
    vis = STATE["vis"]
    best = STATE["best"]
    DEC = 0.97
    STUCK = 8

    cur = {i: tuple(step.pose(i)) for i in range(n)}
    states = [step.state(i) for i in range(n)]

    def vget(i, pose):
        e = vis.get((i, pose))
        if e is None:
            return 0.0
        dt = T - e[1]
        if dt < 0:
            dt = 0
        return e[0] * (DEC ** dt)

    # ---- visit counts and progress tracking ----
    for i in range(n):
        st = states[i]
        if st["at_goal"]:
            best[i] = (INF, T)
            continue
        p = cur[i]
        vis[(i, p)] = (vget(i, p) + 1.0, T)
        b = best.get(i)
        if b is None or st["dist"] < b[0] or b[0] >= INF:
            best[i] = (st["dist"], T)

    # ---- validate existing plans ----
    valid = {}
    for i in list(plans.keys()):
        t0, poses = plans[i]
        k = min(T - t0, len(poses) - 1)
        if k >= 0 and poses[k] == cur[i]:
            b = best.get(i)
            if (not states[i]["at_goal"] and b is not None and T - b[1] >= STUCK
                    and k < len(poses) - 1):
                # planned but not making progress: drop and replan
                del plans[i]
                fail[i] = fail.get(i, 0) + 1
                best[i] = (states[i]["dist"], T)
                continue
            valid[i] = poses[k:]
        else:
            del plans[i]

    full = STATE["first"] or (
        T - STATE["last_full"] >= 12 and any(fail.get(i, 0) >= 6 for i in range(n)))

    tb = view.toolbox
    if full:
        STATE["first"] = False
        STATE["last_full"] = T
        plans.clear()
        valid = {}
        dists = {i: states[i]["dist"] for i in range(n)}
        cands = sorted(range(n), key=lambda i: (-fail.get(i, 0), -dists[i], i))
        cap = 10000
        max_calls = n
    else:
        pos_in_order = {a: k for k, a in enumerate(order)}
        cands = [i for i in range(n) if i not in valid and next_try.get(i, -1) <= T]
        cands.sort(key=lambda i: (-fail.get(i, 0), -states[i]["elapsed"],
                                  pos_in_order.get(i, n)))
        cap = 3000
        max_calls = 12

    if cands:
        table = tb.new_table()
        for i, rem in list(valid.items()):
            try:
                table.add_path(i, rem)
            except ValueError:
                plans.pop(i, None)
                valid.pop(i, None)
        candset = set(cands[:max_calls])
        if not full:
            # short holds for unplanned, not-at-goal agents not being planned now
            for j in range(n):
                if j in valid or j in candset or states[j]["at_goal"]:
                    continue
                try:
                    table.hold(j, cur[j], 2)
                except ValueError:
                    pass
        calls = 0
        for i in cands:
            if calls >= max_calls:
                break
            calls += 1
            p = None
            try:
                p = table.path(i, cur[i], cap=cap)
            except ValueError:
                p = None
            if p:
                p = [tuple(q) for q in p]
                try:
                    table.add_path(i, p)
                    plans[i] = (T, p)
                    fail[i] = 0
                    next_try[i] = T
                    best[i] = (states[i]["dist"], T)
                except ValueError:
                    fail[i] = fail.get(i, 0) + 1
                    next_try[i] = T + min(fail[i], 4)
            else:
                fail[i] = fail.get(i, 0) + 1
                next_try[i] = T + min(fail[i], 4)

    nxt = {}
    for i, (t0, poses) in plans.items():
        k = T - t0
        nxt[i] = poses[min(k + 1, len(poses) - 1)]

    MAXD = 8
    PER_AGENT = 200
    budget = [0]

    def ranked(i, depth):
        opts = step.options(i)
        keyed = []
        for idx, o in enumerate(opts):
            if depth > 0 and o["wait"]:
                continue
            d = o["dist"]
            if d >= INF:
                continue
            pose = tuple(o["pose"])
            pen = 0.0 if d == 0 else min(vget(i, pose), 12.0) * 0.4
            if depth == 0:
                key = (d + pen, o["blockers"], 1 if o["wait"] else 0, idx)
            else:
                key = (o["blockers"], d + pen, idx)
            keyed.append((key, pose))
        keyed.sort(key=lambda t: t[0])
        return [p for _, p in keyed]

    def push(i, depth):
        if depth > 0:
            if step.exhausted() or depth > MAXD or budget[0] <= 0:
                return False
        budget[0] -= 1
        here = cur[i]
        cands_p = []
        if i in nxt:
            cands_p.append(nxt[i])
            if depth == 0:
                cands_p.append(here)
        cands_p.extend(ranked(i, depth))
        seen = set()
        for p in cands_p:
            if p in seen:
                continue
            seen.add(p)
            if depth > 0 and p == here:
                continue
            ok, bl = step.check(i, p)
            if not ok:
                continue
            if bl and (budget[0] <= 0 or step.exhausted()):
                continue
            m = step.mark()
            step.assign(i, p)
            if push_all(bl, depth):
                return True
            step.undo(m)
        return False

    def push_all(agents, depth):
        for j in agents:
            if step.assigned(j) is None and not push(j, depth + 1):
                return False
        return True

    for i in step.constrained():
        budget[0] = PER_AGENT
        m = step.mark()
        if not push_all(step.blockers_of(i), 0):
            step.undo(m)

    pos_in_order = {a: k for k, a in enumerate(order)}
    planned = [i for i in order if i in nxt]
    unplanned = [i for i in range(n) if i not in nxt]
    unplanned.sort(key=lambda i: (1 if states[i]["at_goal"] else 0,
                                  -states[i]["elapsed"], pos_in_order.get(i, n)))
    for i in planned + unplanned:
        if step.assigned(i) is not None:
            continue
        budget[0] = PER_AGENT
        if not push(i, 0):
            here = cur[i]
            ok, bl = step.check(i, here)
            if ok and not bl:
                step.assign(i, here)
