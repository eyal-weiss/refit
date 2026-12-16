# v1-S1-pibt-r1: program 543576d04ebe660d (most-covering on validation: 25 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
STATE = {}


def generate(order, step, view):
    import random
    T = step.time
    n = view.n_agents
    sig = (n, view.width, view.height,
           tuple(tuple(view.agents[i]["start"]) for i in range(n)),
           tuple(tuple(view.agents[i]["goal"]) if view.agents[i]["goal"] is not None else None
                 for i in range(n)))
    if STATE.get("sig") != sig or STATE.get("last") is None or T != STATE["last"] + 1:
        STATE.clear()
        STATE["sig"] = sig
        STATE["plans"] = {}
        STATE["mode"] = "pibt"
        STATE["fail"] = {}
        STATE["visits"] = {}
        STATE["next_attempt"] = T
        STATE["att_fail"] = 0
        STATE["pplans"] = {}
        STATE["pfail"] = {}
        STATE["pnext"] = {}
        STATE["best_goal"] = -1
        STATE["best_dsum"] = None
        STATE["stall"] = 0
    STATE["last"] = T

    plans = STATE["plans"]
    fail = STATE["fail"]
    visits = STATE["visits"]
    pplans = STATE["pplans"]
    pfail = STATE["pfail"]
    pnext = STATE["pnext"]
    cur = {i: tuple(step.pose(i)) for i in range(n)}
    sts = [step.state(i) for i in range(n)]
    tb = view.toolbox
    rng = random.Random(T * 1000003 + n * 7919 + 17)

    # ---- progress / stall tracking ----
    ngoal = 0
    dsum = 0
    for i in range(n):
        if sts[i]["at_goal"]:
            ngoal += 1
        d = sts[i]["dist"]
        if d < view.INF:
            dsum += d
    improved = False
    if ngoal > STATE["best_goal"]:
        STATE["best_goal"] = ngoal
        improved = True
    if STATE["best_dsum"] is None or dsum < STATE["best_dsum"]:
        STATE["best_dsum"] = dsum
        improved = True
    if improved:
        STATE["stall"] = 0
    else:
        STATE["stall"] += 1
    stall = STATE["stall"]
    noise = min(stall / 25.0, 2.5) if stall > 15 else 0.0

    for i in range(n):
        if sts[i]["at_goal"]:
            if i in visits:
                del visits[i]
        else:
            vd = visits.get(i)
            if vd is None:
                vd = {}
                visits[i] = vd
            vd[cur[i]] = vd.get(cur[i], 0) + 1

    def attempt(cap, salt):
        table = tb.new_table()
        r2 = random.Random(T * 7727 + salt * 131 + n)
        tie = {i: r2.random() for i in range(n)}
        cands = sorted(range(n), key=lambda i: (-fail.get(i, 0),
                                                1 if sts[i]["at_goal"] else 0,
                                                -sts[i]["dist"] + (tie[i] * 3.0 if salt else 0.0),
                                                tie[i]))
        newp = {}
        for idx, i in enumerate(cands):
            p = None
            try:
                p = table.path(i, cur[i], cap=cap)
            except ValueError:
                p = None
            if not p:
                fail[i] = fail.get(i, 0) + 1
                return None, idx
            p = [tuple(q) for q in p]
            try:
                table.add_path(i, p)
            except ValueError:
                fail[i] = fail.get(i, 0) + 1
                return None, idx
            newp[i] = (T, p)
        return newp, n

    # ---- full plan mode validation / repair ----
    if STATE["mode"] == "plan":
        valid = {}
        bad = []
        for i in range(n):
            if i not in plans:
                bad.append(i)
                continue
            t0, poses = plans[i]
            k = min(T - t0, len(poses) - 1)
            if k >= 0 and poses[k] == cur[i]:
                valid[i] = poses[k:]
            else:
                bad.append(i)
        if bad:
            ok_all = True
            table = tb.new_table()
            for i, rem in valid.items():
                try:
                    table.add_path(i, rem)
                except ValueError:
                    ok_all = False
                    break
            if ok_all:
                for i in bad:
                    p = None
                    try:
                        p = table.path(i, cur[i], cap=6000)
                    except ValueError:
                        p = None
                    if not p:
                        ok_all = False
                        break
                    p = [tuple(q) for q in p]
                    try:
                        table.add_path(i, p)
                    except ValueError:
                        ok_all = False
                        break
                    plans[i] = (T, p)
            if not ok_all:
                plans.clear()
                STATE["mode"] = "pibt"
                STATE["next_attempt"] = T + 5

    # ---- pibt mode: occasional full planning attempt ----
    if STATE["mode"] == "pibt" and T >= STATE["next_attempt"]:
        res, reached = attempt(8000, 0)
        if res is None and reached < n // 3 and not step.exhausted():
            res, reached = attempt(8000, STATE["att_fail"] + 1)
        if res is not None:
            plans.clear()
            plans.update(res)
            pplans.clear()
            STATE["mode"] = "plan"
            STATE["att_fail"] = 0
        else:
            STATE["att_fail"] += 1
            STATE["next_attempt"] = T + min(6 + 4 * STATE["att_fail"], 40)

    nxt = {}
    if STATE["mode"] == "plan":
        for i, (t0, poses) in plans.items():
            k = T - t0
            nxt[i] = poses[min(k + 1, len(poses) - 1)]
    else:
        # ---- partial rolling plans for long-waiting agents ----
        HOLD = 3 if stall > 20 else 2
        pvalid = {}
        for i in list(pplans.keys()):
            t0, poses = pplans[i]
            k = T - t0
            if sts[i]["at_goal"] or k < 0:
                del pplans[i]
                continue
            k = min(k, len(poses) - 1)
            if poses[k] == cur[i]:
                pvalid[i] = poses[k:]
            else:
                del pplans[i]
        cands = [i for i in range(n) if not sts[i]["at_goal"] and i not in pvalid
                 and pnext.get(i, -1) <= T]
        cands.sort(key=lambda i: (-sts[i]["elapsed"], -pfail.get(i, 0), i))
        cands = cands[:4]
        if cands and not step.exhausted():
            aset = set(cands)
            table = tb.new_table()
            for i, rem in pvalid.items():
                try:
                    table.add_path(i, rem)
                except ValueError:
                    pplans.pop(i, None)
                    try:
                        table.hold(i, cur[i], HOLD)
                    except ValueError:
                        pass
            for i in range(n):
                if i in pvalid or i in aset:
                    continue
                try:
                    table.hold(i, cur[i], HOLD)
                except ValueError:
                    pass
            for i in cands:
                p = None
                try:
                    p = table.path(i, cur[i], cap=2000)
                except ValueError:
                    p = None
                ok = False
                if p:
                    p = [tuple(q) for q in p]
                    try:
                        table.add_path(i, p)
                        pplans[i] = (T, p)
                        pfail[i] = 0
                        ok = True
                    except ValueError:
                        ok = False
                if not ok:
                    pfail[i] = pfail.get(i, 0) + 1
                    pnext[i] = T + min(pfail[i], 5)
                    try:
                        table.hold(i, cur[i], HOLD)
                    except ValueError:
                        pass
        for i, (t0, poses) in pplans.items():
            k = T - t0
            nxt[i] = poses[min(k + 1, len(poses) - 1)]

    MAXD = 10
    plan_mode = STATE["mode"] == "plan"

    def ranked(i, depth):
        opts = step.options(i)
        vd = visits.get(i)
        res = []
        nz = 0.0 if (plan_mode or sts[i]["at_goal"]) else noise
        for o in opts:
            if depth > 0 and o["wait"]:
                continue
            p = tuple(o["pose"])
            v = vd.get(p, 0) if vd else 0
            gpen = 0.0
            for b in o["blocker_ids"]:
                if sts[b]["at_goal"]:
                    gpen += 0.2
            sc = o["dist"] + 0.25 * min(v, 16) + 0.3 * o["blockers"] + gpen
            r = rng.random()
            if nz > 0.0:
                sc += nz * r
            res.append((sc, o["blockers"], r, p))
        res.sort()
        return [r[3] for r in res]

    def push(i, depth):
        if depth > 0 and (step.exhausted() or depth > MAXD):
            return False
        here = cur[i]
        cl = []
        if i in nxt:
            cl.append(nxt[i])
        cl.extend(ranked(i, depth))
        seen = set()
        for p in cl:
            if p in seen:
                continue
            seen.add(p)
            if depth > 0 and p == here:
                continue
            ok, bl = step.check(i, p)
            if not ok:
                continue
            if bl and step.exhausted():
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
        m = step.mark()
        if not push_all(step.blockers_of(i), 0):
            step.undo(m)

    pos_in_order = {a: k for k, a in enumerate(order)}
    if plan_mode:
        seq = list(order)
    else:
        seq = sorted(range(n), key=lambda i: (1 if sts[i]["at_goal"] else 0,
                                              0 if i in pplans else 1,
                                              -sts[i]["elapsed"],
                                              -sts[i]["dist"],
                                              pos_in_order.get(i, n)))
    for i in seq:
        if step.assigned(i) is None and not push(i, 0):
            here = cur[i]
            ok, bl = step.check(i, here)
            if ok and not bl:
                step.assign(i, here)
