# v1+whrandom-S2-pibt-r2: program bb1e9de17f6c6820 (most-covering on validation: 38 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

STATE = {}


def generate(order, step, view):
    S = STATE
    n = step.n_agents
    T = step.time
    tb = view.toolbox
    INF = view.INF
    CAP = 5000
    HOLD = 3
    MAXCALLS = 6000
    R0 = 15
    R1 = 5
    STALL = 40

    sig = (view.n_agents, view.width, view.height,
           tuple(tuple(a["start"]) for a in view.agents))
    if S.get("sig") != sig or T < S.get("last", -1):
        S.clear()
        S["sig"] = sig
        S["plans"] = {}
        S["fail"] = {}
        S["fails"] = [0] * n
        S["full"] = -10 ** 9
        S["porder"] = None
        S["calls"] = 0
        S["selfok"] = None
        S["best"] = None
        S["improve"] = T
        S["shake_until"] = -1
        S["shakes"] = 0
        S["force"] = False
        S["vis"] = [dict() for _ in range(n)]
    S["last"] = T

    plans = S["plans"]
    fails = S["fails"]
    vis = S["vis"]
    opos = {a: r for r, a in enumerate(order)}
    cur = [tuple(step.pose(i)) for i in range(n)]
    states = [step.state(i) for i in range(n)]
    at_goal = [bool(states[i]["at_goal"]) for i in range(n)]
    rng = random.Random(T * 1000003 + n * 97 + S["shakes"] * 13 + S["calls"])

    def plan_at(i, t):
        t0, poses = plans[i]
        k = t - t0
        if k < 0:
            return None
        return poses[k] if k < len(poses) else poses[-1]

    for i in list(plans):
        if plan_at(i, T) != cur[i]:
            del plans[i]

    def late(i):
        s = states[i]
        d = s["dist"]
        if d >= INF:
            d = 1000
        sd = view.agents[i]["start_dist"]
        if sd >= INF:
            sd = 0
        return s["elapsed"] + d - sd

    # progress tracking
    ng = 0
    sdist = 0
    for i in range(n):
        if at_goal[i]:
            ng += 1
            if vis[i]:
                vis[i].clear()
        else:
            d = states[i]["dist"]
            sdist += d if d < INF else 1000
            v = vis[i]
            v[cur[i]] = v.get(cur[i], 0) + 1
    score = (ng, -sdist)
    if S["best"] is None or score > S["best"]:
        S["best"] = score
        S["improve"] = T

    shaking = T < S["shake_until"]
    if not shaking and ng < n and T - S["improve"] > STALL:
        ln = 6 + 2 * min(S["shakes"], 5)
        S["shakes"] += 1
        S["shake_until"] = T + ln
        S["improve"] = T + ln
        S["force"] = True
        plans.clear()
        shaking = True
    if shaking:
        plans.clear()

    if S["selfok"] is None:
        ok = False
        try:
            i0 = 0
            for i in range(n):
                if view.dist(i, cur[i]) < INF:
                    i0 = i
                    break
            t0 = tb.new_table()
            t0.hold(i0, cur[i0], HOLD)
            S["calls"] += 1
            ok = t0.path(i0, cur[i0], CAP) is not None
        except ValueError:
            ok = False
        S["selfok"] = ok

    def cap_of(i):
        f = fails[i]
        if f == 0:
            return CAP
        if f < 3:
            return 2 * CAP
        return 3 * CAP

    def attempt(olist, holds_all):
        tbl = tb.new_table()
        if holds_all:
            for j in range(n):
                tbl.hold(j, cur[j], HOLD)
        res = {}
        failed = []
        cost = 0
        for i in olist:
            S["calls"] += 1
            p = tbl.path(i, cur[i], cap_of(i))
            if p:
                poses = [tuple(q) for q in p]
                tbl.add_path(i, poses)
                res[i] = poses
                cost += len(poses)
            else:
                failed.append(i)
                tbl.hold(i, cur[i], HOLD * 4)
        return res, failed, cost

    def full_plan(olist, R):
        best = None
        prevf = None
        for a in range(R):
            if a > 0 and S["calls"] > MAXCALLS:
                break
            res, failed, cost = attempt(olist, S["selfok"])
            nf = sum(1 for i in failed if not at_goal[i])
            key = (nf, len(failed), cost)
            if best is None or key < best[0]:
                best = (key, res, failed, list(olist))
            if not failed:
                break
            fs = set(failed)
            rest = [i for i in olist if i not in fs]
            fl = list(failed)
            if prevf == fs:
                rng.shuffle(fl)
                if len(rest) > 1:
                    k = rng.randrange(len(rest))
                    j = rng.randrange(len(rest))
                    rest[k], rest[j] = rest[j], rest[k]
            prevf = fs
            olist = fl + rest
        key, res, failed, ol = best
        plans.clear()
        for i, poses in res.items():
            plans[i] = (T, poses)
        for i in failed:
            fails[i] += 1
            S["fail"][i] = T
        S["porder"] = ol
        S["full"] = T

    if not shaking:
        try:
            need = [i for i in range(n) if i not in plans]
            if S["porder"] is None:
                init = sorted(range(n), key=lambda i: (-view.agents[i]["area"],
                                                        -view.dist(i, cur[i]),
                                                        opos.get(i, n)))
                full_plan(init, R0)
            elif S["force"]:
                S["force"] = False
                tie = list(range(n))
                rng.shuffle(tie)
                movers = sorted([i for i in range(n) if not at_goal[i]],
                                key=lambda i: (-(late(i) + 6 * fails[i]), tie[i]))
                parked = sorted([i for i in range(n) if at_goal[i]],
                                key=lambda i: (-late(i), tie[i]))
                full_plan(movers + parked, R1 if S["calls"] < 2 * MAXCALLS else 2)
            elif need:
                stuck = [i for i in need if not at_goal[i]]
                if stuck and T - S["full"] >= 20 and S["calls"] < MAXCALLS:
                    front = sorted(need, key=lambda i: (at_goal[i], -fails[i],
                                                        -late(i), opos.get(i, n)))
                    fset = set(front)
                    rest = [i for i in S["porder"] if i not in fset]
                    seen = fset | set(rest)
                    rest += [i for i in range(n) if i not in seen]
                    full_plan(front + rest, R1)
                else:
                    todo = [i for i in need if S["fail"].get(i, -100) <= T - 3]
                    if todo and S["calls"] < MAXCALLS * 2:
                        todo.sort(key=lambda i: (at_goal[i], -fails[i], -late(i),
                                                 opos.get(i, n)))
                        tset = set(todo)
                        table = tb.new_table()
                        for j in list(plans):
                            t0, poses = plans[j]
                            k = T - t0
                            rest = poses[k:] if k < len(poses) else [poses[-1]]
                            table.add_path(j, rest)
                        for j in need:
                            if j not in tset:
                                table.hold(j, cur[j], HOLD)
                        for i in todo:
                            S["calls"] += 1
                            path = table.path(i, cur[i], cap_of(i))
                            if path:
                                poses = [tuple(p) for p in path]
                                table.add_path(i, poses)
                                plans[i] = (T, poses)
                            else:
                                fails[i] += 1
                                S["fail"][i] = T
                                table.hold(i, cur[i], HOLD)
        except ValueError:
            pass

    occ = {}

    def get_occ():
        if not occ:
            occ[0] = True
            o1 = {}
            o2 = {}
            for j in plans:
                for c in view.cells(j, plan_at(j, T + 1)):
                    o1[c] = j
                for c in view.cells(j, plan_at(j, T + 2)):
                    o2[c] = j
            occ[1] = o1
            occ[2] = o2
        return occ[1], occ[2]

    def ordered(i, opts):
        rk = list(step.rank(i, opts))
        if i in plans:
            want = plan_at(i, T + 1)
            front = [k for k in rk if tuple(opts[k]["pose"]) == want]
            rest = [k for k in rk if tuple(opts[k]["pose"]) != want]
            return front + rest, want
        pos = {k: r for r, k in enumerate(rk)}
        pen = {}
        if plans:
            o1, o2 = get_occ()
            for k in rk:
                c = 0
                for cell in view.cells(i, opts[k]["pose"]):
                    a = o1.get(cell)
                    if a is not None and a != i:
                        c += 2
                    b = o2.get(cell)
                    if b is not None and b != i:
                        c += 1
                pen[k] = c
        else:
            for k in rk:
                pen[k] = 0
        if at_goal[i] and not shaking:
            return sorted(rk, key=lambda k: (pen[k] > 0, pen[k] > 1, pos[k])), None
        v = vis[i]
        w = 0.7 if shaking else 0.3
        jit = {k: (rng.random() * 0.5 if shaking else 0.0) for k in rk}

        def key(k):
            o = opts[k]
            d = o["dist"]
            if d >= INF:
                d = 10 ** 6
            return (pen[k] > 0, pen[k] > 1,
                    d + w * v.get(tuple(o["pose"]), 0) + jit[k], pos[k])
        return sorted(rk, key=key), None

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        idxs, want = ordered(i, opts)
        here_dist = states[i]["dist"]
        for k in idxs:
            o = opts[k]
            p = o["pose"]
            if depth > 0 and o["wait"]:
                continue
            ok, blockers = step.check(i, p)
            if not ok:
                if depth == 0 and o["turn"] and (o["dist"] < here_dist or tuple(p) == want) \
                        and step.sweepers(i, p):
                    m = step.mark()
                    out = step.clear(i, p)
                    if out is not None and push_all(out, 0):
                        return True
                    step.undo(m)
                continue
            m = step.mark()
            step.assign(i, p)
            if push_all(blockers, depth):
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

    if shaking:
        cand = sorted([i for i in range(n) if not at_goal[i]], key=lambda i: (-late(i), i))
        cand = cand[:4]
        exec_order = list(order)
        if cand:
            leader = cand[(T // 3) % len(cand)]
            exec_order = [leader] + [i for i in order if i != leader]
    else:
        exec_order = [i for i in order if i in plans] + [i for i in order if i not in plans]

    for i in exec_order:
        if step.assigned(i) is None and not push(i, 0):
            here = step.pose(i)
            ok, blockers = step.check(i, here)
            if ok and not blockers:
                step.assign(i, here)
