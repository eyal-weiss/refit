# v1+whrandom-S2-pibt-r2: program 67be231a45b75dd9 (chosen on validation: 35 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random
import heapq

STATE = {}


def generate(order, step, view):
    S = STATE
    n = step.n_agents
    T = step.time
    tb = view.toolbox
    INF = view.INF
    CAP = 5000
    CAP_RETRY = 2500
    HOLD = 3
    MAXCALLS = 8000 + 12 * T
    MAXLOCAL = 20000 + 8 * T
    R0 = 10
    R1 = 4
    STALL = 40

    sig = (view.n_agents, view.width, view.height,
           tuple(tuple(a["start"]) for a in view.agents))
    if S.get("sig") != sig or T < S.get("last", -1):
        S.clear()
        S["sig"] = sig
        S["plans"] = {}
        S["soft"] = set()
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
        S["vis"] = [dict() for _ in range(n)]
        S["solo"] = {}
        S["empty"] = []
    S["last"] = T

    plans = S["plans"]
    soft = S["soft"]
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
    for i in list(soft):
        if i not in plans:
            soft.discard(i)

    def late(i):
        s = states[i]
        d = s["dist"]
        if d >= INF:
            d = 1000
        sd = view.agents[i]["start_dist"]
        if sd >= INF:
            sd = 0
        return s["elapsed"] + d - sd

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
        S["full"] = -10 ** 9
        plans.clear()
        soft.clear()
        shaking = True
    if shaking:
        plans.clear()
        soft.clear()

    def solo(i, pose):
        cache = S["solo"]
        key = (i, pose)
        c = cache.get(key)
        if c is None:
            if len(cache) > 30000:
                cache.clear()
            if not S["empty"]:
                S["empty"].append(tb.new_table())
            S["calls"] += 1
            p = None
            try:
                p = S["empty"][0].path(i, pose, CAP)
            except ValueError:
                p = None
            if p:
                poses = [tuple(q) for q in p]
                fp = set()
                for q in poses:
                    fp.update(view.cells(i, q))
                c = (fp, poses[-1], len(poses))
            else:
                g = view.agents[i]["goal"]
                gp = None
                if g[2] is not None:
                    gp = (g[0], g[1], g[2])
                else:
                    for h in range(4):
                        if view.fits(i, (g[0], g[1], h)):
                            gp = (g[0], g[1], h)
                            break
                if gp is not None and not view.fits(i, gp):
                    gp = None
                c = (set(view.cells(i, pose)), gp, 10 ** 6)
            cache[key] = c
        return c

    def dep_order(agents):
        agents = list(agents)
        if len(agents) <= 1:
            return agents
        info = {i: solo(i, cur[i]) for i in agents}
        owner = {}
        for i in agents:
            gp = info[i][1]
            if gp is None:
                continue
            for c in view.cells(i, gp):
                owner.setdefault(c, []).append(i)
        succ = {i: set() for i in agents}
        indeg = {i: 0 for i in agents}
        for i in agents:
            fp = info[i][0]
            si = succ[i]
            for c in fp:
                for j in owner.get(c, ()):
                    if j != i and j not in si:
                        si.add(j)
                        indeg[j] += 1

        def key(i):
            return (-view.agents[i]["area"], -min(info[i][2], 10 ** 6),
                    opos.get(i, n), i)

        heap = [(key(i), i) for i in agents if indeg[i] == 0]
        heapq.heapify(heap)
        done = set()
        out = []
        remaining = set(agents)
        while remaining:
            if heap:
                _, i = heapq.heappop(heap)
                if i in done:
                    continue
            else:
                i = min(remaining, key=lambda a: (indeg[a], key(a)))
            done.add(i)
            remaining.discard(i)
            out.append(i)
            for j in succ[i]:
                if j in done:
                    continue
                indeg[j] -= 1
                if indeg[j] == 0:
                    heapq.heappush(heap, (key(j), j))
        return out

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
        if f < 8:
            return 3 * CAP
        return 4 * CAP

    def attempt(olist):
        tbl = tb.new_table()
        if S["selfok"]:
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

    def restarts(olist, R, best):
        prevf = None
        for a in range(R):
            if a > 0 and S["calls"] > MAXCALLS:
                break
            res, failed, cost = attempt(olist)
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
        return best

    def full_plan(orders, R, force):
        best = None
        for ol in orders:
            if best is not None and (best[0][0] == 0 and not best[2]):
                break
            if best is not None and S["calls"] > MAXCALLS:
                break
            best = restarts(ol, R, best)
        S["full"] = T
        if best is None:
            return False
        key, res, failed, ol = best
        if not force:
            curbad = sum(1 for i in range(n) if i not in plans and not at_goal[i])
            if key[0] >= curbad:
                return False
        plans.clear()
        soft.clear()
        for i, poses in res.items():
            plans[i] = (T, poses)
        for i in failed:
            fails[i] += 1
            S["fail"][i] = T
        S["porder"] = ol
        return True

    def is_parked(j):
        if j not in plans or j in soft:
            return False
        t0, poses = plans[j]
        return T - t0 >= len(poses) - 1 and at_goal[j]

    if not shaking:
        try:
            need = [i for i in range(n) if i not in plans]
            done = False
            if S["porder"] is None:
                dep = dep_order(range(n))
                alt = sorted(range(n), key=lambda i: (-view.agents[i]["area"],
                                                       -view.dist(i, cur[i]),
                                                       opos.get(i, n)))
                full_plan([dep, alt], R0, True)
                done = True
            elif need and S["calls"] < MAXCALLS and T - S["full"] >= 15:
                stuck = [i for i in need if not at_goal[i]]
                if stuck:
                    dep = dep_order(range(n))
                    sset = set(stuck)
                    front = sorted(stuck, key=lambda i: (-fails[i], -late(i),
                                                         opos.get(i, n)))
                    alt = front + [i for i in dep if i not in sset]
                    orders = [dep, alt]
                    if S["shakes"] > 0:
                        rf = list(stuck)
                        rng.shuffle(rf)
                        rr = [i for i in dep if i not in sset]
                        for _ in range(min(4, len(rr) // 2)):
                            a1 = rng.randrange(len(rr))
                            a2 = rng.randrange(len(rr))
                            rr[a1], rr[a2] = rr[a2], rr[a1]
                        orders.append(rf + rr)
                    if full_plan(orders, R1, False):
                        done = True
            if not done:
                need = [i for i in range(n) if i not in plans]
                todo = [i for i in need
                        if S["fail"].get(i, -100) <= T - min(3 + fails[i], 10)]
                if todo and S["calls"] < MAXLOCAL:
                    stuck_t = [i for i in todo if not at_goal[i]]
                    park_t = [i for i in todo if at_goal[i]]
                    todo = dep_order(stuck_t) + park_t
                    tset = set(todo)
                    parked = set(j for j in plans if is_parked(j))
                    table = tb.new_table()
                    stable = tb.new_table()
                    for j in list(plans):
                        t0, poses = plans[j]
                        k = T - t0
                        rest = poses[k:] if k < len(poses) else [poses[-1]]
                        table.add_path(j, rest)
                        if j not in parked:
                            stable.add_path(j, rest)
                    for j in need:
                        if j not in tset:
                            table.hold(j, cur[j], HOLD)
                            stable.hold(j, cur[j], HOLD)
                    for i in todo:
                        if S["calls"] >= MAXLOCAL:
                            break
                        S["calls"] += 1
                        path = table.path(i, cur[i], cap_of(i))
                        if path:
                            poses = [tuple(p) for p in path]
                            table.add_path(i, poses)
                            stable.add_path(i, poses)
                            plans[i] = (T, poses)
                            soft.discard(i)
                            continue
                        fails[i] += 1
                        S["fail"][i] = T
                        spath = None
                        if parked and not at_goal[i]:
                            S["calls"] += 1
                            try:
                                spath = stable.path(i, cur[i], CAP_RETRY)
                            except ValueError:
                                spath = None
                        placed = False
                        if spath and len(spath) > 1:
                            poses = [tuple(p) for p in spath]
                            try:
                                table.add_path(i, poses)
                                stable.add_path(i, poses)
                                plans[i] = (T, poses)
                                soft.add(i)
                                placed = True
                            except ValueError:
                                placed = False
                        if not placed:
                            table.hold(i, cur[i], HOLD)
                            stable.hold(i, cur[i], HOLD)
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

    def follow(i, depth):
        if depth > 0 and step.exhausted():
            return False
        want = plan_at(i, T + 1)
        if want is None or want == cur[i]:
            return False
        ok, bl = step.check(i, want)
        if not ok:
            return False
        m = step.mark()
        step.assign(i, want)
        if push_all(bl, depth):
            return True
        step.undo(m)
        return False

    def move(j, depth):
        if j in plans and follow(j, depth):
            return True
        return push(j, depth)

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        if depth > 16:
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
            if step.assigned(j) is None and not move(j, depth + 1):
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
        parked_now = set(j for j in plans if is_parked(j))
        hard_moving = [i for i in order if i in plans and i not in soft
                       and i not in parked_now]
        soft_list = [i for i in order if i in soft and i in plans]
        unplanned = [i for i in order if i not in plans]
        parked_list = [i for i in order if i in parked_now]
        exec_order = hard_moving + soft_list + unplanned + parked_list

    for i in exec_order:
        if step.assigned(i) is None and not push(i, 0):
            here = step.pose(i)
            ok, blockers = step.check(i, here)
            if ok and not blockers:
                step.assign(i, here)
