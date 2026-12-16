# v1-S2-pibt-r3: program 8f09fe523609bf5f (most-covering on validation: 23 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

STATE = {}


def generate(order, step, view):
    n = step.n_agents
    T = step.time
    tb = view.toolbox
    key = (n, view.width, view.height,
           tuple(tuple(a["start"]) for a in view.agents))
    st = STATE.get("s")
    if st is None or st["key"] != key or T < st["last"]:
        seed = n * 7919
        for k, a in enumerate(view.agents):
            s = a["start"]
            seed = (seed + (s[0] * 131 + s[1] * 17 + s[2] * 3 + 1) * (k + 1)) % 2147483647
        st = {"key": key, "last": -1, "plans": {}, "T0": 0, "calls": 0,
              "last_replan": -10 ** 9, "last_full": -10 ** 9, "visits": {}, "pp": None,
              "held": set(), "table": None, "init": False, "off": False,
              "best_prog": None, "best_T": 0, "kicks": 0,
              "rng": random.Random(seed)}
        STATE["s"] = st
    rng = st["rng"]
    limit = 150 * n + 600 + max(n + 10, 24) * max(T, 0) // 3
    W_VISIT = 0.3
    INF = view.INF
    small = n <= 20
    big_cap = 20000 if small else 10000
    rep_att = 5 if n <= 12 else (4 if small else 2)

    cur = [tuple(step.pose(i)) for i in range(n)]
    if T != st["last"]:
        vis = st["visits"]
        dsum = 0
        ag = 0
        for i in range(n):
            vis[(i, cur[i])] = vis.get((i, cur[i]), 0) + 1
            s = step.state(i)
            if s["at_goal"]:
                ag += 1
            d = s["dist"]
            dsum += d if d < INF else 1000
        prog = (ag, -dsum)
        if st["best_prog"] is None or prog > st["best_prog"]:
            st["best_prog"] = prog
            st["best_T"] = T
        st["last"] = T

    def plan_once(prio, holds, cap, lim):
        table = tb.new_table()
        plans = {}
        for h in holds:
            table.add_path(h, [cur[h]])
            plans[h] = [cur[h]]
        failed = []
        hs = set(holds)
        for i in prio:
            if i in hs:
                continue
            if st["calls"] >= lim:
                failed.append(i)
                continue
            st["calls"] += 1
            p = table.path(i, cur[i], cap)
            if not p:
                failed.append(i)
                continue
            p = [tuple(x) for x in p]
            table.add_path(i, p)
            plans[i] = p
        return plans, failed, table

    def heuristic_order():
        routes = []
        starts = []
        goals = []
        for i in range(n):
            pose = cur[i]
            d = view.dist(i, pose)
            cells = set(view.cells(i, pose))
            sc = set(cells)
            steps = 0
            while 0 < d < INF and steps < 400:
                best = None
                for q in view.neighbours(i, pose):
                    q = tuple(q)
                    dq = view.dist(i, q)
                    if dq < d and (best is None or dq < best[0]):
                        best = (dq, q)
                if best is None:
                    break
                d, pose = best
                cells.update(view.cells(i, pose))
                steps += 1
            routes.append(cells)
            starts.append(sc)
            goals.append(set(view.cells(i, pose)) if d == 0 else set())
        score = []
        for j in range(n):
            sb = 0
            gb = 0
            for i in range(n):
                if i == j:
                    continue
                if starts[j] & routes[i]:
                    sb += 1
                if goals[j] & routes[i]:
                    gb += 1
            score.append(gb - sb)
        return sorted(range(n), key=lambda j: (score[j], -view.agents[j]["area"],
                                               -view.agents[j]["start_dist"], j))

    def commit(plans, table, prio, holds, full):
        st["plans"] = plans
        st["table"] = table
        st["pp"] = list(prio)
        st["held"] = set(holds)
        st["T0"] = T
        st["last_replan"] = T
        if full:
            st["last_full"] = T
        st["init"] = True

    def search_orders(prio, max_att, lim, first_cap, cap, extras=None):
        extras = list(extras) if extras else []
        best = None
        tried = set()
        att = 0
        while True:
            tp = tuple(prio)
            if tp in tried:
                prio = list(prio)
                rng.shuffle(prio)
                tp = tuple(prio)
            tried.add(tp)
            c = first_cap if att == 0 else cap
            plans, failed, table = plan_once(prio, [], c, lim)
            cost = sum(len(p) for p in plans.values())
            sc = (len(failed), cost)
            if best is None or sc < best[0]:
                best = (sc, plans, failed, table, list(prio))
            att += 1
            if not failed or st["calls"] >= lim or att >= max_att:
                break
            fset = set(failed)
            while extras and tuple(extras[0]) in tried:
                extras.pop(0)
            if extras and att % 2 == 1:
                prio = list(extras.pop(0))
                continue
            mode = att % 4
            if mode == 2:
                src = best[4]
                bf = best[2]
                bset = set(bf)
                rest = [i for i in src if i not in bset and i not in fset]
                head = list(failed) + [i for i in bf if i not in fset]
                prio = head + rest
            elif mode == 3:
                rest = [i for i in prio if i not in fset]
                rng.shuffle(rest)
                f2 = list(failed)
                rng.shuffle(f2)
                prio = f2 + rest
            else:
                rest = [i for i in prio if i not in fset]
                prio = list(failed) + rest
        return best

    def finish(best, lim):
        _, plans, failed, table, prio = best
        holds = []
        if failed and st["calls"] < lim:
            hs = set(failed)
            prio2 = list(failed) + [i for i in prio if i not in hs]
            p2, f2, t2 = plan_once(prio2, list(failed), 10000, lim)
            if len(f2) < len(failed):
                plans, table, prio = p2, t2, prio2
                holds = list(failed)
        commit(plans, table, prio, holds, True)

    def initial():
        base = heuristic_order()
        init_lim = min(limit, 100 * n + 500)
        max_att = 60 if n <= 12 else (30 if n <= 20 else (10 if n <= 40 else 6))
        ag = view.agents
        extras = [
            sorted(range(n), key=lambda j: (-ag[j]["start_dist"], j)),
            sorted(range(n), key=lambda j: (ag[j]["start_dist"], j)),
            sorted(range(n), key=lambda j: (-ag[j]["area"], ag[j]["start_dist"], j)),
            list(reversed(base)),
        ]
        best = search_orders(list(base), max_att, init_lim, 20000, big_cap, extras)
        finish(best, limit)

    def full_replan(first):
        base = st["pp"]
        if base is None:
            base = list(range(n))
        fs = set(first)
        prio = list(first) + [i for i in base if i not in fs]
        best = search_orders(prio, rep_att, limit, big_cap, big_cap)
        finish(best, limit)

    def kick_replan():
        st["kicks"] += 1
        prio = list(range(n))
        rng.shuffle(prio)
        held = list(st["held"])
        if held and st["kicks"] % 2 == 0:
            hs = set(held)
            prio = [i for i in prio if i not in hs] + held
        best = search_orders(prio, rep_att + 1, limit, big_cap, big_cap)
        finish(best, limit)
        st["best_T"] = T

    def repair(R):
        t = T - st["T0"]
        rs = set(R)
        table = tb.new_table()
        newplans = {}
        for i, p in st["plans"].items():
            if i in rs:
                continue
            rem = p[t:] if t < len(p) else [p[-1]]
            table.add_path(i, rem)
            newplans[i] = rem
        pp = st["pp"] or list(range(n))
        rank = {a: k for k, a in enumerate(pp)}
        failed = []
        for i in sorted(R, key=lambda a: rank.get(a, n + a)):
            if st["calls"] >= limit:
                failed.append(i)
                continue
            st["calls"] += 1
            p = table.path(i, cur[i], 8000)
            if not p:
                failed.append(i)
                continue
            p = [tuple(x) for x in p]
            table.add_path(i, p)
            newplans[i] = p
        commit(newplans, table, pp, st["held"] - set(failed), False)
        return failed

    def synced_set():
        plans = st["plans"]
        t = T - st["T0"]
        out = set()
        desync = []
        for i, p in plans.items():
            q = p[t] if t < len(p) else p[-1]
            if q == cur[i]:
                out.add(i)
            else:
                desync.append(i)
        return out, desync

    if not st["off"]:
        try:
            if not st["init"]:
                initial()
            else:
                syn, desync = synced_set()
                unplanned = [i for i in range(n) if i not in st["plans"]]
                incomplete = bool(desync or unplanned or st["held"])
                stagnant = incomplete and T - st["best_T"] >= 24
                if stagnant and T - st["last_full"] >= 3 and st["calls"] < limit:
                    kick_replan()
                elif desync and st["calls"] < limit:
                    R = desync + (unplanned if T - st["last_full"] >= 3 else [])
                    failed = repair(R)
                    if failed and T - st["last_full"] >= 3 and st["calls"] < limit:
                        first = []
                        seen = set()
                        for i in failed + list(st["held"]):
                            if i not in seen:
                                seen.add(i)
                                first.append(i)
                        full_replan(first)
                elif (unplanned or st["held"]) and T - st["last_full"] >= 3 and st["calls"] < limit:
                    first = []
                    seen = set()
                    for i in list(st["held"]) + unplanned:
                        if i not in seen:
                            seen.add(i)
                            first.append(i)
                    full_replan(first)
        except ValueError:
            st["off"] = True
            st["plans"] = {}
            st["table"] = None

    plans = st["plans"]
    t = T - st["T0"]
    syn = set()
    desired = {}
    for i, p in plans.items():
        q = p[t] if t < len(p) else p[-1]
        if q == cur[i]:
            syn.add(i)
            desired[i] = p[t + 1] if t + 1 < len(p) else p[-1]
    table = st["table"]
    vis = st["visits"]

    def reserve_pen(i, pose):
        if table is None or i in plans:
            return 0.0
        pen = 0.0
        for (x, y) in view.cells(i, pose):
            for dt, w in ((1, 2.0), (2, 0.8), (3, 0.3)):
                occ = table.occupant(t + dt, x, y)
                if occ is not None and occ != i:
                    pen += w
                    break
        return pen

    def ranked(i, opts):
        base = step.rank(i, opts)
        d = desired.get(i)
        keys = []
        for r, k in enumerate(base):
            o = opts[k]
            pose = tuple(o["pose"])
            if d is not None and pose == d:
                s = -1e9
            else:
                s = o["dist"]
                if o["dist"] > 0:
                    s += W_VISIT * vis.get((i, pose), 0)
                s += reserve_pen(i, pose)
            keys.append((s, r, k))
        keys.sort()
        return [k for _, _, k in keys]

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        here_dist = step.state(i)["dist"]
        for k in ranked(i, opts):
            o = opts[k]
            if depth > 0 and o["wait"]:
                continue
            ok, blockers = step.check(i, o["pose"])
            if not ok:
                if depth == 0 and o["dist"] < here_dist and step.sweepers(i, o["pose"]):
                    m = step.mark()
                    out = step.clear(i, o["pose"])
                    if out is not None and push_all(out, 0):
                        return True
                    step.undo(m)
                continue
            m = step.mark()
            step.assign(i, o["pose"])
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
        if not push_all(step.blockers_of(i), 0):
            return

    pp = st["pp"] if st["pp"] is not None else []
    first = [i for i in pp if i in syn]
    fs = set(first)
    seq = first + [i for i in order if i not in fs]
    for i in seq:
        if step.assigned(i) is None and not push(i, 0):
            here = step.pose(i)
            ok, blockers = step.check(i, here)
            if not ok or blockers:
                return
            step.assign(i, here)
