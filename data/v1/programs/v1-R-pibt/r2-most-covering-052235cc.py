# v1-R-pibt-r2: program 052235cc328e505d (most-covering on validation: 24 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

S = {}


def generate(order, step, view):
    T = step.time
    n = view.n_agents
    agents = view.agents
    INF = view.INF
    sig = (view.width, view.height, n,
           tuple(tuple(a["start"]) for a in agents),
           tuple(tuple(a["goal"]) for a in agents))
    if S.get("sig") != sig or T < S.get("last", -1):
        S.clear()
        S.update(sig=sig, plans={}, prio=None, last_full=-10 ** 9,
                 last_accept=0, failed=set(), stuck={}, prev={},
                 newfail=False, best_sum=10 ** 18, last_prog=T, stall_k=0,
                 last_stall=-10 ** 9)
    S["last"] = T
    plans = S["plans"]
    stuck = S["stuck"]
    prev = S["prev"]
    tb = view.toolbox
    rng = random.Random(T * 7919 + n * 31 + view.width * 3 + view.height)

    def cur(i):
        return tuple(step.pose(i))

    for i in range(n):
        p = cur(i)
        if prev.get(i) == p and not step.state(i)["at_goal"]:
            stuck[i] = stuck.get(i, 0) + 1
        else:
            stuck[i] = 0
        prev[i] = p

    def dist(i):
        d = step.state(i)["dist"]
        return d if d < 100000 else 100000

    def extra_hold(j):
        return min(stuck.get(j, 0), 10) // 2

    def expected(i, t):
        t0, path = plans[i]
        k = t - t0
        if k < 0:
            k = 0
        return path[k] if k < len(path) else path[-1]

    def plan_order(ordl, cap, hold_k):
        newplans = {}
        fails = []
        total = 0
        done = []
        single = tb.new_table() if hold_k <= 0 else None
        for idx, i in enumerate(ordl):
            if single is not None:
                table = single
            else:
                table = tb.new_table()
                for j, pj in done:
                    table.add_path(j, pj)
                for j in fails:
                    table.hold(j, cur(j), hold_k + extra_hold(j))
                for j in ordl[idx + 1:]:
                    table.hold(j, cur(j), hold_k)
            p = table.path(i, cur(i), cap)
            if p:
                p = [tuple(x) for x in p]
                if single is not None:
                    single.add_path(i, p)
                done.append((i, p))
                newplans[i] = (T, p)
                total += len(p)
            else:
                fails.append(i)
                total += 2 * min(dist(i), 1000) + 60
        return (len(fails), total), newplans, fails

    def failed_first(base, fl, shuffle):
        fs = set(fl)
        f = list(fl)
        rest = [i for i in base if i not in fs]
        if shuffle:
            rng.shuffle(f)
            for _ in range(len(rest)):
                if len(rest) > 1:
                    a = rng.randrange(len(rest) - 1)
                    rest[a], rest[a + 1] = rest[a + 1], rest[a]
        return f + rest

    def trace(i, pose):
        cells = set()
        for c in view.cells(i, pose):
            cells.add((c[0], c[1]))
        d = view.dist(i, pose)
        if d >= INF:
            return cells
        guard = 0
        while d > 0 and guard < 500:
            nb = None
            for q in view.neighbours(i, pose):
                q = tuple(q)
                if q == pose or not view.fits(i, q):
                    continue
                dq = view.dist(i, q)
                if dq < d:
                    nb = q
                    d = dq
                    break
            if nb is None:
                break
            pose = nb
            for c in view.cells(i, pose):
                cells.add((c[0], c[1]))
            guard += 1
        return cells

    def goal_pose(i, p):
        g = agents[i]["goal"]
        h = g[2] if g[2] is not None else p[2]
        return (g[0], g[1], h)

    def dep_orders(poses):
        # returns (score-sorted order, topological precedence order)
        paths = [trace(i, poses[i]) for i in range(n)]
        idx = {}
        for j in range(n):
            for c in paths[j]:
                idx.setdefault(c, []).append(j)
        gb = [0] * n
        sb = [0] * n
        pre = [set() for _ in range(n)]
        for i in range(n):
            gs = set()
            for c in view.cells(i, goal_pose(i, poses[i])):
                for j in idx.get((c[0], c[1]), ()):
                    if j != i:
                        gs.add(j)
            gb[i] = len(gs)
            for j in gs:
                pre[j].add(i)
            ss = set()
            for c in view.cells(i, poses[i]):
                for j in idx.get((c[0], c[1]), ()):
                    if j != i:
                        ss.add(j)
            sb[i] = len(ss)
            for j in ss:
                pre[i].add(j)
        o1 = sorted(range(n), key=lambda i: (gb[i] - sb[i], -agents[i]["area"],
                                             -dist(i), i))
        indeg = [0] * n
        for j in range(n):
            for k in pre[j]:
                indeg[k] += 1
        remaining = set(range(n))
        o2 = []
        while remaining:
            b = min(remaining, key=lambda i: (indeg[i], -len(pre[i]), -dist(i), i))
            o2.append(b)
            remaining.discard(b)
            for k in pre[b]:
                indeg[k] -= 1
        return o1, o2

    tot = 0
    for i in range(n):
        tot += dist(i)
    if tot < S["best_sum"]:
        S["best_sum"] = tot
        S["last_prog"] = T
        S["stall_k"] = 0

    if S["prio"] is None:
        base = list(range(n))
        dep, dep2 = dep_orders([tuple(a["start"]) for a in agents])
        queue = [
            (dep, 2),
            (sorted(base, key=lambda i: (-agents[i]["area"], -dist(i), i)), 2),
            (dep2, 2),
            (dep, 0),
            (sorted(base, key=lambda i: (-dist(i), i)), 2),
        ]
        best = None
        attempts = 0
        tried = set()
        while attempts < 14:
            if not queue:
                if best[0][0] == 0:
                    break
                queue.append((failed_first(best[3], best[2], attempts % 3 == 2),
                              2 if attempts % 2 == 0 else 0))
            ordl, hk = queue.pop(0)
            key = (tuple(ordl), hk)
            attempts += 1
            if key in tried:
                continue
            tried.add(key)
            score, np_, fails = plan_order(ordl, 20000, hk)
            if best is None or score < best[0]:
                best = (score, np_, fails, list(ordl))
            if best[0][0] == 0 and attempts >= 2:
                break
            if score[0] > 0 and len(queue) > 0 and attempts >= 5:
                queue = []
        plans.clear()
        plans.update(best[1])
        S["failed"] = set(best[2])
        S["prio"] = best[3]
        S["last_full"] = T
        S["last_accept"] = T
    else:
        failed = S["failed"]
        did_full = False
        window = min(200, 30 * (2 ** min(S["stall_k"], 3)))
        if T - S["last_prog"] >= window and T - S["last_stall"] >= 10:
            S["stall_k"] += 1
            S["last_prog"] = T
            S["last_stall"] = T
            S["last_full"] = T
            notgoal = [i for i in range(n) if not step.state(i)["at_goal"]]
            fl = list(sorted(failed, key=lambda i: (-stuck.get(i, 0), -dist(i), i)))
            fl += [i for i in sorted(notgoal, key=lambda i: (-stuck.get(i, 0), -dist(i), i))
                   if i not in failed]
            d1, d2 = dep_orders([cur(i) for i in range(n)])
            variants = [(d2, 2), (d1, 2),
                        (failed_first(S["prio"], fl, False), 2),
                        (failed_first(S["prio"], fl, True), 2),
                        (failed_first(S["prio"], fl, True), 0)]
            best = None
            for ordl, hk in variants:
                score, np_, fails = plan_order(ordl, 10000, hk)
                if best is None or score < best[0]:
                    best = (score, np_, fails, list(ordl))
                if score[0] == 0:
                    break
            if best is not None and (best[0][0] < len(failed) or
                                     (best[0][0] == len(failed) and S["stall_k"] >= 2) or
                                     not failed):
                plans.clear()
                plans.update(best[1])
                S["failed"] = set(best[2])
                S["prio"] = best[3]
                S["last_accept"] = T
                did_full = True
        failed = S["failed"]
        trigger = (not did_full) and bool(failed) and (
            T - S["last_full"] >= 8 or (S["newfail"] and T - S["last_full"] >= 3))
        if trigger:
            S["last_full"] = T
            S["newfail"] = False
            fl = sorted(failed, key=lambda i: (-stuck.get(i, 0), -dist(i), i))
            variants = [(failed_first(S["prio"], fl, False), 2),
                        (failed_first(S["prio"], fl, True), 2),
                        (failed_first(S["prio"], fl, True), 0)]
            best = None
            for ordl, hk in variants:
                score, np_, fails = plan_order(ordl, 10000, hk)
                if best is None or score < best[0]:
                    best = (score, np_, fails, ordl)
                if score[0] == 0:
                    break
            if best[0][0] < len(failed) or (best[0][0] == len(failed)
                                            and T - S["last_accept"] >= 30):
                plans.clear()
                plans.update(best[1])
                S["failed"] = set(best[2])
                S["prio"] = best[3]
                S["last_accept"] = T
                did_full = True
        if not did_full:
            failed = S["failed"]
            valid = set(i for i in plans if cur(i) == expected(i, T))
            deviators = [i for i in plans if i not in valid]
            todo = set(deviators)
            if failed and T % 6 == 0:
                todo |= failed
            if todo:
                table = tb.new_table()
                for j in list(valid):
                    t0, path = plans[j]
                    k = T - t0
                    if k >= len(path):
                        k = len(path) - 1
                    if k < 0:
                        k = 0
                    rest = path[k:]
                    table.add_path(j, rest)
                    plans[j] = (T, rest)
                for j in failed:
                    if j not in todo and j not in plans:
                        table.hold(j, cur(j), 2 + extra_hold(j))
                for i in deviators:
                    plans.pop(i, None)
                newfail = set(i for i in failed if i not in todo)
                for i in S["prio"]:
                    if i not in todo:
                        continue
                    p = table.path(i, cur(i), 8000)
                    if p:
                        p = [tuple(x) for x in p]
                        table.add_path(i, p)
                        plans[i] = (T, p)
                    else:
                        newfail.add(i)
                if newfail - failed:
                    S["newfail"] = True
                S["failed"] = newfail

    planned = set(plans)

    def nxt(i):
        return expected(i, T + 1)

    future = set()
    if len(planned) < n:
        for j in planned:
            for k in (1, 2, 3):
                for c in view.cells(j, expected(j, T + k)):
                    future.add((c[0], c[1]))

    def blocked_by_planned(bl):
        for j in bl:
            if j in planned and step.assigned(j) is None:
                return True
        return False

    def ranked(i, opts):
        r = step.rank(i, opts)
        if i in planned or not future:
            return r
        pos = {}
        for idx, k in enumerate(r):
            pos[k] = idx
        pen = {}
        for k in r:
            c = 0
            for cc in view.cells(i, opts[k]["pose"]):
                if (cc[0], cc[1]) in future:
                    c += 1
            pen[k] = c
        return sorted(r, key=lambda k: (pen[k], pos[k]))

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
                if depth == 0 and o["dist"] < here_dist and o["turn"]:
                    sw = step.sweepers(i, o["pose"])
                    if sw and not blocked_by_planned(sw):
                        m = step.mark()
                        out = step.clear(i, o["pose"])
                        if out is not None and push_all(out, 0):
                            return True
                        step.undo(m)
                continue
            if blocked_by_planned(blockers):
                continue
            m = step.mark()
            step.assign(i, o["pose"])
            if push_all(blockers, depth):
                return True
            step.undo(m)
        return False

    def push_all(ags, depth):
        for j in ags:
            if step.assigned(j) is None and not push(j, depth + 1):
                return False
        return True

    def follow(i, depth):
        if step.assigned(i) is not None:
            return True
        if step.exhausted() or depth > 3 * n + 5:
            return False
        p = nxt(i)
        ok, bl = step.check(i, p)
        if not ok:
            return False
        m = step.mark()
        step.assign(i, p)
        for j in bl:
            if step.assigned(j) is not None:
                continue
            if j in planned:
                r = follow(j, depth + 1)
            else:
                r = push(j, 1)
            if not r:
                step.undo(m)
                return False
        return True

    for i in step.constrained():
        push_all(step.blockers_of(i), 0)

    for i in S["prio"]:
        if i in planned and step.assigned(i) is None:
            follow(i, 0)

    for i in order:
        if step.assigned(i) is None and i not in planned:
            push(i, 0)
