# v1-R-pibt-r2: program 6b77e2903107c2b6 (chosen on validation: 23 of 50 sets).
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
           tuple(tuple(a["goal"]) if a["goal"] is not None else None for a in agents))
    if S.get("sig") != sig or T < S.get("last", -1):
        S.clear()
        S.update(sig=sig, plans={}, prio=None, last_full=-10 ** 9,
                 last_accept=0, failed=set(), best_sum=10 ** 18,
                 last_prog=T, stall_k=0, pre=None, vis={}, rec=-1, tr={})
    S["last"] = T
    plans = S["plans"]
    VIS = S["vis"]
    TR = S["tr"]
    tb = view.toolbox
    if n <= 24:
        cap_full, cap_mid, cap_inc = 30000, 20000, 12000
    else:
        cap_full, cap_mid, cap_inc = 20000, 12000, 8000
    HOLD = 6
    rng = random.Random(T * 7919 + n * 31 + view.width * 3 + view.height)

    def cur(i):
        return tuple(step.pose(i))

    if S["rec"] != T:
        S["rec"] = T
        for i in range(n):
            if not step.state(i)["at_goal"]:
                key = (i, cur(i))
                VIS[key] = VIS.get(key, 0) + 1

    def dist(i):
        d = step.state(i)["dist"]
        return d if d < 100000 else 100000

    def expected(i, t):
        t0, path = plans[i]
        k = t - t0
        if k < 0:
            k = 0
        return path[k] if k < len(path) else path[-1]

    def trace(i, p):
        cells = set()
        for c in view.cells(i, p):
            cells.add((c[0], c[1]))
        d = view.dist(i, p)
        if d >= INF:
            return cells
        steps = 0
        while d > 0 and steps < 600:
            nx = None
            for q in view.neighbours(i, p):
                q = tuple(q)
                if q == p:
                    continue
                dq = view.dist(i, q)
                if dq < d:
                    nx = q
                    d = dq
                    break
            if nx is None:
                break
            p = nx
            for c in view.cells(i, p):
                cells.add((c[0], c[1]))
            steps += 1
        return cells

    def trace_cached(i, p):
        key = (i, p)
        r = TR.get(key)
        if r is None:
            if len(TR) > 6000:
                TR.clear()
            r = frozenset(trace(i, p))
            TR[key] = r
        return r

    def goal_pose(i, p):
        g = agents[i]["goal"]
        if g is None:
            return None
        h = g[2] if len(g) > 2 and g[2] is not None else p[2]
        return (g[0], g[1], h)

    def deps_from(poses):
        idx = {}
        for j in range(n):
            for c in trace_cached(j, poses[j]):
                idx.setdefault(c, []).append(j)
        pre = [set() for _ in range(n)]
        for i in range(n):
            gp = goal_pose(i, poses[i])
            if gp is not None and view.fits(i, gp):
                for c in view.cells(i, gp):
                    for j in idx.get((c[0], c[1]), ()):
                        if j != i:
                            pre[j].add(i)
            for c in view.cells(i, poses[i]):
                for j in idx.get((c[0], c[1]), ()):
                    if j != i:
                        pre[i].add(j)
        return pre

    def dep_order(pre, variant):
        indeg = [0] * n
        for j in range(n):
            for k in pre[j]:
                indeg[k] += 1
        remaining = set(range(n))
        out = []
        dd = [dist(i) for i in range(n)]
        while remaining:
            if variant == 0:
                best = min(remaining, key=lambda i: (indeg[i], -len(pre[i]), -dd[i], i))
            else:
                best = min(remaining, key=lambda i: (indeg[i], -agents[i]["area"], -dd[i], i))
            out.append(best)
            remaining.discard(best)
            for k in pre[best]:
                indeg[k] -= 1
        return out

    def plan_order(ordl, cap, holds=()):
        table = tb.new_table()
        for f in holds:
            table.hold(f, cur(f), HOLD)
        newplans = {}
        fails = []
        total = 0
        for i in ordl:
            p = table.path(i, cur(i), cap)
            if p:
                p = [tuple(x) for x in p]
                table.add_path(i, p)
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

    def raise_rand(base, fl):
        o = list(base)
        for f in fl:
            if f not in o:
                continue
            idx = o.index(f)
            o.pop(idx)
            pos = rng.randrange(0, idx) if idx > 0 else 0
            o.insert(pos, f)
        return o

    def dep_raise(base, fl):
        pre = S["pre"]
        if pre is None:
            return failed_first(base, fl, False)
        o = list(base)
        for f in fl:
            if f not in o:
                continue
            idx = o.index(f)
            mn = idx
            for k, j in enumerate(o):
                if k >= idx:
                    break
                if j in pre[f]:
                    mn = k
                    break
            if mn < idx:
                o.pop(idx)
                o.insert(mn, f)
        return o

    def mutate(base, fl, kind):
        if kind == 0:
            return failed_first(base, fl, False)
        if kind == 1:
            return failed_first(base, fl, True)
        if kind == 3:
            return dep_raise(base, fl)
        return raise_rand(base, fl)

    # ---------- conflict-directed repair ----------
    def blockers_for(f, o, newplans):
        if f not in o:
            return []
        pf = o.index(f)
        pf_pose = cur(f)
        tr = trace_cached(f, pf_pose)
        mine = set((c[0], c[1]) for c in view.cells(f, pf_pose))
        blk = []
        for j in o[:pf]:
            pl = newplans.get(j)
            if pl is None:
                continue
            p = pl[1]
            hit = False
            for c in view.cells(j, p[-1]):
                if (c[0], c[1]) in tr:
                    hit = True
                    break
            if not hit:
                for t in range(min(4, len(p))):
                    for c in view.cells(j, p[t]):
                        if (c[0], c[1]) in mine:
                            hit = True
                            break
                    if hit:
                        break
            if hit:
                blk.append(j)
        return blk

    def repair(ordl, newplans, fails):
        o = list(ordl)
        changed = False
        fl = sorted(fails, key=lambda f: o.index(f) if f in o else 0)
        for f in fl:
            blk = blockers_for(f, o, newplans)
            if not blk:
                continue
            pos = {a: k for k, a in enumerate(o)}
            tgt = min(pos[j] for j in blk)
            if tgt < pos[f]:
                o.remove(f)
                o.insert(tgt, f)
                changed = True
        return o if changed else None

    def search(queue, budget, cap_a, cap_b, min_att):
        best = None
        last = None
        tried = set()
        attempts = 0
        guard = 0
        while attempts < budget and guard < budget * 4:
            guard += 1
            if not queue:
                if best is None or best[0][0] == 0:
                    break
                src = last if (last is not None and last[2] and attempts % 2 == 1) else best
                queue.append(mutate(src[3], src[2], attempts % 4))
            ordl = queue.pop(0)
            key = tuple(ordl)
            if key in tried:
                continue
            tried.add(key)
            cap = cap_a if attempts < 5 else cap_b
            attempts += 1
            score, np_, fails = plan_order(ordl, cap)
            last = (score, np_, fails, list(ordl))
            if best is None or score < best[0]:
                best = last
            if best[0][0] == 0 and attempts >= min_att:
                break
            if fails:
                r = repair(ordl, np_, fails)
                if r is not None and tuple(r) not in tried:
                    queue.insert(min(1, len(queue)), r)
        return best

    tot = 0
    for i in range(n):
        tot += dist(i)
    if tot < S["best_sum"]:
        S["best_sum"] = tot
        S["last_prog"] = T
        S["stall_k"] = 0

    # ---------- (re)planning ----------
    if S["prio"] is None:
        base = list(range(n))
        poses = [cur(i) for i in range(n)]
        pre = deps_from(poses)
        S["pre"] = pre
        queue = [
            sorted(base, key=lambda i: (-agents[i]["area"], -dist(i), i)),
            dep_order(pre, 0),
            dep_order(pre, 1),
            sorted(base, key=lambda i: (-dist(i), i)),
            sorted(base, key=lambda i: (dist(i), i)),
        ]
        budget = max(6, min(18, 300 // max(1, n)))
        best = search(queue, budget, cap_full, cap_mid, 3)
        chosen_plans = best[1]
        chosen_fail = set(best[2])
        chosen_prio = best[3]
        if chosen_fail:
            rest = [i for i in chosen_prio if i not in chosen_fail]
            sc2, np2, f2 = plan_order(rest, cap_mid, holds=list(chosen_fail))
            if not f2:
                chosen_plans = np2
        plans.clear()
        plans.update(chosen_plans)
        S["failed"] = chosen_fail
        S["prio"] = chosen_prio
        S["last_full"] = T
        S["last_accept"] = T
    else:
        failed = S["failed"]
        did_full = False
        window = min(200, 30 * (2 ** min(S["stall_k"], 3)))
        if T - S["last_prog"] >= window and T - S["last_full"] >= 10:
            S["stall_k"] += 1
            S["last_prog"] = T
            S["last_full"] = T
            pre = deps_from([cur(i) for i in range(n)])
            S["pre"] = pre
            notgoal = [i for i in range(n) if not step.state(i)["at_goal"]]
            fl = list(failed) + [i for i in sorted(notgoal, key=lambda i: (-dist(i), i))
                                 if i not in failed]
            cands = [dep_order(pre, 0)]
            for att in (3, 0, 1, 2):
                cands.append(mutate(S["prio"], fl, att))
            if n <= 30:
                sh = list(S["prio"])
                rng.shuffle(sh)
                cands.append(sh)
                cands.append(dep_order(pre, 1))
                bud = len(cands) + 3
            else:
                cands = cands[:3]
                bud = len(cands) + 1
            best = search(cands, bud, cap_mid, cap_mid, 1)
            if best is not None:
                chosen_plans = best[1]
                if best[2]:
                    bf = set(best[2])
                    rest = [i for i in best[3] if i not in bf]
                    sc2, np2, f2 = plan_order(rest, cap_mid, holds=list(best[2]))
                    if not f2:
                        chosen_plans = np2
                plans.clear()
                plans.update(chosen_plans)
                S["failed"] = set(best[2])
                S["prio"] = best[3]
                S["last_accept"] = T
                did_full = True
        interval = 10 if n <= 30 else 15
        if not did_full and failed and T - S["last_full"] >= interval:
            S["last_full"] = T
            S["pre"] = deps_from([cur(i) for i in range(n)])
            fl = sorted(failed, key=lambda i: (-dist(i), i))
            kinds = (3, 0, 1, 2) if n <= 30 else (3, 0, 1)
            cands = [mutate(S["prio"], fl, att) for att in kinds]
            bud = len(cands) + (2 if n <= 30 else 1)
            best = search(cands, bud, cap_mid, cap_mid, 1)
            if best is not None and (best[0][0] < len(failed) or (best[0][0] == len(failed)
                                                                  and T - S["last_accept"] >= 60)):
                plans.clear()
                plans.update(best[1])
                S["failed"] = set(best[2])
                S["prio"] = best[3]
                S["last_accept"] = T
                did_full = True
        if not did_full:
            failed = S["failed"]
            valid = set(i for i in plans if cur(i) == tuple(expected(i, T)))
            deviators = [i for i in plans if i not in valid]
            todo = set(deviators)
            if failed and T % 4 == 0:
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
                    if j not in todo and j not in valid:
                        table.hold(j, cur(j), HOLD)
                for i in deviators:
                    plans.pop(i, None)
                newfail = set(i for i in failed if i not in todo)
                for i in S["prio"]:
                    if i not in todo:
                        continue
                    p = table.path(i, cur(i), cap_inc)
                    if p:
                        p = [tuple(x) for x in p]
                        table.add_path(i, p)
                        plans[i] = (T, p)
                    else:
                        newfail.add(i)
                S["failed"] = newfail

    planned = set(plans)

    # ---------- release parked agents blocking unplanned agents ----------
    released = set()
    unplanned_active = [i for i in range(n)
                        if i not in planned and not step.state(i)["at_goal"]]
    if unplanned_active:
        need = set()
        for i in unplanned_active:
            need |= trace_cached(i, cur(i))
        for j in planned:
            t0, path = plans[j]
            if T - t0 < len(path) - 1:
                continue
            if not step.state(j)["at_goal"]:
                continue
            for c in view.cells(j, cur(j)):
                if (c[0], c[1]) in need:
                    released.add(j)
                    break
    followers = planned - released

    def nxt(i):
        return tuple(expected(i, T + 1))

    future = set()
    if len(followers) < n:
        for j in followers:
            for k in (1, 2, 3):
                for c in view.cells(j, expected(j, T + k)):
                    future.add((c[0], c[1]))

    phase = [True]

    def blocked_by_planned(bl):
        if not phase[0]:
            return False
        for j in bl:
            if j in followers and step.assigned(j) is None:
                return True
        return False

    W = 0.5

    def ranked(i, opts, depth):
        use_future = bool(future) and i not in followers
        sc = []
        for k, o in enumerate(opts):
            d = o["dist"]
            s = float(d if d < 1000000 else 1000000)
            pose = tuple(o["pose"])
            if d > 0:
                s += W * VIS.get((i, pose), 0)
            if depth > 0:
                s += 0.3 * o["blockers"]
            if use_future:
                c = 0
                for cc in view.cells(i, pose):
                    if (cc[0], cc[1]) in future:
                        c += 1
                s += 1.0 * c
            s += rng.random() * 0.1
            sc.append((s, k))
        sc.sort()
        return [k for _, k in sc]

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        here_dist = step.state(i)["dist"]
        for k in ranked(i, opts, depth):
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

    def follow(i, stack):
        if step.assigned(i) is not None:
            return True
        if step.exhausted():
            return False
        p = nxt(i)
        ok, bl = step.check(i, p)
        if not ok:
            return False
        stack.add(i)
        for j in bl:
            if j in followers and step.assigned(j) is None:
                if j in stack or not follow(j, stack):
                    stack.discard(i)
                    return False
        stack.discard(i)
        ok, bl = step.check(i, p)
        if not ok:
            return False
        m = step.mark()
        step.assign(i, p)
        if push_all(bl, 0):
            return True
        step.undo(m)
        return False

    for i in step.constrained():
        if not push_all(step.blockers_of(i), 0):
            return

    for i in S["prio"]:
        if i in followers and step.assigned(i) is None:
            follow(i, set())

    phase[0] = False
    moving = []
    resting = []
    for i in order:
        if step.state(i)["at_goal"]:
            resting.append(i)
        else:
            moving.append(i)
    for i in moving + resting:
        if step.assigned(i) is None and not push(i, 0):
            here = step.pose(i)
            ok, blockers = step.check(i, here)
            if not ok or blockers:
                return
            step.assign(i, here)
