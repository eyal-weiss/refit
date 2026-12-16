# v1+whrandom-S2-pibt-r3: program c9da8fb4486b6d8b (most-covering on validation: 30 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

STATE = {}

HOLD = 200
KH = 4
FH = 6
UH = 4
UGH = 12
CALL_LIMIT = 25000
DODGE_H = 6
DODGE_BUDGET = 200
DODGE_MAX = 6
STALL_T = 20
FORCE_GAP = 25


def generate(order, step, view):
    n = view.n_agents
    T = step.time
    key = (n, view.width, view.height,
           tuple(tuple(a["start"]) for a in view.agents),
           tuple(tuple(a["goal"]) for a in view.agents))
    S = STATE.get(key)
    if S is None or T < S["last_T"] or (T == 0 and S["last_T"] > 0):
        S = {"last_T": -1, "plans": {}, "fails": {}, "ntry": {}, "order": list(range(n)),
             "last_full": 0, "full_gap": 15, "calls": 0, "init": False,
             "foot": set(), "foot_T": -100, "foot_dirty": True, "cc": {}, "vis": {},
             "nb": {}, "dc": {}, "soft": set(), "best_sum": 10 ** 12, "best_T": 0,
             "last_force": 0, "nforce": 0}
        STATE[key] = S
    S["last_T"] = T
    tb = view.toolbox
    plans = S["plans"]
    fails = S["fails"]
    ntry = S["ntry"]
    cc = S["cc"]
    vis = S["vis"]
    nbc = S["nb"]
    dcache = S["dc"]
    softset = S["soft"]
    rng = random.Random(T * 7919 + n * 31 + S["calls"])

    def cur(i):
        return tuple(step.pose(i))

    def cells_of(i, pose):
        k = (i, pose)
        v = cc.get(k)
        if v is None:
            v = tuple(tuple(c) for c in view.cells(i, pose))
            cc[k] = v
        return v

    def vdist(i, p):
        d = dcache.get((i, p))
        if d is None:
            d = view.dist(i, p)
            dcache[(i, p)] = d
        return d

    def nbrs(i, p):
        r = nbc.get((i, p))
        if r is None:
            r = [tuple(q) for q in view.neighbours(i, p) if view.fits(i, tuple(q))]
            if p not in r:
                r.append(p)
            nbc[(i, p)] = r
        return r

    def pidx(i):
        path, pt = plans[i]
        return min(max(T - pt, 0), len(path) - 1)

    for i in list(plans.keys()):
        path, pt = plans[i]
        if T - pt < 0 or path[pidx(i)] != cur(i):
            del plans[i]
            softset.discard(i)
            ntry[i] = T
            S["foot_dirty"] = True

    # stall detection (summed distance not improving)
    sumd = 0
    for i in range(n):
        d = step.state(i)["dist"]
        sumd += d if d < view.INF else 1000
    if sumd < S["best_sum"]:
        S["best_sum"] = sumd
        S["best_T"] = T
    stall = (sumd > 0 and T - S["best_T"] >= STALL_T and T - S["last_force"] >= FORCE_GAP)

    def safe_hold(table, j, p, k):
        try:
            table.hold(j, p, k)
        except ValueError:
            try:
                table.hold(j, p, min(k, 30))
            except ValueError:
                pass

    def add(table, j, p):
        try:
            table.add_path(j, p)
        except ValueError:
            safe_hold(table, j, p[0], HOLD)

    def search(i, start, committed, holds, cap):
        if S["calls"] >= CALL_LIMIT:
            return None
        table = tb.new_table()
        for j, p in committed.items():
            add(table, j, p)
        for (j, q, k) in holds:
            safe_hold(table, j, q, k)
        S["calls"] += 1
        try:
            path = table.path(i, start, cap)
        except ValueError:
            path = None
        if not path:
            return None
        path = [tuple(q) for q in path]
        if path[0] != start:
            return None
        return path

    def uhold(j):
        if step.state(j)["at_goal"]:
            return UGH
        return UH

    def conflicts(committed, failed, poses):
        if not failed:
            return []
        table = tb.new_table()
        for f in failed:
            safe_hold(table, f, poses[f], FH)
        bad = []
        for j, p in committed.items():
            lim = min(len(p) - 1, FH + 1)
            for t in range(lim):
                try:
                    ok = table.step_ok(j, p[t], p[t + 1], t)
                except ValueError:
                    ok = True
                if not ok:
                    bad.append(j)
                    break
        return bad

    def attempt(ol, cap, kh=KH):
        poses = {i: cur(i) for i in range(n)}
        committed = {}
        failed = []
        for idx, i in enumerate(ol):
            holds = [(j, poses[j], FH) for j in failed] + \
                    [(j, poses[j], kh) for j in ol[idx + 1:]]
            p = search(i, poses[i], committed, holds, cap)
            if p is None:
                failed.append(i)
            else:
                committed[i] = p
        for _ in range(2):
            bad = conflicts(committed, failed, poses)
            if not bad:
                break
            bs = set(bad)
            for j in bad:
                del committed[j]
            bo = [j for j in ol if j in bs]
            for idx, i in enumerate(bo):
                holds = [(j, poses[j], FH) for j in failed] + \
                        [(j, poses[j], kh) for j in bo[idx + 1:]]
                p = search(i, poses[i], committed, holds, cap)
                if p is None:
                    failed.append(i)
                else:
                    committed[i] = p
        cost = sum(len(p) for p in committed.values())
        return committed, failed, cost

    def score(a):
        return (len(a[1]), a[2])

    def adopt(res, ol):
        committed, failed, _ = res
        plans.clear()
        softset.clear()
        for i, p in committed.items():
            plans[i] = (p, T)
            fails[i] = 0
        for f in failed:
            fails[f] = fails.get(f, 0) + 1
            ntry[f] = T + 2
        fs = set(failed)
        S["order"] = list(failed) + [i for i in ol if i not in fs]
        S["foot_dirty"] = True

    def stalled():
        for i in plans:
            if pidx(i) < len(plans[i][0]) - 1:
                return False
        return True

    did_plan = False
    try:
        if not S["init"]:
            S["init"] = True
            did_plan = True
            o1 = sorted(range(n), key=lambda i: (-view.agents[i]["area"],
                                                -step.state(i)["dist"], i))
            best = attempt(o1, 20000)
            bo = o1
            if best[1]:
                o2 = sorted(range(n), key=lambda i: (-step.state(i)["dist"],
                                                    -view.agents[i]["area"], i))
                cand = attempt(o2, 20000)
                if score(cand) < score(best):
                    best, bo = cand, o2
            tries = 5
            shuffle = False
            while best[1] and tries > 0 and S["calls"] < CALL_LIMIT:
                tries -= 1
                fs = list(best[1])
                fset = set(fs)
                rest = [i for i in bo if i not in fset]
                if shuffle:
                    rng.shuffle(rest)
                o2 = fs + rest
                cand = attempt(o2, 20000)
                if score(cand) < score(best):
                    best, bo = cand, o2
                    shuffle = False
                else:
                    shuffle = True
            adopt(best, bo)
            S["last_full"] = T
        elif stall and S["calls"] < CALL_LIMIT:
            did_plan = True
            S["last_force"] = T
            S["best_T"] = T
            S["nforce"] += 1
            cap = 6000 if S["calls"] < 10000 else 3000
            base = list(S["order"])
            seen = set(base)
            base += [i for i in range(n) if i not in seen]
            notg = [i for i in base if not step.state(i)["at_goal"]]
            atg = [i for i in base if step.state(i)["at_goal"]]
            cands = [notg + atg]
            frng = random.Random(T * 104729 + n * 17 + S["nforce"])
            for _ in range(2):
                a = notg[:]
                b = atg[:]
                frng.shuffle(a)
                frng.shuffle(b)
                cands.append(a + b)
            best = None
            bo = None
            for ol in cands:
                if best is not None and S["calls"] >= CALL_LIMIT:
                    break
                r = attempt(ol, cap)
                if best is None or score(r) < score(best):
                    best, bo = r, ol
                if not best[1]:
                    break
            unpl = [i for i in range(n) if i not in plans and not step.state(i)["at_goal"]]
            nun = sum(1 for i in best[1] if not step.state(i)["at_goal"])
            if nun <= len(unpl):
                adopt(best, bo)
            S["last_full"] = T
        else:
            unpl = [i for i in range(n) if i not in plans and not step.state(i)["at_goal"]]
            if unpl and S["calls"] < CALL_LIMIT and T - S["last_full"] >= S["full_gap"] and \
                    max(fails.get(i, 0) for i in unpl) >= 3:
                did_plan = True
                cap = 10000 if S["calls"] < 8000 else 5000
                us = set(unpl)
                base = [i for i in S["order"] if i not in us]
                seen = set(base) | us
                base += [i for i in range(n) if i not in seen]
                ol = sorted(unpl, key=lambda i: (-fails.get(i, 0), step.state(i)["dist"], i)) + base
                best = attempt(ol, cap)
                bo = ol
                if best[1] and S["calls"] < CALL_LIMIT:
                    fs = list(best[1])
                    fset = set(fs)
                    o2 = fs + [i for i in bo if i not in fset]
                    cand = attempt(o2, cap)
                    if score(cand) < score(best):
                        best, bo = cand, o2
                nun = sum(1 for i in best[1] if not step.state(i)["at_goal"])
                st = stalled()
                if nun < len(unpl) or (st and nun <= len(unpl)):
                    adopt(best, bo)
                    S["full_gap"] = 20
                else:
                    S["full_gap"] = min(S["full_gap"] * 2, 160)
                    for i in unpl:
                        ntry[i] = max(ntry.get(i, 0), T + 1)
                S["last_full"] = T
        if not did_plan and S["calls"] < CALL_LIMIT:
            cands = [i for i in range(n) if i not in plans and ntry.get(i, 0) <= T]
            cands.sort(key=lambda i: (step.state(i)["at_goal"], fails.get(i, 0), ntry.get(i, 0), i))
            lim = 6 if S["calls"] < 12000 else 2
            cap = 8000 if S["calls"] < 12000 else 4000
            nsoft = 0
            for i in cands[:lim]:
                committed = {}
                for j in plans:
                    committed[j] = plans[j][0][pidx(j):]
                holds = [(j, cur(j), uhold(j)) for j in range(n) if j not in plans and j != i]
                p = search(i, cur(i), committed, holds, cap)
                is_soft = False
                if p is None and fails.get(i, 0) >= 2 and nsoft < 3 \
                        and not step.state(i)["at_goal"] and S["calls"] < CALL_LIMIT:
                    nsoft += 1
                    committed2 = {}
                    holds2 = []
                    for j, rem in committed.items():
                        if len(rem) == 1 and step.state(j)["at_goal"]:
                            holds2.append((j, rem[0], 3))
                        else:
                            committed2[j] = rem
                    holds2 += [(j, cur(j), 2) for j in range(n) if j not in plans and j != i]
                    p = search(i, cur(i), committed2, holds2, max(2000, cap // 2))
                    is_soft = p is not None
                if p is None:
                    fails[i] = fails.get(i, 0) + 1
                    ntry[i] = T + min(2 ** fails[i], 20)
                else:
                    plans[i] = (p, T)
                    fails[i] = 0
                    if is_soft:
                        softset.add(i)
                    else:
                        softset.discard(i)
                    S["foot_dirty"] = True
                    if i not in S["order"]:
                        S["order"].append(i)
    except ValueError:
        pass

    if S["foot_dirty"] or T - S["foot_T"] >= 8:
        foot = set()
        for i, (p, pt) in plans.items():
            for q in p[pidx(i):]:
                foot.update(cells_of(i, q))
        S["foot"] = foot
        S["foot_T"] = T
        S["foot_dirty"] = False
    foot = S["foot"]

    def pen(i, pose):
        c = 0
        for x in cells_of(i, pose):
            if x in foot:
                c += 1
        return c

    dodges = {}
    try:
        dcand = []
        if plans:
            for i in order:
                if i in plans or step.state(i)["at_goal"]:
                    continue
                if pen(i, cur(i)) > 0:
                    dcand.append(i)
                if len(dcand) >= DODGE_MAX:
                    break
        if dcand:
            dtable = tb.new_table()
            for j in plans:
                add(dtable, j, plans[j][0][pidx(j):])

            def dodge(i):
                calls = [0]
                dead = set()
                path = [cur(i)]

                def ok_step(p, q, t):
                    try:
                        return dtable.step_ok(i, p, q, t)
                    except ValueError:
                        return False

                def rec(p, t):
                    if t == DODGE_H:
                        return True
                    cand = sorted(nbrs(i, p), key=lambda q: (
                        vdist(i, q) + 2 * pen(i, q) + (0.3 if q == p else 0.0)
                        + 0.25 * vis.get((i, q), 0), q))
                    for q in cand:
                        if (q, t + 1) in dead:
                            continue
                        calls[0] += 1
                        if calls[0] > DODGE_BUDGET:
                            return False
                        if not ok_step(p, q, t):
                            continue
                        path.append(q)
                        if rec(q, t + 1):
                            return True
                        path.pop()
                        dead.add((q, t + 1))
                    return False

                if rec(cur(i), 0) and len(path) > 1:
                    return path[1]
                return None

            for i in dcand:
                d = dodge(i)
                if d is not None and d != cur(i):
                    dodges[i] = d
    except ValueError:
        dodges = {}

    def desired(i):
        path, pt = plans[i]
        return path[min(max(T - pt, 0) + 1, len(path) - 1)]

    def finished(i):
        return pidx(i) >= len(plans[i][0]) - 1

    def push(i, depth, disturb, nowait=False):
        if depth > 0 and step.exhausted():
            return False
        here = cur(i)
        tried = set()
        if i in plans:
            nxt = desired(i)
            tried.add(nxt)
            sd = disturb or (i in softset)
            ok, bl = step.check(i, nxt)
            if ok:
                m = step.mark()
                step.assign(i, nxt)
                if push_all(bl, depth, sd):
                    return True
                step.undo(m)
            elif depth == 0 and nxt != here:
                sw = step.sweepers(i, nxt)
                if sw:
                    m = step.mark()
                    out = step.clear(i, nxt)
                    if out is not None and push_all(out, 0, sd):
                        return True
                    step.undo(m)
            if depth == 0:
                return False
            if not (disturb and finished(i)):
                return False
        opts = step.options(i)
        ranked = list(step.rank(i, opts))
        pos = {k: r for r, k in enumerate(ranked)}
        if depth == 0:
            ranked.sort(key=lambda k: (opts[k]["dist"] + pen(i, tuple(opts[k]["pose"])),
                                       vis.get((i, tuple(opts[k]["pose"])), 0), pos[k]))
        else:
            ranked.sort(key=lambda k: (pen(i, tuple(opts[k]["pose"])),
                                       vis.get((i, tuple(opts[k]["pose"])), 0) // 4, pos[k]))
        here_dist = step.state(i)["dist"]
        for k in ranked:
            o = opts[k]
            pose = tuple(o["pose"])
            if pose in tried:
                continue
            if o["wait"] and (depth > 0 or nowait):
                continue
            ok, bl = step.check(i, pose)
            if not ok:
                if depth == 0 and o["dist"] < here_dist and step.sweepers(i, pose):
                    m = step.mark()
                    out = step.clear(i, pose)
                    if out is not None and push_all(out, 0, disturb):
                        return True
                    step.undo(m)
                continue
            m = step.mark()
            step.assign(i, pose)
            if push_all(bl, depth, disturb):
                return True
            step.undo(m)
        return False

    def push_all(agents, depth, disturb):
        for j in agents:
            if step.assigned(j) is None and not push(j, depth + 1, disturb):
                return False
        return True

    def stay(i):
        here = cur(i)
        ok, bl = step.check(i, here)
        if ok and not bl:
            step.assign(i, here)

    for i in step.constrained():
        push_all(step.blockers_of(i), 0, False)

    for i in range(n):
        if i not in plans:
            kk = (i, cur(i))
            vis[kk] = vis.get(kk, 0) + 1

    seen = set()
    porder = []
    for i in S["order"]:
        if i in plans and i not in seen:
            porder.append(i)
            seen.add(i)
    for i in order:
        if i in plans and i not in seen:
            porder.append(i)
            seen.add(i)
    for i in porder:
        if step.assigned(i) is None:
            if not push(i, 0, False):
                stay(i)

    dead = S["calls"] >= CALL_LIMIT
    for i in order:
        if step.assigned(i) is not None or i in plans:
            continue
        stt = step.state(i)
        if stt["at_goal"]:
            stay(i)
            continue
        here = cur(i)
        d = dodges.get(i)
        if d is not None:
            ok, bl = step.check(i, d)
            if ok:
                m = step.mark()
                step.assign(i, d)
                if push_all(bl, 0, False):
                    continue
                step.undo(m)
        m = step.mark()
        if push(i, 0, False) and step.assigned(i) is not None and step.assigned(i) != here:
            continue
        if dead or fails.get(i, 0) >= 3:
            step.undo(m)
            if push(i, 0, True, True):
                continue
            if not push(i, 0, False):
                stay(i)
        elif step.assigned(i) is None:
            stay(i)
    for i in order:
        if step.assigned(i) is None:
            stay(i)
