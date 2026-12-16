# v1-S3-pp_pibt-r3: program f5846b566898c58d (chosen on validation: 25 of 50 sets).
# Slot pp_pibt.replan of family pp_pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

MEM = {}


def replan(view, state):
    t = state["time"]
    n = view.n_agents
    at_goal = state["at_goal"]
    INF = view.INF
    P = [tuple(p) for p in state["poses"]]

    if t == 0 or MEM.get("n") != n or MEM.get("t", -1) >= t:
        MEM.clear()
        MEM["n"] = n
        MEM["best"] = [INF * 10] * n
        MEM["imp"] = [t] * n
        MEM["bel"] = {}
        MEM["fails"] = 0
        MEM["stall_mark"] = t
        MEM["ipath"] = {}
    MEM["t"] = t

    best = MEM["best"]
    imp = MEM["imp"]
    dist = [0] * n
    for i in range(n):
        d = view.dist(i, P[i])
        if d >= INF:
            d = 10 ** 6
        dist[i] = d
        if d < best[i]:
            best[i] = d
            imp[i] = t
        if at_goal[i]:
            imp[i] = t

    retry = max(1, int(state["retry"]))
    since = t - state["last_plan"]
    off = list(state["off_plan"])
    unpl = list(state["unplanned"])
    unpl_ng = [i for i in unpl if not at_goal[i]]
    not_goal = [i for i in range(n) if not at_goal[i]]
    tu = state["time_used"]
    planned = state["planned"]
    bel = MEM["bel"]

    W = max(2 * retry, 12)
    stalled = False
    if not_goal and t > 0:
        recent = max(max(imp[i] for i in not_goal), MEM["stall_mark"])
        stalled = (t - recent) >= W and since >= retry

    # drop beliefs of agents without a plan
    for i in list(bel.keys()):
        if i not in planned:
            del bel[i]

    need = t == 0 or bool(off) or (unpl and since >= retry) or stalled
    if not need:
        return None

    cur = list(state["order"])
    if len(cur) != n or len(set(cur)) != n:
        cur = list(range(n))
    pos_in = {a: k for k, a in enumerate(cur)}

    def valid(o):
        return o is not None and len(o) == n and len(set(o)) == n

    offs = set(off)

    # ---- validate beliefs ----
    invalid = set()
    diffs = {}
    for i in planned:
        if i in offs:
            continue
        b = bel.get(i)
        if b is None:
            invalid.add(i)
            continue
        t0, path = b
        k = t - t0
        if k < 0:
            invalid.add(i)
            continue
        if path[min(k, len(path) - 1)] != P[i]:
            invalid.add(i)
            continue
        rem = max(0, len(path) - 1 - k)
        try:
            diffs[i] = int(planned[i]) - rem
        except Exception:
            pass
    if diffs:
        cnt = {}
        for v in diffs.values():
            cnt[v] = cnt.get(v, 0) + 1
        mode = max(cnt.items(), key=lambda kv: (kv[1], -abs(kv[0])))[0]
        for i, v in diffs.items():
            if v != mode:
                invalid.add(i)

    # ---- cheap path under time pressure ----
    if t > 0 and tu > 0.85:
        lst = sorted(offs | set(unpl) | invalid, key=lambda a: pos_in.get(a, n))
        for i in lst:
            bel.pop(i, None)
        if lst:
            return {"order": lst, "keep": True}
        return None

    if stalled:
        MEM["stall_mark"] = t
    failure = bool(unpl_ng) or stalled
    if t > 0 and failure:
        MEM["fails"] += 1
    kf = MEM["fails"]
    rng = random.Random(t * 1000003 + state["replans"] * 7919 + n * 31 + kf)

    if tu < 0.4:
        L = 800 if n <= 5 else max(n + 1, min(14 * n, 400))
    else:
        L = 300 if n <= 5 else max(n + 1, min(6 * n, 160))
    cap = 20000 if n <= 10 else 8000
    tb = view.toolbox
    calls = [0]
    ipath = MEM["ipath"]

    def ideal(i, p):
        key = (i, p)
        c = ipath.get(key)
        if c is not None:
            return c
        path = [p]
        d = view.dist(i, p)
        steps = 0
        while 0 < d < INF and steps < 200:
            nxt = None
            for q in view.neighbours(i, p):
                q = tuple(q)
                if q != p and view.dist(i, q) == d - 1:
                    nxt = q
                    break
            if nxt is None:
                break
            p = nxt
            d -= 1
            path.append(p)
            steps += 1
        if len(ipath) > 4 * n + 200:
            ipath.clear()
        ipath[key] = path
        return path

    def area_key(i):
        return (1 if at_goal[i] else 0, -view.agents[i]["area"], -dist[i])

    # ---- full replanning ----
    def full_eval(order, bound):
        tbl = tb.new_table()
        fails = 0
        cost = 0
        failed = []
        paths = {}
        for i in order:
            if calls[0] >= L:
                return None
            calls[0] += 1
            p = tbl.path(i, P[i], cap)
            if p is None or len(p) == 0:
                fails += 1
                failed.append(i)
            else:
                pl = [tuple(q) for q in p]
                tbl.add_path(i, pl)
                cost += len(pl) - 1
                paths[i] = pl
            if bound is not None and (fails, cost) > bound:
                return (fails, cost, failed, paths, False)
        return (fails, cost, failed, paths, True)

    def full_search(seeds, randomize):
        bres = None
        border = None
        seen = set()
        for o in seeds:
            if not valid(o) or tuple(o) in seen:
                continue
            seen.add(tuple(o))
            bnd = None if bres is None else (bres[0], bres[1])
            r = full_eval(o, bnd)
            if r is None:
                break
            if r[4] and (bres is None or (r[0], r[1]) < (bres[0], bres[1])):
                bres, border = r, list(o)
        it = 0
        while bres is not None and calls[0] + n <= L and it < 10:
            it += 1
            if bres[0] == 0 and not randomize:
                break
            fs = set(bres[2])
            if fs and it % 2 == 1:
                lst = list(bres[2])
                rng.shuffle(lst)
                nxt = lst + [i for i in border if i not in fs]
            else:
                mv = [i for i in border if not at_goal[i]]
                pk = [i for i in border if at_goal[i]]
                rng.shuffle(mv)
                nxt = mv + pk
            if tuple(nxt) in seen:
                continue
            seen.add(tuple(nxt))
            r = full_eval(nxt, (bres[0], bres[1]))
            if r is None:
                break
            if r[4] and (r[0], r[1]) < (bres[0], bres[1]):
                bres, border = r, list(nxt)
        return border, bres

    def commit_full(order, res):
        bel.clear()
        if res is not None:
            for i, pl in res[3].items():
                bel[i] = (t, pl)
            if res[0] == 0 and not stalled:
                MEM["fails"] = 0
        return {"order": list(order), "keep": False}

    def full_seeds():
        gl = [i for i in cur if not at_goal[i]] + [i for i in cur if at_goal[i]]
        ar = sorted(range(n), key=area_key)
        stuck = set(i for i in not_goal if (t - imp[i]) >= W // 2) | set(unpl_ng)
        sf = [i for i in cur if i in stuck] + [i for i in cur if i not in stuck]
        mv = [i for i in range(n) if not at_goal[i]]
        rng.shuffle(mv)
        rs = mv + [i for i in range(n) if at_goal[i]]
        if kf >= 3:
            return [rs, sf, ar, gl]
        return [gl, ar, sf, rs]

    try:
        if t == 0:
            o, r = full_search([sorted(range(n), key=area_key),
                                sorted(range(n), key=lambda i: (1 if at_goal[i] else 0, -dist[i]))],
                               False)
            if o is None:
                o = sorted(range(n), key=area_key)
            return commit_full(o, r)

        go_full = len(invalid) > max(4, n // 2) or (stalled and kf >= 3 and kf % 2 == 1)
        if go_full:
            o, r = full_search(full_seeds(), stalled)
            if o is None:
                o = full_seeds()[0]
            return commit_full(o, r)

        # ---- neighbourhood ----
        N0 = set(off) | set(unpl) | invalid
        if stalled:
            stuck = [i for i in not_goal if (t - imp[i]) >= W // 2]
            if not stuck:
                stuck = list(not_goal)
            N0 |= set(stuck)
        if not N0:
            return None
        maxN = max(len(N0) + 2, min(len(N0) + 12, max(8, n // 2)))

        def base_table(excl):
            tbl = tb.new_table()
            for i in range(n):
                if i in excl:
                    continue
                b = bel.get(i)
                if b is not None and i in planned and i not in invalid and i not in offs:
                    t0, path = b
                    k = t - t0
                    tbl.add_path(i, path[min(k, len(path) - 1):])
                else:
                    tbl.add_path(i, [P[i]])
            return tbl

        B = []
        Bs = set()
        tbl0 = base_table(N0)
        src = sorted(N0, key=lambda a: (0 if a in unpl_ng else 1, -dist[a]))[:10]
        for a in src:
            if len(N0) + len(B) >= maxN:
                break
            if at_goal[a] and a not in unpl_ng and not stalled:
                continue
            ip = ideal(a, P[a])
            for s, p in enumerate(ip):
                for (x, y) in view.cells(a, p):
                    for tt in (s, s + 3):
                        b = tbl0.occupant(tt, x, y)
                        if b is not None and b != a and b not in N0 and b not in Bs:
                            Bs.add(b)
                            B.append(b)
            T = len(ip)
            for (x, y) in view.cells(a, ip[-1]):
                for tt in range(T, T + 40, 4):
                    b = tbl0.occupant(tt, x, y)
                    if b is not None and b != a and b not in N0 and b not in Bs:
                        Bs.add(b)
                        B.append(b)
        room = maxN - len(N0)
        B = B[:max(0, room)]
        Nset = set(N0) | set(B)
        Nl = list(Nset)

        def lns_eval(order, bound):
            tbl = base_table(Nset)
            fails = 0
            cost = 0
            failed = []
            paths = {}
            for i in order:
                if calls[0] >= L:
                    return None
                calls[0] += 1
                p = tbl.path(i, P[i], cap)
                if p is None or len(p) == 0:
                    fails += 1
                    failed.append(i)
                else:
                    pl = [tuple(q) for q in p]
                    tbl.add_path(i, pl)
                    cost += len(pl) - 1
                    paths[i] = pl
                if bound is not None and (fails, cost) > bound:
                    return (fails, cost, failed, paths, False)
            return (fails, cost, failed, paths, True)

        n0s = sorted(N0, key=area_key)
        bs = sorted(B, key=lambda a: pos_in.get(a, n))
        seeds = [n0s + bs, bs + n0s, sorted(Nl, key=area_key),
                 sorted(Nl, key=lambda a: (1 if at_goal[a] else 0, -dist[a])),
                 sorted(Nl, key=lambda a: pos_in.get(a, n))]
        lbudget = L if tu > 0.6 else int(L * 0.6)
        lres = None
        lord = None
        seen = set()
        for o in seeds:
            if tuple(o) in seen:
                continue
            seen.add(tuple(o))
            if calls[0] + len(o) > lbudget and lres is not None:
                break
            bnd = None if lres is None else (lres[0], lres[1])
            r = lns_eval(o, bnd)
            if r is None:
                break
            if r[4] and (lres is None or (r[0], r[1]) < (lres[0], lres[1])):
                lres, lord = r, list(o)
        it = 0
        while lres is not None and calls[0] + len(Nl) <= lbudget and it < 12 and len(Nl) > 1:
            it += 1
            if lres[0] == 0 and (not stalled or it > 4):
                break
            fs = set(lres[2])
            if fs and it % 2 == 1:
                lst = list(lres[2])
                rng.shuffle(lst)
                nxt = lst + [i for i in lord if i not in fs]
            else:
                nxt = list(lord)
                rng.shuffle(nxt)
            if tuple(nxt) in seen:
                continue
            seen.add(tuple(nxt))
            r = lns_eval(nxt, (lres[0], lres[1]))
            if r is None:
                break
            if r[4] and (r[0], r[1]) < (lres[0], lres[1]):
                lres, lord = r, list(nxt)

        if lres is not None and lres[0] > 0 and tu < 0.6 and calls[0] + n <= L:
            fo, fr = full_search(full_seeds(), stalled)
            if fr is not None and fr[0] < lres[0]:
                return commit_full(fo, fr)

        if lord is None:
            lord = sorted(Nl, key=lambda a: pos_in.get(a, n))
        for i in lord:
            bel.pop(i, None)
        if lres is not None:
            for i, pl in lres[3].items():
                bel[i] = (t, pl)
            if lres[0] == 0 and not stalled:
                MEM["fails"] = 0
        if not lord or len(set(lord)) != len(lord):
            return None
        return {"order": list(lord), "keep": True}
    except Exception:
        bel.clear()
        gl = [i for i in cur if not at_goal[i]] + [i for i in cur if at_goal[i]]
        return {"order": gl if valid(gl) else list(range(n)), "keep": False}
