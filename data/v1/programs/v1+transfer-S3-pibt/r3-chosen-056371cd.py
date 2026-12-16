# v1+transfer-S3-pibt-r3: program 056371cd8febe391 (chosen on validation: 23 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random
import itertools

STATE = {}


def greedy_route(view, i, pose, cache):
    key = (i, pose)
    if key in cache:
        return cache[key]
    cells, p, d, steps = set(), pose, view.dist(i, pose), 0
    while True:
        cells.update((c[0], c[1]) for c in view.cells(i, p))
        if d <= 0 or d >= view.INF or steps > 300:
            break
        best, bd = None, d
        for q in view.neighbours(i, p):
            q = tuple(q)
            dq = view.dist(i, q)
            if dq < bd:
                best, bd = q, dq
        if best is None:
            break
        p, d, steps = best, bd, steps + 1
    cache[key] = (frozenset(cells), p)
    return cache[key]


def dep_order(view, poses, gcells, cache, dists):
    ids = range(view.n_agents)
    route = {i: greedy_route(view, i, poses[i], cache)[0] for i in ids}
    here = {i: frozenset((c[0], c[1]) for c in view.cells(i, poses[i])) for i in ids}
    w, inc, out = {}, {i: 0 for i in ids}, {i: 0 for i in ids}

    def edge(a, b, x):
        w[(a, b)] = w.get((a, b), 0) + x
        inc[b] += x
        out[a] += x

    for i in ids:
        for j in ids:
            if i == j:
                continue
            if not gcells[j].isdisjoint(route[i]):
                edge(i, j, 2)
            if not here[j].isdisjoint(route[i]):
                edge(j, i, 1)
    rem, res = set(ids), []
    while rem:
        x = min(rem, key=lambda a: (inc[a], -out[a], -dists[a], a))
        rem.discard(x)
        res.append(x)
        for k in rem:
            inc[k] -= w.get((x, k), 0)
            out[k] -= w.get((k, x), 0)
    return res


def small_perms(order, rng, limit=40):
    n = len(order)
    if n <= 1:
        return []
    if n <= 4:
        return [list(p) for p in itertools.permutations(order)][1:]
    res, seen = [], {tuple(order)}
    for _ in range(limit * 3):
        if len(res) >= limit:
            break
        c = list(order)
        rng.shuffle(c)
        if tuple(c) not in seen:
            seen.add(tuple(c))
            res.append(c)
    return res


def plan_seq(tb, n, poses, order, fixed, K, LONG, cap, counter, atg=None):
    planned, failed, todo = dict(fixed), [], set(order)
    for i in order:
        if i in planned:
            continue
        p = None
        strict_useful = False
        if atg is not None:
            for j in range(n):
                if (j != i and j not in planned and atg[j] and j in todo
                        and j not in failed):
                    strict_useful = True
                    break
        modes = [True, False] if strict_useful else [False]
        for strict in modes:
            if counter[0] <= 0:
                break
            table = tb.new_table()
            for j, pp in planned.items():
                table.add_path(j, pp)
            for j in range(n):
                if j != i and j not in planned:
                    if j in failed or j not in todo or (strict and atg[j]):
                        hk = LONG
                    else:
                        hk = K
                    table.hold(j, poses[j], hk)
            if strict:
                p = table.path(i, poses[i], max(4000, cap // 3))
            else:
                counter[0] -= 1
                p = table.path(i, poses[i], cap)
            if p:
                break
        if p:
            planned[i] = [tuple(x) for x in p]
        else:
            failed.append(i)
    return planned, failed


def plan_full(tb, n, poses, order, Ks, LONG, cap, counter, maxr, rng, rand_after=None,
              fixer=None, wt=None, atg=None, perms=None):
    if rand_after is None:
        rand_after = maxr
    if wt is None:
        wt = {}
    perm_list = list(perms) if perms else []

    def wsum(L):
        return sum(wt.get(a, 1) for a in L)

    best, cur, seen = None, list(order), {tuple(order)}
    for r in range(maxr):
        if counter[0] <= 0:
            break
        planned, failed = plan_seq(tb, n, poses, cur, {}, Ks[r % len(Ks)], LONG, cap,
                                   counter, atg)
        score = (wsum(failed), len(failed), sum(len(p) for p in planned.values()))
        if best is None or score < best[0]:
            best = (score, planned, failed, list(cur))
        if not failed:
            break
        fset = set(failed)
        fsorted = sorted(failed, key=lambda a: (-wt.get(a, 1), a))
        nxt = None
        while perm_list:
            c = perm_list.pop(0)
            if tuple(c) not in seen:
                nxt = list(c)
                break
        if nxt is None:
            if r + 1 >= rand_after:
                fl = list(failed)
                rng.shuffle(fl)
                rest = [a for a in cur if a not in fset]
                for _ in range(max(1, len(rest) // 2)):
                    if len(rest) >= 2:
                        a = rng.randrange(len(rest) - 1)
                        rest[a], rest[a + 1] = rest[a + 1], rest[a]
                nxt = fl + rest
            elif fixer is not None and r % 2 == 0:
                try:
                    nxt = fixer(cur, failed)
                except Exception:
                    nxt = None
            if nxt is None or tuple(nxt) in seen:
                if r + 1 < rand_after:
                    nxt = fsorted + [a for a in cur if a not in fset]
            if nxt is None or tuple(nxt) in seen:
                nxt = list(cur)
                rng.shuffle(nxt)
        seen.add(tuple(nxt))
        cur = nxt
    if best is None:
        return {}, list(order), list(order)
    return best[1], best[2], best[3]


def generate(order, step, view):
    n, t, agents, tb = view.n_agents, step.time, view.agents, view.toolbox
    INF = view.INF
    CAP = max(12000, min(50000, 200000 // max(n, 1)))
    LONG, KS, W = 40, [3, 8, 1, 5], 3
    STAG = 30
    FREEZE_T = 12
    SMALL = n <= 6

    sig = (n, view.width, view.height, tuple(tuple(a["start"]) for a in agents))
    st = STATE
    if st.get("sig") != sig or t < st.get("last", -1):
        st.clear()
        st.update(sig=sig, plans={}, since={}, visits={}, retry={}, afails={},
                  gfails=0, next_full=-1, last=-1, init=False, rcache={},
                  gcells=None, prio=list(range(n)), leader=None, lead_until=-1,
                  lead_cnt={}, devs={}, lead_rep=0, best_key=None, best_t=t,
                  lead_best=INF, lead_imp=t)
    plans, since, visits = st["plans"], st["since"], st["visits"]
    retry, afails, rcache = st["retry"], st["afails"], st["rcache"]
    lead_cnt, devs = st["lead_cnt"], st["devs"]
    new_time = t != st["last"]
    st["last"] = t

    poses = [tuple(step.pose(i)) for i in range(n)]
    sts = [step.state(i) for i in range(n)]
    atg = [s["at_goal"] for s in sts]
    cd = [min(s["dist"], 1000) for s in sts]
    if new_time:
        for i in range(n):
            if not atg[i]:
                visits[(i, poses[i])] = visits.get((i, poses[i]), 0) + 1
            else:
                devs[i] = 0
        key = (sum(1 for a in atg if a), -sum(cd))
        if st["best_key"] is None or key > st["best_key"]:
            st["best_key"] = key
            st["best_t"] = t
    if len(rcache) > 20000:
        rcache.clear()

    def ensure_gcells():
        if st["gcells"] is None:
            g = []
            for i in range(n):
                fp = greedy_route(view, i, tuple(agents[i]["start"]), rcache)[1]
                g.append(frozenset((c[0], c[1]) for c in view.cells(i, fp)))
            st["gcells"] = g
        return st["gcells"]

    def compute_order():
        g = ensure_gcells()
        return dep_order(view, poses, g, rcache, cd)

    def fixer(cur, failed):
        g = ensure_gcells()
        seq = list(cur)
        for f in failed:
            if f not in seq:
                continue
            route = greedy_route(view, f, poses[f], rcache)[0]
            orig = seq.index(f)
            seq.remove(f)
            pos = 0
            for idx in range(orig):
                j = seq[idx]
                if not g[j].isdisjoint(route):
                    pos = idx
                    break
            seq.insert(pos, f)
        return seq

    def install(planned):
        plans.clear()
        for i, p in planned.items():
            plans[i] = (t, p)
            since.pop(i, None)

    def lead_plan(i):
        k = 1 if st["lead_rep"] < 3 else 6
        if any(atg[j] for j in range(n) if j != i):
            table = tb.new_table()
            for j in range(n):
                if j != i:
                    table.hold(j, poses[j], 12 if atg[j] else k)
            p = table.path(i, poses[i], max(10000, CAP // 2))
            if p:
                return [tuple(x) for x in p]
        table = tb.new_table()
        for j in range(n):
            if j != i:
                table.hold(j, poses[j], 1 if atg[j] else k)
        p = table.path(i, poses[i], max(30000, CAP))
        if not p and k > 1:
            table = tb.new_table()
            for j in range(n):
                if j != i:
                    table.hold(j, poses[j], 1)
            p = table.path(i, poses[i], max(30000, CAP))
        if p:
            return [tuple(x) for x in p]
        return None

    ontrack, needs = [], []
    for i in range(n):
        if i in plans:
            T0, path = plans[i]
            k = t - T0
            if k >= 0 and path[min(k, len(path) - 1)] == poses[i]:
                ontrack.append(i)
                since.pop(i, None)
                continue
            del plans[i]
            if new_time and not atg[i]:
                devs[i] = devs.get(i, 0) + 1
        needs.append(i)
        since.setdefault(i, t)

    wt = {}
    for i in range(n):
        d = sts[i]["dist"]
        if d >= INF:
            d = 60
        age = t - since.get(i, t)
        wt[i] = 1 + min(d, 60) + min(age, 120) // 4

    def wsum(L):
        return sum(wt.get(a, 1) for a in L)

    if new_time and st["leader"] is not None:
        L0 = st["leader"]
        if cd[L0] < st["lead_best"]:
            st["lead_best"] = cd[L0]
            st["lead_imp"] = t
        if atg[L0] or t >= st["lead_until"] or t - st["lead_imp"] > 40:
            st["leader"] = None

    if new_time:
        rng = random.Random(t * 7919 + n * 31 + 17 + st["gfails"] * 101)
        try:
            if not st["init"]:
                st["init"] = True
                try:
                    st["prio"] = compute_order()
                except Exception:
                    st["prio"] = sorted(range(n), key=lambda i: (-agents[i]["start_dist"], i))
                if SMALL:
                    perms = small_perms(st["prio"], rng, 40)
                    planned, failed, st["prio"] = plan_full(
                        tb, n, poses, st["prio"], KS, LONG, CAP, [40 * n + 30],
                        len(perms) + 10, rng, rand_after=len(perms) + 4, fixer=None,
                        wt=wt, atg=atg, perms=perms)
                else:
                    planned, failed, st["prio"] = plan_full(
                        tb, n, poses, st["prio"], KS, LONG, CAP, [10 * n + 30], 15, rng,
                        rand_after=8, fixer=fixer, wt=wt, atg=atg)
                install(planned)
                if failed:
                    st["gfails"] = 1
                    st["next_full"] = t + 2
            else:
                newlead = False
                stagnant = t - st["best_t"] >= STAG
                if st["leader"] is None:
                    cands = [i for i in range(n) if not atg[i] and
                             ((i not in plans and t - since.get(i, t) >= 12)
                              or devs.get(i, 0) >= 6 or stagnant)]
                    if cands:
                        c = min(cands, key=lambda i: (lead_cnt.get(i, 0), since.get(i, t),
                                                      -wt[i], i))
                        st["leader"] = c
                        lead_cnt[c] = lead_cnt.get(c, 0) + 1
                        devs[c] = 0
                        st["lead_rep"] = 0
                        d0 = sts[c]["dist"]
                        if d0 >= INF:
                            d0 = 100
                        st["lead_until"] = t + 3 * d0 + 60
                        st["lead_best"] = cd[c]
                        st["lead_imp"] = t
                        if stagnant:
                            st["best_t"] = t
                        newlead = True
                leader = st["leader"]
                if leader is not None and (newlead or leader not in plans):
                    if not newlead:
                        st["lead_rep"] += 1
                    lp = lead_plan(leader)
                    if lp:
                        others = [j for j in st["prio"] if j != leader]
                        planned, failed = plan_seq(tb, n, poses, others, {leader: lp}, 3,
                                                   LONG, CAP, [n + 4], atg)
                        install(planned)
                        st["prio"] = [leader] + others
                        for j in failed:
                            since.setdefault(j, t)
                    else:
                        st["leader"] = None
                elif needs:
                    fixed = {}
                    for i in ontrack:
                        if i in plans:
                            T0, path = plans[i]
                            fixed[i] = path[min(t - T0, len(path) - 1):]
                    pr = {a: r for r, a in enumerate(st["prio"])}
                    cand = sorted((i for i in needs if retry.get(i, 0) <= t),
                                  key=lambda i: (pr.get(i, n), since[i], i))
                    planned, failed = fixed, list(needs)
                    if cand:
                        planned, fc = plan_seq(tb, n, poses, cand, fixed, 3, LONG, CAP,
                                               [n + 4], atg)
                        cset = set(cand)
                        failed = fc + [i for i in needs if i not in cset]
                        for i in cand:
                            if i in planned:
                                afails[i] = 0
                                retry.pop(i, None)
                            else:
                                afails[i] = afails.get(i, 0) + 1
                                retry[i] = t + min(2 ** afails[i], 8)
                    if failed and t >= st["next_full"] and st["leader"] is None:
                        try:
                            seq0 = compute_order()
                        except Exception:
                            fs = sorted(failed, key=lambda i: (-wt[i], i))
                            fset0 = set(fs)
                            seq0 = fs + [i for i in st["prio"] if i not in fset0]
                        esc = min(max(st["gfails"] - 1, 0), 4)
                        if st["gfails"] % 2 == 1:
                            try:
                                seq0 = fixer(seq0, failed)
                            except Exception:
                                pass
                        elif esc >= 2:
                            fs = sorted(failed, key=lambda i: (-wt[i], i))
                            fset = set(fs)
                            seq0 = fs + [i for i in seq0 if i not in fset]
                        if SMALL:
                            lim = 8 + 2 * esc
                            perms = small_perms(seq0, rng, lim)
                            if len(perms) > lim:
                                rng.shuffle(perms)
                                perms = perms[:lim]
                            fp, ff, fo = plan_full(
                                tb, n, poses, seq0, KS, LONG, CAP,
                                [(lim + 4) * n + 20], lim + 4, rng,
                                rand_after=lim + 2, fixer=None, wt=wt, atg=atg,
                                perms=perms)
                        else:
                            fp, ff, fo = plan_full(tb, n, poses, seq0, KS, LONG,
                                                   min(CAP * (1 + esc), 120000),
                                                   [(6 + 2 * esc) * n + 20], 6 + 3 * esc,
                                                   rng,
                                                   rand_after=(4 if esc >= 1 else None),
                                                   fixer=fixer, wt=wt, atg=atg)
                        if (wsum(ff), len(ff)) < (wsum(failed), len(failed)):
                            planned, failed, st["prio"] = fp, ff, fo
                            for i in fp:
                                afails[i] = 0
                                retry.pop(i, None)
                        if failed:
                            st["gfails"] += 1
                            st["next_full"] = t + min(2 ** st["gfails"], 10)
                        else:
                            st["gfails"] = 0
                    install(planned)
        except Exception:
            pass

    leader = st["leader"]
    stuck = any(i not in plans and t - since.get(i, t) >= 20 and not atg[i] for i in range(n))

    want, parked = {}, set()
    fcell = {}
    moving = False
    for i, (T0, path) in plans.items():
        k = t - T0
        L = len(path)
        if k < 0 or path[min(k, L - 1)] != poses[i]:
            continue
        want[i] = path[min(k + 1, L - 1)]
        if k < L - 1:
            moving = True
        if stuck and k >= L - 1 and atg[i] and i != leader:
            parked.add(i)
            continue
        for d in range(1, W + 1):
            pp = path[min(k + d, L - 1)]
            for c in view.cells(i, pp):
                cc = (c[0], c[1])
                prev = fcell.get(cc)
                if prev is None or d < prev[0] or (i == leader and d == prev[0]):
                    fcell[cc] = (d, i)

    # unplanned agents hold still (as the planner modelled them) while planned agents move
    frozen = set()
    if moving:
        for i in range(n):
            if i not in want and i != leader and t - since.get(i, t) < FREEZE_T:
                frozen.add(i)
                want[i] = poses[i]

    cell_cache = {}

    def conflicts(i, p):
        key = (i, p)
        v = cell_cache.get(key)
        if v is None:
            nx, fu = 0, 0
            for c in view.cells(i, p):
                o = fcell.get((c[0], c[1]))
                if o is not None and o[1] != i:
                    if o[0] == 1:
                        nx = 1
                    else:
                        fu += 1 + (2 if o[1] == leader else 0)
            v = (nx, fu)
            cell_cache[key] = v
        return v

    def ranked(i, opts):
        idx = step.rank(i, opts)
        pos = {k: r for r, k in enumerate(idx)}
        w = want.get(i)
        vw = 0.25 if w is not None else 0.5
        vc = 6 if w is not None else 10

        def key(k):
            o = opts[k]
            p = tuple(o["pose"])
            first = 0 if (w is not None and p == w) else 1
            nx, fu = conflicts(i, p)
            d = o["dist"]
            if d > 0:
                d += vw * min(visits.get((i, p), 0), vc)
            return (first, nx, min(fu, 1), d, fu, pos[k])

        return sorted(idx, key=key)

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        here_dist = sts[i]["dist"]
        can_reach = here_dist < INF
        w = want.get(i)
        for k in ranked(i, opts):
            o = opts[k]
            if depth > 0 and o["wait"]:
                continue
            if can_reach and o["dist"] >= INF:
                continue
            p = tuple(o["pose"])
            ok, blockers = step.check(i, o["pose"])
            if not ok:
                if (depth == 0 and i not in frozen
                        and (o["dist"] < here_dist or (p == w and o["turn"]))
                        and step.sweepers(i, o["pose"])):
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

    def push_all(ags, depth):
        for j in ags:
            if step.assigned(j) is None and not push(j, depth + 1):
                return False
        return True

    for i in step.constrained():
        if not push_all(step.blockers_of(i), 0):
            return

    head = [leader] if leader is not None else []
    seq = (head
           + [i for i in order if i in want and i not in parked and i not in frozen
              and i != leader]
           + [i for i in order if i in frozen]
           + [i for i in order if i not in want and i != leader]
           + [i for i in order if i in parked and i != leader])
    for i in seq:
        if step.assigned(i) is None and not push(i, 0):
            ok, blockers = step.check(i, step.pose(i))
            if ok and not blockers:
                step.assign(i, step.pose(i))
