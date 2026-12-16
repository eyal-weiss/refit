# v1+transfer-S3-pibt-r2: program dbc42a07413b50d3 (most-covering on validation: 34 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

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


def plan_seq(tb, n, poses, order, fixed, K, LONG, cap, counter):
    planned, failed, todo = dict(fixed), [], set(order)
    for i in order:
        if i in planned:
            continue
        table = tb.new_table()
        for j, p in planned.items():
            table.add_path(j, p)
        for j in range(n):
            if j != i and j not in planned:
                table.hold(j, poses[j], LONG if (j in failed or j not in todo) else K)
        p = None
        if counter[0] > 0:
            counter[0] -= 1
            p = table.path(i, poses[i], cap)
        if p:
            planned[i] = [tuple(x) for x in p]
        else:
            failed.append(i)
    return planned, failed


def plan_consistent(tb, n, poses, order, fixed, K, LONG, cap, counter):
    # first pass; if somebody fails, re-plan the rest treating failed agents as
    # long-standing obstacles so the surviving plans do not run into them
    planned, failed = plan_seq(tb, n, poses, order, fixed, K, LONG, cap, counter)
    if failed:
        fs = set(failed)
        rest = [a for a in order if a not in fs and a not in fixed]
        if rest and counter[0] >= len(rest):
            p2, f2 = plan_seq(tb, n, poses, rest, fixed, K, LONG, cap, counter)
            planned, failed = p2, list(failed) + list(f2)
    return planned, failed


def plan_full(tb, n, poses, order, Ks, LONG, cap, counter, maxr, rng, rand_after=None, fixer=None):
    if rand_after is None:
        rand_after = maxr
    best, cur, seen = None, list(order), {tuple(order)}
    for r in range(maxr):
        if counter[0] <= 0:
            break
        planned, failed = plan_consistent(tb, n, poses, cur, {}, Ks[r % len(Ks)], LONG, cap, counter)
        score = (len(failed), sum(len(p) for p in planned.values()))
        if best is None or score < best[0]:
            best = (score, planned, failed, list(cur))
        if not failed:
            break
        fset = set(failed)
        nxt = None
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
                nxt = failed + [a for a in cur if a not in fset]
        if nxt is None or tuple(nxt) in seen:
            nxt = list(cur)
            rng.shuffle(nxt)
        seen.add(tuple(nxt))
        cur = nxt
    if best is None:
        return {}, list(order), list(order)
    return best[1], best[2], best[3]


def bfs_escape(view, table, i, start, H, visits, LCAP):
    dcache = {}
    INF = view.INF

    def dist(q):
        v = dcache.get(q)
        if v is None:
            v = view.dist(i, q)
            dcache[q] = v
        return v

    start_ok = dist(start) < INF
    layers = [{start: None}]
    cur = [start]
    for t in range(H):
        nxt = {}
        for p in cur:
            for q in view.neighbours(i, p):
                q = tuple(q)
                if q in nxt:
                    continue
                if start_ok and dist(q) >= INF:
                    continue
                if table.step_ok(i, p, q, t):
                    nxt[q] = p
        if not nxt:
            return None
        cur = list(nxt)
        if len(cur) > LCAP:
            cur.sort(key=lambda q: (dist(q), q))
            cur = cur[:LCAP]
            nxt = {q: nxt[q] for q in cur}
        layers.append(nxt)

    def score(q):
        d = dist(q)
        if d <= 0:
            return 0.0
        return d + 0.4 * min(visits.get((i, q), 0), 6)

    cands = sorted(cur, key=lambda q: (score(q), q))
    best = None
    for q in cands[:10]:
        if all(table.step_ok(i, q, q, H + u) for u in range(3)):
            best = q
            break
    if best is None:
        best = cands[0]
    path = [best]
    for tt in range(H, 0, -1):
        path.append(layers[tt][path[-1]])
    path.reverse()
    return path


def escape_paths(view, tb, n, poses, planned, failed, H, visits, maxa, LCAP):
    out = {}
    for idx, i in enumerate(failed):
        if idx >= maxa:
            break
        table = tb.new_table()
        for j, p in planned.items():
            table.add_path(j, p)
        for j, p in out.items():
            table.add_path(j, p)
        for j in range(n):
            if j != i and j not in planned and j not in out:
                table.hold(j, poses[j], H + 3)
        path = bfs_escape(view, table, i, poses[i], H, visits, LCAP)
        if path:
            out[i] = path
    return out


def generate(order, step, view):
    n, t, agents, tb = view.n_agents, step.time, view.agents, view.toolbox
    INF = view.INF
    CAP, LONG, KS, W = 12000, 40, [3, 8, 1, 5, 12, 20], 3
    HE, MAXESC, LCAP = 5, 4, 60

    sig = (n, view.width, view.height, tuple(tuple(a["start"]) for a in agents))
    st = STATE
    if st.get("sig") != sig or t < st.get("last", -1):
        st.clear()
        st.update(sig=sig, plans={}, since={}, visits={}, retry={}, afails={},
                  gfails=0, next_full=-1, last=-1, init=False, rcache={},
                  gcells=None, prio=list(range(n)), bestp=None, prog_t=t)
    plans, since, visits = st["plans"], st["since"], st["visits"]
    retry, afails, rcache = st["retry"], st["afails"], st["rcache"]
    new_time = t != st["last"]
    st["last"] = t

    poses = [tuple(step.pose(i)) for i in range(n)]
    states = [step.state(i) for i in range(n)]
    if new_time:
        for i in range(n):
            if not states[i]["at_goal"]:
                visits[(i, poses[i])] = visits.get((i, poses[i]), 0) + 1
    if len(rcache) > 20000:
        rcache.clear()

    force = False
    if new_time:
        ag, sd, allg = 0, 0, True
        for i in range(n):
            s = states[i]
            if s["at_goal"]:
                ag += 1
            else:
                allg = False
            sd += min(s["dist"], 1000000)
        prog = (ag, -sd)
        if st["bestp"] is None or prog > st["bestp"]:
            st["bestp"] = prog
            st["prog_t"] = t
        elif not allg and t - st["prog_t"] >= 25:
            force = True
            st["prog_t"] = t
            st["bestp"] = prog
            st["next_full"] = min(st["next_full"], t)
            retry.clear()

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
        dists = [states[i]["dist"] for i in range(n)]
        return dep_order(view, poses, g, rcache, dists)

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

    def install(planned, esc):
        plans.clear()
        for i, p in planned.items():
            plans[i] = (t, p, False)
            since.pop(i, None)
        for i, p in esc.items():
            if i not in plans:
                plans[i] = (t, p, True)

    ontrack, needs = [], []
    for i in range(n):
        if i in plans:
            T0, path, part = plans[i]
            k = t - T0
            L = len(path)
            if k >= 0 and path[min(k, L - 1)] == poses[i]:
                if not part:
                    ontrack.append(i)
                    since.pop(i, None)
                    continue
                if not new_time and k < L - 1:
                    continue
            del plans[i]
        needs.append(i)
        since.setdefault(i, t)

    if new_time and (not st["init"] or needs or force):
        rng = random.Random(t * 7919 + n * 31 + 17 + st["gfails"] * 101)
        ok, planned, failed = False, {}, []
        try:
            if not st["init"]:
                st["init"] = True
                try:
                    st["prio"] = compute_order()
                except Exception:
                    st["prio"] = sorted(range(n), key=lambda i: (-agents[i]["start_dist"], i))
                planned, failed, st["prio"] = plan_full(tb, n, poses, st["prio"], KS, LONG,
                                                        CAP, [14 * n + 40], 15, rng,
                                                        rand_after=8, fixer=fixer)
                if failed:
                    st["gfails"] = 1
                    st["next_full"] = t + 2
                ok = True
            else:
                fixed = {}
                for i in ontrack:
                    T0, path, part = plans[i]
                    fixed[i] = path[min(t - T0, len(path) - 1):]
                pr = {a: r for r, a in enumerate(st["prio"])}
                cand = sorted((i for i in needs if retry.get(i, 0) <= t),
                              key=lambda i: (pr.get(i, n), since[i], i))
                planned, failed = fixed, list(needs)
                if cand:
                    planned, fc = plan_consistent(tb, n, poses, cand, fixed, 3, LONG, CAP,
                                                  [2 * len(cand) + 4])
                    cset = set(cand)
                    failed = list(fc) + [i for i in needs if i not in cset]
                    for i in cand:
                        if i in planned:
                            afails[i] = 0
                            retry.pop(i, None)
                        else:
                            afails[i] = afails.get(i, 0) + 1
                            retry[i] = t + min(2 ** afails[i], 8)
                if (failed or force) and t >= st["next_full"]:
                    try:
                        seq0 = compute_order()
                    except Exception:
                        fs = sorted(failed, key=lambda i: (since.get(i, t), i))
                        seq0 = fs + [i for i in st["prio"] if i not in set(fs)]
                    esc_lvl = min(max(st["gfails"] - 1, 0), 4)
                    if st["gfails"] % 2 == 1:
                        try:
                            seq0 = fixer(seq0, failed)
                        except Exception:
                            pass
                    elif esc_lvl >= 2:
                        fs = sorted(failed, key=lambda i: (since.get(i, t), i))
                        fset = set(fs)
                        seq0 = fs + [i for i in seq0 if i not in fset]
                    ra = 2 if force else (4 if esc_lvl >= 1 else None)
                    fp, ff, fo = plan_full(tb, n, poses, seq0, KS, LONG, CAP * (1 + esc_lvl),
                                           [(8 + 3 * esc_lvl) * n + 30], 6 + 3 * esc_lvl, rng,
                                           rand_after=ra, fixer=fixer)
                    if len(ff) < len(failed) or (force and len(ff) <= len(failed)):
                        planned, failed, st["prio"] = fp, ff, fo
                        for i in fp:
                            afails[i] = 0
                            retry.pop(i, None)
                    if failed:
                        st["gfails"] += 1
                        st["next_full"] = t + min(2 ** st["gfails"], 10)
                    else:
                        st["gfails"] = 0
                ok = True
        except Exception:
            ok = False
        if ok:
            esc = {}
            if failed:
                try:
                    fl = sorted(failed, key=lambda i: (states[i]["at_goal"], -states[i]["dist"], i))
                    esc = escape_paths(view, tb, n, poses, planned, fl, HE, visits, MAXESC, LCAP)
                except Exception:
                    esc = {}
            install(planned, esc)

    stuck = any(not (i in plans and not plans[i][2]) and t - since.get(i, t) >= 20
                and not states[i]["at_goal"] for i in range(n))

    want, parked, partw = {}, set(), set()
    fcell = {}
    for i, (T0, path, part) in plans.items():
        k = t - T0
        L = len(path)
        if k < 0 or path[min(k, L - 1)] != poses[i]:
            continue
        want[i] = path[min(k + 1, L - 1)]
        if part:
            partw.add(i)
        elif stuck and k >= L - 1 and states[i]["at_goal"]:
            parked.add(i)
            continue
        for d in range(1, W + 1):
            pp = path[min(k + d, L - 1)]
            for c in view.cells(i, pp):
                cc = (c[0], c[1])
                prev = fcell.get(cc)
                if prev is None or d < prev[0]:
                    fcell[cc] = (d, i)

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
                        fu += 1
            v = (nx, fu)
            cell_cache[key] = v
        return v

    def ranked(i, opts, depth):
        idx = step.rank(i, opts)
        pos = {k: r for r, k in enumerate(idx)}
        w = want.get(i)
        here = states[i]["dist"]

        def key(k):
            o = opts[k]
            p = tuple(o["pose"])
            first = 0 if (w is not None and p == w) else 1
            nx, fu = conflicts(i, p)
            d = o["dist"]
            jump = 1 if (depth > 0 and here < INF and d > here + 6) else 0
            if d > 0:
                d += 0.25 * min(visits.get((i, p), 0), 6)
            return (first, nx, jump, min(fu, 1), d, fu, pos[k])

        return sorted(idx, key=key)

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        here_dist = states[i]["dist"]
        safe = here_dist < INF
        for k in ranked(i, opts, depth):
            o = opts[k]
            if depth > 0 and o["wait"]:
                continue
            if safe and o["dist"] >= INF:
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

    def push_all(ags, depth):
        for j in ags:
            if step.assigned(j) is None and not push(j, depth + 1):
                return False
        return True

    for i in step.constrained():
        if not push_all(step.blockers_of(i), 0):
            return

    seq = ([i for i in order if i in want and i not in parked and i not in partw]
           + [i for i in order if i in partw]
           + [i for i in order if i not in want]
           + [i for i in order if i in parked])
    for i in seq:
        if step.assigned(i) is None and not push(i, 0):
            ok, blockers = step.check(i, step.pose(i))
            if ok and not blockers:
                step.assign(i, step.pose(i))
