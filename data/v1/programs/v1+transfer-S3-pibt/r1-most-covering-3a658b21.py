# v1+transfer-S3-pibt-r1: program 3a658b21f4123584 (most-covering on validation: 26 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
# Recipe v1 tool output for PIBT in S2: v1-S2-pibt-r2, program 975ab881b7b0e1a6 (chosen on validation; seed of the v1 + transfer variant, plan_table_v1.md §3)
import random

STATE = {}


def greedy_route(view, i, pose, cache):
    """Cells covered by greedy descent on view.dist from pose, plus the final pose."""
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


def plan_full(tb, n, poses, order, Ks, LONG, cap, counter, maxr, rng, rand_after=None, fixer=None):
    if rand_after is None:
        rand_after = maxr
    best, cur, seen = None, list(order), {tuple(order)}
    for r in range(maxr):
        if counter[0] <= 0:
            break
        planned, failed = plan_seq(tb, n, poses, cur, {}, Ks[r % len(Ks)], LONG, cap, counter)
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


def generate(order, step, view):
    n, t, agents, tb = view.n_agents, step.time, view.agents, view.toolbox
    CAP, LONG, KS, W = 12000, 40, [3, 8, 1, 5], 3

    sig = (n, view.width, view.height, tuple(tuple(a["start"]) for a in agents))
    st = STATE
    if st.get("sig") != sig or t < st.get("last", -1):
        st.clear()
        st.update(sig=sig, plans={}, since={}, visits={}, retry={}, afails={},
                  gfails=0, next_full=-1, last=-1, init=False, rcache={},
                  gcells=None, prio=list(range(n)))
    plans, since, visits = st["plans"], st["since"], st["visits"]
    retry, afails, rcache = st["retry"], st["afails"], st["rcache"]
    new_time = t != st["last"]
    st["last"] = t

    poses = [tuple(step.pose(i)) for i in range(n)]
    if new_time:
        for i in range(n):
            if not step.state(i)["at_goal"]:
                visits[(i, poses[i])] = visits.get((i, poses[i]), 0) + 1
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
        dists = [step.state(i)["dist"] for i in range(n)]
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

    def install(planned):
        plans.clear()
        for i, p in planned.items():
            plans[i] = (t, p)
            since.pop(i, None)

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
        needs.append(i)
        since.setdefault(i, t)

    if new_time and (not st["init"] or needs):
        rng = random.Random(t * 7919 + n * 31 + 17 + st["gfails"] * 101)
        try:
            if not st["init"]:
                st["init"] = True
                try:
                    st["prio"] = compute_order()
                except Exception:
                    st["prio"] = sorted(range(n), key=lambda i: (-agents[i]["start_dist"], i))
                planned, failed, st["prio"] = plan_full(tb, n, poses, st["prio"], KS, LONG,
                                                        CAP, [10 * n + 30], 15, rng,
                                                        rand_after=8, fixer=fixer)
                install(planned)
                if failed:
                    st["gfails"] = 1
                    st["next_full"] = t + 2
            else:
                fixed = {}
                for i in ontrack:
                    T0, path = plans[i]
                    fixed[i] = path[min(t - T0, len(path) - 1):]
                pr = {a: r for r, a in enumerate(st["prio"])}
                cand = sorted((i for i in needs if retry.get(i, 0) <= t),
                              key=lambda i: (pr.get(i, n), since[i], i))
                planned, failed = fixed, list(needs)
                if cand:
                    planned, fc = plan_seq(tb, n, poses, cand, fixed, 3, LONG, CAP, [n + 4])
                    cset = set(cand)
                    failed = fc + [i for i in needs if i not in cset]
                    for i in cand:
                        if i in planned:
                            afails[i] = 0
                            retry.pop(i, None)
                        else:
                            afails[i] = afails.get(i, 0) + 1
                            retry[i] = t + min(2 ** afails[i], 8)
                if failed and t >= st["next_full"]:
                    try:
                        seq0 = compute_order()
                    except Exception:
                        fs = sorted(failed, key=lambda i: (since.get(i, t), i))
                        seq0 = fs + [i for i in st["prio"] if i not in set(fs)]
                    esc = min(max(st["gfails"] - 1, 0), 4)
                    if st["gfails"] % 2 == 1:
                        try:
                            seq0 = fixer(seq0, failed)
                        except Exception:
                            pass
                    elif esc >= 2:
                        fs = sorted(failed, key=lambda i: (since.get(i, t), i))
                        fset = set(fs)
                        seq0 = fs + [i for i in seq0 if i not in fset]
                    fp, ff, fo = plan_full(tb, n, poses, seq0, KS, LONG, CAP * (1 + esc),
                                           [(6 + 2 * esc) * n + 20], 6 + 3 * esc, rng,
                                           rand_after=(4 if esc >= 1 else None), fixer=fixer)
                    if len(ff) < len(failed):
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

    stuck = any(i not in plans and t - since.get(i, t) >= 20
                and not step.state(i)["at_goal"] for i in range(n))

    want, parked = {}, set()
    fcell = {}
    for i, (T0, path) in plans.items():
        k = t - T0
        L = len(path)
        if k < 0 or path[min(k, L - 1)] != poses[i]:
            continue
        want[i] = path[min(k + 1, L - 1)]
        if stuck and k >= L - 1 and step.state(i)["at_goal"]:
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

    def ranked(i, opts):
        idx = step.rank(i, opts)
        pos = {k: r for r, k in enumerate(idx)}
        w = want.get(i)

        def key(k):
            o = opts[k]
            p = tuple(o["pose"])
            first = 0 if (w is not None and p == w) else 1
            nx, fu = conflicts(i, p)
            d = o["dist"]
            if d > 0:
                d += 0.25 * min(visits.get((i, p), 0), 6)
            return (first, nx, min(fu, 1), d, fu, pos[k])

        return sorted(idx, key=key)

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

    def push_all(ags, depth):
        for j in ags:
            if step.assigned(j) is None and not push(j, depth + 1):
                return False
        return True

    for i in step.constrained():
        if not push_all(step.blockers_of(i), 0):
            return

    seq = ([i for i in order if i in want and i not in parked]
           + [i for i in order if i not in want]
           + [i for i in order if i in parked])
    for i in seq:
        if step.assigned(i) is None and not push(i, 0):
            ok, blockers = step.check(i, step.pose(i))
            if ok and not blockers:
                step.assign(i, step.pose(i))
