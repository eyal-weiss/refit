# v1+transfer-S3-pibt-r1: program d98940dcddb4b6e5 (chosen on validation: 25 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random
import itertools

STATE = {}


def cellset(view, i, pose):
    return frozenset((c[0], c[1]) for c in view.cells(i, tuple(pose)))


def greedy_route(view, i, pose, cache):
    key = (i, pose)
    if key not in cache:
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
            if i != j:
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


def evac_path(view, b, start, R, tab, H, ev):
    """Space-time BFS for b to a pose off the route cells R where it can park safely."""
    layers = [{start: None}]
    frontier = [start]
    for t in range(24):
        nxt = {}
        for p in frontier:
            for q in view.neighbours(b, p):
                q = tuple(q)
                if q in nxt:
                    continue
                if ev["ops"] <= 0:
                    return None
                ev["ops"] -= 1
                if tab.step_ok(b, p, q, t):
                    nxt[q] = p
        if not nxt:
            return None
        layers.append(nxt)
        cands = [q for q in nxt if R.isdisjoint(cellset(view, b, q))]
        cands.sort(key=lambda q: (view.dist(b, q), q))
        for q in cands[:4]:
            ok = True
            for tt in range(t + 1, max(H, t + 3)):
                ev["ops"] -= 1
                if not tab.step_ok(b, q, q, tt):
                    ok = False
                    break
            if ok:
                path, cur = [q], q
                for L in range(t + 1, 0, -1):
                    cur = layers[L][cur]
                    path.append(cur)
                path.reverse()
                return path
        frontier = list(nxt)
    return None


def try_evac(ctx, i, poses, planned, failed, todo, K, LONG, cap, ev):
    tb, n, view = ctx["tb"], ctx["n"], ctx["view"]

    def hl(j):
        return LONG if (j in failed or j not in todo) else K

    t1 = tb.new_table()
    for j, p in planned.items():
        t1.add_path(j, p)
    pr = t1.path(i, poses[i], cap)
    loose = False
    if not pr:
        pr = tb.new_table().path(i, poses[i], cap)
        loose = True
        if not pr:
            return None
    R = set()
    for q in pr:
        R.update(cellset(view, i, q))
    B = []
    for j in range(n):
        if j == i:
            continue
        if j in planned:
            if loose and not R.isdisjoint(cellset(view, j, planned[j][-1])):
                B.append(j)
        elif not R.isdisjoint(cellset(view, j, poses[j])):
            B.append(j)
    if not B or len(B) > 3:
        return None
    cnt = ev["count"]
    if any(cnt.get((j, i), 0) >= 3 for j in B):
        return None
    Bs = set(B)
    base = {j: p for j, p in planned.items() if j not in Bs}
    H = max([len(p) for p in base.values()] + [1]) + K + 3
    orders = [B] if len(B) == 1 else [B, B[::-1]]
    for seqB in orders:
        newp = {}
        for b in seqB:
            tab = tb.new_table()
            for j, p in base.items():
                tab.add_path(j, p)
            for j, p in newp.items():
                tab.add_path(j, p)
            for j in range(n):
                if j == b or j in base or j in newp:
                    continue
                if j == i:
                    tab.hold(j, poses[j], 2)
                elif j in Bs:
                    tab.hold(j, poses[j], H + 2)
                else:
                    tab.hold(j, poses[j], hl(j))
            ep = evac_path(view, b, poses[b], R, tab, H, ev)
            if ep is None:
                newp = None
                break
            newp[b] = ep
        if newp is None:
            continue
        tab = tb.new_table()
        for j, p in base.items():
            tab.add_path(j, p)
        for j, p in newp.items():
            tab.add_path(j, p)
        for j in range(n):
            if j != i and j not in base and j not in newp:
                tab.hold(j, poses[j], hl(j))
        p = tab.path(i, poses[i], cap)
        if p:
            newp[i] = [tuple(x) for x in p]
            for b in B:
                cnt[(b, i)] = cnt.get((b, i), 0) + 1
                ev["for"][b] = i
            return newp
    return None


def plan_seq(ctx, poses, order, fixed, K, LONG, cap, budget, ev=None):
    tb, n = ctx["tb"], ctx["n"]
    planned, failed, todo, evs = dict(fixed), [], set(order), set()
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
        if budget[0] > 0:
            budget[0] -= 1
            p = table.path(i, poses[i], cap)
        if p:
            planned[i] = [tuple(x) for x in p]
            continue
        res = None
        if ev is not None and ev["left"] > 0 and ev["ok"](i) and budget[0] > 0:
            ev["left"] -= 1
            budget[0] -= 2
            try:
                res = try_evac(ctx, i, poses, planned, failed, todo, K, LONG, cap, ev)
            except Exception:
                res = None
        if res:
            for j, q in res.items():
                planned[j] = q
                if j != i:
                    evs.add(j)
                    if j in failed:
                        failed.remove(j)
            evs.discard(i)
        else:
            failed.append(i)
    return planned, failed, evs


def better(best, planned, failed, seq):
    sc = (len(failed), sum(len(p) for p in planned.values()))
    if best is None or sc < best[0]:
        return (sc, planned, failed, list(seq))
    return best


def plan_enum(ctx, poses, base, Ks, LONG, cap, budget):
    rank = {a: r for r, a in enumerate(base)}
    perms = sorted(itertools.permutations(base),
                   key=lambda p: (sum(abs(r - rank[a]) for r, a in enumerate(p)), p))
    tries = [(p, K) for K in Ks for p in perms[:12]] + [(p, K) for p in perms[12:] for K in Ks]
    best = None
    for perm, K in tries:
        if budget[0] <= 0:
            break
        planned, failed, _ = plan_seq(ctx, poses, list(perm), {}, K, LONG, cap, budget)
        best = better(best, planned, failed, perm)
        if not failed:
            break
    return best[1:] if best else ({}, list(base), list(base))


def plan_full(ctx, poses, order, Ks, LONG, cap, budget, rounds, rng, rand_after, fixer):
    rand_after = rounds if rand_after is None else rand_after
    best, cur, seen = None, list(order), {tuple(order)}
    for r in range(rounds):
        if budget[0] <= 0:
            break
        planned, failed, _ = plan_seq(ctx, poses, cur, {}, Ks[r % len(Ks)], LONG, cap, budget)
        best = better(best, planned, failed, cur)
        if not failed:
            break
        fset = set(failed)
        rest = [a for a in cur if a not in fset]
        nxt = None
        if r + 1 >= rand_after:
            fl = list(failed)
            rng.shuffle(fl)
            for _ in range(max(1, len(rest) // 2)):
                if len(rest) >= 2:
                    a = rng.randrange(len(rest) - 1)
                    rest[a], rest[a + 1] = rest[a + 1], rest[a]
            nxt = fl + rest
        else:
            if r % 2 == 0:
                nxt = fixer(cur, failed)
            if nxt is None or tuple(nxt) in seen:
                nxt = failed + rest
        if tuple(nxt) in seen:
            nxt = list(cur)
            rng.shuffle(nxt)
        seen.add(tuple(nxt))
        cur = nxt
    return best[1:] if best else ({}, list(order), list(order))


def generate(order, step, view):
    n, t, agents, tb = view.n_agents, step.time, view.agents, view.toolbox
    CAP, LONG, KS, W, FOREVER = 12000, 40, [3, 8, 1, 5], 3, 300
    small = n <= 5
    ctx = {"tb": tb, "n": n, "view": view}

    st = STATE
    sig = (n, view.width, view.height, tuple(tuple(a["start"]) for a in agents))
    if st.get("sig") != sig or t < st.get("last", -1):
        st.clear()
        st.update(sig=sig, plans={}, since={}, visits={}, retry={}, afails={},
                  rcache={}, gfails=0, next_full=-1, last=-1, init=False, gcells=None,
                  prio=list(range(n)), evac=set(), evfor={}, evcount={})
    plans, since, visits = st["plans"], st["since"], st["visits"]
    retry, afails, rcache = st["retry"], st["afails"], st["rcache"]
    evac, evfor = st["evac"], st["evfor"]
    new_time = t != st["last"]
    st["last"] = t

    poses = [tuple(step.pose(i)) for i in range(n)]
    at_goal = [step.state(i)["at_goal"] for i in range(n)]
    if new_time:
        for i in range(n):
            if not at_goal[i]:
                visits[(i, poses[i])] = visits.get((i, poses[i]), 0) + 1
    if len(rcache) > 20000:
        rcache.clear()

    def gcells():
        if st["gcells"] is None:
            st["gcells"] = [frozenset((c[0], c[1]) for c in view.cells(
                i, greedy_route(view, i, tuple(agents[i]["start"]), rcache)[1]))
                for i in range(n)]
        return st["gcells"]

    def compute_order():
        return dep_order(view, poses, gcells(), rcache, [step.state(i)["dist"] for i in range(n)])

    def fixer(cur, failed):
        g, seq = gcells(), list(cur)
        for f in failed:
            if f not in seq:
                continue
            route = greedy_route(view, f, poses[f], rcache)[0]
            orig = seq.index(f)
            seq.remove(f)
            pos = next((x for x in range(orig) if not g[seq[x]].isdisjoint(route)), 0)
            seq.insert(pos, f)
        return seq

    def failed_first(failed, seq):
        fs = sorted(failed, key=lambda i: (since.get(i, t), i))
        fset = set(fs)
        return fs + [i for i in seq if i not in fset]

    def install(planned, evs):
        plans.clear()
        keep = {j for j in evs if j in planned}
        evac.clear()
        evac.update(keep)
        for i, p in planned.items():
            plans[i] = (t, p)
            since.pop(i, None)

    def make_ev(minwait, left):
        return {"left": left, "ops": 15000 if n <= 20 else 6000, "count": st["evcount"],
                "for": {}, "ok": lambda a: t - since.get(a, t) >= minwait}

    # ---------- drop plans agents have left / finished evacuations ----------
    needs, ev_done = [], set()
    for i in range(n):
        if i in plans:
            T0, path = plans[i]
            k, L = t - T0, len(path)
            if k >= 0 and path[min(k, L - 1)] == poses[i]:
                if not (i in evac and k >= L - 1 and not at_goal[i]):
                    since.pop(i, None)
                    continue
                ev_done.add(i)
            del plans[i]
            evac.discard(i)
        needs.append(i)
        since.setdefault(i, t)

    def initial_plan(rng):
        st["init"] = True
        try:
            st["prio"] = compute_order()
        except Exception:
            st["prio"] = sorted(range(n), key=lambda i: (-agents[i]["start_dist"], i))
        planned, failed, fo = plan_full(ctx, poses, st["prio"], KS, LONG, CAP,
                                        [10 * n + 30], 15, rng, 8, fixer)
        if failed and small:
            ep, ef, eo = plan_enum(ctx, poses, st["prio"], [3, FOREVER, 1, 8],
                                   LONG, CAP, [80 * n + 40])
            if len(ef) < len(failed):
                planned, failed, fo = ep, ef, eo
        evs = set()
        if failed:
            ev = make_ev(0, max(2, len(failed)))
            p2, f2, e2 = plan_seq(ctx, poses, fo, {}, 3, LONG, CAP, [4 * n + 10], ev)
            if len(f2) < len(failed):
                planned, failed, evs = p2, f2, e2
                evfor.update(ev["for"])
        st["prio"] = fo
        install(planned, evs)
        if failed:
            st["gfails"], st["next_full"] = 1, t + 2

    def replan(rng):
        old_evac = set(evac)
        fixed = {i: path[min(t - T0, len(path) - 1):] for i, (T0, path) in plans.items()}
        pr = {a: r for r, a in enumerate(st["prio"])}
        cand = sorted((i for i in needs if retry.get(i, 0) <= t),
                      key=lambda i: (pr.get(i, n), since[i], i))
        planned, failed, evs = fixed, list(needs), set()
        ev = make_ev(2, 2)
        if cand:
            planned, fc, evs = plan_seq(ctx, poses, cand, fixed, 3, LONG, CAP, [n + 6], ev)
            cset = set(cand)
            failed = [i for i in fc + [i for i in needs if i not in cset] if i not in planned]
            for i in cand:
                if i in planned:
                    afails[i] = 0
                    retry.pop(i, None)
                else:
                    afails[i] = afails.get(i, 0) + 1
                    retry[i] = t + min(2 ** afails[i], 8)
            evfor.update(ev["for"])
        evs = set(evs) | {j for j in old_evac if j in fixed}
        # evacuees whose beneficiary is not home yet keep their parking spot
        for j in list(failed):
            if j in ev_done and j in evfor and not at_goal[evfor[j]]:
                planned[j] = [poses[j]]
                evs.add(j)
                failed.remove(j)
        if failed and t >= st["next_full"]:
            try:
                seq0 = compute_order()
            except Exception:
                seq0 = failed_first(failed, st["prio"])
            esc = min(max(st["gfails"] - 1, 0), 4)
            if st["gfails"] % 2 == 1:
                seq0 = fixer(seq0, failed)
            elif esc >= 2:
                seq0 = failed_first(failed, seq0)
            if small:
                Ks = [3, FOREVER, 1] if esc % 2 == 0 else [1, FOREVER, 5]
                fp, ff, fo = plan_enum(ctx, poses, failed_first(failed, seq0), Ks,
                                       LONG, CAP, [25 * n + 20])
            else:
                fp, ff, fo = plan_full(ctx, poses, seq0, KS, LONG, CAP * (1 + esc),
                                       [(6 + 2 * esc) * n + 20], 6 + 3 * esc, rng,
                                       4 if esc >= 1 else None, fixer)
            if len(ff) < len(failed):
                planned, failed, st["prio"] = fp, ff, fo
                evs = set()
                for i in fp:
                    afails[i] = 0
                    retry.pop(i, None)
            if failed:
                st["gfails"] += 1
                st["next_full"] = t + min(2 ** st["gfails"], 8 if small else 10)
            else:
                st["gfails"] = 0
        install(planned, evs)

    if new_time and (needs or not st["init"]):
        rng = random.Random(t * 7919 + n * 31 + 17 + st["gfails"] * 101)
        try:
            if st["init"]:
                replan(rng)
            else:
                initial_plan(rng)
        except Exception:
            pass

    # ---------- PIBT that follows the plans ----------
    stuck = any(i not in plans and t - since.get(i, t) >= 20 and not at_goal[i]
                for i in range(n))
    want, parked, fcell = {}, set(), {}
    for i, (T0, path) in plans.items():
        k, L = t - T0, len(path)
        if k < 0 or path[min(k, L - 1)] != poses[i]:
            continue
        want[i] = path[min(k + 1, L - 1)]
        if stuck and k >= L - 1 and at_goal[i]:
            parked.add(i)
            continue
        for d in range(1, W + 1):
            for c in view.cells(i, path[min(k + d, L - 1)]):
                cc = (c[0], c[1])
                prev = fcell.get(cc)
                if prev is None or d < prev[0]:
                    fcell[cc] = (d, i)

    cell_cache = {}

    def conflicts(i, p):
        key = (i, p)
        if key not in cell_cache:
            nx, fu = 0, 0
            for c in view.cells(i, p):
                o = fcell.get((c[0], c[1]))
                if o is not None and o[1] != i:
                    if o[0] == 1:
                        nx = 1
                    else:
                        fu += 1
            cell_cache[key] = (nx, fu)
        return cell_cache[key]

    def ranked(i, opts):
        idx = step.rank(i, opts)
        pos = {k: r for r, k in enumerate(idx)}
        w = want.get(i)
        vw, vc = (0.25, 6) if i in want else (0.5, 12)

        def key(k):
            o = opts[k]
            p = tuple(o["pose"])
            nx, fu = conflicts(i, p)
            d = o["dist"]
            if d > 0:
                d += vw * min(visits.get((i, p), 0), vc)
            return (0 if p == w else 1, nx, min(fu, 1), d, fu, pos[k])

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
