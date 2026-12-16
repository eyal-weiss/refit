# v1-S3-lacam-r3: program bac2af9b20a71f9f (most-covering on validation: 25 of 50 sets).
# Slot lacam.generator of family lacam; recipe v1. Exported by scripts/export_v1_data.py.
import random

STATE = {}


def generate(order, step, view):
    tb = view.toolbox
    n = view.n_agents
    key = (n, view.width, view.height,
           tuple(tuple(view.agents[i]["start"]) for i in range(n)),
           tuple(tuple(view.agents[i]["goal"]) if view.agents[i]["goal"] is not None else None
                 for i in range(n)))
    S = STATE.get(key)
    if S is None:
        S = {"plans": [], "cfg": {}, "full": 0, "rep": 0,
             "tried": set(), "stuck": set(), "visits": {}, "desc": {}}
        STATE[key] = S
    MAXFULL = 25
    MAXREP = 80
    HOLD = 4
    T = step.time
    C = tuple(tuple(step.pose(i)) for i in range(n))
    INF = view.INF

    if len(S["cfg"]) > 400000:
        S["cfg"].clear()
    if len(S["visits"]) > 400000:
        S["visits"].clear()
    if len(S["desc"]) > 100000:
        S["desc"].clear()
    visits = S["visits"]
    v = visits.get(C, 0) + 1
    visits[C] = v

    def at(p, k):
        return p[k] if k < len(p) else p[-1]

    def dd(i, p):
        d = view.dist(i, p)
        return d if d < INF else 10 ** 6

    def descend(i, s):
        k = (i, s)
        r = S["desc"].get(k)
        if r is not None:
            return r
        path = [s]
        cur = s
        d = view.dist(i, cur)
        steps = 0
        while d < INF and d > 0 and steps < 3000:
            steps += 1
            best = None
            for q in view.neighbours(i, cur):
                q = tuple(q)
                if q == cur:
                    continue
                dq = view.dist(i, q)
                if dq < d and (best is None or dq < best[0] or (dq == best[0] and q < best[1])):
                    best = (dq, q)
            if best is None:
                break
            d, cur = best
            path.append(cur)
        S["desc"][k] = path
        return path

    def dep_order(starts, seed):
        rng = random.Random(seed) if seed else None
        routes = {i: descend(i, starts[i]) for i in range(n)}
        gidx = {}
        sidx = {}
        for i in range(n):
            for c in view.cells(i, routes[i][-1]):
                gidx.setdefault((c[0], c[1]), []).append(i)
            for c in view.cells(i, starts[i]):
                sidx.setdefault((c[0], c[1]), []).append(i)
        out = [dict() for _ in range(n)]
        indeg = [0] * n

        def add(u, w, wt):
            if out[u].get(w, 0) < wt:
                indeg[w] += wt - out[u].get(w, 0)
                out[u][w] = wt

        for a in range(n):
            r = routes[a]
            if len(r) <= 1:
                continue
            pc = set()
            for q in r[1:]:
                for c in view.cells(a, q):
                    pc.add((c[0], c[1]))
            for c in pc:
                for b in gidx.get(c, ()):
                    if b != a:
                        add(a, b, 2)
                for b in sidx.get(c, ()):
                    if b != a:
                        add(b, a, 1)
        noise = {}
        for i in range(n):
            f = (0.7 + 0.6 * rng.random()) if rng is not None else 1.0
            noise[i] = dd(i, starts[i]) * f + 0.5 * view.agents[i]["area"]
        remaining = set(range(n))
        res = []
        while remaining:
            pick = min(remaining, key=lambda x: (indeg[x], -noise[x], x))
            remaining.discard(pick)
            res.append(pick)
            for w, wt in out[pick].items():
                indeg[w] -= wt
        return res

    def plan_pp(starts, prio, cap, fixed):
        paths = {}
        failed = []
        try:
            for idx in range(len(prio)):
                i = prio[idx]
                table = tb.new_table()
                for j, p in fixed.items():
                    table.add_path(j, p)
                for j, p in paths.items():
                    table.add_path(j, p)
                for j in prio[idx + 1:]:
                    table.hold(j, starts[j], HOLD)
                for j in failed:
                    table.hold(j, starts[j], HOLD)
                p = table.path(i, starts[i], cap)
                if p is None or len(p) == 0:
                    failed.append(i)
                    continue
                paths[i] = [tuple(q) for q in p]
        except ValueError:
            return None, None
        return paths, failed

    def run_pp(starts, prio, cap, attempts):
        best = None
        bestkey = None
        cur = list(prio)
        for a in range(attempts):
            paths, failed = plan_pp(starts, cur, cap, {})
            if paths is None:
                break
            cost = sum(len(p) for p in paths.values())
            k = (len(failed), cost)
            if best is None or k < bestkey:
                best = paths
                bestkey = k
            if not failed:
                break
            fs = set(failed)
            cur = failed + [i for i in cur if i not in fs]
        if best is None:
            return None, None, None
        return best, bestkey[0], bestkey[1]

    def add_plan(paths):
        S["plans"].append({"paths": paths, "base": T})
        return len(S["plans"]) - 1

    def full_paths(cap, attempts, seed):
        prio = dep_order(C, seed)
        p, f, c = run_pp(C, prio, cap, attempts)
        return p, f

    def initial_paths():
        att = max(2, min(8, 600 // max(1, n)))
        best, bf, bc = run_pp(C, dep_order(C, 0), 20000, att)
        if best is not None and bf == 0:
            return best, bf
        sd = {i: dd(i, C[i]) for i in range(n)}
        o1 = sorted(range(n), key=lambda i: (-sd[i], i))
        o2 = sorted(range(n), key=lambda i: (-view.agents[i]["area"], -sd[i], i))
        o3 = list(range(n))
        random.Random(n * 7919 + view.width).shuffle(o3)
        per = max(2, min(4, 400 // max(1, n)))
        for o in (o1, o2, o3):
            p, f, c = run_pp(C, o, 20000, per)
            if p is None:
                continue
            if best is None or (f, c) < (bf, bc):
                best, bf, bc = p, f, c
            if bf == 0:
                break
        return best, bf

    def repair_paths(pid, k):
        old = S["plans"][pid]["paths"]
        keep = {}
        redo = []
        for i in range(n):
            p = old.get(i)
            if p is not None and at(p, k) == C[i]:
                keep[i] = list(p[k:]) if k < len(p) else [p[-1]]
            else:
                redo.append(i)
        if not redo:
            return None, None
        rs = set(redo)
        prio = [i for i in dep_order(C, 0) if i in rs]
        paths, failed = plan_pp(C, prio, 5000, keep)
        if paths is None:
            return None, None
        merged = dict(keep)
        merged.update(paths)
        return merged, len(failed)

    ent = S["cfg"].get(C)
    if ent is None:
        if not S["plans"]:
            paths, nf = initial_paths()
            if paths is not None:
                ent = (add_plan(paths), 0)
                S["tried"].add(C)
        else:
            pid = len(S["plans"]) - 1
            ent = (pid, max(0, T - S["plans"][pid]["base"]))
        if ent is not None:
            S["cfg"][C] = ent

    if ent is not None and C not in S["tried"]:
        pid, k = ent
        paths = S["plans"][pid]["paths"]
        off = False
        for i, p in paths.items():
            if at(p, k) != C[i]:
                off = True
                break
        if off:
            S["tried"].add(C)
            rp, rf = None, None
            if S["rep"] < MAXREP:
                S["rep"] += 1
                rp, rf = repair_paths(pid, k)
            chosen = None
            if rp is not None and rf == 0:
                chosen = rp
            else:
                fp, ff = None, None
                if S["full"] < MAXFULL:
                    S["full"] += 1
                    fp, ff = full_paths(5000, 2, 0)
                if fp is not None and (rp is None or ff <= rf):
                    chosen = fp
                elif rp is not None:
                    chosen = rp
            if chosen is not None:
                ent = (add_plan(chosen), 0)
                S["cfg"][C] = ent

    def unfinished_any():
        for i in range(n):
            if not step.state(i)["at_goal"]:
                return True
        return False

    if v in (30, 300, 3000, 30000) and S["full"] < MAXFULL and unfinished_any():
        S["full"] += 1
        fp, ff = full_paths(5000, 2, v * 31 + T + 1)
        if fp is not None:
            ent = (add_plan(fp), 0)
            S["cfg"][C] = ent

    def run(ent):
        target = {}
        paths = {}
        k0 = 0
        if ent is not None:
            pid, k0 = ent
            paths = S["plans"][pid]["paths"]
            for i, p in paths.items():
                if at(p, k0) == C[i]:
                    target[i] = at(p, k0 + 1)

        occ_cache = {}

        def occ(dt):
            d = occ_cache.get(dt)
            if d is None:
                d = {}
                for j in target:
                    p = paths[j]
                    for c in view.cells(j, at(p, k0 + dt)):
                        d[(c[0], c[1])] = j
                occ_cache[dt] = d
            return d

        def penalty(i, pose):
            pen = 0
            cells = view.cells(i, pose)
            for dt, w in ((2, 2), (3, 1)):
                d = occ(dt)
                for c in cells:
                    j = d.get((c[0], c[1]))
                    if j is not None and j != i:
                        pen += w
                        break
            return pen

        def ranked(i):
            opts = step.options(i)
            idx = list(step.rank(i, opts))
            want = target.get(i)
            first = []
            if want is not None:
                first = [q for q in idx if tuple(opts[q]["pose"]) == want]
                idx = [q for q in idx if tuple(opts[q]["pose"]) != want]
            if target and len(idx) > 1:
                sc = {}
                for pos, q in enumerate(idx):
                    sc[q] = pos + 3 * penalty(i, tuple(opts[q]["pose"]))
                idx.sort(key=lambda q: sc[q])
            return opts, first + idx

        def push(i, depth):
            if depth > 0 and step.exhausted():
                return False
            opts, idx = ranked(i)
            here_dist = step.state(i)["dist"]
            want = target.get(i)
            for q in idx:
                o = opts[q]
                pose = tuple(o["pose"])
                if depth > 0 and o["wait"]:
                    continue
                ok, blockers = step.check(i, pose)
                if not ok:
                    if (depth == 0 and (o["dist"] < here_dist or pose == want)
                            and step.sweepers(i, pose)):
                        m = step.mark()
                        out = step.clear(i, pose)
                        if out is not None and push_all(out, 0):
                            return True
                        step.undo(m)
                    continue
                m = step.mark()
                step.assign(i, pose)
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
                return False

        for i in order:
            if step.assigned(i) is not None or i not in target:
                continue
            if step.exhausted():
                break
            want = target[i]
            ok, blockers = step.check(i, want)
            if not ok:
                continue
            m = step.mark()
            step.assign(i, want)
            if not push_all(blockers, 0):
                step.undo(m)

        for i in order:
            if step.assigned(i) is None and not push(i, 0):
                here = C[i]
                ok, blockers = step.check(i, here)
                if not ok or blockers:
                    return False
                step.assign(i, here)
        return True

    def child_cfg():
        out = []
        for i in range(n):
            a = step.assigned(i)
            out.append(tuple(a) if a is not None else C[i])
        return tuple(out)

    def record(ent, child):
        if ent is None or child in S["cfg"]:
            return
        S["cfg"][child] = (ent[0], ent[1] + 1)

    m0 = step.mark()
    if not run(ent):
        return
    child = child_cfg()
    if child != C:
        record(ent, child)
        return
    if S["full"] < MAXFULL and C not in S["stuck"] and unfinished_any():
        S["stuck"].add(C)
        S["full"] += 1
        fp, ff = full_paths(5000, 2, v * 17 + T + 7)
        if fp is not None:
            step.undo(m0)
            ent = (add_plan(fp), 0)
            S["cfg"][C] = ent
            if not run(ent):
                return
            child = child_cfg()
            record(ent, child)
            return
    record(ent, child)
