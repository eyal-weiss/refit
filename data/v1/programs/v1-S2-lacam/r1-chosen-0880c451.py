# v1-S2-lacam-r1: program 0880c45114794c5b (chosen on validation: 20 of 50 sets).
# Slot lacam.generator of family lacam; recipe v1. Exported by scripts/export_v1_data.py.
CACHE = {}
RESUME = {}
STATS = {"plans": 0, "work": 0, "failed": set()}
FAILS = {}
MAX_WORK = 40000000
MAX_CACHE = 300000
CAP = 4000
CAP2 = 2000
CAP3 = 1200
MAX_TRIES = 3
EARLY_PLANS = 25
STORE_HORIZON = 300
WINDOW = 6
HOLD = 12
PROTECT = 2
MAX_REPAIR = 8
BIG = 10 ** 9


def generate(order, step, view):
    n = step.n_agents
    key = tuple(step.pose(i) for i in range(n))
    INF = view.INF
    pos = {a: k for k, a in enumerate(order)}

    def probe_ok():
        v = STATS.get("probe")
        if v is not None:
            return v
        v = False
        cand = None
        for i in range(n):
            p = step.pose(i)
            d = view.dist(i, p)
            if d >= INF:
                continue
            if view.agents[i]["area"] > 1 or d == 0:
                cand = i
                break
        if cand is not None:
            p = step.pose(cand)
            try:
                t = view.toolbox.new_table()
                t.hold(cand, p, PROTECT)
                path = t.path(cand, p, cap=CAP)
                v = bool(path)
            except ValueError:
                v = False
        STATS["probe"] = v
        return v

    def first_conflict(table, i, p, limit):
        cells = view.cells(i, p)
        for t in range(1, limit):
            for c in cells:
                o = table.occupant(t, c[0], c[1])
                if o is not None and o != i:
                    return t
        return limit

    def attempt(pri, cap, max_fail, protect, base):
        table = view.toolbox.new_table()
        paths = {}
        if base:
            for j, path in base.items():
                table.add_path(j, path)
                paths[j] = path
        if protect:
            for j in pri:
                try:
                    table.hold(j, step.pose(j), PROTECT)
                except ValueError:
                    pass
        failed = []
        work = 0
        for i in pri:
            p = step.pose(i)
            path = None
            if view.dist(i, p) < INF:
                path = table.path(i, p, cap=cap)
                if path:
                    work += 40 * len(path) + 200
                else:
                    work += cap
            if path:
                table.add_path(i, path)
                paths[i] = path
            else:
                failed.append(i)
                if len(failed) > max_fail:
                    return None, failed, 0, work
                tf = first_conflict(table, i, p, HOLD)
                if tf >= 1:
                    try:
                        table.hold(i, p, tf)
                    except ValueError:
                        pass
        tc = BIG
        for f in failed:
            t = first_conflict(table, f, step.pose(f), WINDOW + 2)
            if t < WINDOW + 2 and t < tc:
                tc = t
        return paths, failed, tc, work

    def store(paths, failed, tc, depth):
        if not paths:
            return None
        complete = not failed
        T = max(len(p) for p in paths.values())
        if complete:
            L = max(1, min(T - 1, STORE_HORIZON))
        else:
            L = max(1, min(WINDOW, tc - 1))
        first = None
        for k in range(L):
            cfg = list(key)
            nxt = {}
            for i, p in paths.items():
                cfg[i] = p[min(k, len(p) - 1)]
                nxt[i] = p[min(k + 1, len(p) - 1)]
            if k + 1 < tc:
                for f in failed:
                    nxt[f] = key[f]
            cfg = tuple(cfg)
            if k == 0:
                first = nxt
                CACHE[cfg] = nxt
            elif len(CACHE) < MAX_CACHE and (complete or cfg not in CACHE):
                CACHE[cfg] = nxt
        if (not complete or T - 1 > L) and len(RESUME) < MAX_CACHE:
            cfg = list(key)
            base = {}
            for i, p in paths.items():
                s = p[min(L, len(p) - 1):]
                base[i] = s
                cfg[i] = s[0]
            if L < tc:
                for f in failed:
                    cfg[f] = key[f]
                cfg = tuple(cfg)
                RESUME[cfg] = (base, list(failed), depth + 1)
        return first

    def make_plan():
        pri = sorted(range(n), key=lambda a: (-FAILS.get(a, 0),
                                              -view.agents[a]["area"],
                                              pos.get(a, n + a)))
        use_protect = probe_ok()
        early = STATS["plans"] < EARLY_PLANS
        tries = MAX_TRIES if early else 2
        best = None
        seen = set()
        last_failed = []
        for tr in range(tries):
            if tr > 0 and STATS["work"] >= MAX_WORK:
                break
            protect = use_protect and tr != 2
            tp = (tuple(pri), protect)
            if tp in seen:
                continue
            seen.add(tp)
            lim = n if best is None else len(best[1])
            if tr == 0:
                cap = CAP if early else CAP2
            else:
                cap = CAP2 if early else CAP3
            paths, failed, tc, work = attempt(pri, cap, lim, protect, None)
            STATS["plans"] += 1
            STATS["work"] += work
            if paths is not None:
                if (best is None or len(failed) < len(best[1])
                        or (len(failed) == len(best[1]) and tc > best[2])):
                    best = (paths, failed, tc)
            last_failed = failed
            if best is not None and not best[1]:
                break
            if not failed:
                break
            fs = set(failed)
            pri = list(failed) + [a for a in pri if a not in fs]
        if best is None:
            return None
        paths, failed, tc = best
        for f in failed:
            FAILS[f] = FAILS.get(f, 0) + 1
        for f in last_failed:
            if f not in failed:
                FAILS[f] = FAILS.get(f, 0) + 1
        return store(paths, failed, tc, 0)

    def repair(entry):
        base, failed, depth = entry
        if depth > MAX_REPAIR:
            return None
        if not failed:
            return store(dict(base), [], BIG, depth)
        use_protect = probe_ok()
        pri = sorted(failed, key=lambda a: (-FAILS.get(a, 0),
                                            -view.agents[a]["area"],
                                            pos.get(a, n + a)))
        best = None
        for tr in range(2):
            b = dict(base)
            paths, f2, tc, work = attempt(pri, CAP2, len(pri), use_protect and tr == 0, b)
            STATS["work"] += work
            if paths is not None:
                if (best is None or len(f2) < len(best[1])
                        or (len(f2) == len(best[1]) and tc > best[2])):
                    best = (paths, f2, tc)
            if not f2 or len(pri) < 2:
                break
            fs = set(f2)
            pri = list(f2) + [a for a in pri if a not in fs]
        if best is None:
            return None
        paths, f2, tc = best
        if f2 and depth >= MAX_REPAIR // 2 and len(f2) >= len(failed):
            return None
        for f in f2:
            FAILS[f] = FAILS.get(f, 0) + 1
        return store(paths, f2, tc, depth)

    sugg = CACHE.get(key)
    if sugg is None and key not in STATS["failed"]:
        entry = RESUME.get(key)
        if entry is not None and STATS["work"] < 2 * MAX_WORK:
            try:
                sugg = repair(entry)
            except ValueError:
                sugg = None
        if sugg is None and STATS["work"] < MAX_WORK:
            try:
                sugg = make_plan()
            except ValueError:
                sugg = None
        if sugg is None:
            STATS["failed"].add(key)
    if sugg is None:
        sugg = {}

    def ranked(i, opts):
        idx = list(step.rank(i, opts))
        want = sugg.get(i)
        if want is not None:
            want = tuple(want)
            for p, k in enumerate(idx):
                if tuple(opts[k]["pose"]) == want:
                    if p > 0:
                        idx.pop(p)
                        idx.insert(0, k)
                    break
        return idx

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

    def follow_plan():
        # apply the planned joint step directly (plans are conflict-free)
        pending = [i for i in order if i in sugg and step.assigned(i) is None]
        if not pending:
            return False
        m = step.mark()
        done = []
        try:
            for _ in range(4):
                nxt = []
                for i in pending:
                    want = tuple(sugg[i])
                    ok, _bl = step.check(i, want)
                    if ok:
                        step.assign(i, want)
                        done.append(i)
                    else:
                        nxt.append(i)
                if not nxt or len(nxt) == len(pending):
                    pending = nxt
                    break
                pending = nxt
            if pending:
                step.undo(m)
                return False
            for i in done:
                bl = step.blockers_of(i)
                if bl and not push_all(bl, 0):
                    step.undo(m)
                    return False
        except ValueError:
            step.undo(m)
            return False
        return True

    for i in step.constrained():
        if not push_all(step.blockers_of(i), 0):
            return
    if sugg:
        follow_plan()
    for i in order:
        if step.assigned(i) is None and not push(i, 0):
            here = step.pose(i)
            ok, blockers = step.check(i, here)
            if not ok or blockers:
                return
            step.assign(i, here)
