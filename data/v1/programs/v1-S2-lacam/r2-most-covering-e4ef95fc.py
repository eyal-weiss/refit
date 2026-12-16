# v1-S2-lacam-r2: program e4ef95fcf7866cc6 (most-covering on validation: 11 of 50 sets).
# Slot lacam.generator of family lacam; recipe v1. Exported by scripts/export_v1_data.py.
PP_STATE = {"plans": {}, "tails": {}, "paths": 0, "replans": 0}


def generate(order, step, view):
    n = step.n_agents
    PATH_LIMIT = 10000
    REPLAN_LIMIT = 600
    CAP = 3000
    H = 10
    plans = PP_STATE["plans"]
    tails = PP_STATE["tails"]

    cfg = tuple(tuple(step.pose(i)) for i in range(n))

    def dkey(i):
        return min(view.dist(i, cfg[i]), view.INF)

    def plan_round(pp_order, F, hold_f, fixed=None):
        tb = view.toolbox
        paths = {}
        failed = []
        for i in pp_order:
            if i in F or (fixed is not None and i in fixed):
                continue
            if PP_STATE["paths"] >= PATH_LIMIT:
                failed.append(i)
                continue
            t = tb.new_table()
            if fixed is not None:
                for j, p in fixed.items():
                    t.add_path(j, p)
            for j, p in paths.items():
                t.add_path(j, p)
            for j in range(n):
                if j != i and j not in paths and (fixed is None or j not in fixed):
                    t.hold(j, cfg[j], hold_f if j in F else 2)
            PP_STATE["paths"] += 1
            p = t.path(i, cfg[i], CAP)
            if p:
                paths[i] = [tuple(q) for q in p]
            else:
                failed.append(i)
        return paths, failed

    def store(paths, last, F=None):
        if not paths or last < 1:
            return

        def conf_at(t):
            return tuple(paths[i][min(t, len(paths[i]) - 1)] if i in paths else cfg[i]
                         for i in range(n))

        prev = conf_at(0)
        reached = True
        for t in range(1, last + 1):
            cur = conf_at(t)
            if cur == prev:
                reached = False
                break
            plans[prev] = cur
            prev = cur
        if F and reached:
            tl = {}
            for i, p in paths.items():
                tl[i] = p[min(last, len(p) - 1):]
            tails[prev] = (tl, sorted(F))

    def warm():
        ent = tails.get(cfg)
        if ent is None:
            return False
        tl, F = ent
        for i, p in tl.items():
            if tuple(p[0]) != cfg[i]:
                return False
        if PP_STATE["paths"] + len(F) > PATH_LIMIT:
            return False
        forder = sorted(F, key=lambda i: (-dkey(i), -view.agents[i]["area"], i))
        paths, failed = plan_round(forder, set(), 2, fixed=tl)
        if failed:
            return False
        merged = dict(tl)
        merged.update(paths)
        L = max(len(p) for p in merged.values())
        store(merged, L - 1)
        return cfg in plans

    def plan_from():
        if warm():
            return
        pp_order = sorted(range(n), key=lambda i: (-dkey(i), -view.agents[i]["area"], i))
        cur_order = pp_order
        first_paths = None
        for r in range(3):
            paths, failed = plan_round(cur_order, set(), 2)
            if first_paths is None:
                first_paths = paths
            if not failed:
                if paths:
                    store(paths, max(len(p) for p in paths.values()) - 1)
                return
            if PP_STATE["paths"] >= PATH_LIMIT:
                store(paths, 1)
                return
            fs = set(failed)
            last_paths, last_failed = paths, failed
            cur_order = failed + [i for i in cur_order if i not in fs]
        # windowed repair: hold persistent failures in place for H steps
        F = set(last_failed)
        rest = [i for i in cur_order if i not in F]
        good = None
        for r in range(3):
            if PP_STATE["paths"] >= PATH_LIMIT or len(F) * 2 > n:
                break
            pw, nf = plan_round(rest, F, H)
            if not nf:
                good = pw
                break
            F |= set(nf)
            nfs = set(nf)
            rest = [i for i in rest if i not in nfs]
        if good:
            L = max(len(p) for p in good.values())
            store(good, min(L - 1, H - 1), F)
        else:
            store(last_paths, 1)

    nxt = plans.get(cfg)
    if (nxt is None and not step.constrained()
            and PP_STATE["paths"] < PATH_LIMIT and PP_STATE["replans"] < REPLAN_LIMIT):
        PP_STATE["replans"] += 1
        plan_from()
        nxt = plans.get(cfg)

    def follow(i):
        if step.assigned(i) is not None:
            return True
        if nxt is None:
            return False
        tgt = nxt[i]
        ok, bl = step.check(i, tgt)
        if not ok:
            return False
        m = step.mark()
        step.assign(i, tgt)
        for b in bl:
            if step.assigned(b) is None and not follow(b):
                step.undo(m)
                return False
        return True

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        here_dist = step.state(i)["dist"]
        for k in step.rank(i, opts):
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

    # pass 1: follow the cached cooperative plan where it is consistent
    if nxt is not None:
        for i in order:
            if step.assigned(i) is None:
                follow(i)

    # pass 2: make room for LaCAM's constrained agents
    for i in step.constrained():
        if not push_all(step.blockers_of(i), 0):
            return

    # pass 3: PIBT fallback for everyone else
    for i in order:
        if step.assigned(i) is None and not push(i, 0):
            here = step.pose(i)
            ok, blockers = step.check(i, here)
            if not ok or blockers:
                return
            step.assign(i, here)
