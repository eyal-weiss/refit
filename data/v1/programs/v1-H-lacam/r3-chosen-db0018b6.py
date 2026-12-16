# v1-H-lacam-r3: program db0018b61ce6fb9a (chosen on validation: 10 of 45 sets).
# Slot lacam.generator of family lacam; recipe v1. Exported by scripts/export_v1_data.py.
PLAN = {"paths": None, "base": 0, "replans": 0, "full": 0, "done": set(),
        "prio": {}, "parked": set(), "calls": 0}

HOLD = 4


def plan_key(view, poses):
    prio = PLAN["prio"]

    def key(i):
        d = min(view.dist(i, poses[i]), view.INF)
        return (-prio.get(i, 0), -view.agents[i]["area"], -d, i)
    return key


def plan_round(view, poses, order, cap, parked, budget):
    tb = view.toolbox
    n = len(poses)
    paths = [None] * n
    for i in parked:
        paths[i] = [poses[i]]
    todo = [i for i in order if i not in parked]
    failed = []
    rebuild = n <= 120
    table = None
    if not rebuild:
        table = tb.new_table()
        for i in parked:
            table.add_path(i, paths[i])
    for idx, i in enumerate(todo):
        if PLAN["calls"] >= budget:
            failed.append(i)
            continue
        if rebuild:
            table = tb.new_table()
            for j in range(n):
                if paths[j] is not None:
                    table.add_path(j, paths[j])
            for j in failed:
                table.add_path(j, [poses[j]])
            for j in todo[idx + 1:]:
                table.hold(j, poses[j], HOLD)
        PLAN["calls"] += 1
        p = table.path(i, poses[i], cap)
        if p:
            pp = [tuple(q) for q in p]
            paths[i] = pp
            if not rebuild:
                table.add_path(i, pp)
        else:
            failed.append(i)
            if not rebuild:
                table.add_path(i, [poses[i]])
    return paths, failed


def build_plan(view, poses, cap, rounds, repairs, budget):
    n = len(poses)
    prio = PLAN["prio"]
    order = sorted(range(n), key=plan_key(view, poses))
    best = None
    best_failed = None
    for _ in range(rounds):
        paths, failed = plan_round(view, poses, order, cap, set(), budget)
        if best is None or len(failed) < len(best_failed):
            best, best_failed = paths, failed
        if not failed or PLAN["calls"] >= budget:
            break
        fs = set(failed)
        for i in failed:
            prio[i] = prio.get(i, 0) + 1
        order = failed + [i for i in order if i not in fs]
    parked = set()
    paths = best
    if best_failed:
        parked = set(best_failed)
        for _ in range(repairs):
            if PLAN["calls"] >= budget:
                break
            paths, failed = plan_round(view, poses, order, cap, parked, budget)
            if not failed:
                break
            parked |= set(failed)
    for i in range(n):
        if paths[i] is None:
            paths[i] = [poses[i]]
            parked.add(i)
    return paths, parked


def patch_plan(view, poses, rel, off, cap, budget):
    old = PLAN["paths"]
    n = len(poses)
    offs = set(off)
    table = view.toolbox.new_table()
    newp = [None] * n
    for i in range(n):
        if i in offs:
            continue
        p = old[i]
        suf = p[rel:] if rel < len(p) else [p[-1]]
        if not suf:
            suf = [p[-1]]
        newp[i] = list(suf)
        table.add_path(i, newp[i])
    for i in sorted(off, key=plan_key(view, poses)):
        if PLAN["calls"] >= budget:
            return None
        PLAN["calls"] += 1
        p = table.path(i, poses[i], cap)
        if not p:
            return None
        pp = [tuple(q) for q in p]
        newp[i] = pp
        table.add_path(i, pp)
    return newp


def plan_at(paths, i, t):
    if paths is None or t < 0:
        return None
    p = paths[i]
    if p is None:
        return None
    if t >= len(p):
        return p[-1]
    return p[t]


def generate(order, step, view):
    n = step.n_agents
    T = step.time
    poses = [tuple(step.pose(i)) for i in range(n)]
    budget = 40 * n + 500

    if PLAN["paths"] is None:
        paths, parked = build_plan(view, poses, 20000, 3, 2, budget)
        PLAN["paths"] = paths
        PLAN["parked"] = parked
        PLAN["base"] = T
        PLAN["full"] += 1
        PLAN["done"].add((T, tuple(poses)))

    at_goal = [step.state(i)["at_goal"] for i in range(n)]

    def desired_moves():
        paths = PLAN["paths"]
        rel = T - PLAN["base"]
        des = [None] * n
        off = []
        hdone = True
        for i in range(n):
            cur = plan_at(paths, i, rel)
            if cur is not None and tuple(cur) == poses[i]:
                nxt = plan_at(paths, i, rel + 1)
                if nxt is not None:
                    des[i] = tuple(nxt)
                if rel + 1 < len(paths[i]):
                    hdone = False
            else:
                off.append(i)
        return des, off, hdone, rel

    desired, off, hdone, rel = desired_moves()
    need = bool(off) or (hdone and not all(at_goal))
    if need and PLAN["replans"] < 60 and PLAN["calls"] < budget:
        key = (T, tuple(poses))
        if key not in PLAN["done"]:
            PLAN["done"].add(key)
            PLAN["replans"] += 1
            newp = None
            if off and len(off) * 2 <= n:
                newp = patch_plan(view, poses, rel, off, 6000, budget)
                if newp is not None:
                    PLAN["paths"] = newp
                    PLAN["parked"] = PLAN["parked"] - set(off)
                    PLAN["base"] = T
            if newp is None and PLAN["full"] < 10:
                PLAN["full"] += 1
                for i in PLAN["parked"]:
                    PLAN["prio"][i] = PLAN["prio"].get(i, 0) + 2
                paths, parked = build_plan(view, poses, 6000, 2, 2, budget)
                PLAN["paths"] = paths
                PLAN["parked"] = parked
                PLAN["base"] = T
            desired, off, hdone, rel = desired_moves()

    def ranked(i, opts):
        ks = list(step.rank(i, opts))
        d = desired[i]
        if d is not None:
            for idx, k in enumerate(ks):
                if tuple(opts[k]["pose"]) == d:
                    if idx > 0:
                        ks.pop(idx)
                        ks.insert(0, k)
                    break
        return ks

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

    for i in step.constrained():
        if not push_all(step.blockers_of(i), 0):
            return

    seq = [i for i in order if desired[i] is not None] + [i for i in order if desired[i] is None]

    # fixed-point pass: take planned moves that are directly compatible (resolves follow chains)
    progress = True
    rounds = 0
    while progress and rounds < 8:
        progress = False
        rounds += 1
        for i in seq:
            if step.assigned(i) is not None or desired[i] is None:
                continue
            ok, blockers = step.check(i, desired[i])
            if ok and not blockers:
                step.assign(i, desired[i])
                progress = True

    for i in seq:
        if step.assigned(i) is None and not push(i, 0):
            here = step.pose(i)
            ok, blockers = step.check(i, here)
            if not ok or blockers:
                return
            step.assign(i, here)
