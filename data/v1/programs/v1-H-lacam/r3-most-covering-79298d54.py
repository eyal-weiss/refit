# v1-H-lacam-r3: program 79298d54cad8390d (most-covering on validation: 15 of 45 sets).
# Slot lacam.generator of family lacam; recipe v1. Exported by scripts/export_v1_data.py.
import bisect

PLAN = {"plans": [], "replans": 0, "done": set(), "prio": {}, "calls": [0]}

CALL_LIMIT = 4000
MAX_REPLANS = 25
MAX_PLANS = 6
HOLD_K = 2
LATE_MAX = 3


def plan_round(view, poses, order, cap, parked):
    tb = view.toolbox
    n = len(poses)
    paths = [None] * n
    for i in parked:
        paths[i] = [poses[i]]
    failed = []
    for i in order:
        if i in parked:
            continue
        if PLAN["calls"][0] >= CALL_LIMIT:
            failed.append(i)
            continue
        table = tb.new_table()
        for j in range(n):
            if j == i:
                continue
            if paths[j] is not None:
                table.add_path(j, paths[j])
            else:
                table.hold(j, poses[j], HOLD_K)
        PLAN["calls"][0] += 1
        p = table.path(i, poses[i], cap)
        if p:
            paths[i] = [tuple(q) for q in p]
        else:
            failed.append(i)
    return paths, failed


def build_plan(view, poses, cap, rounds, repairs):
    n = len(poses)
    prio = PLAN["prio"]

    def key(i):
        d = min(view.dist(i, poses[i]), view.INF)
        return (-prio.get(i, 0), -view.agents[i]["area"], -d, i)

    order = sorted(range(n), key=key)
    best = None
    best_failed = None
    for _ in range(rounds):
        paths, failed = plan_round(view, poses, order, cap, set())
        if best is None or len(failed) < len(best_failed):
            best, best_failed = paths, failed
        if not failed:
            break
        if PLAN["calls"][0] >= CALL_LIMIT:
            break
        fs = set(failed)
        for i in failed:
            prio[i] = prio.get(i, 0) + 1
        order = failed + [i for i in order if i not in fs]
    if not best_failed:
        return best, set()
    parked = set(best_failed)
    paths = best
    ok = False
    for _ in range(repairs):
        if PLAN["calls"][0] >= CALL_LIMIT:
            break
        paths, failed = plan_round(view, poses, order, cap, parked)
        if not failed:
            ok = True
            break
        parked |= set(failed)
    if not ok:
        # fallback: everything that failed waits in place (may be inconsistent; host validates)
        paths = [paths[i] if paths[i] is not None else [poses[i]] for i in range(n)]
    for i in range(n):
        if paths[i] is None:
            paths[i] = [poses[i]]
    return paths, parked


def make_plan(paths, parked, base):
    index = []
    for p in paths:
        d = {}
        for k, q in enumerate(p):
            d.setdefault(q, []).append(k)
        index.append(d)
    return {"paths": paths, "index": index, "parked": parked, "base": base}


def generate(order, step, view):
    n = step.n_agents
    T = step.time
    poses = [tuple(step.pose(i)) for i in range(n)]
    at_goal = [step.state(i)["at_goal"] for i in range(n)]
    plans = PLAN["plans"]

    def add_plan(paths, parked):
        plans.append(make_plan(paths, parked, T))
        while len(plans) > MAX_PLANS:
            del plans[0]

    if not plans:
        paths, parked = build_plan(view, poses, 20000, 4, 3)
        add_plan(paths, parked)
        PLAN["done"].add((T, tuple(poses)))

    def evaluate(plan):
        rel = T - plan["base"]
        ks = [None] * n
        off = 0
        for i in range(n):
            idxs = plan["index"][i].get(poses[i])
            if not idxs:
                if not at_goal[i]:
                    off += 1
                continue
            pos = bisect.bisect_right(idxs, rel)
            if pos > 0:
                ks[i] = idxs[pos - 1]
            else:
                ks[i] = idxs[0]
        valid = [k for k in ks if k is not None]
        r0 = min(valid) if valid else rel
        reff = max(rel, r0)
        des = [None] * n
        late = 0
        active = False
        for i in range(n):
            k = ks[i]
            if k is None:
                continue
            p = plan["paths"][i]
            if k < len(p) - 1:
                active = True
            if k > reff:
                des[i] = p[k]
            elif k + 1 < len(p):
                des[i] = p[k + 1]
            else:
                des[i] = p[-1]
            if reff - k > late and k < len(p) - 1:
                late = reff - k
        return des, off, late, active

    best = None
    for idx in range(len(plans) - 1, -1, -1):
        ev = evaluate(plans[idx])
        score = (ev[1], ev[2])
        if best is None or score < best[0]:
            best = (score, ev)
    desired, off, late, active = best[1]

    need = off > 0 or late > LATE_MAX or (not active and not all(at_goal))
    if need and PLAN["replans"] < MAX_REPLANS and PLAN["calls"][0] < CALL_LIMIT:
        key = (T, tuple(poses))
        if key not in PLAN["done"]:
            PLAN["done"].add(key)
            PLAN["replans"] += 1
            for i in plans[-1]["parked"]:
                PLAN["prio"][i] = PLAN["prio"].get(i, 0) + 2
            paths, parked = build_plan(view, poses, 10000, 2, 2)
            add_plan(paths, parked)
            desired, off, late, active = evaluate(plans[-1])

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
    for i in seq:
        if step.assigned(i) is not None or desired[i] is None:
            continue
        ok, blockers = step.check(i, desired[i])
        if ok and not blockers:
            step.assign(i, desired[i])

    for i in seq:
        if step.assigned(i) is None and not push(i, 0):
            here = step.pose(i)
            ok, blockers = step.check(i, here)
            if not ok or blockers:
                return
            step.assign(i, here)
