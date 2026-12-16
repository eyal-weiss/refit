# v1-S1-lacam-r3: program 0b93b28f9724cc21 (chosen on validation: 21 of 50 sets).
# Slot lacam.generator of family lacam; recipe v1. Exported by scripts/export_v1_data.py.
import random

PLANS = {}
VISITS = {}


def goal_match(g, pose):
    if g[0] != pose[0] or g[1] != pose[1]:
        return False
    return g[2] is None or g[2] == pose[2]


def index_paths(paths):
    index = {}
    for i, p in paths.items():
        d = {}
        for k, q in enumerate(p):
            d.setdefault(q, []).append(k)
        index[i] = d
    return index


def plan_once(view, starts, order, caps, budget):
    tb = view.toolbox
    table = tb.new_table()
    paths = {}
    failed = []
    calls = 0
    for i in order:
        if calls >= budget:
            failed.append(i)
            continue
        calls += 1
        try:
            p = table.path(i, starts[i], cap=caps.get(i, 5000))
        except ValueError:
            p = None
        if p is None or len(p) == 0:
            failed.append(i)
            continue
        p = [tuple(q) for q in p]
        try:
            table.add_path(i, p)
        except ValueError:
            failed.append(i)
            continue
        paths[i] = p
    return paths, failed, calls


def build_initial(view):
    n = view.n_agents
    ags = view.agents
    starts = [tuple(a["start"]) for a in ags]
    order = sorted(range(n), key=lambda i: (-ags[i]["area"], -ags[i]["start_dist"], i))
    rng = random.Random(n * 7919 + view.width * 31 + view.height)
    best = {}
    best_key = None
    budget = 6 * n + 10
    used = 0
    prev_failed = set()
    for attempt in range(6):
        caps = {}
        for i in order:
            caps[i] = 12000 if (i in prev_failed or attempt >= 2) else 5000
        paths, failed, c = plan_once(view, starts, order, caps, budget - used)
        used += c
        key = (len(paths), -sum(len(p) for p in paths.values()))
        if best_key is None or key > best_key:
            best, best_key = paths, key
        if not failed or used >= budget:
            break
        prev_failed = set(failed)
        rest = [i for i in order if i not in prev_failed]
        for k in range(len(rest) - 1):
            if rng.random() < 0.15:
                rest[k], rest[k + 1] = rest[k + 1], rest[k]
        order = failed + rest
    return {"paths": best, "index": index_paths(best), "T0": 0}


def replan(view, poses, goals, t0, prev_set):
    n = view.n_agents
    ags = view.agents
    prev_failed = set(i for i in range(n) if i not in prev_set["paths"])
    moving = []
    parked = []
    dists = {}
    for i in range(n):
        if goal_match(goals[i], poses[i]):
            parked.append(i)
        else:
            dists[i] = view.dist(i, poses[i])
            moving.append(i)
    moving.sort(key=lambda i: (0 if i in prev_failed else 1, -ags[i]["area"], -dists[i], i))
    order = moving + parked
    caps = {i: 4000 for i in order}
    budget = n + 10
    paths, failed, c = plan_once(view, poses, order, caps, budget)
    if failed and len(failed) * 3 < n:
        order2 = failed + [i for i in order if i not in set(failed)]
        caps2 = {i: (8000 if i in failed else 4000) for i in order2}
        paths2, failed2, _ = plan_once(view, poses, order2, caps2, n + 10)
        if len(paths2) > len(paths):
            paths = paths2
    return {"paths": paths, "index": index_paths(paths), "T0": t0}


def generate(order, step, view):
    n = view.n_agents
    if "sets" not in PLANS:
        PLANS["sets"] = []
        PLANS["replans"] = [0]
        PLANS["goals"] = [tuple(a["goal"]) for a in view.agents]
        try:
            PLANS["sets"].append(build_initial(view))
        except ValueError:
            PLANS["sets"].append({"paths": {}, "index": {}, "T0": 0})
    sets = PLANS["sets"]
    goals = PLANS["goals"]
    t = step.time
    poses = [tuple(step.pose(i)) for i in range(n)]
    SLACK = 4

    def off_count(ps):
        tt = t - ps["T0"]
        idx = ps["index"]
        off = 0
        for i in range(n):
            pose = poses[i]
            d = idx.get(i)
            ok = False
            if d is not None:
                ks = d.get(pose)
                if ks:
                    for k in ks:
                        if abs(k - tt) <= SLACK:
                            ok = True
                            break
            if not ok and not goal_match(goals[i], pose):
                off += 1
        return off

    thresh = max(4, n // 6)
    cur = sets[-1]
    best_off = off_count(cur)
    if best_off > thresh and len(sets) > 1:
        for ps in sets[-2:-5:-1]:
            if t < ps["T0"]:
                continue
            o = off_count(ps)
            if o < best_off:
                best_off, cur = o, ps
    if best_off > thresh and PLANS["replans"][0] < 14:
        far = True
        for ps in sets:
            if abs(ps["T0"] - t) < 10:
                far = False
                break
        if far:
            PLANS["replans"][0] += 1
            try:
                ns = replan(view, poses, goals, t, cur)
                sets.append(ns)
                if off_count(ns) < best_off:
                    cur = ns
            except ValueError:
                pass

    paths = cur["paths"]
    index = cur["index"]
    tt = t - cur["T0"]
    pref_cache = {}

    for i in order:
        key = (i, poses[i])
        VISITS[key] = VISITS.get(key, 0) + 1

    def preferred(i):
        if i in pref_cache:
            return pref_cache[i]
        res = None
        p = paths.get(i)
        if p is not None:
            idxs = index[i].get(poses[i])
            if idxs:
                best = idxs[0]
                bd = abs(best - tt)
                for k in idxs:
                    dd = abs(k - tt)
                    if dd < bd or (dd == bd and k > best):
                        best, bd = k, dd
                res = p[best + 1] if best + 1 < len(p) else p[-1]
        pref_cache[i] = res
        return res

    def candidates(i, opts):
        ranked = list(step.rank(i, opts))
        pr = preferred(i)
        if pr is None:
            pos_of = {k: r for r, k in enumerate(ranked)}

            def keyf(k):
                o = opts[k]
                v = VISITS.get((i, tuple(o["pose"])), 0)
                return (o["dist"], v // 4, pos_of[k])

            ranked.sort(key=keyf)
            return ranked
        for pos, k in enumerate(ranked):
            if tuple(opts[k]["pose"]) == pr:
                if pos > 0:
                    ranked.pop(pos)
                    ranked.insert(0, k)
                break
        return ranked

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        here_dist = step.state(i)["dist"]
        for k in candidates(i, opts):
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

    on_plan = [i for i in order if preferred(i) is not None]
    off_plan = [i for i in order if preferred(i) is None]
    for i in on_plan + off_plan:
        if step.assigned(i) is not None:
            continue
        if push(i, 0):
            continue
        here = step.pose(i)
        ok, blockers = step.check(i, here)
        if ok and not blockers:
            step.assign(i, here)
        elif not ok:
            return
