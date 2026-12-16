# v1-S1-lacam-r3: program 0c30b5c37dae2999 (most-covering on validation: 26 of 50 sets).
# Slot lacam.generator of family lacam; recipe v1. Exported by scripts/export_v1_data.py.
import random

PLANS = {}
VISITS = {}
CALLS = {}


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


def match_index(ps, i, pose, tt, slack):
    d = ps["index"].get(i)
    if not d:
        return None
    ks = d.get(pose)
    if not ks:
        return None
    best = None
    bd = slack + 1
    for k in ks:
        dd = abs(k - tt)
        if dd < bd or (dd == bd and best is not None and k > best):
            best, bd = k, dd
    return best


def plan_once(view, starts, order, caps, budget):
    table = view.toolbox.new_table()
    paths = {}
    failed = []
    calls = 0
    for i in order:
        if calls >= budget:
            failed.append(i)
            continue
        calls += 1
        try:
            p = table.path(i, starts[i], cap=caps.get(i, 4000))
        except ValueError:
            p = None
        if not p:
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
    budget = 5 * n + 10
    used = 0
    prev_failed = set()
    for attempt in range(5):
        caps = {}
        for i in order:
            caps[i] = 10000 if (i in prev_failed or attempt >= 2) else 4000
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
    paths, failed, c = plan_once(view, poses, order, caps, n + 10)
    if failed and len(failed) * 3 < n:
        fs = set(failed)
        order2 = failed + [i for i in order if i not in fs]
        caps2 = {i: (8000 if i in fs else 4000) for i in order2}
        paths2, failed2, _ = plan_once(view, poses, order2, caps2, n + 10)
        if len(paths2) > len(paths):
            paths = paths2
    return {"paths": paths, "index": index_paths(paths), "T0": t0}


def repair(view, poses, goals, t, cur, slack, cap, offs):
    n = view.n_agents
    ags = view.agents
    table = view.toolbox.new_table()
    tt = t - cur["T0"]
    paths = {}
    offset = set(offs)
    off = []
    for i in range(n):
        p = None
        if i not in offset:
            k = match_index(cur, i, poses[i], tt, slack)
            if k is not None:
                p = cur["paths"][i][k:]
                if not p:
                    p = [poses[i]]
            elif goal_match(goals[i], poses[i]):
                p = [poses[i]]
        if p is None:
            off.append(i)
            continue
        try:
            table.add_path(i, p)
            paths[i] = p
        except ValueError:
            off.append(i)
    dists = {i: view.dist(i, poses[i]) for i in off}
    off.sort(key=lambda i: (-ags[i]["area"], -dists[i], i))
    for i in off[: len(offs) + 2]:
        try:
            p = table.path(i, poses[i], cap=cap)
        except ValueError:
            p = None
        if not p:
            continue
        p = [tuple(q) for q in p]
        try:
            table.add_path(i, p)
            paths[i] = p
        except ValueError:
            pass
    return {"paths": paths, "index": index_paths(paths), "T0": t}


def generate(order, step, view):
    n = view.n_agents
    SLACK = 4
    if "sets" not in PLANS:
        PLANS["sets"] = []
        PLANS["reps"] = []
        PLANS["replans"] = [0]
        PLANS["nrep"] = [0]
        PLANS["bucket"] = {}
        PLANS["tried"] = set()
        PLANS["goals"] = [tuple(a["goal"]) for a in view.agents]
        try:
            PLANS["sets"].append(build_initial(view))
        except ValueError:
            PLANS["sets"].append({"paths": {}, "index": {}, "T0": 0})
    sets = PLANS["sets"]
    reps = PLANS["reps"]
    goals = PLANS["goals"]

    t = step.time
    poses = tuple(tuple(step.pose(i)) for i in range(n))
    cons = tuple(step.constrained())
    ckey = hash((poses, cons))
    c = CALLS.get(ckey, 0)
    CALLS[ckey] = c + 1
    rng = random.Random((ckey * 1000003 + c * 7919) & 0xFFFFFFFF)
    MAXD = 10
    ALPHA = 0.35
    FAILCAP = 4
    WINDOW = 4 + 2 * c
    use_plan = c < 3

    cur = sets[-1]
    if use_plan:
        def off_list(ps):
            tt0 = t - ps["T0"]
            res = []
            for i in range(n):
                if match_index(ps, i, poses[i], tt0, SLACK) is None and not goal_match(goals[i], poses[i]):
                    res.append(i)
            return res

        thresh = max(4, n // 6)
        offs = off_list(cur)
        if offs:
            cands = []
            if len(offs) > thresh:
                cands.extend(sets[-2:-5:-1])
            cands.extend(reps[-1:-4:-1])
            for ps in cands:
                if t < ps["T0"]:
                    continue
                o = off_list(ps)
                if len(o) < len(offs):
                    offs, cur = o, ps
                    if not offs:
                        break

        if c == 0 and len(offs) > thresh and PLANS["replans"][0] < 14:
            far = True
            for ps in sets:
                if abs(ps["T0"] - t) < 10:
                    far = False
                    break
            if far:
                PLANS["replans"][0] += 1
                try:
                    ns = replan(view, list(poses), goals, t, cur)
                    sets.append(ns)
                    o = off_list(ns)
                    if len(o) < len(offs):
                        cur, offs = ns, o
                except ValueError:
                    pass

        if c == 0 and offs and len(offs) <= thresh and PLANS["nrep"][0] < 80:
            bk = t // 4
            key = (t, tuple((i, poses[i]) for i in offs))
            if key not in PLANS["tried"] and PLANS["bucket"].get(bk, 0) < 2:
                PLANS["tried"].add(key)
                PLANS["bucket"][bk] = PLANS["bucket"].get(bk, 0) + 1
                PLANS["nrep"][0] += 1
                try:
                    ns = repair(view, list(poses), goals, t, cur, SLACK, 2000, offs)
                    o = off_list(ns)
                    if len(o) < len(offs):
                        reps.append(ns)
                        cur, offs = ns, o
                except ValueError:
                    pass

    paths = cur["paths"]
    index = cur["index"]
    tt = t - cur["T0"]
    pref_cache = {}
    fails = {}

    def preferred(i):
        if i in pref_cache:
            return pref_cache[i]
        res = None
        if use_plan:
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
                    if bd <= WINDOW:
                        res = p[best + 1] if best + 1 < len(p) else p[-1]
        pref_cache[i] = res
        return res

    def pen(i, o):
        if o["dist"] == 0:
            return 0.0
        v = VISITS.get((i, tuple(o["pose"])), 0)
        if v > 25:
            v = 25
        return ALPHA * v

    def ranked(i, opts, depth, mode):
        keys = []
        for k, o in enumerate(opts):
            b = o["blockers"]
            d = o["dist"] + pen(i, o)
            if mode == 1 and depth > 0:
                kk = (1 if b > 0 else 0, b, rng.random(), d)
            elif depth > 0:
                kk = (1 if b > 0 else 0, d, b, rng.random())
            else:
                kk = (d, b, rng.random())
            keys.append((kk, k))
        keys.sort()
        res = [k for _, k in keys]
        if mode == 0:
            pr = preferred(i)
            if pr is not None:
                for pos, k in enumerate(res):
                    if tuple(opts[k]["pose"]) == pr:
                        if pos > 0:
                            res.pop(pos)
                            res.insert(0, k)
                        break
        return res

    def push(i, depth, limit, mode):
        if depth > 0:
            if step.exhausted() or depth > limit:
                return False
            if fails.get(i, 0) >= FAILCAP:
                return False
        opts = step.options(i)
        here_dist = step.state(i)["dist"]
        for k in ranked(i, opts, depth, mode):
            o = opts[k]
            if depth > 0 and o["wait"]:
                continue
            ok, blockers = step.check(i, o["pose"])
            if not ok:
                if depth == 0 and o["turn"] and o["dist"] < here_dist and step.sweepers(i, o["pose"]):
                    m = step.mark()
                    out = step.clear(i, o["pose"])
                    if out is not None and push_all(out, 0, limit, mode):
                        return True
                    step.undo(m)
                continue
            m = step.mark()
            step.assign(i, o["pose"])
            if push_all(blockers, depth, limit, mode):
                return True
            step.undo(m)
        if depth > 0:
            fails[i] = fails.get(i, 0) + 1
        return False

    def push_all(agents, depth, limit, mode):
        for j in agents:
            if step.assigned(j) is None and not push(j, depth + 1, limit, mode):
                return False
        return True

    def fallback(i):
        here = poses[i]
        ok, blockers = step.check(i, here)
        if ok and not blockers:
            step.assign(i, here)
            return
        opts = step.options(i)
        for k in ranked(i, opts, 1, 0):
            o = opts[k]
            ok, blockers = step.check(i, o["pose"])
            if ok and not blockers:
                step.assign(i, o["pose"])
                return

    pending = []
    for i in cons:
        bl = [j for j in step.blockers_of(i) if step.assigned(j) is None]
        if not bl:
            continue
        m = step.mark()
        if push_all(bl, 0, 1000, 0):
            continue
        step.undo(m)
        if step.exhausted():
            pending.extend(bl)
            continue
        fails.clear()
        m = step.mark()
        if push_all(list(reversed(bl)), 0, 1000, 1):
            continue
        step.undo(m)
        pending.extend(bl)

    seen = set()
    first = []
    for j in pending:
        if j not in seen:
            seen.add(j)
            first.append(j)
    on_plan = [i for i in order if i not in seen and preferred(i) is not None]
    off_plan = [i for i in order if i not in seen and preferred(i) is None]
    for i in first + on_plan + off_plan:
        if step.assigned(i) is not None:
            continue
        if push(i, 0, MAXD, 0):
            continue
        if step.assigned(i) is not None:
            continue
        fallback(i)

    for i in range(n):
        a = step.assigned(i)
        a = poses[i] if a is None else tuple(a)
        kk = (i, a)
        VISITS[kk] = VISITS.get(kk, 0) + 1
