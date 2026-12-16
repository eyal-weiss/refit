# v1-S2-lacam-r3: program 5fe0f5983247e1f1 (most-covering on validation: 8 of 50 sets).
# Slot lacam.generator of family lacam; recipe v1. Exported by scripts/export_v1_data.py.
import random

STATE = {}
PLANS = {}
CACHE = {}
RETRY = {}
VISITS = {}
META = {"calls": 0}


def build_initial(view):
    STATE["built"] = True
    n = view.n_agents
    tb = view.toolbox
    agents = view.agents
    rng = random.Random(n * 7919 + view.width * 31 + view.height)
    order = sorted(range(n), key=lambda i: (-agents[i]["area"], -agents[i]["start_dist"], i))
    best = None
    for attempt in range(10):
        table = tb.new_table()
        paths = {}
        failed = []
        cap = 20000 if attempt < 3 else 10000
        for i in order:
            s = tuple(agents[i]["start"])
            try:
                p = table.path(i, s, cap=cap)
            except ValueError:
                p = None
            if p:
                p = [tuple(q) for q in p]
                try:
                    table.add_path(i, p)
                    paths[i] = p
                    continue
                except ValueError:
                    pass
            failed.append(i)
            try:
                table.add_path(i, [s])
            except ValueError:
                pass
        score = (len(failed), sum(len(p) for p in paths.values()))
        if best is None or score < best[0]:
            best = (score, paths)
        if not failed:
            break
        fs = set(failed)
        rest = [i for i in order if i not in fs]
        if attempt % 2 == 1:
            rng.shuffle(rest)
        order = failed + rest
    for i, p in best[1].items():
        PLANS[i] = (0, p)


def generate(order, step, view):
    if "built" not in STATE:
        build_initial(view)
    n = step.n_agents
    T = step.time
    META["calls"] += 1
    calls = META["calls"]
    poses = [tuple(step.pose(i)) for i in range(n)]
    key = (T, tuple(poses))
    rng = random.Random(hash(key) & 0xFFFFFFFF)
    pref = CACHE.get(key)
    if pref is None:
        if len(CACHE) > 30000:
            CACHE.clear()
        if len(RETRY) > 100000:
            RETRY.clear()
        tb = view.toolbox
        at_goal = {i: step.state(i)["at_goal"] for i in range(n)}
        suffixes = {}
        for j in range(n):
            pl = PLANS.get(j)
            if pl is None:
                continue
            anchor, path = pl
            idx = T - anchor
            if idx < 0 or not path:
                continue
            if idx >= len(path):
                if path[-1] == poses[j]:
                    suffixes[j] = [path[-1]]
            elif path[idx] == poses[j]:
                suffixes[j] = path[idx:]
        for j in range(n):
            if j not in suffixes and at_goal[j]:
                suffixes[j] = [poses[j]]

        table = tb.new_table()
        good = {}
        for j, suf in suffixes.items():
            try:
                table.add_path(j, suf)
                good[j] = suf
            except ValueError:
                pass
        suffixes = good

        prio = []
        seen = set()
        for i in list(step.constrained()) + list(order) + list(range(n)):
            if i not in seen:
                seen.add(i)
                prio.append(i)

        limit = 8
        planned = 0
        fails = 0
        relaxed_used = False
        for i in prio:
            if planned >= limit or fails >= 3:
                break
            if i in suffixes or at_goal[i]:
                continue
            if RETRY.get(i, 0) > calls:
                continue
            planned += 1
            start = poses[i]
            try:
                p = table.path(i, start, cap=2500)
            except ValueError:
                p = None
            if not p and not relaxed_used:
                relaxed_used = True
                t2 = tb.new_table()
                ok2 = True
                for j, suf in suffixes.items():
                    if len(suf) == 1 and at_goal[j]:
                        continue
                    try:
                        t2.add_path(j, suf)
                    except ValueError:
                        ok2 = False
                        break
                if ok2:
                    try:
                        p2 = t2.path(i, start, cap=2500)
                    except ValueError:
                        p2 = None
                    if p2:
                        path = [tuple(q) for q in p2]
                        PLANS[i] = (T, path)
                        RETRY[i] = calls + 10
                        suffixes[i] = path
                        continue
            if not p:
                fails += 1
                RETRY[i] = calls + 40
                continue
            path = [tuple(q) for q in p]
            try:
                table.add_path(i, path)
            except ValueError:
                pass
            PLANS[i] = (T, path)
            suffixes[i] = path

        pref = {}
        for j, suf in suffixes.items():
            pref[j] = suf[1] if len(suf) > 1 else suf[0]
        CACHE[key] = pref

    MAXD = 12

    def ranked(i, opts):
        base = list(step.rank(i, opts))
        pos = {k: idx for idx, k in enumerate(base)}
        want = pref.get(i)
        keys = []
        for k in base:
            p = tuple(opts[k]["pose"])
            pf = 0 if (want is not None and p == want) else 1
            v = VISITS.get((i, p), 0)
            keys.append(((pf, pos[k], min(v, 3), rng.random()), k))
        keys.sort(key=lambda t: t[0])
        return [k for _, k in keys]

    def push(i, depth):
        if depth > 0 and (step.exhausted() or depth > MAXD):
            return False
        opts = step.options(i)
        here_dist = step.state(i)["dist"]
        want = pref.get(i)
        for k in ranked(i, opts):
            o = opts[k]
            if depth > 0 and o["wait"]:
                continue
            pose = o["pose"]
            ok, blockers = step.check(i, pose)
            if not ok:
                if depth == 0 and o["turn"] and (o["dist"] < here_dist or tuple(pose) == want):
                    sw = step.sweepers(i, pose)
                    if sw:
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
            return

    on_plan = [i for i in order if i in pref]
    off_plan = [i for i in order if i not in pref]
    for i in on_plan + off_plan:
        if step.assigned(i) is None and not push(i, 0):
            here = step.pose(i)
            ok, blockers = step.check(i, here)
            if not ok or blockers:
                return
            step.assign(i, here)

    if len(VISITS) > 200000:
        VISITS.clear()
    for i in range(n):
        a = step.assigned(i)
        if a is not None:
            kk = (i, tuple(a))
            VISITS[kk] = VISITS.get(kk, 0) + 1
