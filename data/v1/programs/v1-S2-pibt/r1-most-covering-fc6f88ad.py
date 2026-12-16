# v1-S2-pibt-r1: program fc6f88ad9e5ca024 (most-covering on validation: 29 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

S = {}

K_SAFE = 4


def generate(order, step, view):
    t = step.time
    n = step.n_agents
    INF = view.INF
    tb = view.toolbox
    key = (view.n_agents, view.width, view.height,
           tuple(view.agents[0]["start"]), tuple(view.agents[n - 1]["start"]))
    last = S.get("last", -1)
    if S.get("key") != key or t < last or (t == 0 and last > 0):
        S.clear()
        S.update(key=key, plans={}, streak={}, last_full=-1000, best=None,
                 best_t=t, seen_t=-1, prio=list(order), nfull=0, visits={})
    S["last"] = t

    plans = S["plans"]
    streak = S["streak"]
    visits = S["visits"]
    poses = [tuple(step.pose(i)) for i in range(n)]
    sts = [step.state(i) for i in range(n)]
    dists = [sts[i]["dist"] for i in range(n)]
    atg = [bool(sts[i]["at_goal"]) or dists[i] == 0 for i in range(n)]
    HOLD = 3
    HD = 4

    new_step = S["seen_t"] != t
    S["seen_t"] = t
    total = sum(min(d, 10000) for d in dists)
    if new_step:
        for i in range(n):
            if not atg[i]:
                kk = (i, poses[i])
                visits[kk] = visits.get(kk, 0) + 1
        if S["best"] is None or total < S["best"]:
            S["best"] = total
            S["best_t"] = t
    stagnant = t - S["best_t"]

    def vpen(i, q):
        return 0.5 * min(visits.get((i, q), 0), 12)

    def rest_of(entry):
        base, path, kind = entry
        idx = t - base
        if idx < len(path):
            return path[idx:]
        return [path[-1]]

    def build(pl, exclude, pending):
        table = tb.new_table()
        for j, entry in pl.items():
            if j == exclude:
                continue
            rest = rest_of(entry)
            if entry[2] == "goal":
                table.add_path(j, rest)
            else:
                if all(p == rest[0] for p in rest):
                    table.hold(j, rest[0], max(len(rest), 2))
                else:
                    table.add_path(j, rest)
        for j in pending:
            if j != exclude and j not in pl:
                table.hold(j, poses[j], HOLD)
        return table

    def tpath(table, i, cap):
        try:
            r = table.path(i, poses[i], cap=cap)
        except ValueError:
            return None
        if not r:
            return None
        return [tuple(p) for p in r]

    def dodge(table, i):
        start = poses[i]
        layers = [{start: None}]

        def dk(q):
            d = view.dist(i, q)
            if d >= INF:
                d = 10 ** 6
            return (d + vpen(i, q), 0 if q == start else 1, q)

        try:
            for tt in range(HD):
                cur = layers[-1]
                nxt = {}
                for p in cur:
                    for q in view.neighbours(i, p):
                        q = tuple(q)
                        if q in nxt:
                            continue
                        if table.step_ok(i, p, q, tt):
                            nxt[q] = p
                if not nxt:
                    break
                if len(nxt) > 40:
                    keep = sorted(nxt, key=dk)[:40]
                    nxt = {q: nxt[q] for q in keep}
                layers.append(nxt)
            if len(layers) == 1:
                return [start] * HOLD
            T = len(layers) - 1
            best = None
            for q in layers[T]:
                safe = 0
                for k in range(K_SAFE):
                    if table.step_ok(i, q, q, T + k):
                        safe += 1
                    else:
                        break
                kk = (-safe,) + dk(q)
                if best is None or kk < best[0]:
                    best = (kk, q)
            end = best[1]
        except ValueError:
            return [start] * HOLD
        path = [end]
        for L in range(len(layers) - 1, 0, -1):
            path.append(layers[L][path[-1]])
        path.reverse()
        if len(path) < 2:
            path = [start] * HOLD
        return path

    def plan_into(pl, i, pending, cap):
        table = build(pl, i, pending)
        path = None
        if dists[i] < INF:
            path = tpath(table, i, cap)
        if path:
            pl[i] = (t, path, "goal")
            return True
        pl[i] = (t, dodge(table, i), "temp")
        return False

    if new_step:
        for i in list(plans.keys()):
            base, path, kind = plans[i]
            idx = t - base
            if idx < 0:
                del plans[i]
                continue
            exp = path[idx] if idx < len(path) else path[-1]
            if exp != poses[i]:
                del plans[i]
                continue
            if kind == "temp" and idx >= len(path) - 1:
                del plans[i]
        needs = [i for i in range(n) if i not in plans]
        stuck_now = any(streak.get(i, 0) >= 3 and dists[i] < INF for i in range(n))
        full = S["nfull"] == 0 or (stuck_now and needs and t - S["last_full"] >= 10) or (
            stagnant >= 30 and total > 0 and t - S["last_full"] >= 30)
        if full:
            shuffle_mode = stagnant >= 30 and S["nfull"] > 0
            rng = random.Random(t * 7919 + n * 31 + 17 + S["nfull"])
            stuck = sorted([i for i in range(n) if streak.get(i, 0) > 0 and dists[i] < INF],
                           key=lambda i: (-streak.get(i, 0), i))
            sset = set(stuck)
            prio = [i for i in S["prio"] if i not in sset]
            for i in range(n):
                if i not in sset and i not in prio:
                    prio.append(i)
            orders = []
            if not shuffle_mode:
                orders.append(stuck + prio)
                orders.append(stuck + sorted(prio, key=lambda i: (-min(dists[i], 10 ** 6), i)))
            r1 = list(prio)
            rng.shuffle(r1)
            orders.append(stuck + r1)
            if shuffle_mode:
                r2 = list(prio)
                rng.shuffle(r2)
                orders.append(stuck + r2)
            if n > 40:
                orders = orders[:1]
            elif n > 16:
                orders = orders[:2]
            cap = 6000 if n <= 16 else 3000
            best = None
            for ordl in orders:
                pl = {}
                pending = set(ordl)
                fails = []
                cost = 0
                for i in ordl:
                    pending.discard(i)
                    ok = plan_into(pl, i, pending, cap)
                    if ok:
                        cost += len(pl[i][1])
                    else:
                        fails.append(i)
                        cost += 1000
                sc = (len(fails), cost)
                if best is None or sc < best[0]:
                    best = (sc, pl, fails, ordl)
            plans.clear()
            plans.update(best[1])
            fset = set(best[2])
            for i in range(n):
                if i in fset:
                    streak[i] = streak.get(i, 0) + 1
                else:
                    streak[i] = 0
            S["prio"] = list(best[3])
            S["last_full"] = t
            S["nfull"] = S["nfull"] + 1
            if shuffle_mode:
                S["best_t"] = t
                S["best"] = total
        elif needs:
            needs.sort(key=lambda i: (-streak.get(i, 0), i))
            pending = set(needs)
            todo = needs[:12]
            for i in needs[12:]:
                plans[i] = (t, [poses[i]] * HOLD, "temp")
            for i in todo:
                pending.discard(i)
                if plan_into(plans, i, pending, 4000):
                    streak[i] = 0
                else:
                    streak[i] = streak.get(i, 0) + 1

    def plan_next(i):
        p = plans.get(i)
        if p is None:
            return None
        base, path, kind = p
        idx = t + 1 - base
        if idx < 0:
            return None
        return path[idx] if idx < len(path) else path[-1]

    def prefs(i, opts):
        nxt = plan_next(i)
        rk = step.rank(i, opts)
        keys = []
        for r, k in enumerate(rk):
            o = opts[k]
            pose = tuple(o["pose"])
            first = 0 if (nxt is not None and pose == nxt) else 1
            d = o["dist"]
            if d >= INF:
                d = 10 ** 9
            elif d > 0:
                d = d + vpen(i, pose)
            keys.append((first, d, o["blockers"], r, k))
        keys.sort()
        return [x[4] for x in keys]

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        here_dist = dists[i]
        for k in prefs(i, opts):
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

    rank_of = {i: k for k, i in enumerate(S["prio"])}
    pos_in_order = {i: k for k, i in enumerate(order)}

    def ek(i):
        p = plans.get(i)
        cls = 2 if p is None else (0 if p[2] == "goal" else 1)
        return (cls, rank_of.get(i, n + pos_in_order.get(i, 0)))

    exec_order = sorted(range(n), key=ek)
    for i in exec_order:
        if step.assigned(i) is None and not push(i, 0):
            here = step.pose(i)
            ok, blockers = step.check(i, here)
            if ok and not blockers:
                step.assign(i, here)
