# v1-S1-pibt-r3: program 81a9481f856510d3 (most-covering on validation: 42 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

STATE = {}


def generate(order, step, view):
    S = STATE
    T = step.time
    n = step.n_agents
    INF = view.INF
    sig = tuple(tuple(a["start"]) for a in view.agents)
    if S.get("sig") != sig or T < S.get("last_t", -1):
        S.clear()
        S["sig"] = sig
        S["boost"] = {}
        S["fail"] = {}
        S["visits"] = {}
        S["plans"] = None
        S["last_full"] = -100
        S["still"] = 0
        S["cfg"] = None
        S["best_sum"] = None
        S["best_t"] = T
        S["nfull"] = 0
    new_t = S.get("last_t", -1) != T
    S["last_t"] = T
    tb = view.toolbox
    boost = S["boost"]
    fail = S["fail"]
    visits = S["visits"]
    H = 6
    rng = random.Random(T * 7919 + n * 131 + 7)

    poses = [tuple(step.pose(i)) for i in range(n)]
    states = [step.state(i) for i in range(n)]
    if new_t:
        for i in range(n):
            if not states[i]["at_goal"]:
                key = (i, poses[i])
                visits[key] = visits.get(key, 0) + 1
    cfg = tuple(poses)
    if new_t:
        if S["cfg"] == cfg:
            S["still"] += 1
        else:
            S["still"] = 0
    S["cfg"] = cfg
    all_goal = all(s["at_goal"] for s in states)

    # progress tracking (livelock detection)
    cur_sum = 0
    for s in states:
        d = s["dist"]
        cur_sum += d if d < INF else 1000
    if new_t:
        if S["best_sum"] is None or cur_sum < S["best_sum"]:
            S["best_sum"] = cur_sum
            S["best_t"] = T

    def hold(table, i, k):
        try:
            table.hold(i, poses[i], k)
        except ValueError:
            pass

    def full_replan(attempts, cap):
        S["nfull"] += 1
        prng = random.Random(T * 104729 + S["nfull"] * 7 + n)
        best = None
        for a in range(attempts):
            if a == 0:
                prio = sorted(range(n), key=lambda i: (-boost.get(i, 0), -states[i]["dist"], i))
            else:
                noise = {i: prng.random() for i in range(n)}
                prio = sorted(range(n), key=lambda i: (-boost.get(i, 0),
                                                       -states[i]["dist"] * (0.5 + noise[i]),
                                                       noise[i]))
            table = tb.new_table()
            plans = {}
            failed = []
            cost = 0
            for i in prio:
                p = table.path(i, poses[i], cap)
                if p is None or len(p) == 0:
                    failed.append(i)
                    hold(table, i, H)
                    continue
                p = [tuple(q) for q in p]
                try:
                    table.add_path(i, p)
                except ValueError:
                    failed.append(i)
                    hold(table, i, H)
                    continue
                plans[i] = (T, p)
                cost += len(p)
            for i in failed:
                boost[i] = boost.get(i, 0) + 1
            score = (len(failed), cost)
            if best is None or score < best[0]:
                best = (score, plans)
            if not failed and a >= 1:
                break
            if not failed and attempts <= 2:
                break
        S["plans"] = best[1]
        S["last_full"] = T
        for i in range(n):
            fail[i] = 0 if i in best[1] else fail.get(i, 0) + 1

    def expected(i):
        s, p = S["plans"][i]
        k = T - s
        return p[k] if k < len(p) else p[-1]

    def on_track(i):
        pl = S["plans"]
        return pl is not None and i in pl and poses[i] == expected(i)

    def remaining(i):
        s, p = S["plans"][i]
        k = T - s
        return p[k:] if k < len(p) else [p[-1]]

    def repair(cap, limit):
        plans = S["plans"]
        table = tb.new_table()
        good = [i for i in plans if on_track(i)]
        gs = set(good)
        for i in good:
            table.add_path(i, remaining(i))
        off = [i for i in range(n) if i not in gs]
        off.sort(key=lambda i: (-boost.get(i, 0), -states[i]["elapsed"], -states[i]["dist"], i))
        for i in off:
            if i in plans:
                del plans[i]
        done = 0
        for i in off:
            if done >= limit:
                hold(table, i, H)
                continue
            done += 1
            p = table.path(i, poses[i], cap)
            if p is None or len(p) == 0:
                fail[i] = fail.get(i, 0) + 1
                hold(table, i, H)
                continue
            p = [tuple(q) for q in p]
            try:
                table.add_path(i, p)
            except ValueError:
                fail[i] = fail.get(i, 0) + 1
                hold(table, i, H)
                continue
            plans[i] = (T, p)
            fail[i] = 0

    if S["plans"] is None:
        full_replan(4, 15000)
    elif new_t:
        stalled = (not all_goal) and S["still"] >= 4
        stuck = any(fail.get(i, 0) >= 3 for i in range(n)) and T - S["last_full"] >= 4
        livelock = (not all_goal) and T - S["best_t"] >= 30 and T - S["last_full"] >= 10
        if stalled or stuck or livelock:
            for i in range(n):
                if not states[i]["at_goal"] and (fail.get(i, 0) >= 2 or (stalled or livelock) and i not in S["plans"]):
                    boost[i] = boost.get(i, 0) + 1
            if (stalled and rng.random() < 0.5) or livelock:
                cand = [i for i in range(n) if not states[i]["at_goal"]]
                if cand:
                    j = cand[rng.randrange(len(cand))]
                    boost[j] = boost.get(j, 0) + 2
            S["still"] = 0
            if livelock:
                S["best_t"] = T
                S["best_sum"] = cur_sum
            full_replan(3, 10000)
        else:
            if any(not on_track(i) for i in range(n)):
                repair(6000, 12)

    plans = S["plans"]

    def want(i):
        s, p = plans[i]
        k = T - s
        return p[k + 1] if k + 1 < len(p) else p[-1]

    def ranked(i, opts, depth):
        bw = 0.25 if depth == 0 else 1.0
        keys = []
        for kk, o in enumerate(opts):
            d = o["dist"]
            if d >= INF:
                d = INF
            sc = d + 0.5 * visits.get((i, tuple(o["pose"])), 0) + bw * o["blockers"]
            keys.append((sc, rng.random(), kk))
        keys.sort()
        return [kk for _, _, kk in keys]

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        here_dist = states[i]["dist"]
        for kk in ranked(i, opts, depth):
            o = opts[kk]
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
            if step.assigned(j) is not None:
                continue
            if j in plans and on_track(j) and depth < 8 and follow(j, depth + 1):
                continue
            if not push(j, depth + 1):
                return False
        return True

    def follow(i, depth):
        if depth > 0 and step.exhausted():
            return False
        nxt = want(i)
        ok, bl = step.check(i, nxt)
        if not ok:
            return False
        m = step.mark()
        step.assign(i, nxt)
        if push_all(bl, depth):
            return True
        step.undo(m)
        return False

    def stay(i):
        here = step.pose(i)
        ok, blockers = step.check(i, here)
        if ok and not blockers:
            step.assign(i, here)
            return True
        return False

    for i in step.constrained():
        if not push_all(step.blockers_of(i), 0):
            return

    exec_order = sorted([i for i in plans if on_track(i)],
                        key=lambda i: (-boost.get(i, 0), -states[i]["elapsed"], i))
    for i in exec_order:
        if step.assigned(i) is None:
            if not follow(i, 0):
                if not stay(i):
                    if not push(i, 0):
                        return

    pos_in = {a: kk for kk, a in enumerate(order)}

    def prio_key(i):
        s = states[i]
        if s["at_goal"]:
            return (1, 0, pos_in.get(i, n))
        return (0, -s["elapsed"], pos_in.get(i, n))

    for i in sorted(range(n), key=prio_key):
        if step.assigned(i) is None:
            if not stay(i):
                if not push(i, 0):
                    return
