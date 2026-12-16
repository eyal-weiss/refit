# v1+transfer-S2-pibt-r1: program 40413465d4501d94 (most-covering on validation: 28 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

STATE = {}


def generate(order, step, view):
    S = STATE
    T = step.time
    n = step.n_agents
    INF = view.INF
    tb = view.toolbox
    sig = (n, tuple(tuple(a["start"]) for a in view.agents))
    if S.get("sig") != sig or T < S.get("last_t", -1):
        S.clear()
        S["sig"] = sig
        S["plans"] = {}
        S["init"] = False
        S["last_full"] = -1000
        S["nfull"] = 0
        S["visits"] = {}
        S["front"] = []
        S["complete"] = False
        S["fail"] = {}
        S["retry"] = {}
        S["boost"] = {}
        S["cfg"] = None
        S["still"] = 0
        S["best_sum"] = None
        S["best_t"] = T
        S["gblock"] = None
    new_t = S.get("last_t") != T
    S["last_t"] = T
    plans = S["plans"]
    visits = S["visits"]
    front = S["front"]
    fail = S["fail"]
    retry = S["retry"]
    boost = S["boost"]
    K = 3
    rng = random.Random(T * 7919 + n * 131 + 7)
    if n <= 10:
        R = 5
    elif n <= 30:
        R = 8
    else:
        R = 15

    poses = [tuple(step.pose(i)) for i in range(n)]
    states = [step.state(i) for i in range(n)]
    all_goal = all(s["at_goal"] for s in states)

    def dd(i):
        d = states[i]["dist"]
        return d if d < INF else 10 ** 6

    if new_t:
        for i in range(n):
            if not states[i]["at_goal"]:
                key = (i, poses[i])
                visits[key] = visits.get(key, 0) + 1
        cfg = tuple(poses)
        if S["cfg"] == cfg:
            S["still"] += 1
        else:
            S["still"] = 0
        S["cfg"] = cfg
        cur = sum(min(dd(i), 1000) for i in range(n))
        if S["best_sum"] is None or cur < S["best_sum"]:
            S["best_sum"] = cur
            S["best_t"] = T

    def compute_gblock():
        cnt = [0] * n
        pathcells = []
        goalcells = []
        for i in range(n):
            pc = set()
            gc = set()
            try:
                table = tb.new_table()
                p = table.path(i, poses[i], 4000)
                if p:
                    for q in p:
                        for c in view.cells(i, tuple(q)):
                            pc.add(c)
                    for c in view.cells(i, tuple(p[-1])):
                        gc.add(c)
            except ValueError:
                pass
            pathcells.append(pc)
            goalcells.append(gc)
        for j in range(n):
            gc = goalcells[j]
            if not gc:
                continue
            c = 0
            for i in range(n):
                if i != j and pathcells[i] and not gc.isdisjoint(pathcells[i]):
                    c += 1
            cnt[j] = c
        return cnt

    def expected(i):
        s, p = plans[i]
        k = T - s
        return p[k] if 0 <= k < len(p) else p[-1]

    def on_track(i):
        return i in plans and poses[i] == expected(i)

    def remaining(i):
        s, p = plans[i]
        k = T - s
        return p[k:] if 0 <= k < len(p) else [p[-1]]

    def parked(i):
        s, p = plans[i]
        return T - s >= len(p) - 1

    def plan_pass(prio, khold, abort, cap, fhold):
        fixed = {}
        failed = []
        for idx, i in enumerate(prio):
            p = None
            try:
                table = tb.new_table()
                for j, pj in fixed.items():
                    table.add_path(j, pj)
                for j in prio[idx + 1:]:
                    table.hold(j, poses[j], khold)
                for j in failed:
                    table.hold(j, poses[j], fhold)
                p = table.path(i, poses[i], cap)
            except ValueError:
                p = None
            if not p:
                failed.append(i)
                if abort:
                    return fixed, failed
                continue
            fixed[i] = [tuple(q) for q in p]
        return fixed, failed

    def with_front(base):
        fr = [i for i in front if i in base]
        fs = set(fr)
        return fr + [i for i in base if i not in fs]

    def to_front(f):
        if f in front:
            front.remove(f)
        front.insert(0, f)
        if len(front) > n:
            del front[n:]

    def full_replan():
        S["nfull"] += 1
        S["last_full"] = T
        prng = random.Random(T * 104729 + S["nfull"] * 7919 + n)
        gb = S["gblock"] or [0] * n
        o0 = sorted(range(n), key=lambda i: (-boost.get(i, 0), -dd(i), i))
        o1 = sorted(range(n), key=lambda i: (-view.agents[i]["area"], -dd(i), i))
        o2 = sorted(range(n), key=lambda i: (-boost.get(i, 0), gb[i], -dd(i), i))
        attempts = 10 if n <= 20 else (6 if n <= 40 else 4)
        cap = 20000 if n <= 40 else 8000
        best = None
        nsucc = 0
        for a in range(attempts):
            if a == 0:
                prio = with_front(o0)
            elif a == 1:
                prio = with_front(o1)
            elif a == 2:
                prio = with_front(o2)
            else:
                base = list(range(n))
                prng.shuffle(base)
                prio = with_front(base)
            res, failed = plan_pass(prio, K, True, cap, K)
            if not failed:
                cost = sum(len(p) for p in res.values())
                if best is None or cost < best[0]:
                    best = (cost, res)
                nsucc += 1
                if nsucc >= 2:
                    break
            else:
                to_front(failed[0])
        if best is not None:
            res = best[1]
            S["complete"] = True
        else:
            pcap = 8000 if n <= 40 else 4000
            cands = [with_front(o0)]
            p2 = with_front(o2)
            if p2 != cands[0]:
                cands.append(p2)
            chosen = None
            for prio in cands:
                r, f = plan_pass(prio, K, False, pcap, K)
                key = (len(f), sum(len(p) for p in r.values()))
                if chosen is None or key < chosen[0]:
                    chosen = (key, r, f)
            res, failed = chosen[1], chosen[2]
            S["complete"] = False
            for i in failed:
                fail[i] = fail.get(i, 0) + 1
                retry[i] = T + min(6, 1 + fail[i])
        plans.clear()
        for i, p in res.items():
            plans[i] = (T, p)
            fail[i] = 0
            retry[i] = 0

    def repair(limit):
        cand = [i for i in range(n) if i not in plans and T >= retry.get(i, 0)]
        cand.sort(key=lambda i: (states[i]["at_goal"], -boost.get(i, 0),
                                 -states[i]["elapsed"], -dd(i), i))
        cand = cand[:limit]
        cap = 6000 if n <= 40 else 3000
        for c in cand:
            p = None
            try:
                table = tb.new_table()
                for j in plans:
                    table.add_path(j, remaining(j))
                for j in range(n):
                    if j != c and j not in plans:
                        table.hold(j, poses[j], K)
                p = table.path(c, poses[c], cap)
            except ValueError:
                p = None
            if not p:
                fail[c] = fail.get(c, 0) + 1
                retry[c] = T + min(8, 1 + fail[c])
                continue
            plans[c] = (T, [tuple(q) for q in p])
            fail[c] = 0
            retry[c] = 0

    if not S["init"]:
        S["init"] = True
        if S["gblock"] is None:
            S["gblock"] = compute_gblock()
        full_replan()
    elif new_t:
        stalled = (not all_goal) and S["still"] >= 4 and T - S["last_full"] >= 3
        livelock = (not all_goal) and T - S["best_t"] >= 40 and T - S["last_full"] >= 10
        off = [i for i in list(plans) if not on_track(i)]
        if stalled or livelock:
            cand = [i for i in range(n) if not states[i]["at_goal"]]
            for i in cand:
                if i not in plans or i in off:
                    boost[i] = boost.get(i, 0) + 1
            if cand:
                j = cand[rng.randrange(len(cand))]
                boost[j] = boost.get(j, 0) + 2
                to_front(j)
            S["still"] = 0
            if livelock:
                S["best_t"] = T
                S["best_sum"] = None
            full_replan()
        elif S["complete"]:
            if off:
                if T - S["last_full"] >= 2:
                    full_replan()
                else:
                    for i in off:
                        del plans[i]
                    S["complete"] = False
        else:
            for i in off:
                del plans[i]
            if T - S["last_full"] >= R:
                full_replan()
            elif any(i not in plans for i in range(n)):
                repair(4 if n > 30 else 6)

    complete = S["complete"]

    rtab = None
    if not complete and plans:
        try:
            rtab = tb.new_table()
            for j in plans:
                if on_track(j):
                    rtab.add_path(j, remaining(j))
        except ValueError:
            rtab = None

    def reserved_conflict(i, pose, dt):
        if rtab is None:
            return False
        try:
            for (x, y) in view.cells(i, pose):
                o = rtab.occupant(dt, x, y)
                if o is not None and o != i:
                    return True
        except ValueError:
            return False
        return False

    def want(i):
        s, p = plans[i]
        k = T - s
        return p[k + 1] if 0 <= k + 1 < len(p) else p[-1]

    def ranked(i, opts, depth):
        bw = 0.25 if depth == 0 else 1.0
        free_agent = rtab is not None and not on_track(i)
        keys = []
        for kk, o in enumerate(opts):
            d = o["dist"]
            if d >= INF:
                d = INF
            pose = tuple(o["pose"])
            sc = d + 0.5 * visits.get((i, pose), 0) + bw * o["blockers"]
            if free_agent:
                if reserved_conflict(i, pose, 1):
                    sc += 4.0
                if reserved_conflict(i, pose, 2):
                    sc += 1.5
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
            if on_track(j) and depth < 10 and follow(j, depth + 1):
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

    pos_in = {a: kk for kk, a in enumerate(order)}

    def prio_key(i):
        s = states[i]
        if s["at_goal"]:
            return (1, 0, pos_in.get(i, n))
        return (0, -boost.get(i, 0), -s["elapsed"], pos_in.get(i, n))

    if complete:
        exec_order = sorted([i for i in plans if on_track(i)],
                            key=lambda i: (pos_in.get(i, n), i))
        for i in exec_order:
            if step.assigned(i) is None:
                if not follow(i, 0):
                    if not stay(i):
                        if not push(i, 0):
                            return
        for i in sorted(range(n), key=prio_key):
            if step.assigned(i) is None:
                if not stay(i):
                    if not push(i, 0):
                        return
        return

    moving = sorted([i for i in plans if on_track(i) and not parked(i)],
                    key=lambda i: (-boost.get(i, 0), pos_in.get(i, n), i))
    for i in moving:
        if step.assigned(i) is None:
            if not follow(i, 0):
                if not stay(i):
                    if not push(i, 0):
                        return

    free_movers = [i for i in range(n)
                   if step.assigned(i) is None and not states[i]["at_goal"]
                   and not on_track(i)]
    free_movers.sort(key=prio_key)

    def desperate(i):
        return (fail.get(i, 0) >= 3 or boost.get(i, 0) >= 2 or
                states[i]["elapsed"] > 3 * max(10, view.agents[i]["start_dist"]))

    for i in free_movers:
        if step.assigned(i) is None and desperate(i):
            if not push(i, 0):
                if not stay(i):
                    return

    parked_list = sorted([i for i in plans if on_track(i) and parked(i)],
                         key=lambda i: pos_in.get(i, n))
    for i in parked_list:
        if step.assigned(i) is None:
            if not follow(i, 0):
                if not stay(i):
                    if not push(i, 0):
                        return

    for i in free_movers:
        if step.assigned(i) is None:
            if not push(i, 0):
                if not stay(i):
                    return

    for i in sorted(range(n), key=prio_key):
        if step.assigned(i) is None:
            if on_track(i) and follow(i, 0):
                continue
            if states[i]["at_goal"] or i in plans:
                if not stay(i):
                    if not push(i, 0):
                        return
            else:
                if not push(i, 0):
                    if not stay(i):
                        return
