# v1-R-pibt-r1: program d2dc376ef79a46c6 (chosen on validation: 23 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

STATE = {}


def generate(order, step, view):
    tb = view.toolbox
    T = step.time
    n = step.n_agents
    cur = [tuple(step.pose(i)) for i in range(n)]
    CAP_INC = 4000
    CAP_FULL = 5000
    GAP = 4
    ATT = 6
    H = 5
    W = 0.5

    key = (n, view.width, view.height, tuple(tuple(view.agents[i]["start"]) for i in range(n)))
    if STATE.get("key") != key or T < STATE.get("lastT", -1):
        STATE.clear()
        STATE["key"] = key
        STATE["plans"] = {}
        STATE["lastfull"] = -1000
        STATE["visits"] = {}
        STATE["prev"] = [None] * n
        STATE["stuck"] = [0] * n
        STATE["frozen"] = 0
        STATE["tie"] = [random.Random(1234567 + 7919 * i).random() for i in range(n)]
        STATE["seenT"] = -1
    STATE["lastT"] = T
    plans = STATE["plans"]
    visits = STATE["visits"]
    prev = STATE["prev"]
    stuck = STATE["stuck"]
    tie = STATE["tie"]

    states = [step.state(i) for i in range(n)]
    dists = [states[i]["dist"] for i in range(n)]
    areas = [view.agents[i]["area"] for i in range(n)]

    if STATE["seenT"] != T:
        STATE["seenT"] = T
        moved = False
        for i in range(n):
            p = cur[i]
            if prev[i] is not None and p == prev[i]:
                stuck[i] += 1
            else:
                if prev[i] is not None:
                    moved = True
                stuck[i] = 0
            prev[i] = p
            if not states[i]["at_goal"]:
                kk = (i, p)
                visits[kk] = visits.get(kk, 0) + 1
        all_goal = all(s["at_goal"] for s in states)
        if T > 0 and not moved and not all_goal:
            STATE["frozen"] += 1
            r = random.Random(T * 7919 + STATE["frozen"] * 31 + 5)
            for i in range(n):
                tie[i] = r.random()
        else:
            STATE["frozen"] = 0
    frozen = STATE["frozen"]

    def at(i, t):
        e = plans.get(i)
        if e is None:
            return None
        s, p = e
        k = t - s
        if k < 0:
            return None
        if k < len(p):
            return p[k]
        return p[-1]

    for i in list(plans.keys()):
        if at(i, T) != cur[i]:
            del plans[i]

    def plan_order(ordr):
        table = tb.new_table()
        new = {}
        failed = []
        for i in ordr:
            p = table.path(i, cur[i], CAP_FULL)
            if not p:
                failed.append(i)
                continue
            p = [tuple(q) for q in p]
            table.add_path(i, p)
            new[i] = p
        return new, failed

    def full_replan(hint0):
        rng = random.Random(T * 1000003 + n * 7 + 12345 + frozen * 101)
        base = sorted(range(n), key=lambda i: (-areas[i], -dists[i], i))
        hint = list(hint0)
        best = None
        for a in range(ATT):
            if a == 0:
                ordr = hint + [i for i in base if i not in hint]
            elif a == 1:
                ordr = list(base)
            else:
                h = list(hint)
                rng.shuffle(h)
                rest = [i for i in base if i not in h]
                if a % 2 == 0:
                    rng.shuffle(rest)
                ordr = h + rest
            new, fl = plan_order(ordr)
            score = (len(fl), sum(len(p) for p in new.values()))
            if best is None or score < best[2]:
                best = (new, fl, score)
            if not fl:
                break
            hint = fl + [i for i in hint if i not in fl]
        return best

    unplanned = [i for i in range(n) if i not in plans]
    if unplanned:
        table = tb.new_table()
        for i in list(plans.keys()):
            s, p = plans[i]
            k = T - s
            suf = p[k:] if k < len(p) else [p[-1]]
            table.add_path(i, suf)
        unplanned.sort(key=lambda i: (-areas[i], -dists[i], i))
        failed = []
        for i in unplanned:
            p = table.path(i, cur[i], CAP_INC)
            if p:
                p = [tuple(q) for q in p]
                table.add_path(i, p)
                plans[i] = (T, p)
            else:
                failed.append(i)
        long_stuck = any(stuck[i] >= 8 for i in failed)
        urgent = frozen >= 2 or long_stuck
        if failed and (T - STATE["lastfull"] >= GAP or (urgent and T - STATE["lastfull"] >= 2)):
            STATE["lastfull"] = T
            res = full_replan(failed)
            if res is not None:
                nf = len(res[1])
                if nf < len(failed) or (urgent and nf <= len(failed)):
                    plans.clear()
                    for i, p in res[0].items():
                        plans[i] = (T, p)

    pref = {}
    for i in range(n):
        if at(i, T) == cur[i]:
            nxt = at(i, T + 1)
            if nxt is not None:
                pref[i] = nxt

    fut = {}
    for i in pref:
        for k in range(1, H + 1):
            q = at(i, T + k)
            if q is None:
                break
            for c in view.cells(i, q):
                c = tuple(c)
                v = fut.get(c)
                if v is None or v > k:
                    fut[c] = k

    rng2 = random.Random(T * 7777 + 31)

    def option_order(i, opts, depth):
        idx = list(step.rank(i, opts))
        want = pref.get(i)
        if want is not None:
            for k in range(len(opts)):
                if tuple(opts[k]["pose"]) == want:
                    return [k] + [j for j in idx if j != k]
            return idx
        pos = {k: r for r, k in enumerate(idx)}
        sc = {}
        for k in idx:
            o = opts[k]
            pz = tuple(o["pose"])
            hard = 0
            soft = 0
            if fut:
                for c in view.cells(i, pz):
                    kk = fut.get(tuple(c))
                    if kk is not None:
                        if kk == 1:
                            hard += 1
                        else:
                            soft += H + 1 - kk
            d = o["dist"]
            s = float(d)
            if d > 0:
                s += W * visits.get((i, pz), 0)
            s += 0.3 * soft
            s += (1.0 if depth > 0 else 0.2) * len(o["blocker_ids"])
            s += 0.01 * rng2.random()
            sc[k] = (1 if hard else 0, s, pos[k])
        return sorted(idx, key=lambda k: sc[k])

    def push(i, depth):
        if depth > 0 and (step.exhausted() or depth > 12):
            return False
        opts = step.options(i)
        here_dist = dists[i]
        for k in option_order(i, opts, depth):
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

    rankpos = {a: r for r, a in enumerate(order)}
    planned_seq = [i for i in order if i in pref]
    rest = [i for i in order if i not in pref]
    rest.sort(key=lambda i: (1 if states[i]["at_goal"] else 0, -states[i]["elapsed"], tie[i], rankpos[i]))
    seq = planned_seq + rest
    for i in seq:
        if step.assigned(i) is None and not push(i, 0):
            here = step.pose(i)
            ok, blockers = step.check(i, here)
            if not ok or blockers:
                return
            step.assign(i, here)
