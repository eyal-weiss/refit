# v1-H-pibt-r3: program f25eab9ff6b77e14 (most-covering on validation: 18 of 45 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

STATE = {}

HOLD = 16
CAP = 4000
CAP2 = 9000
FULL_CAP = 6000


def generate(order, step, view):
    n = step.n_agents
    t = step.time
    tb = view.toolbox
    sig = (view.n_agents, view.width, view.height,
           tuple(tuple(a["start"]) for a in view.agents))
    if STATE.get("sig") != sig or t < STATE.get("t", -1):
        STATE.clear()
        STATE["sig"] = sig
        STATE["cnt"] = {}
        STATE["t"] = -1
        STATE["plans"] = {}
        STATE["streak"] = {}
        STATE["fails"] = {}
        STATE["next_try"] = {}
        STATE["boost"] = {}
        STATE["meta"] = {"last_full": -1000, "err": 0, "first": 1, "nfull": 0}
    cnt = STATE["cnt"]
    plans = STATE["plans"]
    streak = STATE["streak"]
    fails = STATE["fails"]
    next_try = STATE["next_try"]
    boost = STATE["boost"]
    meta = STATE["meta"]

    pos_of = {}
    for i in range(n):
        pos_of[i] = tuple(step.pose(i))
    opos = {}
    for k, a in enumerate(order):
        opos[a] = k

    def plan_at(i, tt):
        T0, ps = plans[i]
        k = tt - T0
        if k < 0:
            return None
        if k >= len(ps):
            k = len(ps) - 1
        return ps[k]

    def rebuild(keep, search, holdonly):
        table = tb.new_table()
        for i in keep:
            T0, ps = plans[i]
            k = t - T0
            if k >= len(ps):
                k = len(ps) - 1
            table.add_path(i, list(ps[k:]))
        for i in holdonly:
            table.hold(i, pos_of[i], HOLD)
        for i in search:
            cap = CAP if fails.get(i, 0) == 0 else CAP2
            p = table.path(i, pos_of[i], cap)
            if p:
                pl = [tuple(x) for x in p]
                if pl[0] != pos_of[i]:
                    plans.pop(i, None)
                    table.hold(i, pos_of[i], HOLD)
                    continue
                table.add_path(i, pl)
                plans[i] = (t, pl)
                fails[i] = 0
                next_try[i] = t
            else:
                plans.pop(i, None)
                table.hold(i, pos_of[i], HOLD)
                f = fails.get(i, 0) + 1
                fails[i] = f
                next_try[i] = t + min(1 + 2 * f, 12)

    def attempt(seq):
        table = tb.new_table()
        newp = {}
        failed = []
        for i in seq:
            cap = FULL_CAP if fails.get(i, 0) == 0 else CAP2
            p = table.path(i, pos_of[i], cap)
            if p:
                pl = [tuple(x) for x in p]
                if pl[0] == pos_of[i]:
                    table.add_path(i, pl)
                    newp[i] = pl
                    continue
            failed.append(i)
            table.hold(i, pos_of[i], HOLD)
        return newp, failed

    def full_replan(at_goal, initial):
        if initial:
            seq = sorted(range(n), key=lambda i: (
                1 if at_goal[i] else 0, -boost.get(i, 0),
                -view.agents[i]["area"], -view.agents[i]["start_dist"],
                opos.get(i, n)))
            max_att = 5 if n <= 50 else 3
        else:
            seq = sorted(range(n), key=lambda i: (
                1 if at_goal[i] else 0, -boost.get(i, 0), -streak.get(i, 0),
                -view.agents[i]["area"], opos.get(i, n)))
            max_att = 3
        rng2 = random.Random(t * 104729 + n * 13 + meta["nfull"])
        seen = set()
        best = None
        for a in range(max_att):
            key = tuple(seq)
            if key in seen:
                rest = seq[1:]
                rng2.shuffle(rest)
                seq = [seq[0]] + rest
                key = tuple(seq)
            seen.add(key)
            newp, failed = attempt(seq)
            ng = sum(1 for i in failed if not at_goal[i])
            tot = sum(len(v) for v in newp.values())
            score = (ng, len(failed), tot)
            if best is None or score < best[0]:
                best = (score, newp, failed)
            if not failed:
                break
            for i in failed:
                boost[i] = min(boost.get(i, 0) + 1, 50)
            fs = set(failed)
            seq = list(failed) + [i for i in seq if i not in fs]
        _, newp, failed = best
        plans.clear()
        for i, pl in newp.items():
            plans[i] = (t, pl)
            fails[i] = 0
            next_try[i] = t
        for i in failed:
            f = fails.get(i, 0) + 1
            fails[i] = f
            next_try[i] = t + min(1 + 2 * f, 12)

    if t != STATE["t"]:
        STATE["t"] = t
        at_goal = {}
        for i in range(n):
            st = step.state(i)
            at_goal[i] = bool(st["at_goal"])
            if st["at_goal"]:
                continue
            p = st["pose"]
            key = (i, p[0], p[1], p[2])
            cnt[key] = cnt.get(key, 0) + 1
        for i in list(plans.keys()):
            if plan_at(i, t) != pos_of[i]:
                del plans[i]
        for i in range(n):
            if i in plans:
                streak[i] = 0
            else:
                streak[i] = streak.get(i, 0) + 1
        if meta["err"] < 3:
            off = [i for i in range(n) if i not in plans]
            try:
                if meta["first"]:
                    meta["first"] = 0
                    meta["last_full"] = t
                    meta["nfull"] += 1
                    full_replan(at_goal, True)
                elif off:
                    offng = [i for i in off if not at_goal[i]]
                    ms = max([streak[i] for i in offng] + [0])
                    cool = 10 + min(meta["nfull"], 20) // 2
                    if ms >= 8 and t - meta["last_full"] >= cool:
                        meta["last_full"] = t
                        meta["nfull"] += 1
                        full_replan(at_goal, False)
                    else:
                        cand = [i for i in off if next_try.get(i, 0) <= t]
                        if cand:
                            cand.sort(key=lambda i: (
                                1 if at_goal[i] else 0, -boost.get(i, 0),
                                -streak.get(i, 0), opos.get(i, n)))
                            cs = set(cand)
                            keep = [i for i in range(n) if i in plans]
                            holdonly = [i for i in off if i not in cs]
                            rebuild(keep, cand, holdonly)
            except Exception:
                plans.clear()
                meta["err"] += 1

    nxt_map = {}
    for i in list(plans.keys()):
        if plan_at(i, t) == pos_of[i]:
            q = plan_at(i, t + 1)
            if q is not None:
                nxt_map[i] = q

    max_off_streak = 0
    for i in range(n):
        if i not in plans:
            s = streak.get(i, 0)
            if s > max_off_streak:
                max_off_streak = s
    if max_off_streak >= 25:
        for i in list(nxt_map.keys()):
            T0, ps = plans[i]
            if t + 1 - T0 >= len(ps) - 1 and nxt_map[i] == pos_of[i]:
                del nxt_map[i]

    avoid = {}
    for i, q in nxt_map.items():
        for c in view.cells(i, q):
            avoid[tuple(c)] = i
        if q[2] != pos_of[i][2]:
            for c in view.cells(i, pos_of[i]):
                avoid.setdefault(tuple(c), i)

    failed_follow = set()

    rng = random.Random(t * 7919 + view.n_agents * 31 + 17)
    INF = view.INF
    W = 0.6
    MAX_DEPTH = 10

    def ranked(i, opts, depth):
        base = step.rank(i, opts)
        pos = {}
        for r, k in enumerate(base):
            pos[k] = r
        nn = len(opts)
        scored = []
        for k, o in enumerate(opts):
            if depth > 0 and o["wait"]:
                continue
            p = tuple(o["pose"])
            d = o["dist"]
            if d >= INF:
                s = 1e6
            else:
                pen = 0.0 if d == 0 else W * cnt.get((i, p[0], p[1], p[2]), 0)
                s = d + pen
            if avoid:
                for c in view.cells(i, p):
                    ow = avoid.get(tuple(c))
                    if ow is not None and ow != i and ow not in failed_follow \
                            and step.assigned(ow) is None:
                        s += 25
                        break
            if depth > 0:
                s += 0.4 * o["blockers"]
            else:
                s += 0.15 * o["blockers"]
            s += 0.01 * pos.get(k, nn) + rng.random() * 0.001
            scored.append((s, k))
        scored.sort()
        return [k for _, k in scored]

    def push(i, depth):
        if depth > 0 and (step.exhausted() or depth > MAX_DEPTH):
            return False
        opts = step.options(i)
        here_dist = step.state(i)["dist"]
        ks = ranked(i, opts, depth)
        first = True
        for k in ks:
            o = opts[k]
            ok, blockers = step.check(i, o["pose"])
            if not ok:
                if depth == 0 and o["turn"] and (o["dist"] < here_dist or first) \
                        and not step.exhausted():
                    sw = step.sweepers(i, o["pose"])
                    if sw:
                        m = step.mark()
                        out = step.clear(i, o["pose"])
                        if out is not None and push_all(out, 0):
                            return True
                        step.undo(m)
                first = False
                continue
            first = False
            m = step.mark()
            step.assign(i, o["pose"])
            if not blockers or push_all(blockers, depth):
                return True
            step.undo(m)
            if depth > 0 and step.exhausted():
                return False
        return False

    def push_all(agents, depth):
        for j in agents:
            if step.assigned(j) is None and not push(j, depth + 1):
                return False
        return True

    def follow(i):
        a = step.assigned(i)
        if a is not None:
            return tuple(a) == nxt_map.get(i)
        if i in failed_follow or i not in nxt_map:
            return False
        nxt = nxt_map[i]
        ok, bl = step.check(i, nxt)
        if not ok:
            failed_follow.add(i)
            return False
        m = step.mark()
        step.assign(i, nxt)
        for b in bl:
            if step.assigned(b) is not None:
                continue
            if b in nxt_map and b not in failed_follow:
                if follow(b):
                    continue
            if step.exhausted():
                step.undo(m)
                failed_follow.add(i)
                return False
            if push(b, 1):
                continue
            step.undo(m)
            failed_follow.add(i)
            return False
        return True

    for i in step.constrained():
        bl = step.blockers_of(i)
        if bl:
            m = step.mark()
            if not push_all(bl, 0):
                step.undo(m)

    for i in order:
        if i in nxt_map and step.assigned(i) is None:
            follow(i)

    for i in order:
        if step.assigned(i) is not None:
            continue
        if push(i, 0):
            continue
        here = step.pose(i)
        ok, blockers = step.check(i, here)
        if ok and not blockers:
            step.assign(i, here)
