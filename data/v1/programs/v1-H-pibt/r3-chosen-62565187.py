# v1-H-pibt-r3: program 625651873f8ead5b (chosen on validation: 14 of 45 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

STATE = {}

HOLD = 16
CAP = 4000
FULL_CAP = 6000
MAX_REPAIR = 2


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
        STATE["meta"] = {"last_full": -1000, "err": 0, "nfull": 0}
    cnt = STATE["cnt"]
    plans = STATE["plans"]
    streak = STATE["streak"]
    fails = STATE["fails"]
    next_try = STATE["next_try"]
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

    def remaining(j):
        T0, ps = plans[j]
        k = t - T0
        if k >= len(ps):
            k = len(ps) - 1
        if k < 0:
            k = 0
        return list(ps[k:])

    def rebuild(keep, search, holdonly):
        table = tb.new_table()
        failed = []
        for i in keep:
            table.add_path(i, remaining(i))
        for i in holdonly:
            table.hold(i, pos_of[i], HOLD)
        for i in search:
            p = table.path(i, pos_of[i], CAP)
            if p:
                pl = [tuple(x) for x in p]
                if pl[0] != pos_of[i]:
                    plans.pop(i, None)
                    table.hold(i, pos_of[i], HOLD)
                    failed.append(i)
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
                failed.append(i)
        return failed

    def repair(i, at_goal):
        # re-plan agent i ignoring parked agents, then re-plan the parked ones around it
        parked = []
        moving = []
        for j in list(plans.keys()):
            if j == i:
                continue
            rem = remaining(j)
            if at_goal.get(j, False) and all(p == rem[0] for p in rem):
                parked.append(j)
            else:
                moving.append((j, rem))
        if not parked:
            return False
        table = tb.new_table()
        for j, rem in moving:
            table.add_path(j, rem)
        for j in range(n):
            if j != i and j not in plans:
                table.hold(j, pos_of[j], HOLD)
        p = table.path(i, pos_of[i], CAP)
        if not p:
            return False
        pl = [tuple(x) for x in p]
        if pl[0] != pos_of[i]:
            return False
        table.add_path(i, pl)
        newp = {i: pl}
        parked.sort(key=lambda j: (-view.agents[j]["area"], opos.get(j, n), j))
        for j in parked:
            q = table.path(j, pos_of[j], CAP)
            if not q:
                return False
            ql = [tuple(x) for x in q]
            if ql[0] != pos_of[j]:
                return False
            table.add_path(j, ql)
            newp[j] = ql
        for j, path in newp.items():
            plans[j] = (t, path)
            fails[j] = 0
            next_try[j] = t
        return True

    def attempt(seq, cap):
        table = tb.new_table()
        res = {}
        failed = []
        cost = 0
        for i in seq:
            p = table.path(i, pos_of[i], cap)
            pl = None
            if p:
                pl = [tuple(x) for x in p]
                if pl[0] != pos_of[i]:
                    pl = None
            if pl is not None:
                table.add_path(i, pl)
                res[i] = pl
                cost += len(pl)
            else:
                table.hold(i, pos_of[i], HOLD)
                failed.append(i)
                cost += 200
        return res, failed, cost

    def full_replan(seq0, max_att):
        rng2 = random.Random(t * 104729 + n * 13 + meta["nfull"])
        best = None
        seq = list(seq0)
        seen = set()
        for a in range(max_att):
            key = tuple(seq)
            if key in seen:
                rest = seq[1:]
                rng2.shuffle(rest)
                seq = [seq[0]] + rest
                key = tuple(seq)
            seen.add(key)
            res, failed, cost = attempt(seq, FULL_CAP)
            sc = (len(failed), cost)
            if best is None or sc < best[0]:
                best = (sc, res, failed)
            if not failed:
                break
            fs = set(failed)
            seq = failed + [i for i in seq if i not in fs]
        plans.clear()
        _, res, failed = best
        for i, pl in res.items():
            plans[i] = (t, pl)
            fails[i] = 0
            next_try[i] = t
        for i in failed:
            f = fails.get(i, 0) + 1
            fails[i] = f
            next_try[i] = t + min(1 + 2 * f, 12)
        return list(failed)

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
            if off:
                ms = max(streak[i] for i in off)
                cool = 12 + min(meta["nfull"], 20)
                try:
                    failed = []
                    if not plans and meta["nfull"] == 0:
                        meta["last_full"] = t
                        meta["nfull"] += 1
                        seq = sorted(range(n), key=lambda i: (
                            1 if at_goal[i] else 0,
                            -view.agents[i]["area"],
                            -view.agents[i]["start_dist"],
                            opos.get(i, n)))
                        failed = full_replan(seq, 6 if n <= 50 else 4)
                    elif t > 0 and ms >= 10 and t - meta["last_full"] >= cool:
                        meta["last_full"] = t
                        meta["nfull"] += 1
                        seq = sorted(range(n), key=lambda i: (
                            1 if at_goal[i] else 0, -streak.get(i, 0),
                            opos.get(i, n)))
                        failed = full_replan(seq, 4)
                    else:
                        cand = [i for i in off if next_try.get(i, 0) <= t]
                        if cand:
                            cand.sort(key=lambda i: (
                                1 if at_goal[i] else 0, -streak.get(i, 0),
                                opos.get(i, n)))
                            cs = set(cand)
                            keep = [i for i in range(n) if i in plans]
                            holdonly = [i for i in off if i not in cs]
                            failed = rebuild(keep, cand, holdonly)
                    nrep = 0
                    for i in failed:
                        if nrep >= MAX_REPAIR:
                            break
                        if at_goal.get(i, False) or i in plans:
                            continue
                        nrep += 1
                        repair(i, at_goal)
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
