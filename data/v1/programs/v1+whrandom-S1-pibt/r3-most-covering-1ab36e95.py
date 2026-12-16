# v1+whrandom-S1-pibt-r3: program 1ab36e95fa504fa2 (most-covering on validation: 50 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random
from collections import deque

STATE = {}


def generate(order, step, view):
    S = STATE
    t, n = step.time, step.n_agents
    if S.get("view") is not view or t < S.get("last", -1):
        S.clear()
        S.update(view=view, plans={}, fails=[0] * n, needfull=True,
                 lastfull=-100, lastmiss=-100, hist={}, hist_t=None,
                 prio=sorted(range(n), key=lambda a: -view.agents[a]["start_dist"]))
    S["last"] = t
    plans, fails, hist = S["plans"], S["fails"], S["hist"]
    tb = view.toolbox
    base_cap = max(1000, min(20000, 150000 // max(1, n)))

    def cur(i):
        return tuple(step.pose(i))

    def at_goal(i):
        return 1 if step.state(i)["at_goal"] else 0

    if S["hist_t"] != t:
        S["hist_t"] = t
        for i in range(n):
            st = step.state(i)
            dq = hist.get(i)
            if dq is None:
                dq = deque(maxlen=12)
                hist[i] = dq
            if st["at_goal"]:
                dq.clear()
            else:
                dq.append(tuple(st["pose"]))

    remaining = sum(1 for i in range(n) if not at_goal(i))
    endgame = remaining <= max(6, n // 5)

    def cap_of(i):
        if endgame:
            return 20000
        return min(20000, base_cap * (1 + 2 * fails[i]))

    def plan_at(i, tt):
        p = plans.get(i)
        if p is None or tt < p[0]:
            return None
        poses = p[1]
        return poses[min(tt - p[0], len(poses) - 1)]

    def priority_key():
        pos = {a: k for k, a in enumerate(S["prio"])}
        return lambda a: (-fails[a], at_goal(a), pos.get(a, n))

    def plan_into(table, agents, new, failed, count_fail):
        for i in agents:
            p = table.path(i, cur(i), cap_of(i))
            if p is None:
                failed.append(i)
                if count_fail:
                    fails[i] += 1
                continue
            table.add_path(i, p)
            new[i] = (t, [tuple(x) for x in p])

    def promote(failed):
        fs = set(failed)
        return failed + [a for a in S["prio"] if a not in fs]

    def plan_all():
        rng = random.Random(t * 7919 + n)
        best, best_failed = None, None
        attempts = 3 if endgame else 2
        for attempt in range(attempts):
            seq = sorted(range(n), key=priority_key())
            if attempt > 0:
                bf = set(best_failed)
                head = [a for a in seq if fails[a] > 0 and a in bf]
                hs = set(head)
                rest = [a for a in seq if a not in hs]
                rng.shuffle(rest)
                rest.sort(key=at_goal)
                seq = head + rest
            new, failed = {}, []
            plan_into(tb.new_table(), seq, new, failed, False)
            if best is None or len(failed) < len(best_failed):
                best, best_failed = new, failed
            if not failed:
                break
            for a in failed:
                fails[a] += 1
            fs = set(failed)
            S["prio"] = failed + [a for a in seq if a not in fs]
        plans.clear()
        plans.update(best)
        S["lastfull"] = t
        S["needfull"] = bool(best_failed)

    def plan_some(todo):
        todo = set(todo)
        table, new = tb.new_table(), {}
        for i, (T0, poses) in list(plans.items()):
            k = t - T0
            if i in todo or k < 0 or poses[min(k, len(poses) - 1)] != cur(i):
                todo.add(i)
                continue
            suffix = poses[k:] if k < len(poses) else [poses[-1]]
            table.add_path(i, suffix)
            new[i] = (t, suffix)
        failed = []
        plan_into(table, sorted(todo, key=priority_key()), new, failed, True)
        plans.clear()
        plans.update(new)
        if failed:
            S["needfull"] = True
            S["prio"] = promote(failed)

    # ---- planning ----
    if n <= 40:
        period = 4
    elif endgame:
        period = 5
    else:
        period = 10
    if not plans:
        if t - S["lastfull"] >= 1:
            plan_all()
    elif S["needfull"] and t - S["lastfull"] >= period:
        plan_all()
    else:
        todo = [i for i in plans if plan_at(i, t) != cur(i)]
        missing = [i for i in range(n) if i not in plans]
        if missing and t - S["lastmiss"] >= 3:
            todo += missing
            S["lastmiss"] = t
        if todo:
            plan_some(todo)

    # ---- execution (PIBT with pushing) ----
    def ranked(i):
        opts = step.options(i)
        rk = list(step.rank(i, opts))
        if plan_at(i, t) == cur(i):
            q = plan_at(i, t + 1)
            if q is not None:
                for idx, k in enumerate(rk):
                    if tuple(opts[k]["pose"]) == q:
                        rk.insert(0, rk.pop(idx))
                        return opts, rk
        dq = hist.get(i)
        if dq and not step.state(i)["at_goal"]:
            pos = {k: idx for idx, k in enumerate(rk)}

            def key(k):
                o = opts[k]
                rc = dq.count(tuple(o["pose"]))
                return (o["dist"] + 0.6 * rc + 0.15 * o["blockers"], pos[k])
            rk.sort(key=key)
        return opts, rk

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts, rk = ranked(i)
        here_dist = step.state(i)["dist"]
        for k in rk:
            o = opts[k]
            if depth > 0 and o["wait"]:
                continue
            ok, blockers = step.check(i, o["pose"])
            if not ok:
                if (depth == 0 and o["turn"] and o["dist"] < here_dist
                        and step.sweepers(i, o["pose"])):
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

    on_plan = [i for i in order if plan_at(i, t) == cur(i)]
    on_set = set(on_plan)
    rest = [i for i in order if i not in on_set]
    rest_np = [i for i in rest if not at_goal(i)]
    rest_g = [i for i in rest if at_goal(i)]
    if endgame and rest_np:
        # stuck agents without a valid plan may push agents parked at goals
        moving = [i for i in on_plan if not at_goal(i)]
        parked = [i for i in on_plan if at_goal(i)]
        seq = moving + rest_np + parked + rest_g
    else:
        seq = on_plan + rest_np + rest_g
    for i in seq:
        if step.assigned(i) is None and not push(i, 0):
            here = cur(i)
            ok, blockers = step.check(i, here)
            if ok and not blockers:
                step.assign(i, here)
