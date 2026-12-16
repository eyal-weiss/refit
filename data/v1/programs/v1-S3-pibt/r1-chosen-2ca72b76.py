# v1-S3-pibt-r1: program 2ca72b761444e567 (chosen on validation: 21 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

STATE = {}


def generate(order, step, view):
    S = STATE
    n = view.n_agents
    t = step.time
    W = 6
    FULL_INT = 6
    CAP = 8000
    RCAP = 4000
    FAIL_COST = 20
    BUDGET = 100000
    tb = view.toolbox

    sig = (n, view.width, view.height,
           tuple(tuple(a["start"]) for a in view.agents),
           tuple(tuple(a["goal"]) for a in view.agents))
    if S.get("sig") != sig or t < S.get("t", -1):
        S.clear()
        S["sig"] = sig
        S["plans"] = {}
        S["held"] = set()
        S["work"] = 0
        S["cool"] = 0
        S["last_full"] = -10 ** 9
        S["stuck"] = 0
        S["visits"] = {}
        S["first"] = True
        S["prio"] = sorted(range(n), key=lambda i: (-view.agents[i]["area"],
                                                    -view.agents[i]["start_dist"], i))
    S["t"] = t
    visits = S["visits"]
    for i in range(n):
        key = (i, tuple(step.pose(i)))
        visits[key] = visits.get(key, 0) + 1

    # ---------------- PIBT fallback ----------------
    def ranked(i, opts):
        base = step.rank(i, opts)
        pos = {k: r for r, k in enumerate(base)}
        return sorted(base, key=lambda k: (
            opts[k]["dist"] + 0.3 * min(visits.get((i, tuple(opts[k]["pose"])), 0), 10),
            pos[k]))

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        here_dist = step.state(i)["dist"]
        for k in ranked(i, opts):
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

    def run_pibt():
        for i in step.constrained():
            if not push_all(step.blockers_of(i), 0):
                return
        for i in order:
            if step.assigned(i) is None and not push(i, 0):
                here = step.pose(i)
                ok, blockers = step.check(i, here)
                if not ok or blockers:
                    return
                step.assign(i, here)

    if step.constrained():
        run_pibt()
        return

    poses = {i: tuple(step.pose(i)) for i in range(n)}
    plans = S["plans"]

    def ppose(i, tt):
        t0, p = plans[i]
        k = tt - t0
        if k < 0:
            k = 0
        if k >= len(p):
            k = len(p) - 1
        return p[k]

    def remaining(i):
        t0, p = plans[i]
        k = max(0, t - t0)
        if k >= len(p):
            return [p[-1]]
        return p[k:]

    # invalidate plans that diverged
    invalid_now = []
    for i in list(plans.keys()):
        if ppose(i, t) != poses[i]:
            del plans[i]
            invalid_now.append(i)

    def get_path(table, i, cap):
        p = table.path(i, poses[i], cap)
        if p is None or len(p) == 0:
            S["work"] += FAIL_COST
            return None
        S["work"] += 1
        return [tuple(q) for q in p]

    # ---------------- full prioritised replan ----------------
    def attempt(prio, pre):
        table = tb.new_table()
        for h in pre:
            table.hold(h, poses[h], W)
        pl = {}
        failed = []
        for i in prio:
            if i in pre:
                continue
            p = get_path(table, i, CAP)
            if p is None:
                failed.append(i)
                table.hold(i, poses[i], W)
            else:
                table.add_path(i, p)
                pl[i] = p
        return pl, failed

    def full_replan():
        S["last_full"] = t
        R = 8 if S["first"] else 3
        S["first"] = False
        prio = list(S["prio"])
        if S["stuck"] >= 2 and len(prio) > 2:
            rng = random.Random(t * 1000003 + n * 31 + S["stuck"])
            tail = prio[1:]
            rng.shuffle(tail)
            prio = prio[:1] + tail
        best = None
        for _ in range(R):
            pl, failed = attempt(prio, set())
            if best is None or len(failed) < len(best[1]):
                best = (pl, failed)
            if not failed or not pl:
                break
            fs = set(failed)
            prio = failed + [i for i in prio if i not in fs]
            if S["work"] >= BUDGET:
                break
        S["prio"] = prio
        pl, failed = best
        if not pl:
            return None
        held = set(failed)
        if failed:
            pl2, f2 = attempt(prio, held)
            if pl2:
                pl = pl2
                held = held | set(f2)
        return pl, held

    # ---------------- incremental repair ----------------
    def repair(bad):
        prio = S["prio"]
        keep = [i for i in prio if i in plans]
        badset = set(bad)

        def run(keep_list, todo, pre):
            table = tb.new_table()
            for h in pre:
                table.hold(h, poses[h], W)
            for i in keep_list:
                table.add_path(i, remaining(i))
            new = {}
            failed = []
            for i in todo:
                if i in pre:
                    continue
                if S["work"] >= BUDGET:
                    failed.append(i)
                    table.hold(i, poses[i], W)
                    continue
                p = get_path(table, i, RCAP)
                if p is None:
                    failed.append(i)
                    table.hold(i, poses[i], W)
                else:
                    table.add_path(i, p)
                    new[i] = p
            return new, failed

        todo = [i for i in prio if i in badset]
        new, failed = run(keep, todo, set())
        if failed:
            ht = tb.new_table()
            for h in failed:
                ht.hold(h, poses[h], W)
            conflicted = set()
            cand = [(i, remaining(i)) for i in keep] + list(new.items())
            for i, path in cand:
                path = list(path)
                while len(path) < W + 1:
                    path.append(path[-1])
                for k in range(W):
                    if not ht.step_ok(i, path[k], path[k + 1], k):
                        conflicted.add(i)
                        break
            if conflicted and S["work"] < BUDGET:
                pre = set(failed)
                keep2 = [i for i in keep if i not in conflicted]
                for i in conflicted:
                    if i in plans:
                        del plans[i]
                todo2 = [i for i in prio if (i in badset or i in conflicted) and i not in pre]
                new, failed2 = run(keep2, todo2, pre)
                failed = list(pre) + failed2
        for i, p in new.items():
            plans[i] = (t, p)
        S["held"] = set(failed)

    try:
        if S["work"] < BUDGET:
            if not plans:
                if t >= S["cool"]:
                    res = full_replan()
                    if res is None:
                        S["cool"] = t + 5
                        S["held"] = set()
                    else:
                        pl, held = res
                        plans.clear()
                        for i, p in pl.items():
                            plans[i] = (t, p)
                        S["held"] = held
            else:
                bad = [i for i in S["prio"] if i not in plans]
                if bad and (invalid_now or t % 2 == 0):
                    repair(bad)
                if S["held"] and t - S["last_full"] >= FULL_INT and S["work"] < BUDGET:
                    res = full_replan()
                    if res is not None:
                        pl, held = res
                        if len(held) <= len(S["held"]):
                            if held and held == S["held"]:
                                S["stuck"] += 1
                            plans.clear()
                            for i, p in pl.items():
                                plans[i] = (t, p)
                            S["held"] = held
                        else:
                            S["stuck"] += 1
                if not S["held"]:
                    S["stuck"] = 0
    except Exception:
        S["cool"] = t + 3

    S["held"] = set(i for i in S["held"] if i not in plans)
    held = S["held"]

    if not plans:
        run_pibt()
        return

    def nxt(i):
        return ppose(i, t + 1)

    def assign_planned(i):
        if step.assigned(i) is not None:
            return True
        target = nxt(i)
        ok, bl = step.check(i, target)
        if not ok:
            return False
        m = step.mark()
        step.assign(i, target)
        for j in bl:
            if step.assigned(j) is not None:
                continue
            if j in plans:
                if not assign_planned(j):
                    step.undo(m)
                    return False
            else:
                if not push(j, 1):
                    step.undo(m)
                    return False
        return True

    for _ in range(2):
        for i in S["prio"]:
            if i in plans and step.assigned(i) is None:
                assign_planned(i)
    for i in S["prio"]:
        if i in plans or step.assigned(i) is not None:
            continue
        if S["work"] >= BUDGET and i not in held:
            if push(i, 0):
                continue
        here = step.pose(i)
        ok, bl = step.check(i, here)
        if ok and not bl:
            step.assign(i, here)
