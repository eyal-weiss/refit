# v1+whrandom-S1-pibt-r1: program 6f7e43824df7b6aa (most-covering on validation: 49 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

S = {}


def generate(order, step, view):
    tb = view.toolbox
    n = step.n_agents
    T = step.time
    W = 40
    RETRY = 3
    STAG = 40
    STAG_GAP = 25

    sig = (n, tuple(tuple(view.agents[i]["start"]) for i in range(min(n, 8))))
    if T == 0 or S.get("sig") != sig or S.get("last_T", -1) >= T:
        S.clear()
        S["sig"] = sig
        S["prio"] = sorted(range(n), key=lambda i: -view.agents[i]["start_dist"])
        S["plans"] = {}
        S["fail"] = [0] * n
        S["last_try"] = [-1000] * n
        S["last_full"] = -1000
        S["init"] = False
        S["loose"] = set()
        S["best_cnt"] = -1
        S["last_prog"] = T
        S["last_stag"] = -1000
        S["stag_n"] = 0
    S["last_T"] = T
    plans = S["plans"]
    fail = S["fail"]
    last_try = S["last_try"]
    loose = S["loose"]

    atg = [bool(step.state(i)["at_goal"]) for i in range(n)]
    cnt = sum(atg)
    if cnt > S["best_cnt"]:
        S["best_cnt"] = cnt
        S["last_prog"] = T

    def remaining(i):
        T0, p = plans[i]
        idx = T - T0
        if idx < 0:
            return None
        if idx >= len(p):
            idx = len(p) - 1
        if tuple(step.pose(i)) != tuple(p[idx]):
            return None
        return p[idx:]

    def full_replan(prio, cap):
        table = tb.new_table()
        newplans = {}
        failed = []
        for i in prio:
            pose = tuple(step.pose(i))
            p = table.path(i, pose, cap)
            if p:
                try:
                    table.add_path(i, p)
                except ValueError:
                    pass
                newplans[i] = (T, [tuple(q) for q in p])
            else:
                failed.append(i)
                try:
                    table.hold(i, pose, W)
                except ValueError:
                    pass
        return newplans, failed

    def adopt(newplans, failed, prio):
        plans.clear()
        plans.update(newplans)
        loose.clear()
        S["prio"] = list(prio)
        for i in range(n):
            if i in newplans:
                fail[i] = 0
            last_try[i] = T
        for i in failed:
            fail[i] += 1
        S["last_full"] = T

    # ---------- planning ----------
    if not S["init"]:
        S["init"] = True
        prio0 = list(S["prio"])
        prio_area = sorted(range(n), key=lambda i: (-view.agents[i]["area"],
                                                    -view.agents[i]["start_dist"], i))
        best = None
        newplans, failed = full_replan(prio0, 20000)
        best = (newplans, failed, prio0)
        if failed and prio_area != prio0:
            np2, f2 = full_replan(prio_area, 20000)
            if len(f2) < len(best[1]):
                best = (np2, f2, prio_area)
        attempt = 0
        while best[1] and attempt < 2:
            attempt += 1
            fs = set(best[1])
            prio = list(best[1]) + [i for i in best[2] if i not in fs]
            np3, f3 = full_replan(prio, 20000)
            if len(f3) < len(best[1]):
                best = (np3, f3, prio)
            else:
                break
        adopt(best[0], best[1], best[2])
    elif (T - S["last_prog"] >= STAG and T - S["last_stag"] >= STAG_GAP
          and cnt < n):
        S["last_stag"] = T
        S["stag_n"] += 1
        rng = random.Random(T * 7919 + S["stag_n"] * 104729 + n)
        prio_old = S["prio"]
        notg = [i for i in prio_old if not atg[i]]
        isg = [i for i in prio_old if atg[i]]
        best = None
        for attempt in range(3):
            if attempt == 0 and S["stag_n"] % 2 == 1:
                ng = sorted(notg, key=lambda i: (-fail[i], -step.state(i)["dist"]))
            elif attempt == 1:
                ng = sorted(notg, key=lambda i: (-view.agents[i]["area"], -fail[i],
                                                 -step.state(i)["dist"], i))
            else:
                ng = list(notg)
                rng.shuffle(ng)
            newprio = ng + isg
            newplans, failed = full_replan(newprio, 10000)
            if best is None or len(failed) < len(best[1]):
                best = (newplans, failed, newprio)
            if not failed:
                break
        adopt(best[0], best[1], best[2])
    else:
        prio = S["prio"]
        ontrack = {}
        for i in list(plans.keys()):
            r = remaining(i)
            if r is None:
                del plans[i]
                loose.discard(i)
                last_try[i] = -1000
            else:
                ontrack[i] = r
        for i in list(loose):
            if i not in plans:
                loose.discard(i)
        stuck = [i for i in prio if i not in ontrack and fail[i] >= 3]
        if stuck and T - S["last_full"] >= 15:
            ss = set(stuck)
            stuck.sort(key=lambda i: -fail[i])
            newprio = stuck + [i for i in prio if i not in ss]
            newplans, failed = full_replan(newprio, 10000)
            if failed:
                fs = set(failed)
                prio2 = stuck + [i for i in failed if i not in ss] + \
                    [i for i in newprio if i not in ss and i not in fs]
                np2, f2 = full_replan(prio2, 10000)
                if len(f2) < len(failed):
                    newplans, failed, newprio = np2, f2, prio2
            adopt(newplans, failed, newprio)
        else:
            need = [i for i in prio if i not in ontrack and T - last_try[i] >= RETRY]
            if need:
                table = tb.new_table()
                for i in prio:
                    if i in ontrack:
                        try:
                            table.add_path(i, ontrack[i])
                        except ValueError:
                            pass
                needset = set(need)
                for i in prio:
                    if i not in ontrack and i not in needset:
                        try:
                            table.hold(i, tuple(step.pose(i)), W)
                        except ValueError:
                            pass
                fresh = []
                lt = [None]

                def get_lt():
                    if lt[0] is None:
                        t2 = tb.new_table()
                        for j in prio:
                            if j in ontrack and len(ontrack[j]) > 1:
                                try:
                                    t2.add_path(j, ontrack[j])
                                except ValueError:
                                    pass
                        for j in fresh:
                            pj = plans[j][1]
                            if len(pj) > 1:
                                try:
                                    t2.add_path(j, pj)
                                except ValueError:
                                    pass
                        lt[0] = t2
                    return lt[0]

                for i in need:
                    pose = tuple(step.pose(i))
                    p = table.path(i, pose, 10000)
                    last_try[i] = T
                    if p:
                        p = [tuple(q) for q in p]
                        try:
                            table.add_path(i, p)
                        except ValueError:
                            pass
                        plans[i] = (T, p)
                        loose.discard(i)
                        fail[i] = 0
                        fresh.append(i)
                        if lt[0] is not None and len(p) > 1:
                            try:
                                lt[0].add_path(i, p)
                            except ValueError:
                                pass
                    else:
                        fail[i] += 1
                        lp = None
                        if fail[i] >= 2:
                            lp = get_lt().path(i, pose, 10000)
                        if lp and len(lp) > 1:
                            lp = [tuple(q) for q in lp]
                            plans[i] = (T, lp)
                            loose.add(i)
                            fresh.append(i)
                            try:
                                table.add_path(i, lp)
                            except ValueError:
                                pass
                            try:
                                lt[0].add_path(i, lp)
                            except ValueError:
                                pass
                        else:
                            try:
                                table.hold(i, pose, W)
                            except ValueError:
                                pass

    # ---------- execution ----------
    live = {}
    for i in plans:
        T0, p = plans[i]
        idx = T - T0
        if 0 <= idx and tuple(step.pose(i)) == tuple(p[min(idx, len(p) - 1)]):
            live[i] = tuple(p[min(idx + 1, len(p) - 1)])

    def handle_blockers(agents, depth):
        for j in agents:
            if step.assigned(j) is not None:
                continue
            if j in live and exec_plan(j, depth + 1):
                continue
            if not push(j, depth + 1):
                return False
        return True

    def exec_plan(i, depth):
        if depth > 0 and step.exhausted():
            return False
        desired = live[i]
        if depth > 0 and desired == tuple(step.pose(i)):
            return False
        ok, bl = step.check(i, desired)
        if not ok:
            return False
        m = step.mark()
        step.assign(i, desired)
        if handle_blockers(bl, depth):
            return True
        step.undo(m)
        return False

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        here_dist = step.state(i)["dist"]
        for k in step.rank(i, opts):
            o = opts[k]
            if depth > 0 and o["wait"]:
                continue
            ok, blockers = step.check(i, o["pose"])
            if not ok:
                if depth == 0 and o["dist"] < here_dist and step.sweepers(i, o["pose"]):
                    m = step.mark()
                    out = step.clear(i, o["pose"])
                    if out is not None and handle_blockers(out, 0):
                        return True
                    step.undo(m)
                continue
            m = step.mark()
            step.assign(i, o["pose"])
            if handle_blockers(blockers, depth):
                return True
            step.undo(m)
        return False

    for i in step.constrained():
        if not handle_blockers(step.blockers_of(i), 0):
            return

    for i in S["prio"]:
        if i in loose and i in live and step.assigned(i) is None:
            if live[i] != tuple(step.pose(i)):
                exec_plan(i, 0)

    for i in S["prio"]:
        if i not in live or step.assigned(i) is not None:
            continue
        if exec_plan(i, 0):
            continue
        if not push(i, 0):
            here = tuple(step.pose(i))
            ok, bl = step.check(i, here)
            if ok and not bl:
                step.assign(i, here)

    for i in order:
        if step.assigned(i) is not None:
            continue
        here = tuple(step.pose(i))
        ok, bl = step.check(i, here)
        if ok and not bl:
            step.assign(i, here)
            continue
        if not push(i, 0):
            ok, bl = step.check(i, here)
            if ok and not bl:
                step.assign(i, here)
