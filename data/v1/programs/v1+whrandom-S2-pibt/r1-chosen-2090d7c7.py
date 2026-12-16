# v1+whrandom-S2-pibt-r1: program 2090d7c762863553 (chosen on validation: 37 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

STATE = {}


def generate(order, step, view):
    n, t, st = step.n_agents, step.time, STATE
    HOLD, CAP, STALL, SOFT_CAP, HARD_CAP = 3, 10000, 25, 150, 350
    VW = 2

    key = (view.n_agents, view.width, view.height,
           tuple(tuple(a["start"]) for a in view.agents),
           tuple(tuple(a["goal"]) for a in view.agents))
    if st.get("key") != key or t < st.get("last_t", -1):
        st.clear()
        st.update(key=key, plans={}, prio=[], T=-10 ** 9, boost={}, gap=4,
                  count=0, best_ag=-1, best_sd=10 ** 12, prog_t=t,
                  visits={}, stalls=0)
    st["last_t"] = t
    plans, boost, visits = st["plans"], st["boost"], st["visits"]

    cur = [tuple(step.pose(i)) for i in range(n)]
    states = [step.state(i) for i in range(n)]

    # ---- visit counts (anti-oscillation memory) ----
    for i in range(n):
        if states[i]["at_goal"]:
            if i in visits:
                del visits[i]
            continue
        vi = visits.setdefault(i, {})
        vi[cur[i]] = vi.get(cur[i], 0) + 1
        if len(vi) > 400:
            vi.clear()

    def vcount(i, pose):
        vi = visits.get(i)
        return vi.get(pose, 0) if vi else 0

    # ---- progress tracking ----
    ag = sum(1 for s in states if s["at_goal"])
    sd = sum(min(s["dist"], 10 ** 6) for s in states)
    if ag > st["best_ag"] or sd < st["best_sd"]:
        st["best_ag"] = max(st["best_ag"], ag)
        st["best_sd"] = min(st["best_sd"], sd)
        st["prog_t"] = t

    def planned_pose(i, when):
        T0, p = plans[i]
        k = when - T0
        return p[k] if k < len(p) else p[-1]

    dev = False
    for i in list(plans):
        if planned_pose(i, t) != cur[i]:
            del plans[i]
            dev = True

    def plan_seq(seq):
        planned, porder, failed = {}, [], []
        try:
            for i in seq:
                tbl = view.toolbox.new_table()
                for j in porder:
                    tbl.add_path(j, planned[j])
                for j in range(n):
                    if j != i and j not in planned:
                        tbl.hold(j, cur[j], HOLD)
                path = tbl.path(i, cur[i], CAP)
                if path:
                    planned[i] = [tuple(p) for p in path]
                    porder.append(i)
                else:
                    failed.append(i)
            # retry pass: failed agents now see the real paths of later agents
            if failed and len(failed) < n:
                still = []
                for i in failed:
                    tbl = view.toolbox.new_table()
                    for j in porder:
                        tbl.add_path(j, planned[j])
                    for j in range(n):
                        if j != i and j not in planned:
                            tbl.hold(j, cur[j], HOLD)
                    path = tbl.path(i, cur[i], CAP)
                    if path:
                        planned[i] = [tuple(p) for p in path]
                        porder.append(i)
                    else:
                        still.append(i)
                failed = still
        except ValueError:
            pass
        return planned, porder, failed

    def score(res):
        planned, porder, failed = res
        busy = sum(1 for i in porder if not states[i]["at_goal"])
        return (len(porder), busy, -sum(len(planned[i]) for i in porder))

    def boost_seq():
        return sorted(range(n), key=lambda i: (-boost.get(i, 0),
                                               1 if states[i]["at_goal"] else 0,
                                               -states[i]["dist"], i))

    def elapsed_seq(seed, spread):
        rng = random.Random(seed)
        jit = [rng.random() * spread for _ in range(n)]
        return sorted(range(n), key=lambda i: (1 if states[i]["at_goal"] else 0,
                                               -(states[i]["elapsed"] + jit[i]), i))

    def commit(planned, porder):
        plans.clear()
        for i in porder:
            plans[i] = (t, planned[i])
        st["prio"] = porder
        st["T"] = t
        st["count"] += 1
        st["gap"] = (4 + min(st["count"], 150) // 10) if porder else 25

    def replan():
        tries = 3 if st["count"] < 100 else 2
        best = None
        for k in range(tries):
            res = plan_seq(boost_seq())
            for f in res[2]:
                boost[f] = boost.get(f, 0) + 1
            if best is None or score(res) > score(best):
                best = res
            if not res[2]:
                break
        commit(best[0], best[1])

    def stall_replan():
        st["stalls"] += 1
        s = st["stalls"]
        boost.clear()
        for i in list(visits):
            visits[i].clear()
        spread = 10.0 * s
        best = None
        for k in range(2):
            res = plan_seq(elapsed_seq(t * 7919 + s * 104729 + n + k * 31337,
                                       spread))
            if best is None or score(res) > score(best):
                best = res
            if not res[2]:
                break
        for f in best[2]:
            boost[f] = 1
        commit(best[0], best[1])

    constrained = list(step.constrained())
    unplanned_busy = any(i not in plans and not states[i]["at_goal"] for i in range(n))
    if not constrained and (dev or unplanned_busy or not plans):
        since = t - st["T"]
        if since >= st["gap"] and st["count"] < SOFT_CAP:
            replan()
        elif t - st["prog_t"] >= STALL and since >= 4 and st["count"] < HARD_CAP:
            stall_replan()
            st.update(prog_t=t, best_ag=ag, best_sd=sd)

    # ---- PIBT with plan following and anti-oscillation ranking ----
    def try_assign(i, pose, blockers, depth):
        m = step.mark()
        step.assign(i, pose)
        if push_all(blockers, depth):
            return True
        step.undo(m)
        return False

    def ranked(i, opts):
        base = step.rank(i, opts)
        pos = {k: r for r, k in enumerate(base)}
        if i in plans:
            return base

        def sc(k):
            o = opts[k]
            d = o["dist"] if o["dist"] < view.INF else 10 ** 6
            return (d + VW * vcount(i, o["pose"]) + o["blockers"], pos[k])
        return sorted(base, key=sc)

    def pibt(i, depth):
        opts = step.options(i)
        here = states[i]["dist"]
        for k in ranked(i, opts):
            o = opts[k]
            if depth > 0 and o["wait"]:
                continue
            ok, bl = step.check(i, o["pose"])
            if ok:
                if try_assign(i, o["pose"], bl, depth):
                    return True
            elif depth == 0 and o["dist"] < here and step.sweepers(i, o["pose"]):
                m = step.mark()
                out = step.clear(i, o["pose"])
                if out is not None and push_all(out, 0):
                    return True
                step.undo(m)
        return False

    def move(i, depth):
        if depth > 0 and step.exhausted():
            return False
        d = planned_pose(i, t + 1) if i in plans else None
        if d is not None:
            if not (depth > 0 and d == cur[i]):
                ok, bl = step.check(i, d)
                if ok and try_assign(i, d, bl, depth):
                    return True
            if depth == 0:
                ok, bl = step.check(i, cur[i])
                if ok and not bl:
                    step.assign(i, cur[i])
                    return True
        return pibt(i, depth)

    def push_all(agents, depth):
        for j in agents:
            if step.assigned(j) is None and not move(j, depth + 1):
                return False
        return True

    for i in constrained:
        push_all(step.blockers_of(i), 0)
    for i in list(st["prio"]):
        if i in plans and step.assigned(i) is None:
            move(i, 0)

    opos = {a: r for r, a in enumerate(order)}
    rest = sorted(order, key=lambda i: (1 if states[i]["at_goal"] else 0,
                                        -(states[i]["elapsed"] // 8),
                                        opos[i]))
    for i in rest:
        if step.assigned(i) is None and not move(i, 0):
            ok, bl = step.check(i, cur[i])
            if ok and not bl:
                step.assign(i, cur[i])
