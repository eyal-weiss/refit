# v1-S3-pibt-r3: program fa32ca306dd96d04 (chosen on validation: 19 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

_STATE = {}


def generate(order, step, view):
    n = view.n_agents
    key = (n, view.width, view.height,
           tuple(tuple(view.agents[i]["start"]) for i in range(n)),
           tuple(tuple(view.agents[i]["goal"]) for i in range(n)))
    t = step.time
    st = _STATE.get(key)
    if st is None or t < st["last_t"]:
        _STATE.clear()
        st = {"T": None, "plans": {}, "prio": None, "last_full": -10 ** 9,
              "last_t": t, "full_fails": 0, "table": None, "retry": {},
              "fcount": {}, "visits": {}, "exec_order": [],
              "best": None, "best_t": t}
        _STATE[key] = st
    st["last_t"] = t
    tb = view.toolbox
    visits = st["visits"]
    CAP = 15000
    HOLD = 3
    for i in range(n):
        kv = (i, tuple(step.pose(i)))
        visits[kv] = visits.get(kv, 0) + 1

    def default_prio():
        return sorted(range(n), key=lambda i: (-view.agents[i]["area"],
                                               -step.state(i)["dist"], i))

    def build_table(planned, exclude):
        table = tb.new_table()
        for a, p in planned.items():
            table.add_path(a, p)
        for j in range(n):
            if j != exclude and j not in planned:
                try:
                    table.hold(j, tuple(step.pose(j)), HOLD)
                except Exception:
                    pass
        return table

    def plan_seq(base, seq):
        planned = dict(base)
        failed = []
        for i in seq:
            table = build_table(planned, i)
            p = tuple(step.pose(i))
            path = table.path(i, p, CAP)
            ok = False
            if path is not None:
                path = [tuple(q) for q in path]
                if path and path[0] == p:
                    ok = True
            if ok:
                planned[i] = path
            else:
                failed.append(i)
        table = build_table(planned, -1)
        return planned, failed, table

    def mark_fail(i):
        c = st["fcount"].get(i, 0) + 1
        st["fcount"][i] = c
        st["retry"][i] = t + min(16, 2 ** c)

    def full_replan(current_count, force_prio=None):
        prio = force_prio if force_prio is not None else st["prio"]
        if prio is None or len(prio) != n:
            prio = default_prio()
        rng = random.Random(t * 7919 + n * 31 + 17)
        best = None
        for attempt in range(4):
            plans, failed, table = plan_seq({}, prio)
            if best is None or len(plans) > len(best[0]):
                best = (plans, table, prio, list(failed))
            if not failed:
                break
            fs = set(failed)
            rest = [i for i in prio if i not in fs]
            if attempt >= 1:
                rng.shuffle(failed)
            prio = failed + rest
        st["prio"] = prio
        st["last_full"] = t
        plans, table, bprio, bfailed = best
        if len(plans) < n:
            st["full_fails"] += 1
        else:
            st["full_fails"] = 0
        if current_count is not None and len(plans) < current_count:
            return False
        st["plans"] = plans
        st["table"] = table
        st["T"] = t
        st["exec_order"] = [i for i in bprio if i in plans]
        for i in plans:
            st["fcount"][i] = 0
            st["retry"].pop(i, None)
        for i in bfailed:
            mark_fail(i)
        return True

    def incremental(to_plan, devs):
        old = st["plans"]
        idx0 = t - st["T"]
        prio = st["prio"]
        if prio is None or len(prio) != n:
            prio = default_prio()
            st["prio"] = prio
        base = {}
        for i in prio:
            if i in old:
                p = old[i]
                base[i] = p[min(idx0, len(p) - 1):]
        pos = {a: k for k, a in enumerate(prio)}
        seq = sorted(to_plan, key=lambda a: (1 if a in devs else 0, pos.get(a, n)))
        newp, failed, table = plan_seq(base, seq)
        for i in seq:
            if i in newp:
                st["fcount"][i] = 0
                st["retry"].pop(i, None)
        for i in failed:
            mark_fail(i)
        st["plans"] = newp
        st["table"] = table
        st["T"] = t
        st["exec_order"] = [a for a in prio if a in newp]

    # ---------- stagnation detection ----------
    total = 0
    all_goal = True
    for i in range(n):
        s = step.state(i)
        total += s["dist"]
        if not s["at_goal"]:
            all_goal = False
    forced = False
    if st["best"] is None or total < st["best"]:
        st["best"] = total
        st["best_t"] = t
    elif not all_goal and t - st["best_t"] >= 60 and st["T"] is not None:
        rng2 = random.Random(t * 131 + n * 7 + 3)
        pr = default_prio()
        rng2.shuffle(pr)
        full_replan(None, pr)
        st["best_t"] = t
        st["best"] = total
        forced = True

    # ---------- plan maintenance ----------
    if st["T"] is None:
        full_replan(None)
    elif not forced:
        idx = t - st["T"]
        plans = st["plans"]
        dev = [i for i, p in plans.items()
               if tuple(step.pose(i)) != p[min(idx, len(p) - 1)]]
        for i in dev:
            del plans[i]
        devs = set(dev)
        to_plan = list(dev)
        devpos = [step.pose(i) for i in dev]
        for i in range(n):
            if i in plans or i in devs:
                continue
            due = st["retry"].get(i, -10 ** 9) <= t
            if not due and devpos:
                px, py = step.pose(i)[0], step.pose(i)[1]
                for q in devpos:
                    if abs(q[0] - px) + abs(q[1] - py) <= 6:
                        due = True
                        break
            if due:
                to_plan.append(i)
        if to_plan:
            incremental(to_plan, devs)
        missing = [i for i in range(n) if i not in st["plans"]]
        if missing:
            R = min(32, 4 * 2 ** st["full_fails"])
            if t - st["last_full"] >= R:
                full_replan(len(st["plans"]))

    plans = st["plans"]
    idx = t - st["T"]
    table = st["table"]
    exec_order = [i for i in st["exec_order"] if i in plans]
    parked = set()
    for i in exec_order:
        p = plans[i]
        if idx >= len(p) - 1 and step.state(i)["at_goal"]:
            parked.add(i)

    def future_conflict(i, pose):
        if table is None:
            return False
        try:
            cells = view.cells(i, pose)
            for dt in (1, 2):
                for (x, y) in cells:
                    occ = table.occupant(idx + dt, x, y)
                    if occ is not None and occ != i and occ in plans:
                        return True
        except Exception:
            return False
        return False

    def ranked(i, opts):
        base = step.rank(i, opts)
        keyd = {}
        for r, k in enumerate(base):
            o = opts[k]
            pose = tuple(o["pose"])
            d = o["dist"]
            pen = 0.0
            if d > 0:
                pen += 0.25 * min(visits.get((i, pose), 0), 12)
            if i not in plans and future_conflict(i, pose):
                pen += 2.0
            keyd[k] = (d + pen, r)
        return sorted(base, key=lambda k: keyd[k])

    # ---------- PIBT fallback ----------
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
                if depth == 0 and o["dist"] < here_dist:
                    sw = step.sweepers(i, o["pose"])
                    if sw:
                        if any(b in parked for b in sw) and i in plans:
                            continue
                        m = step.mark()
                        out = step.clear(i, o["pose"])
                        if out is not None and push_all(out, 0):
                            return True
                        step.undo(m)
                continue
            if depth == 0 and o["dist"] >= here_dist and any(b in parked for b in blockers):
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

    # ---------- plan following ----------
    def follow(i, depth):
        if depth > 0 and step.exhausted():
            return False
        p = plans[i]
        nxt = p[min(idx + 1, len(p) - 1)]
        ok, bl = step.check(i, nxt)
        if not ok:
            if depth == 0 and tuple(nxt) != tuple(step.pose(i)):
                sw = step.sweepers(i, nxt)
                if sw and not any(b in parked for b in sw):
                    m = step.mark()
                    out = step.clear(i, nxt)
                    if out is not None and push_all(out, 0):
                        return True
                    step.undo(m)
            return False
        m = step.mark()
        step.assign(i, nxt)
        for b in bl:
            if step.assigned(b) is not None:
                continue
            r = False
            if b in plans:
                m2 = step.mark()
                r = follow(b, depth + 1)
                if not r:
                    step.undo(m2)
            if not r:
                r = push(b, depth + 1)
            if not r:
                step.undo(m)
                return False
        return True

    for i in step.constrained():
        if not push_all(step.blockers_of(i), 0):
            return

    for i in exec_order:
        if i in parked:
            continue
        if step.assigned(i) is None:
            m = step.mark()
            if not follow(i, 0):
                step.undo(m)

    unplanned = [i for i in order if i not in plans]
    for i in unplanned + list(exec_order) + list(order):
        if step.assigned(i) is None and not push(i, 0):
            here = step.pose(i)
            ok, blockers = step.check(i, here)
            if not ok or blockers:
                continue
            step.assign(i, here)
