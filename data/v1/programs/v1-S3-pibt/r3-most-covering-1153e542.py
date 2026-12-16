# v1-S3-pibt-r3: program 1153e542c3b75c44 (most-covering on validation: 25 of 50 sets).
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
              "best": None, "best_t": t, "ev": {}, "relax": {}}
        _STATE[key] = st
    st["last_t"] = t
    tb = view.toolbox
    visits = st["visits"]
    ev = st["ev"]
    relax = st["relax"]
    if len(relax) > 4000:
        relax.clear()
    small = n <= 12
    CAP = 15000
    CAPR = 40000 if small else 15000
    HOLD = 3
    HOLD_SEQ = (HOLD, 10, 20, 34) if small else (HOLD, 12)
    H_EV = 10
    K_EV = 5
    EV_BUDGET = 2000
    FULL_REPAIR = 20 if small else 8
    INC_REPAIR = 10 if small else 4
    for i in range(n):
        kv = (i, tuple(step.pose(i)))
        visits[kv] = visits.get(kv, 0) + 1

    def default_prio():
        return sorted(range(n), key=lambda i: (-view.agents[i]["area"],
                                               -step.state(i)["dist"], i))

    def build_table(planned, exclude, holds=None):
        table = tb.new_table()
        for a, p in planned.items():
            table.add_path(a, p)
        for j in range(n):
            if j != exclude and j not in planned:
                h = HOLD
                if holds is not None and j in holds:
                    h = holds[j]
                try:
                    table.hold(j, tuple(step.pose(j)), h)
                except Exception:
                    pass
        return table

    def try_plan(planned, i, holds=None, cap=CAP):
        table = build_table(planned, i, holds)
        p = tuple(step.pose(i))
        try:
            path = table.path(i, p, cap)
        except Exception:
            path = None
        if path is None:
            return None, table
        path = [tuple(q) for q in path]
        if not path or path[0] != p:
            return None, table
        return path, table

    def relaxed(i):
        p = tuple(step.pose(i))
        k = (i, p)
        if k in relax:
            return relax[k]
        try:
            rp = tb.new_table().path(i, p, 6000)
        except Exception:
            rp = None
        rp = [tuple(q) for q in rp] if rp else None
        relax[k] = rp
        return rp

    def blocker_candidates(table, planned, i):
        rp = relaxed(i)
        if not rp:
            return []
        cnt = {}
        L = len(rp)
        try:
            for k in range(L + 6):
                q = rp[min(k, L - 1)]
                w = 2 if k >= L - 1 else 1
                for (x, y) in view.cells(i, q):
                    occ = table.occupant(k, x, y)
                    if occ is not None and occ != i and occ in planned:
                        cnt[occ] = cnt.get(occ, 0) + w
        except Exception:
            return []
        return sorted(cnt, key=lambda a: (-cnt[a], a))

    def evade_path(table, i):
        p0 = tuple(step.pose(i))
        layers = [{p0: None}]
        cur = [p0]
        expanded = 0
        for tt in range(H_EV):
            nxt = {}
            for q in cur:
                for r in view.neighbours(i, q):
                    r = tuple(r)
                    if r in nxt:
                        continue
                    expanded += 1
                    if table.step_ok(i, q, r, tt):
                        nxt[r] = q
                if expanded > EV_BUDGET:
                    break
            if not nxt:
                break
            layers.append(nxt)
            cur = list(nxt.keys())
            if expanded > EV_BUDGET:
                break
        if len(layers) < 2:
            return None
        dcache = {}
        cands = []
        for tau in range(1, len(layers)):
            for q in layers[tau]:
                d = dcache.get(q)
                if d is None:
                    d = view.dist(i, q)
                    dcache[q] = d
                if d >= view.INF:
                    continue
                pen = 0.3 * min(visits.get((i, q), 0), 10)
                cands.append((d + pen, tau, q))
        cands.sort()
        checks = 0
        for sc, tau, q in cands:
            if checks > 80:
                break
            checks += 1
            ok = True
            for k in range(K_EV):
                if not table.step_ok(i, q, q, tau + k):
                    ok = False
                    break
            if ok:
                path = [q]
                cq = q
                for l in range(tau, 0, -1):
                    cq = layers[l][cq]
                    path.append(cq)
                path.reverse()
                if path[0] != p0:
                    return None
                return path
        return None

    def add_evasions(planned, agents):
        evaded = {}
        for i in agents:
            if i in planned:
                continue
            try:
                table = build_table(planned, i)
                ep = evade_path(table, i)
            except Exception:
                ep = None
            if ep is not None and len(ep) >= 2:
                planned[i] = ep
                evaded[i] = len(ep) - 1
        return evaded

    def plan_seq(base, seq, budget):
        planned = dict(base)
        failed = []
        swaps = []
        used = 0
        tried = set()
        for i in seq:
            path, table = try_plan(planned, i)
            if path is not None:
                planned[i] = path
                continue
            done = False
            if used < budget:
                cands = [b for b in blocker_candidates(table, planned, i)
                         if (i, b) not in tried][:3]
                for b in cands:
                    if used >= budget:
                        break
                    tried.add((i, b))
                    saved = planned.pop(b)
                    ok_sw = False
                    for H in HOLD_SEQ:
                        if used >= budget:
                            break
                        used += 1
                        pi, _ = try_plan(planned, i, {b: H}, CAPR)
                        if pi is None:
                            break
                        planned[i] = pi
                        pb, _ = try_plan(planned, b, None, CAPR)
                        if pb is None:
                            del planned[i]
                            continue
                        planned[b] = pb
                        swaps.append((i, b))
                        ok_sw = True
                        break
                    if ok_sw:
                        done = True
                        break
                    planned[b] = saved
            if not done:
                failed.append(i)
        return planned, failed, swaps

    def apply_swaps(prio, swaps):
        prio = list(prio)
        for i, b in swaps:
            if i in prio and b in prio:
                prio.remove(i)
                prio.insert(prio.index(b), i)
        return prio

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
        for attempt in range(3):
            plans, failed, swaps = plan_seq({}, prio, FULL_REPAIR)
            prio = apply_swaps(prio, swaps)
            if best is None or len(plans) > len(best[0]):
                best = (plans, list(prio), list(failed))
            if not failed:
                break
            fs = set(failed)
            rest = [i for i in prio if i not in fs]
            if attempt >= 1:
                rng.shuffle(failed)
            prio = failed + rest
        plans, bprio, bfailed = best
        st["prio"] = bprio
        st["last_full"] = t
        if len(plans) < n:
            st["full_fails"] += 1
        else:
            st["full_fails"] = 0
        if current_count is not None and len(plans) < current_count:
            return False
        evaded = add_evasions(plans, bfailed)
        st["plans"] = plans
        st["table"] = build_table(plans, -1)
        st["T"] = t
        st["exec_order"] = [i for i in bprio if i in plans]
        ev.clear()
        for i, tau in evaded.items():
            ev[i] = t + max(1, tau)
        for i in plans:
            if i not in evaded:
                st["fcount"][i] = 0
                st["retry"].pop(i, None)
        for i in bfailed:
            mark_fail(i)
        return True

    def incremental(to_plan, devs, ev_only):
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
        newp, failed, swaps = plan_seq(base, seq, INC_REPAIR)
        if swaps:
            prio = apply_swaps(prio, swaps)
            st["prio"] = prio
            pos = {a: k for k, a in enumerate(prio)}
            for a, b in swaps:
                ev.pop(b, None)
                st["fcount"][b] = 0
                st["retry"].pop(b, None)
        for i in seq:
            if i in newp:
                st["fcount"][i] = 0
                st["retry"].pop(i, None)
                ev.pop(i, None)
        for i in failed:
            mark_fail(i)
        evs = list(failed) + [a for a in sorted(ev_only, key=lambda a: pos.get(a, n))
                              if a not in newp and a not in failed]
        evaded = add_evasions(newp, evs)
        for i, tau in evaded.items():
            ev[i] = t + max(1, tau)
        st["plans"] = newp
        st["table"] = build_table(newp, -1)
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
        to_plan = []
        ev_only = []
        devs = set(dev)
        for i in dev:
            del plans[i]
            was_ev = i in ev
            ev.pop(i, None)
            if was_ev and st["retry"].get(i, -10 ** 9) > t:
                ev_only.append(i)
            else:
                to_plan.append(i)
        expired = [i for i in list(ev.keys()) if ev[i] <= t]
        for i in expired:
            plans.pop(i, None)
            del ev[i]
            if st["retry"].get(i, -10 ** 9) <= t:
                to_plan.append(i)
            else:
                ev_only.append(i)
        handled = set(to_plan) | set(ev_only)
        devpos = [step.pose(i) for i in dev]
        for i in range(n):
            if i in plans or i in handled:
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
        if to_plan or ev_only:
            incremental(to_plan, devs, ev_only)
        goal_planned = sum(1 for i in st["plans"] if i not in ev)
        if goal_planned < n:
            R = min(32, 4 * 2 ** st["full_fails"])
            if t - st["last_full"] >= R:
                full_replan(goal_planned)

    plans = st["plans"]
    idx = t - st["T"]
    table = st["table"]
    exec_order = [i for i in st["exec_order"] if i in plans]
    parked = set()
    for i in exec_order:
        p = plans[i]
        if i not in ev and idx >= len(p) - 1 and step.state(i)["at_goal"]:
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
