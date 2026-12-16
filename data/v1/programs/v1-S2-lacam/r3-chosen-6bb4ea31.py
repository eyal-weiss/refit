# v1-S2-lacam-r3: program 6bb4ea3164e266c9 (chosen on validation: 4 of 50 sets).
# Slot lacam.generator of family lacam; recipe v1. Exported by scripts/export_v1_data.py.
import random

VISITS = {}
PLAN = {}
TRIED = set()


def prio_key(view, i):
    a = view.agents[i]
    return (-a["area"], -a["start_dist"], i)


def plan_set(view, order, starts, fixed, cap, hold=0, key="calls"):
    tb = view.toolbox

    def base():
        t = tb.new_table()
        bd = []
        for j, suf in fixed.items():
            try:
                t.add_path(j, suf)
            except ValueError:
                bd.append(j)
        return t, bd

    table, bad = base()
    got, failed = {}, []
    order = list(order)
    for idx, i in enumerate(order):
        PLAN[key] = PLAN.get(key, 0) + 1
        if hold > 0:
            work, _ = base()
            for j, p in got.items():
                try:
                    work.add_path(j, p)
                except ValueError:
                    pass
            for j in order[idx + 1:] + failed:
                try:
                    work.hold(j, tuple(starts[j]), hold)
                except ValueError:
                    pass
        else:
            work = table
        try:
            p = work.path(i, tuple(starts[i]), cap=cap)
            if not p:
                raise ValueError
            p = [tuple(q) for q in p]
            table.add_path(i, p)
            got[i] = p
        except ValueError:
            failed.append(i)
    return table, got, failed, bad


def build_plan(view):
    agents = view.agents
    n = view.n_agents
    base_order = sorted(range(n), key=lambda i: prio_key(view, i))
    order = list(base_order)
    starts = {i: tuple(agents[i]["start"]) for i in range(n)}
    best = None
    for attempt in range(3):
        table, got, failed, _ = plan_set(view, order, starts, {},
                                         20000 if attempt == 0 else 10000)
        score = (len(failed), sum(len(p) for p in got.values()))
        if best is None or score < best[0]:
            best = (score, got, table)
        if not failed:
            break
        fs = set(failed)
        order = failed + [i for i in order if i not in fs]
    if best[0][0] > 0:
        for hold in (48, 12):
            order = list(base_order)
            for attempt in range(2):
                table, got, failed, _ = plan_set(view, order, starts, {},
                                                 10000, hold, "icalls")
                score = (len(failed), sum(len(p) for p in got.values()))
                if score < best[0]:
                    best = (score, got, table)
                if not failed:
                    break
                fs = set(failed)
                order = failed + [i for i in order if i not in fs]
            if best[0][0] == 0:
                break
    PLAN["paths"] = dict(best[1])
    PLAN["table"] = best[2]
    PLAN["t0"] = 0
    PLAN["built"] = True


def replan(view, T, poses, onplan, off):
    paths = PLAN["paths"]
    budget_left = 6000 - PLAN.get("calls", 0)
    if budget_left < len(off):
        return
    fixed = {}
    for j in onplan:
        p = paths[j]
        fixed[j] = p[T:] if T < len(p) else [p[-1]]
    offo = sorted(off, key=lambda i: prio_key(view, i))
    starts = {i: poses[i] for i in range(len(poses))}
    table, got, failed, bad = plan_set(view, offo, starts, fixed, 5000)
    choice = ("part", table, got, failed + bad)
    if (failed or bad) and PLAN.get("full", 0) < 40 \
            and 6000 - PLAN.get("calls", 0) >= len(poses):
        PLAN["full"] = PLAN.get("full", 0) + 1
        fl = failed + bad
        fs = set(fl)
        rest = sorted([i for i in range(len(poses)) if i not in fs],
                      key=lambda i: prio_key(view, i))
        t2, g2, f2, _ = plan_set(view, fl + rest, starts, {}, 5000)
        if len(f2) < len(fl):
            choice = ("full", t2, g2, f2)
    if choice[3] and PLAN.get("hfull", 0) < 12 \
            and 6000 - PLAN.get("calls", 0) >= len(poses):
        PLAN["hfull"] = PLAN.get("hfull", 0) + 1
        fl = list(choice[3])
        fs = set(fl)
        rest = sorted([i for i in range(len(poses)) if i not in fs],
                      key=lambda i: prio_key(view, i))
        t3, g3, f3, _ = plan_set(view, fl + rest, starts, {}, 4000, 24)
        if len(f3) < len(fl):
            choice = ("full", t3, g3, f3)
    kind, table, got, failed = choice
    pre = [None] * T
    if kind == "full":
        paths.clear()
    for i, p in got.items():
        paths[i] = pre + p
    for i in failed:
        paths.pop(i, None)
    PLAN["table"] = table
    PLAN["t0"] = T


def generate(order, step, view):
    if "built" not in PLAN:
        build_plan(view)
    paths = PLAN["paths"]
    n, T = step.n_agents, step.time
    poses = tuple(tuple(step.pose(i)) for i in range(n))

    onplan = [i for i, p in paths.items() if T < len(p) and p[T] == poses[i]
              or T >= len(p) and p[-1] == poses[i]]
    ons = set(onplan)
    off = [i for i in range(n) if i not in ons]
    if off:
        key = (T, poses)
        if key not in TRIED:
            TRIED.add(key)
            replan(view, T, poses, onplan, off)
            paths = PLAN["paths"]

    rng = random.Random(hash((T, poses)) & 0xFFFFFFFF)
    MAXD = 10

    nexts = {}
    for i, p in paths.items():
        if p[min(T, len(p) - 1)] == poses[i]:
            nexts[i] = p[min(T + 1, len(p) - 1)]

    table = PLAN.get("table")
    tt = T - PLAN.get("t0", 0)

    def conflict(i, p):
        if table is None or tt < 0:
            return 0
        try:
            return 0 if table.step_ok(i, poses[i], p, tt) else 1
        except ValueError:
            return 0

    def ranked(i, depth):
        nxt = nexts.get(i)
        here = step.state(i)["dist"]
        items = []
        for o in step.options(i):
            if depth > 0 and o["wait"]:
                continue
            p = tuple(o["pose"])
            pf = 0 if p == nxt else 1
            cf = conflict(i, p) if nxt is None else 0
            v = VISITS.get((i, p), 0)
            r = rng.random()
            ok, bl = step.check(i, p)
            if ok:
                nb = len(bl)
                k = (pf, cf, 1 if nb else 0, o["dist"], nb, v, r) if depth > 0 \
                    else (pf, cf, o["dist"], 0, nb, v, r)
                items.append((k, p, False, list(bl)))
            elif depth == 0 and (o["dist"] < here or pf == 0) and step.sweepers(i, p):
                items.append(((pf, cf, o["dist"], 1, 0, v, r), p, True, None))
        items.sort(key=lambda t: t[0])
        return items

    def push(i, depth):
        if depth > 0 and (step.exhausted() or depth > MAXD):
            return False
        for _, p, sweep, blockers in ranked(i, depth):
            if sweep and step.sweepers(i, p) is None:
                continue
            m = step.mark()
            if sweep:
                out = step.clear(i, p)
                if out is not None and push_all(out, 0):
                    return True
            else:
                step.assign(i, p)
                if push_all(blockers, depth):
                    return True
            step.undo(m)
        return False

    def push_all(agents, depth):
        return all(step.assigned(j) is not None or push(j, depth + 1) for j in agents)

    for i in step.constrained():
        if not push_all(step.blockers_of(i), 0):
            return

    for i in [i for i in order if i in nexts] + [i for i in order if i not in nexts]:
        if step.assigned(i) is None and not push(i, 0):
            here = step.pose(i)
            ok, blockers = step.check(i, here)
            if not ok or blockers:
                return
            step.assign(i, here)

    for i in range(n):
        a = step.assigned(i)
        if a is not None:
            k = (i, tuple(a))
            VISITS[k] = VISITS.get(k, 0) + 1
