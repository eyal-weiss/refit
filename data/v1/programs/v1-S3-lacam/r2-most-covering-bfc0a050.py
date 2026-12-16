# v1-S3-lacam-r2: program bfc0a0501c5f1b60 (most-covering on validation: 26 of 50 sets).
# Slot lacam.generator of family lacam; recipe v1. Exported by scripts/export_v1_data.py.
plan_state = {"anchors": {}, "plans": [], "replans": 0, "paths": 0, "order": None,
              "greg": {}, "soft": {}}

REPLAN_CAP = 160
PATH_CAP = 5000
HOLD = 2
HOLD_LONG = 5


def goal_region(view, i):
    """Cells covered by agent i at its goal (any allowed heading); cached."""
    greg = plan_state["greg"]
    if i not in greg:
        cells = set()
        g = view.agents[i]["goal"]
        if g is not None:
            gx, gy, gh = g
            for h in ([gh] if gh is not None else [0, 1, 2, 3]):
                if view.fits(i, (gx, gy, h)):
                    cells.update(tuple(c) for c in view.cells(i, (gx, gy, h)))
        greg[i] = frozenset(cells)
    return greg[i]


def goal_aware_order(view, poses, base):
    n = view.n_agents
    cur = {i: set(tuple(c) for c in view.cells(i, poses[i])) for i in range(n)}
    remaining = list(base)
    out = []
    while remaining:
        chosen = remaining[0]
        for i in remaining:
            gi = goal_region(view, i)
            if not any(j != i and cur[j] & gi for j in remaining):
                chosen = i
                break
        remaining.remove(chosen)
        out.append(chosen)
    return out


def make_plan(view, poses, variants, retries):
    """Prioritised planning over several (order, hold) variants."""
    tb = view.toolbox
    n = view.n_agents

    def run(order, hold):
        plans, failed = {}, []
        for i in order:
            if plan_state["paths"] >= PATH_CAP:
                failed.append(i)
                continue
            table = tb.new_table()
            for j, p in plans.items():
                table.add_path(j, p)
            for j in range(n):
                if j != i and j not in plans:
                    table.hold(j, poses[j], hold)
            plan_state["paths"] += 1
            p = table.path(i, poses[i])
            p = [tuple(q) for q in p] if p else None
            if not p or p[0] != poses[i]:
                failed.append(i)
            else:
                plans[i] = p
        return plans, failed

    best, best_key, best_order = None, None, None
    seen = set()
    for base, hold in variants:
        sig = (tuple(base), hold)
        if sig in seen:
            continue
        seen.add(sig)
        order = list(base)
        for _ in range(retries):
            plans, failed = run(order, hold)
            k = (len(plans), -sum(len(p) - 1 for p in plans.values()))
            if best is None or k > best_key:
                best, best_key, best_order = plans, k, list(order)
            if not failed or plan_state["paths"] >= PATH_CAP:
                break
            fs = set(failed)
            order = failed + [i for i in order if i not in fs]
        if (best is not None and len(best) == n) or plan_state["paths"] >= PATH_CAP:
            break
    return best or {}, best_order


def build_plan(view, poses):
    n = view.n_agents
    area = lambda i: view.agents[i]["area"]
    if plan_state["order"] is None:
        sd = lambda i: view.agents[i]["start_dist"]
        o1 = sorted(range(n), key=lambda i: (-area(i), -sd(i), i))
        o2 = sorted(range(n), key=lambda i: (-sd(i), -area(i), i))
        ga = goal_aware_order(view, poses, o2)
        return make_plan(view, poses,
                         [(o1, HOLD), (o2, HOLD), (ga, HOLD), (ga, HOLD_LONG), (o1, HOLD_LONG)], 6)
    d = [view.dist(i, poses[i]) for i in range(n)]
    alt = sorted(range(n), key=lambda i: (d[i] == 0, -area(i), -d[i], i))
    ga = goal_aware_order(view, poses, sorted(range(n), key=lambda i: (-d[i], -area(i), i)))
    return make_plan(view, poses,
                     [(plan_state["order"], HOLD), (alt, HOLD), (ga, HOLD),
                      (ga, HOLD_LONG)], 2)


def record_soft(pl):
    soft = plan_state["soft"]
    for i, p in pl.items():
        m = {}
        for k in range(len(p) - 1):
            a, b = p[k], p[k + 1]
            if b != a and a not in m:
                m[a] = b
        soft[i] = m


def generate(order, step, view):
    n = step.n_agents
    anchors, plans = plan_state["anchors"], plan_state["plans"]
    key = tuple(tuple(step.pose(i)) for i in range(n))
    anc = anchors.get(key)

    if anc is None and plan_state["replans"] < REPLAN_CAP and plan_state["paths"] < PATH_CAP:
        plan_state["replans"] += 1
        try:
            pl, od = build_plan(view, list(key))
            if pl:
                plans.append(pl)
                anc = (len(plans) - 1, 0)
                anchors[key] = anc
                record_soft(pl)
                if od is not None:
                    plan_state["order"] = od
        except ValueError:
            anc = None

    plan = plans[anc[0]] if anc is not None else {}
    kidx = anc[1] if anc is not None else 0
    at = lambda p, k: p[min(k, len(p) - 1)]

    pref = {i: at(p, kidx + 1) for i, p in plan.items() if at(p, kidx) == key[i]}
    soft_all = plan_state["soft"]
    soft = {}
    for i in range(n):
        if i not in pref and i in soft_all:
            nx = soft_all[i].get(key[i])
            if nx is not None:
                soft[i] = nx

    use_pref = [True]

    def want(i):
        if not use_pref[0]:
            return None
        w = pref.get(i)
        if w is None:
            w = soft.get(i)
        return w

    def ranked(i, opts):
        idx = list(step.rank(i, opts))
        nxt = want(i)
        if nxt is not None:
            for pos, k in enumerate(idx):
                if tuple(opts[k]["pose"]) == nxt:
                    idx.insert(0, idx.pop(pos))
                    break
        return idx

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        here_dist = step.state(i)["dist"]
        w = want(i)
        for k in ranked(i, opts):
            o = opts[k]
            pose = o["pose"]
            if depth > 0 and o["wait"]:
                continue
            ok, blockers = step.check(i, pose)
            if not ok:
                if depth == 0 and (o["dist"] < here_dist or w == tuple(pose)) \
                        and step.sweepers(i, pose):
                    m = step.mark()
                    out = step.clear(i, pose)
                    if out is not None and push_all(out, 0):
                        return True
                    step.undo(m)
                continue
            m = step.mark()
            step.assign(i, pose)
            if push_all(blockers, depth):
                return True
            step.undo(m)
        return False

    def push_all(agents, depth):
        return all(step.assigned(j) is not None or push(j, depth + 1) for j in agents)

    def finish_rest():
        for i in order:
            if step.assigned(i) is None and not push(i, 0):
                here = step.pose(i)
                ok, blockers = step.check(i, here)
                if not ok or blockers:
                    return False
                step.assign(i, here)
        return True

    def clear_for(agents):
        return all(push_all(step.blockers_of(i), 0) for i in agents)

    def follow():
        if not pref:
            return False
        for i in step.constrained():
            if i in pref:
                a = step.assigned(i)
                if a is None or tuple(a) != pref[i]:
                    return False
        m = step.mark()
        rest = [i for i in pref if step.assigned(i) is None]
        progress = True
        while rest and progress:
            progress = False
            nr = []
            for i in rest:
                if step.check(i, pref[i])[0]:
                    step.assign(i, pref[i])
                    progress = True
                else:
                    nr.append(i)
            rest = nr
        if rest or not clear_for(step.constrained()) or not clear_for(pref) or not finish_rest():
            step.undo(m)
            return False
        return True

    m0 = step.mark()
    try:
        done = follow()
    except ValueError:
        done = False
    if not done:
        ok = False
        try:
            ok = clear_for(step.constrained()) and finish_rest()
        except ValueError:
            ok = False
        if not ok and (pref or soft):
            step.undo(m0)
            use_pref[0] = False
            try:
                ok = clear_for(step.constrained()) and finish_rest()
            except ValueError:
                ok = False
        if not ok:
            return

    if anc is not None and plan:
        succ = tuple(tuple(step.assigned(i)) if step.assigned(i) is not None else key[i]
                     for i in range(n))
        if all(succ[i] == at(p, kidx + 1) for i, p in plan.items()) and succ not in anchors:
            anchors[succ] = (anc[0], kidx + 1)
