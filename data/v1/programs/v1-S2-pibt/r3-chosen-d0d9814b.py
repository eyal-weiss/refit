# v1-S2-pibt-r3: program d0d9814ba587d11f (chosen on validation: 16 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
STATE = {}


def generate(order, step, view):
    n = step.n_agents
    T = step.time
    tb = view.toolbox
    key = (n, view.width, view.height,
           tuple(tuple(a["start"]) for a in view.agents))
    st = STATE.get("s")
    if st is None or st["key"] != key or T < st["last"]:
        st = {"key": key, "last": -1, "plans": {}, "T0": 0,
              "spent": 0.0, "budget": 12000.0 * (70 * n + 200),
              "last_replan": -10 ** 9, "visits": {}, "pp": None,
              "failed": set(), "table": None, "init": False, "off": False,
              "errors": 0}
        STATE["s"] = st
    W_VISIT = 0.3
    W = 4 if n <= 30 else (6 if n <= 60 else 10)
    H = 4
    HF = 2 * W
    CAP = 15000 if not st["init"] else 8000

    cur = [tuple(step.pose(i)) for i in range(n)]
    if T != st["last"]:
        vis = st["visits"]
        for i in range(n):
            vis[(i, cur[i])] = vis.get((i, cur[i]), 0) + 1
        st["last"] = T

    def charge(cap, p):
        if p:
            st["spent"] += min(cap, 300 + 40 * len(p))
        else:
            st["spent"] += cap

    def remaining():
        return st["budget"] - st["spent"]

    def at(p, t):
        return p[t] if t < len(p) else p[-1]

    def default_prio():
        return sorted(range(n), key=lambda i: (-view.agents[i]["area"],
                                               -view.agents[i]["start_dist"], i))

    fresh = n <= 60

    def plan_round(prio, gorder, hard):
        plans = {}
        failed = []

        def capof(i):
            return min(30000, 2 * CAP) if i in hard else CAP

        if fresh:
            def build(skip, later, gmode):
                tab = tb.new_table()
                for j, p in plans.items():
                    tab.add_path(j, p)
                for j in failed:
                    tab.hold(j, cur[j], HF)
                for j in later:
                    tab.hold(j, cur[j], H)
                for j in gorder:
                    if j == skip or j in plans:
                        continue
                    if gmode:
                        tab.add_path(j, [cur[j]])
                st["spent"] += 3 * (len(plans) + len(failed) + len(later) + len(gorder))
                return tab

            for idx, i in enumerate(prio):
                later = prio[idx + 1:]
                cap = capof(i)
                d0 = view.dist(i, cur[i])
                tab = build(i, later, True)
                p = tab.path(i, cur[i], cap)
                charge(cap, p)
                if (not p or len(p) - 1 > 1.5 * d0 + 6) and gorder and remaining() > cap:
                    tab2 = build(i, later + gorder, False)
                    q = tab2.path(i, cur[i], cap)
                    charge(cap, q)
                    if q and (not p or len(q) < len(p)):
                        p = q
                if p:
                    plans[i] = [tuple(x) for x in p]
                else:
                    failed.append(i)
            for idx, g in enumerate(gorder):
                tab = tb.new_table()
                for j, p in plans.items():
                    tab.add_path(j, p)
                for j in failed:
                    tab.hold(j, cur[j], HF)
                for j in gorder[idx + 1:]:
                    tab.hold(j, cur[j], H)
                st["spent"] += 3 * (len(plans) + len(failed) + n)
                cap = capof(g)
                p = tab.path(g, cur[g], cap)
                charge(cap, p)
                if p:
                    plans[g] = [tuple(x) for x in p]
                else:
                    failed.append(g)
        else:
            tab = tb.new_table()
            for g in gorder:
                tab.add_path(g, [cur[g]])
                plans[g] = [cur[g]]
            for i in prio:
                cap = capof(i)
                p = tab.path(i, cur[i], cap)
                charge(cap, p)
                if p:
                    p = [tuple(x) for x in p]
                    tab.add_path(i, p)
                    plans[i] = p
                else:
                    failed.append(i)
                    tab.hold(i, cur[i], HF)
        return plans, failed

    def replan():
        pp = st["pp"] if st["pp"] is not None else default_prio()
        fprev = st["failed"]
        ag = set(i for i in range(n) if step.state(i)["at_goal"])
        front = [i for i in pp if i in fprev and i not in ag]
        rest = [i for i in pp if i not in fprev and i not in ag]
        gorder = [i for i in pp if i in ag]
        prio = front + rest
        hard = set(fprev)
        R = 2 if fresh else 0
        best = None
        tries = 0
        while True:
            plans, failed = plan_round(prio, gorder, hard)
            sc = (len(failed), sum(len(p) for p in plans.values()))
            if best is None or sc < best[0]:
                best = (sc, plans, failed, prio, gorder)
            tries += 1
            if (not failed or tries > R or remaining() < 0.25 * st["budget"]
                    or remaining() < n * 6000):
                break
            fs = set(failed)
            newfront = [i for i in prio + gorder if i in fs]
            nprio = newfront + [i for i in prio if i not in fs]
            ngorder = [i for i in gorder if i not in fs]
            if nprio == prio and ngorder == gorder:
                break
            prio, gorder = nprio, ngorder
            hard = hard | fs
        _, plans, failed, prio, gorder = best
        final = tb.new_table()
        for j, p in plans.items():
            final.add_path(j, p)
        st["plans"] = plans
        st["failed"] = set(failed)
        st["table"] = final
        st["pp"] = prio + gorder
        st["T0"] = T
        st["last_replan"] = T
        st["init"] = True

    if not st["off"] and remaining() > n * 3000:
        need = False
        if not st["init"]:
            need = True
        else:
            t0 = T - st["T0"]
            gap = T - st["last_replan"]
            desync = False
            for i, p in st["plans"].items():
                if at(p, t0) != cur[i]:
                    desync = True
                    break
            complete = (not st["failed"]) and len(st["plans"]) == n
            if complete and not desync:
                need = False
            elif gap >= W or (desync and gap >= 2) or (st["failed"] and gap >= max(2, W // 2)):
                need = True
        if need:
            try:
                replan()
            except ValueError:
                st["errors"] += 1
                st["last_replan"] = T
                if st["errors"] >= 3:
                    st["off"] = True
                    st["plans"] = {}
                    st["failed"] = set()
                    st["table"] = None

    plans = st["plans"]
    t = T - st["T0"]
    syn = set()
    desired = {}
    for i, p in plans.items():
        if at(p, t) == cur[i]:
            syn.add(i)
            desired[i] = at(p, t + 1)
    table = st["table"]
    vis = st["visits"]

    def reserve_pen(i, pose):
        if table is None or i in syn:
            return 0.0
        pen = 0.0
        cells = view.cells(i, pose)
        for dt, w in ((1, 3.0), (2, 0.7)):
            for (x, y) in cells:
                occ = table.occupant(t + dt, x, y)
                if occ is not None and occ != i:
                    pen += w
                    break
        return pen

    def ranked(i, opts):
        base = step.rank(i, opts)
        d = desired.get(i)
        keys = []
        for r, k in enumerate(base):
            o = opts[k]
            pose = tuple(o["pose"])
            if d is not None and pose == d:
                s = -1e9
            else:
                s = o["dist"]
                if o["dist"] > 0:
                    s += W_VISIT * vis.get((i, pose), 0)
                s += reserve_pen(i, pose)
            keys.append((s, r, k))
        keys.sort()
        return [k for _, _, k in keys]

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

    for i in step.constrained():
        if not push_all(step.blockers_of(i), 0):
            return

    pp = st["pp"] if st["pp"] is not None else []
    first = [i for i in pp if i in syn]
    fs = set(first)
    seq = first + [i for i in order if i not in fs]
    for i in seq:
        if step.assigned(i) is None and not push(i, 0):
            here = step.pose(i)
            ok, blockers = step.check(i, here)
            if not ok or blockers:
                return
            step.assign(i, here)
