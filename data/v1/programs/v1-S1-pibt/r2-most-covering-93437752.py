# v1-S1-pibt-r2: program 934377525590fe58 (most-covering on validation: 33 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
STATE = {}


def generate(order, step, view):
    tb = view.toolbox
    n = step.n_agents
    t = step.time

    # ---------------- PIBT fallback ----------------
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

    cur = {i: tuple(step.pose(i)) for i in range(n)}

    # ---------------- prioritized planning with restarts ----------------
    def plan_all():
        prio = STATE.get("prio")
        if prio is None or len(prio) != n:
            ordr = sorted(range(n), key=lambda i: (-step.state(i)["dist"], i))
        else:
            ordr = list(prio)
        best = None
        best_order = ordr
        attempts = 3 if n <= 40 else 2
        cap = 20000 if n <= 60 else 8000
        for _ in range(attempts):
            table = tb.new_table()
            plans = {}
            failed = []
            for i in ordr:
                p = table.path(i, cur[i], cap)
                if not p:
                    failed.append(i)
                    continue
                p = [tuple(q) for q in p]
                table.add_path(i, p)
                plans[i] = p
            if best is None or len(plans) > len(best):
                best = plans
                best_order = ordr
            if not failed:
                break
            fs = set(failed)
            ordr = failed + [i for i in ordr if i not in fs]
        STATE["prio"] = list(ordr) if best is not None and len(best) < n else list(best_order)
        STATE["plans"] = best if best is not None else {}
        STATE["order"] = [i for i in best_order if i in STATE["plans"]]
        STATE["t0"] = t

    def plan_pose(i, idx):
        p = STATE["plans"][i]
        if idx < 0:
            return None
        return p[idx] if idx < len(p) else p[-1]

    need = False
    plans = STATE.get("plans")
    if plans is None or STATE.get("n") != n:
        need = True
    else:
        idx = t - STATE["t0"]
        if idx < 0 or (STATE.get("last_t") is not None and t != STATE["last_t"] + 1):
            need = True
        else:
            for i in plans:
                if cur[i] != plan_pose(i, idx):
                    need = True
                    break
        if not need and len(plans) < n and t >= STATE.get("next_replan", 0):
            need = True
    if need:
        plan_all()
        STATE["n"] = n
        STATE["next_replan"] = t + 5
    STATE["last_t"] = t

    plans = STATE["plans"]
    idx = t - STATE["t0"]

    for i in step.constrained():
        push_all(step.blockers_of(i), 0)

    m0 = step.mark()

    # ---------------- execution (recursive, consistent) ----------------
    def exec_plan(i, visiting):
        if step.assigned(i) is not None:
            return True
        if step.exhausted():
            return False
        nxt = plan_pose(i, idx + 1)
        if nxt is None:
            return False
        ok, blockers = step.check(i, nxt)
        if not ok:
            return False
        m = step.mark()
        step.assign(i, nxt)
        visiting.add(i)
        good = True
        for b in blockers:
            if step.assigned(b) is not None:
                continue
            if b in plans and b not in visiting:
                if exec_plan(b, visiting):
                    continue
            if not push(b, 1):
                good = False
                break
        visiting.discard(i)
        if not good:
            step.undo(m)
            return False
        return True

    for i in STATE["order"]:
        if step.assigned(i) is not None:
            continue
        exec_plan(i, set())

    for i in order:
        if step.assigned(i) is None:
            push(i, 0)

    def valid():
        for i in range(n):
            if step.assigned(i) is None:
                ok, bl = step.check(i, cur[i])
                if not ok or bl:
                    return False
        return True

    if not valid():
        step.undo(m0)
        for i in order:
            if step.assigned(i) is None:
                push(i, 0)
        STATE["plans"] = None
