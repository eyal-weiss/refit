# v1-H-pibt-r1: program 1df8f3acd5e2dd7e (chosen on validation: 20 of 45 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

STATE = {}


def generate(order, step, view):
    n = step.n_agents
    T = step.time
    H = 6
    K = 3
    CALL_BUDGET = 25000

    sig = (view.n_agents, view.width, view.height,
           tuple(tuple(a["start"]) for a in view.agents))
    if STATE.get("sig") != sig or T <= STATE.get("last", -1):
        STATE.clear()
        STATE["sig"] = sig
        STATE["plans"] = None
        STATE["held"] = []
        STATE["ptable"] = None
        STATE["pri"] = list(order)
        STATE["t0"] = T
        STATE["score"] = [0.0] * n
        STATE["calls"] = 0
        STATE["first"] = True
        STATE["last_replan"] = -10
        STATE["visits"] = {}
        STATE["stall"] = 0
        STATE["sumd"] = None
        STATE["thrash"] = 0
        STATE["reactive_until"] = -1
    STATE["last"] = T

    cur = {i: tuple(step.pose(i)) for i in range(n)}
    states = [step.state(i) for i in range(n)]

    visits = STATE["visits"]
    sumd = 0
    for i in range(n):
        s = states[i]
        sumd += s["dist"]
        if not s["at_goal"]:
            key = (i, cur[i])
            visits[key] = visits.get(key, 0) + 1
    prev = STATE["sumd"]
    if prev is not None and sumd >= prev:
        STATE["stall"] += 1
    else:
        STATE["stall"] = 0
    STATE["sumd"] = sumd
    stall = STATE["stall"]

    def at(p, k):
        return tuple(p[min(k, len(p) - 1)])

    rng_r = random.Random(T * 7919 + n * 104729 + stall)
    W = 0.6
    noise = 0.3 + min(2.0, 0.1 * stall)
    pos_in_order = {a: k for k, a in enumerate(order)}

    def score(i, o):
        p = tuple(o["pose"])
        v = visits.get((i, p), 0)
        s = o["dist"] + W * v + 0.35 * o["blockers"]
        if o["wait"]:
            s += 0.25
        return s + noise * rng_r.random()

    def ranked(i, opts):
        sc = [(score(i, o), k) for k, o in enumerate(opts)]
        sc.sort()
        return [k for _, k in sc]

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        here_dist = states[i]["dist"]
        for k in ranked(i, opts):
            o = opts[k]
            if depth > 0 and o["wait"]:
                continue
            ok, blockers = step.check(i, o["pose"])
            if not ok:
                if depth == 0 and not o["wait"] and o["dist"] <= here_dist \
                        and step.sweepers(i, o["pose"]):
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
        bl = sorted(agents, key=lambda j: (states[j]["at_goal"], -states[j]["elapsed"]))
        for j in bl:
            if step.assigned(j) is None and not push(j, depth + 1):
                return False
        return True

    def reactive():
        for i in step.constrained():
            if not push_all(step.blockers_of(i), 0):
                return
        pri = sorted(range(n), key=lambda i: (
            1 if states[i]["at_goal"] else 0,
            -states[i]["elapsed"],
            -states[i]["dist"],
            pos_in_order.get(i, n)))
        for i in pri:
            if step.assigned(i) is None and not push(i, 0):
                here = step.pose(i)
                ok, blockers = step.check(i, here)
                if ok and not blockers:
                    step.assign(i, here)

    def replan(attempts, cap):
        tb = view.toolbox
        sc = STATE["score"]
        for i in range(n):
            sc[i] *= 0.7
        atg = {i: (1 if states[i]["at_goal"] else 0) for i in range(n)}
        pos = {i: k for k, i in enumerate(order)}
        rng = random.Random(T * 7919 + n * 31 + STATE["calls"])
        best = None
        for a in range(attempts):
            jit = {i: (rng.random() * 0.9 if a >= 2 else 0.0) for i in range(n)}
            pri = sorted(range(n), key=lambda i: (-(sc[i] + jit[i]), atg[i], pos.get(i, n)))
            table = tb.new_table()
            plans = {}
            failed = []
            for i in pri:
                p = table.path(i, cur[i], cap)
                STATE["calls"] += 1
                if p is None:
                    failed.append(i)
                    continue
                table.add_path(i, p)
                plans[i] = [tuple(q) for q in p]
            if not failed:
                return plans, [], pri
            for i in failed:
                sc[i] += 1.0
            if best is None or len(failed) < len(best[1]):
                best = (pri, failed)
        pri, failed = best
        held = list(failed)
        hs = set(held)
        plans = {}
        for _ in range(3):
            table = tb.new_table()
            for i in held:
                table.hold(i, cur[i], H + 2)
            plans = {}
            newf = []
            for i in pri:
                if i in hs:
                    continue
                p = table.path(i, cur[i], cap)
                STATE["calls"] += 1
                if p is None:
                    newf.append(i)
                    continue
                table.add_path(i, p)
                plans[i] = [tuple(q) for q in p]
            if not newf:
                break
            for i in newf:
                held.append(i)
                hs.add(i)
                sc[i] += 1.0
        for i in range(n):
            if i not in plans and i not in hs:
                held.append(i)
                hs.add(i)
        hp = list(held) + [i for i in pri if i not in hs]
        return plans, held, hp

    if T < STATE["reactive_until"]:
        STATE["plans"] = None
        reactive()
        return

    plans = STATE["plans"]
    held = STATE["held"]
    idx = T - STATE["t0"]
    valid = plans is not None
    if valid:
        if held and idx >= H:
            valid = False
        else:
            for i, p in plans.items():
                if cur[i] != at(p, idx):
                    valid = False
                    break

    if not valid:
        over = STATE["calls"] > CALL_BUDGET
        if stall > 0 and STATE["last_replan"] >= T - 2:
            STATE["thrash"] += 1
        else:
            STATE["thrash"] = max(0, STATE["thrash"] - 1)
        if (over and stall > 3) or STATE["thrash"] >= 6:
            STATE["thrash"] = 0
            STATE["reactive_until"] = T + (4 if not over else 8)
            STATE["plans"] = None
            STATE["last_replan"] = T
            reactive()
            return
        if STATE["first"]:
            attempts = 20
        elif over:
            attempts = 1
        elif STATE["last_replan"] >= T - 1:
            attempts = 2
        else:
            attempts = 5
        cap = 5000 if over else 12000
        STATE["first"] = False
        plans, held, pri = replan(attempts, cap)
        STATE["last_replan"] = T
        if not plans and n > 0:
            STATE["plans"] = None
            STATE["held"] = []
            STATE["ptable"] = None
            reactive()
            return
        STATE["plans"] = plans
        STATE["held"] = held
        STATE["pri"] = pri
        STATE["t0"] = T
        ptable = None
        if held:
            ptable = view.toolbox.new_table()
            for i, p in plans.items():
                ptable.add_path(i, p)
        STATE["ptable"] = ptable
        idx = 0

    plans = STATE["plans"]
    held = STATE["held"]
    hs = set(held)
    pri = STATE["pri"]
    ptable = STATE["ptable"]

    safe_cache = {}

    def safe(i, pose):
        if ptable is None:
            return False
        key = (i, pose)
        if key in safe_cache:
            return safe_cache[key]
        res = True
        try:
            if not ptable.step_ok(i, cur[i], pose, idx):
                res = False
            else:
                for k in range(1, K + 1):
                    if not ptable.step_ok(i, pose, pose, idx + k):
                        res = False
                        break
        except ValueError:
            res = False
        safe_cache[key] = res
        return res

    def held_push(i, depth):
        if step.assigned(i) is not None:
            return True
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        for k in ranked(i, opts):
            o = opts[k]
            if depth > 0 and o["wait"]:
                continue
            p = tuple(o["pose"])
            if not safe(i, p):
                continue
            ok, blockers = step.check(i, p)
            if not ok:
                continue
            if any(j not in hs for j in blockers):
                continue
            m = step.mark()
            step.assign(i, p)
            good = True
            for j in blockers:
                if step.assigned(j) is None and not held_push(j, depth + 1):
                    good = False
                    break
            if good:
                return True
            step.undo(m)
        return False

    def target(i):
        return at(plans[i], idx + 1)

    def follow(i, stack):
        if step.assigned(i) is not None:
            return True
        if i in stack:
            return False
        tgt = target(i)
        ok, bl = step.check(i, tgt)
        if not ok:
            return False
        if bl:
            stack.add(i)
            for j in bl:
                if j in hs:
                    if not held_push(j, 1):
                        stack.discard(i)
                        return False
                    continue
                if j not in plans:
                    stack.discard(i)
                    return False
                if not follow(j, stack):
                    stack.discard(i)
                    return False
            stack.discard(i)
            ok, bl = step.check(i, tgt)
            if not ok or bl:
                return False
        step.assign(i, tgt)
        return True

    for i in pri:
        if i in plans and step.assigned(i) is None:
            follow(i, set())

    if held:
        hord = sorted(held, key=lambda i: (
            1 if states[i]["at_goal"] else 0, -states[i]["elapsed"], -states[i]["dist"]))
        for i in hord:
            if step.assigned(i) is not None:
                continue
            if not held_push(i, 0):
                ok, bl = step.check(i, cur[i])
                if ok and not bl:
                    step.assign(i, cur[i])

    reactive()
