# v1+notoolbox-S1-pibt-r2: program 0719465a4117b475 (chosen on validation: 16 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random
from collections import deque

STATE = {}


def generate(order, step, view):
    n = step.n_agents
    t = step.time
    INF = view.INF
    sig = (n, view.width, view.height, tuple(tuple(view.agents[i]["start"]) for i in range(n)))

    if STATE.get("sig") != sig or STATE.get("t", -1) > t:
        STATE.clear()
        STATE["sig"] = sig
        STATE["leader"] = None
        STATE["best"] = INF
        STATE["stall"] = 0
        STATE["held"] = 0
        STATE["hist"] = {}
        STATE["cnt"] = {}
        STATE["paths"] = {}
        STATE["banned"] = {}
        STATE["t"] = -1

    hist = STATE["hist"]
    cnt = STATE["cnt"]
    paths = STATE["paths"]
    banned = STATE["banned"]
    states = [step.state(i) for i in range(n)]
    pos_in_order = {a: k for k, a in enumerate(order)}
    WINDOW = 30

    def pick_leader():
        cand = [i for i in range(n) if not states[i]["at_goal"] and banned.get(i, -1) < t]
        if not cand:
            cand = [i for i in range(n) if not states[i]["at_goal"]]
        if not cand:
            return None
        return max(cand, key=lambda i: (states[i]["elapsed"], states[i]["dist"], -pos_in_order.get(i, n)))

    new_step = STATE["t"] != t
    if new_step:
        STATE["t"] = t
        for i in range(n):
            p = tuple(states[i]["pose"])
            dq = hist.get(i)
            if dq is None:
                dq = deque()
                hist[i] = dq
                cnt[i] = {}
            c = cnt[i]
            dq.append(p)
            c[p] = c.get(p, 0) + 1
            while len(dq) > WINDOW:
                old = dq.popleft()
                v = c.get(old, 0) - 1
                if v <= 0:
                    c.pop(old, None)
                else:
                    c[old] = v
        ld = STATE["leader"]
        if ld is not None and not states[ld]["at_goal"]:
            d = states[ld]["dist"]
            if d < STATE["best"]:
                STATE["best"] = d
                STATE["stall"] = 0
            else:
                STATE["stall"] += 1
            STATE["held"] += 1
            cap = 2 * view.agents[ld]["start_dist"] + 40
            if STATE["stall"] > 25 or STATE["held"] > cap:
                banned[ld] = t + 25
                ld = None
        else:
            ld = None
        if ld is None:
            ld = pick_leader()
            STATE["leader"] = ld
            STATE["best"] = states[ld]["dist"] if ld is not None else INF
            STATE["stall"] = 0
            STATE["held"] = 0
        if len(paths) > 200000:
            paths.clear()

    leader = STATE["leader"]
    if leader is not None and states[leader]["at_goal"]:
        leader = None

    rng = random.Random(t * 1000003 + n * 7907 + 29)

    def corridor(i, pose, L):
        key = (i, pose, L)
        c = paths.get(key)
        if c is not None:
            return c
        cells = set(view.cells(i, pose))
        p = pose
        d = view.dist(i, p)
        for _ in range(L):
            if d <= 0 or d >= INF:
                break
            best = None
            bd = d
            for q in view.neighbours(i, p):
                if q == p:
                    continue
                if not view.fits(i, q):
                    continue
                dq = view.dist(i, q)
                if dq < bd:
                    bd = dq
                    best = q
            if best is None:
                break
            p = best
            d = bd
            cells.update(view.cells(i, p))
        c = frozenset(cells)
        paths[key] = c
        return c

    lead_corr = frozenset()
    if leader is not None:
        lead_corr = corridor(leader, tuple(step.pose(leader)), 6)

    MAX_DEPTH = 10

    def scored(i, depth, avoid):
        res = []
        w = 2.0 if depth > 0 else 0.4
        bw = 1.0 if depth > 0 else 0.5
        at_goal = states[i]["at_goal"]
        vc = cnt.get(i, {})
        for o in step.options(i):
            if depth > 0 and o["wait"]:
                continue
            d = o["dist"]
            if d >= INF:
                continue
            pen = bw * o["blockers"]
            ov = 0
            if avoid:
                for c in view.cells(i, o["pose"]):
                    if c in avoid:
                        ov += 1
            pen += w * ov
            if d > 0:
                pen += 0.25 * min(vc.get(tuple(o["pose"]), 0), 12)
                if o["wait"]:
                    pen += 0.2
            elif depth == 0 and at_goal and ov == 0:
                pen -= 0.5
            res.append((d + pen + rng.random() * 0.1, o))
        res.sort(key=lambda x: x[0])
        return [o for _, o in res]

    def push_all(js, depth, avoid):
        for j in js:
            if step.assigned(j) is None and not push(j, depth + 1, avoid):
                return False
        return True

    def child_avoid(i, p, avoid):
        if i == leader:
            extra = corridor(i, p, 6)
        else:
            extra = corridor(i, p, 3)
        if avoid:
            return avoid | extra
        return extra

    def push(i, depth, avoid):
        if depth > 0 and (depth > MAX_DEPTH or step.exhausted()):
            return False
        here_dist = states[i]["dist"]
        for o in scored(i, depth, avoid):
            p = o["pose"]
            ok, blockers = step.check(i, p)
            if not ok:
                if depth == 0 and o["turn"] and o["dist"] < here_dist:
                    sw = step.sweepers(i, p)
                    if sw:
                        m = step.mark()
                        out = step.clear(i, p)
                        if out is not None and push_all(out, depth, child_avoid(i, p, avoid)):
                            return True
                        step.undo(m)
                continue
            m = step.mark()
            step.assign(i, p)
            if not blockers:
                return True
            if push_all(blockers, depth, child_avoid(i, p, avoid)):
                return True
            step.undo(m)
            if depth > 0 and step.exhausted():
                return False
        return False

    def leader_clear(i):
        # leader is waiting: push the agents in front of its best improving move off its corridor
        here = tuple(step.pose(i))
        hd = states[i]["dist"]
        opts = [o for o in step.options(i) if not o["wait"] and o["dist"] < hd and o["blocker_ids"]]
        if not opts:
            return
        opts.sort(key=lambda o: (o["dist"], o["blockers"]))
        o = opts[0]
        corr = corridor(i, o["pose"], 6) | frozenset(view.cells(i, here))
        for j in o["blocker_ids"]:
            if j == i or step.assigned(j) is not None:
                continue
            if step.exhausted():
                return
            m2 = step.mark()
            if not push(j, 1, corr):
                step.undo(m2)

    for i in step.constrained():
        m = step.mark()
        a = step.assigned(i)
        ca = corridor(i, a, 3) if a is not None else frozenset()
        if not push_all(step.blockers_of(i), 0, ca):
            step.undo(m)

    def prio(i):
        s = states[i]
        if i == leader:
            return (0, 0, 0, 0)
        if s["at_goal"]:
            return (2, 0, 0, pos_in_order.get(i, n))
        return (1, -s["elapsed"], -s["dist"], pos_in_order.get(i, n))

    for i in sorted(range(n), key=prio):
        if step.assigned(i) is not None:
            continue
        avoid = frozenset() if i == leader else lead_corr
        if push(i, 0, avoid):
            if i == leader:
                a = step.assigned(i)
                if a is not None and tuple(a) == tuple(step.pose(i)) and not states[i]["at_goal"]:
                    leader_clear(i)
            continue
        here = step.pose(i)
        ok, blockers = step.check(i, here)
        if ok and not blockers:
            step.assign(i, here)
            if i == leader and not states[i]["at_goal"]:
                leader_clear(i)
