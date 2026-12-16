# v1+notoolbox-S1-pibt-r1: program 7eafa23705d6e12e (chosen on validation: 6 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random
from collections import deque

MEM = {}


def generate(order, step, view):
    t = step.time
    n = step.n_agents
    INF = view.INF
    A = view.agents
    sig = (n, view.width, view.height, A[0]["start"], A[n - 1]["start"],
           A[0]["goal"], A[n - 1]["goal"])
    last_t = MEM.get("last_t")
    if MEM.get("sig") != sig or (last_t is not None and t < last_t):
        MEM.clear()
        r0 = random.Random(4242 + 31 * n)
        MEM.update(sig=sig, last_t=None, corr={},
                   recent=[deque(maxlen=8) for _ in range(n)],
                   best=[INF] * n, lastimp=[t] * n,
                   eps=[r0.random() for _ in range(n)], rs=r0.randint(1, 10 ** 6))
    corr = MEM["corr"]
    recent = MEM["recent"]
    best = MEM["best"]
    lastimp = MEM["lastimp"]
    eps = MEM["eps"]
    K = 5
    STALL = 30

    states = [step.state(i) for i in range(n)]
    at_goal = [s["at_goal"] for s in states]

    if MEM["last_t"] != t:
        MEM["last_t"] = t
        rr = random.Random(MEM["rs"] + t * 7919)
        for i in range(n):
            st = states[i]
            recent[i].append(st["pose"])
            if st["at_goal"]:
                best[i] = 0
                lastimp[i] = t
            elif st["dist"] < best[i]:
                best[i] = st["dist"]
                lastimp[i] = t
            elif t - lastimp[i] > STALL:
                eps[i] = rr.random()
                best[i] = st["dist"]
                lastimp[i] = t
        if len(corr) > 150000:
            corr.clear()

    rng = random.Random(t * 1000003 + 7919 + n)

    def corridor(i, pose):
        key = (i, pose)
        c = corr.get(key)
        if c is not None:
            return c
        cells = set(view.cells(i, pose))
        p = pose
        d = view.dist(i, p)
        for _ in range(K):
            if d <= 0 or d >= INF:
                break
            bq = None
            bd = d
            for q in view.neighbours(i, p):
                if q == p or not view.fits(i, q):
                    continue
                dq = view.dist(i, q)
                if dq < bd:
                    bd = dq
                    bq = q
            if bq is None:
                break
            p = bq
            d = bd
            cells.update(view.cells(i, p))
        fs = frozenset(cells)
        corr[key] = fs
        return fs

    soft = set()

    def overlap(i, pose, s):
        if not s:
            return 0
        c = 0
        for cell in view.cells(i, pose):
            if cell in s:
                c += 1
        return c

    def pen(i, pose):
        return 0.5 * recent[i].count(pose)

    def bcost(o):
        c = 0.0
        for b in o["blocker_ids"]:
            c += 2.0 if at_goal[b] else 1.0
        return c

    def ranked(i, opts, depth, reserved):
        keys = []
        here_d = states[i]["dist"]
        for k, o in enumerate(opts):
            d = o["dist"]
            if depth > 0 and o["wait"]:
                continue
            if d >= INF and not o["wait"]:
                continue
            r = rng.random()
            p = 0.0 if d == 0 else pen(i, o["pose"])
            if depth == 0:
                so = 0.25 * overlap(i, o["pose"], soft)
                keys.append((d + p + so, o["blockers"], r, k))
            else:
                hv = overlap(i, o["pose"], reserved)
                dd = d - here_d if d < INF else 5
                keys.append((3.0 * hv + bcost(o) + 0.3 * dd + p, r, k))
        keys.sort()
        res = [key[-1] for key in keys]
        if depth >= 5 and len(res) > 2:
            res = res[:2]
        return res

    def push(i, depth, reserved):
        if depth > 0 and (step.exhausted() or depth > 12):
            return False
        opts = step.options(i)
        here_dist = states[i]["dist"]
        for k in ranked(i, opts, depth, reserved):
            o = opts[k]
            ok, blockers = step.check(i, o["pose"])
            if not ok:
                if (depth == 0 and o["turn"] and o["dist"] < here_dist
                        and step.sweepers(i, o["pose"])):
                    m = step.mark()
                    out = step.clear(i, o["pose"])
                    if out is not None and push_all(out, 0, reserved):
                        return True
                    step.undo(m)
                continue
            m = step.mark()
            step.assign(i, o["pose"])
            if blockers:
                res2 = reserved
                if depth == 0:
                    res2 = corridor(i, o["pose"]) if not at_goal[i] else frozenset(view.cells(i, o["pose"]))
                if push_all(blockers, depth, res2):
                    return True
                step.undo(m)
                continue
            return True
        return False

    def push_all(agents, depth, reserved):
        for j in agents:
            if step.assigned(j) is None and not push(j, depth + 1, reserved):
                return False
        return True

    for i in step.constrained():
        p = step.assigned(i)
        if p is None:
            continue
        m = step.mark()
        res = frozenset(view.cells(i, p))
        if not push_all(step.blockers_of(i), 0, res):
            step.undo(m)

    host_idx = {a: k for k, a in enumerate(order)}

    def pkey(i):
        st = states[i]
        if st["at_goal"]:
            return (1, 0.0, host_idx.get(i, n))
        return (0, -(st["elapsed"] + 20.0 * eps[i] + 0.1 * A[i]["area"]), host_idx.get(i, n))

    for i in sorted(order, key=pkey):
        if step.assigned(i) is None:
            if not push(i, 0, frozenset()):
                here = step.pose(i)
                ok, blockers = step.check(i, here)
                if ok and not blockers:
                    step.assign(i, here)
        if not at_goal[i]:
            p = step.assigned(i)
            if p is None:
                p = step.pose(i)
            if view.dist(i, p) < INF:
                soft.update(corridor(i, p))
