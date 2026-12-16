# v1+notoolbox-S1-pibt-r1: program b67fb55fc1c9ba66 (most-covering on validation: 12 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random
from collections import deque

MEM = {}
STALL = 25


def generate(order, step, view):
    t, n, INF = step.time, step.n_agents, view.INF
    A = view.agents
    sig = (n, view.width, view.height, A[0]["start"], A[n - 1]["start"],
           A[0]["goal"], A[n - 1]["goal"])
    if MEM.get("sig") != sig or (MEM.get("last_t") is not None and t < MEM["last_t"]):
        r0 = random.Random(12345 + n)
        MEM.clear()
        MEM.update(sig=sig, last_t=None,
                   visits=[dict() for _ in range(n)],
                   recent=[deque(maxlen=10) for _ in range(n)],
                   prio=[0] * n, best=[INF] * n, lastimp=[t] * n,
                   eps=[r0.random() for _ in range(n)])
    visits, recent, prio = MEM["visits"], MEM["recent"], MEM["prio"]
    best, lastimp, eps = MEM["best"], MEM["lastimp"], MEM["eps"]
    states = [step.state(i) for i in range(n)]

    if MEM["last_t"] != t:
        MEM["last_t"] = t
        for i, st in enumerate(states):
            p = st["pose"]
            visits[i][p] = visits[i].get(p, 0) + 1
            recent[i].append(p)
            if st["at_goal"]:
                prio[i], best[i], lastimp[i] = 0, 0, t
            else:
                prio[i] += 1
                if st["dist"] < best[i]:
                    best[i], lastimp[i] = st["dist"], t
                elif t - lastimp[i] > STALL:
                    prio[i], best[i], lastimp[i] = 0, st["dist"], t

    rng = random.Random(t * 1000003 + 7919 + n)

    def penalty(i, pose):
        return 0.6 * recent[i].count(pose) + 0.05 * min(visits[i].get(pose, 0), 40)

    def ranked(i, opts, depth):
        keys = []
        for k, o in enumerate(opts):
            d = o["dist"]
            if (depth > 0 and o["wait"]) or (d >= INF and not o["wait"]):
                continue
            pen = 0.0 if d == 0 else penalty(i, o["pose"])
            r = rng.random()
            b = o["blockers"]
            if depth == 0:
                keys.append((d + pen + 0.25 * b, b, r, k))
            else:
                keys.append((d + pen + b, r, k))
        keys.sort()
        return [key[-1] for key in keys]

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        for k in ranked(i, opts, depth):
            o = opts[k]
            ok, blockers = step.check(i, o["pose"])
            if ok:
                m = step.mark()
                step.assign(i, o["pose"])
                if push_all(blockers, depth):
                    return True
                step.undo(m)
            elif (depth == 0 and o["turn"] and o["dist"] < states[i]["dist"]
                  and step.sweepers(i, o["pose"])):
                m = step.mark()
                out = step.clear(i, o["pose"])
                if out is not None and push_all(out, 0):
                    return True
                step.undo(m)
        return False

    def push_all(agents, depth):
        for j in agents:
            if step.assigned(j) is None and not push(j, depth + 1):
                return False
        return True

    for i in step.constrained():
        m = step.mark()
        if not push_all(step.blockers_of(i), 0):
            step.undo(m)

    host_idx = {a: k for k, a in enumerate(order)}

    def pkey(i):
        st = states[i]
        if st["at_goal"]:
            return (1, 0, 0, 0.0, host_idx.get(i, n))
        return (0, -prio[i], -A[i]["area"], -(st["dist"] + eps[i]), host_idx.get(i, n))

    for i in sorted(order, key=pkey):
        if step.assigned(i) is not None or push(i, 0):
            continue
        here = step.pose(i)
        ok, blockers = step.check(i, here)
        if ok and not blockers:
            step.assign(i, here)
