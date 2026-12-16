# v1+sampling-S2-pibt-r3: program 3b0693cf5b93edac (most-covering on validation: 2 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

STATE = {}


def generate(order, step, view):
    S = STATE
    t = step.time
    n = step.n_agents
    if S.get("view") is not view or S.get("n") != n or t < S.get("last", -1):
        S.clear()
        S["view"] = view
        S["n"] = n
        S["last"] = -1
        S["visits"] = {}
        S["best"] = {}
        S["improve"] = {}
    visits = S["visits"]
    best = S["best"]
    improve = S["improve"]
    if t != S["last"]:
        for i in range(n):
            p = step.pose(i)
            visits[(i, p)] = visits.get((i, p), 0) + 1
            d = step.state(i)["dist"]
            if i not in best or d < best[i]:
                best[i] = d
                improve[i] = t
        S["last"] = t

    rng = random.Random(t * 1000003 + n * 7919 + 17)
    INF = view.INF
    W = 0.35

    def stall_of(i):
        return t - improve.get(i, t)

    def ranked(i, opts, depth):
        base = step.rank(i, opts)
        stall = stall_of(i)
        amp = 0.05 + min(stall, 60) / 30.0
        scored = []
        for r, k in enumerate(base):
            o = opts[k]
            if depth > 0 and o["wait"]:
                continue
            d = o["dist"]
            if d >= INF:
                key = 1e9 + r
            else:
                pen = 0.0 if d == 0 else W * visits.get((i, o["pose"]), 0)
                key = d + pen + 0.2 * o["blockers"] + rng.random() * amp + r * 1e-3
            scored.append((key, k))
        scored.sort()
        return [k for _, k in scored]

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        here_dist = step.state(i)["dist"]
        stall = stall_of(i)
        for k in ranked(i, opts, depth):
            o = opts[k]
            ok, blockers = step.check(i, o["pose"])
            if not ok:
                if depth == 0 and o["turn"] and (o["dist"] < here_dist or (stall > 8 and o["dist"] < INF)):
                    if step.sweepers(i, o["pose"]):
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
    for i in order:
        if step.assigned(i) is None and not push(i, 0):
            here = step.pose(i)
            ok, blockers = step.check(i, here)
            if not ok or blockers:
                return
            step.assign(i, here)
