# v1+sampling-H-lacam-r2: program 7977a63b8d3cff45 (most-covering on validation: 2 of 45 sets).
# Slot lacam.generator of family lacam; recipe v1. Exported by scripts/export_v1_data.py.
import random

VISITS = {}


def generate(order, step, view):
    t = step.time
    rng = random.Random(t * 1000003 + step.n_agents * 7919 + len(order) * 31)
    INF = view.INF

    if len(VISITS) > 1500000:
        VISITS.clear()

    # record visits of agents that are away from their goal
    for i in order:
        st = step.state(i)
        if not st["at_goal"]:
            key = (i, st["pose"])
            VISITS[key] = VISITS.get(key, 0) + 1

    def ranked(i, opts, depth):
        base = step.rank(i, opts)
        pos = {}
        for r, k in enumerate(base):
            pos[k] = r
        keys = []
        for k, o in enumerate(opts):
            d = o["dist"]
            if d >= INF:
                d = INF
            pen = 0.25 * VISITS.get((i, o["pose"]), 0)
            nb = len(o["blocker_ids"]) if o["blocker_ids"] is not None else o["blockers"]
            if depth > 0:
                score = d + pen + 0.6 * nb + (0.3 if o["turn"] else 0.0)
            else:
                score = d + pen
            keys.append((score, nb, pos.get(k, 999), rng.random(), k))
        keys.sort()
        return [x[-1] for x in keys]

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        here_dist = step.state(i)["dist"]
        for k in ranked(i, opts, depth):
            o = opts[k]
            if depth > 0 and o["wait"]:
                continue
            if o["dist"] >= INF and not o["wait"]:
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
    for i in order:
        if step.assigned(i) is None and not push(i, 0):
            here = step.pose(i)
            ok, blockers = step.check(i, here)
            if not ok or blockers:
                return
            step.assign(i, here)
