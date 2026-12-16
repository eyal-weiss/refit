# v1+sampling-S2-pibt-r2: program 1e08dfedfc9336a6 (most-covering on validation: 3 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random
from collections import defaultdict

VISITS = defaultdict(int)
MEMO = {}


def generate(order, step, view):
    t = step.time
    n = step.n_agents
    INF = view.INF

    if MEMO.get("t") != t:
        MEMO["t"] = t
        for i in range(n):
            st = step.state(i)
            if not st["at_goal"]:
                VISITS[(i, st["pose"])] += 1

    rng = random.Random(t * 1000003 + n * 7919 + 17)

    def ranked(i, opts, depth):
        base = step.rank(i, opts)
        pos = {k: r for r, k in enumerate(base)}
        keys = []
        for k, o in enumerate(opts):
            d = o["dist"]
            if d >= INF:
                score = 1e9
            else:
                pen = VISITS.get((i, o["pose"]), 0) if d > 0 else 0
                bw = 1.0 if depth > 0 else 0.3
                score = d + pen + bw * o["blockers"]
            score += 0.001 * pos.get(k, len(opts)) + 0.0005 * rng.random()
            keys.append((score, k))
        keys.sort()
        return [k for _, k in keys]

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        if not opts:
            return False
        here_dist = step.state(i)["dist"]
        order_k = ranked(i, opts, depth)
        first = True
        for k in order_k:
            o = opts[k]
            if depth > 0 and o["wait"]:
                continue
            ok, blockers = step.check(i, o["pose"])
            if not ok:
                if depth == 0 and o["turn"] and (o["dist"] < here_dist or first) \
                        and o["dist"] < INF and step.sweepers(i, o["pose"]):
                    m = step.mark()
                    out = step.clear(i, o["pose"])
                    if out is not None and push_all(out, 0):
                        return True
                    step.undo(m)
                first = False
                continue
            first = False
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
