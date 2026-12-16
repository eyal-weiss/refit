# v1+sampling-S2-pibt-r1: program 8f0844cc213375bf (most-covering on validation: 3 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

MEM = {"visits": {}, "last": [-1]}


def generate(order, step, view):
    t = step.time
    visits = MEM["visits"]
    last = MEM["last"]
    if t < last[0]:
        visits.clear()
        last[0] = -1
    if t != last[0]:
        for i in range(step.n_agents):
            key = (i, step.pose(i))
            visits[key] = visits.get(key, 0) + 1
        last[0] = t

    def ordered(i, opts, depth):
        base = step.rank(i, opts)
        pos = {}
        for r, k in enumerate(base):
            pos[k] = r
        rng = random.Random(i * 1000003 + t * 7919 + depth)
        noise = [rng.random() for _ in opts]
        bw = 1.0 if depth > 0 else 0.25

        def key(k):
            o = opts[k]
            d = o["dist"]
            if d >= view.INF:
                return (float(view.INF) * 2, 0, 0, 0)
            v = 0
            if d > 0:
                v = visits.get((i, o["pose"]), 0)
            score = d + v + bw * o["blockers"]
            return (score, pos.get(k, len(opts)), noise[k])

        ks = sorted(range(len(opts)), key=key)
        return ks

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        st = step.state(i)
        here_dist = st["dist"]
        stuck = (not st["at_goal"]) and st["elapsed"] > 10
        for k in ordered(i, opts, depth):
            o = opts[k]
            if depth > 0 and o["wait"]:
                continue
            if o["dist"] >= view.INF:
                continue
            ok, blockers = step.check(i, o["pose"])
            if not ok:
                if depth == 0 and (o["dist"] < here_dist or (stuck and o["turn"])) \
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
