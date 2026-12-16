# v1+sampling-S2-pibt-r2: program 4476fdfd0381f3bb (chosen on validation: 1 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

STATE = {}


def generate(order, step, view):
    visits = STATE.setdefault("visits", {})
    t = step.time
    if STATE.get("last") != t:
        STATE["last"] = t
        for a in range(step.n_agents):
            st = step.state(a)
            if not st["at_goal"]:
                key = (a, step.pose(a))
                visits[key] = visits.get(key, 0) + 1

    INF = view.INF

    def ranked(i, opts, depth):
        base = step.rank(i, opts)
        pos = {}
        for r, k in enumerate(base):
            pos[k] = r
        rng = random.Random(t * 1000003 + i * 7919 + depth)
        keys = []
        for k, o in enumerate(opts):
            d = o["dist"]
            if d >= INF:
                score = float(INF)
            else:
                score = float(d)
                if d > 0:
                    score += 0.35 * visits.get((i, o["pose"]), 0)
            if depth > 0:
                score += 0.5 * o["blockers"]
            keys.append((score, pos.get(k, len(opts)), rng.random(), k))
        keys.sort()
        return [x[3] for x in keys]

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        here_dist = step.state(i)["dist"]
        here_visits = visits.get((i, step.pose(i)), 0)
        for k in ranked(i, opts, depth):
            o = opts[k]
            if depth > 0 and o["wait"]:
                continue
            ok, blockers = step.check(i, o["pose"])
            if not ok:
                if depth == 0 and o["turn"] and (o["dist"] < here_dist or here_visits > 6) \
                        and o["dist"] < INF and step.sweepers(i, o["pose"]):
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
