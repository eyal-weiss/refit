# v1+notoolbox-S2-pibt-r3: program 81378477335ecbdf (most-covering on validation: 2 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

VISITS = {}
STUCK = {}
LAST = {}


def generate(order, step, view):
    t = step.time
    n = step.n_agents
    INF = view.INF
    rng = random.Random(t * 7919 + n * 104729 + 17)

    states = [step.state(i) for i in range(n)]
    fresh = LAST.get("t") != t
    LAST["t"] = t
    if fresh:
        for i in range(n):
            s = states[i]
            if s["at_goal"]:
                STUCK[i] = (s["dist"], 0)
                continue
            key = (i,) + tuple(s["pose"])
            VISITS[key] = VISITS.get(key, 0) + 1
            b, c = STUCK.get(i, (INF, 0))
            if s["dist"] < b:
                STUCK[i] = (s["dist"], 0)
            else:
                STUCK[i] = (b, c + 1)

    pos = {a: k for k, a in enumerate(order)}

    def prio_key(i):
        s = states[i]
        c = STUCK.get(i, (INF, 0))[1]
        return (1 if s["at_goal"] else 0, -min(c, 40) // 4, pos.get(i, n))

    my_order = sorted(order, key=prio_key)

    def score(i, o, depth):
        d = o["dist"]
        if d >= INF:
            return None
        v = VISITS.get((i,) + tuple(o["pose"]), 0)
        sc = d + 0.7 * min(v, 30) + 0.4 * o["blockers"] + rng.random() * 0.3
        if o["wait"] and not states[i]["at_goal"]:
            sc += 0.5
        if depth > 0:
            sc += 2.0 * o["blockers"]
        return sc

    def ranked(i, depth):
        opts = step.options(i)
        lst = []
        for o in opts:
            if depth > 0 and o["wait"]:
                continue
            sc = score(i, o, depth)
            if sc is None:
                continue
            lst.append((sc, o))
        if not lst and depth > 0:
            for o in opts:
                if not o["wait"]:
                    lst.append((1e6 + rng.random(), o))
        lst.sort(key=lambda p: p[0])
        return [o for _, o in lst]

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        here_dist = states[i]["dist"]
        frustrated = STUCK.get(i, (INF, 0))[1] > 3
        for o in ranked(i, depth):
            p = o["pose"]
            ok, blockers = step.check(i, p)
            if not ok:
                if depth == 0 and o["turn"] and (o["dist"] < here_dist or frustrated):
                    sw = step.sweepers(i, p)
                    if sw:
                        m = step.mark()
                        out = step.clear(i, p)
                        if out is not None and push_all(out, depth):
                            return True
                        step.undo(m)
                continue
            m = step.mark()
            step.assign(i, p)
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
        push_all(step.blockers_of(i), 0)

    for i in my_order:
        if step.assigned(i) is not None:
            continue
        if push(i, 0):
            continue
        here = step.pose(i)
        ok, blockers = step.check(i, here)
        if ok and not blockers:
            step.assign(i, here)
