# v1+notoolbox-S2-pibt-r2: program c5875fc243ad9666 (most-covering on validation: 1 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

mem = {}


def generate(order, step, view):
    t, n, INF = step.time, step.n_agents, view.INF

    if (mem.get("view") is not view or mem.get("n") != n or
            (mem.get("t") is not None and t < mem["t"] - 1 and t <= 1)):
        mem.update(view=view, n=n, visits={}, best=[None] * n, stall=[0] * n, t=None)
    visits, best, stall = mem["visits"], mem["best"], mem["stall"]

    states = [step.state(a) for a in range(n)]
    at_goal = [s["at_goal"] for s in states]

    if mem["t"] != t:
        mem["t"] = t
        for a, st in enumerate(states):
            key = (a, st["pose"])
            visits[key] = visits.get(key, 0) + 1
            d = st["dist"]
            if st["at_goal"] or d <= 0:
                best[a], stall[a] = 0, 0
            elif best[a] is None or d < best[a]:
                best[a], stall[a] = d, 0
            else:
                stall[a] += 1

    def scored(i, depth):
        rng = random.Random(t * 7919 + i * 104729 + depth * 31 + 17)
        opts = step.options(i)
        rpos = {idx: p for p, idx in enumerate(step.rank(i, opts))}
        st = stall[i]
        w, cap = (0.2, 2.0) if st < 8 else (0.4, 4.0) if st < 25 else (0.6, 7.0)
        noise = 0.3 + 0.02 * min(st, 30)
        out = []
        for k, o in enumerate(opts):
            d = o["dist"]
            if d >= INF:
                continue
            s = float(d)
            if d > 0:
                s += min(w * visits.get((i, o["pose"]), 0), cap)
            for b in o["blocker_ids"]:
                if b != i:
                    if depth == 0:
                        s += 1.3 if at_goal[b] else 0.35
                    else:
                        s += 1.5 if at_goal[b] else 1.0
            if o["wait"] and d > 0 and depth == 0:
                s += 0.1 + 0.05 * min(st, 20)
            s += rpos.get(k, len(opts)) * 0.01 + rng.random() * noise
            out.append((s, k, o))
        out.sort(key=lambda x: (x[0], x[1]))
        return [o for _, _, o in out]

    def try_clear(i, pose):
        if not step.sweepers(i, pose):
            return False
        m = step.mark()
        out = step.clear(i, pose)
        if out is not None and push_all(out, 0):
            return True
        step.undo(m)
        return False

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        here_dist = states[i]["dist"]
        first = True
        for o in scored(i, depth):
            if depth > 0 and o["wait"]:
                continue
            ok, blockers = step.check(i, o["pose"])
            if not ok:
                if (depth == 0 and o["turn"] and o["dist"] < INF
                        and (first or (o["dist"] < here_dist and stall[i] >= 3))
                        and not step.exhausted() and try_clear(i, o["pose"])):
                    return True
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
        return all(step.assigned(j) is not None or push(j, depth + 1) for j in agents)

    for i in step.constrained():
        m = step.mark()
        if not push_all(step.blockers_of(i), 0):
            step.undo(m)

    # Priority: host order, but long-stalled agents go first, rotated per epoch.
    epoch = t // 12
    erng = random.Random(epoch * 15485863 + n * 7 + 3)
    tie = {a: erng.random() for a in range(n)}
    pos = {a: k for k, a in enumerate(order)}
    stalled = [a for a in order if not at_goal[a] and stall[a] >= 10]
    stalled.sort(key=lambda a: (-min(stall[a] // 10, 4), tie[a]))
    sset = set(stalled)
    agents = stalled + [a for a in order if a not in sset]
    for a in range(n):
        if a not in pos:
            agents.append(a)

    for i in agents:
        if step.assigned(i) is not None:
            continue
        m = step.mark()
        if push(i, 0) or step.assigned(i) is not None:
            continue
        step.undo(m)
        here = step.pose(i)
        ok, blockers = step.check(i, here)
        if ok and not blockers:
            step.assign(i, here)
