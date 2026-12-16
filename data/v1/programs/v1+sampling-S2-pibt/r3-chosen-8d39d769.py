# v1+sampling-S2-pibt-r3: program 8d39d76967ebe160 (chosen on validation: 1 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

VISITS = {}
LAST = {}


def generate(order, step, view):
    t = step.time
    n = step.n_agents
    rng = random.Random(t * 7919 + n * 104729 + 17)
    INF = view.INF

    at_goal = [False] * n
    cur_pose = [None] * n
    for i in range(n):
        st = step.state(i)
        at_goal[i] = st["at_goal"]
        cur_pose[i] = st["pose"]

    if LAST.get("t") != t:
        LAST["t"] = t
        for i in range(n):
            if not at_goal[i]:
                key = (i, cur_pose[i])
                VISITS[key] = VISITS.get(key, 0) + 1

    def score(i, pose, d):
        if d <= 0:
            return d
        return d + VISITS.get((i, pose), 0)

    def ranked(i, opts):
        sc = []
        for k, o in enumerate(opts):
            d = o["dist"]
            if d >= INF:
                continue
            goalb = 0
            for j in o["blocker_ids"]:
                if 0 <= j < n and at_goal[j]:
                    goalb += 1
            sc.append((score(i, o["pose"], d), goalb, o["blockers"], rng.random(), k))
        sc.sort()
        return [s[-1] for s in sc]

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        here = step.pose(i)
        here_score = score(i, here, step.state(i)["dist"])
        for k in ranked(i, opts):
            o = opts[k]
            if depth > 0 and o["wait"]:
                continue
            ok, blockers = step.check(i, o["pose"])
            if not ok:
                if depth == 0 and o["turn"] and (
                        o["dist"] < step.state(i)["dist"]
                        or score(i, o["pose"], o["dist"]) < here_score):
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
