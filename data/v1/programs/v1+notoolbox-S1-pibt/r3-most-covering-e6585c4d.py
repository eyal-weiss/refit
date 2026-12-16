# v1+notoolbox-S1-pibt-r3: program e6585c4de93cd4d5 (most-covering on validation: 10 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random
from collections import deque

HIST = {}
CNT = {}
PROGRESS = {}
META = {}


def generate(order, step, view):
    n = step.n_agents
    t = step.time
    sig = (n, view.width, view.height, tuple(view.agents[0]["start"]),
           tuple(view.agents[n - 1]["start"]) if n > 0 else None)
    last_t = META.get("t")
    if META.get("sig") != sig or last_t is None or t < last_t:
        HIST.clear()
        CNT.clear()
        PROGRESS.clear()
    META["sig"] = sig
    META["t"] = t

    rng = random.Random(t * 7919 + n * 104729 + 17)
    states = [step.state(i) for i in range(n)]
    WIN = 24
    if last_t is None or t != last_t or not HIST:
        for i in range(n):
            p = step.pose(i)
            dq = HIST.get(i)
            if dq is None:
                dq = deque()
                HIST[i] = dq
                CNT[i] = {}
            c = CNT[i]
            dq.append(p)
            c[p] = c.get(p, 0) + 1
            if len(dq) > WIN:
                old = dq.popleft()
                v = c.get(old, 0) - 1
                if v <= 0:
                    c.pop(old, None)
                else:
                    c[old] = v
            d = states[i]["dist"]
            rec = PROGRESS.get(i)
            if rec is None or d < rec[0] or states[i]["at_goal"]:
                PROGRESS[i] = (d, t)

    def frustration(i):
        rec = PROGRESS.get(i)
        if rec is None:
            return 0
        return max(0, t - rec[1])

    pos_in_order = {a: k for k, a in enumerate(order)}

    def prio_key(i):
        st = states[i]
        if st["at_goal"]:
            return (1, 0.0, pos_in_order.get(i, 0))
        score = st["elapsed"] + 1.0 * frustration(i) + 0.01 * st["dist"]
        return (0, -score, pos_in_order.get(i, 0))

    my_order = sorted(range(n), key=prio_key)
    MAXD = 6
    ROOT_CAP = 70
    budget = [0]

    def recent(i, pose):
        c = CNT.get(i)
        if c is None:
            return 0
        return c.get(pose, 0)

    def option_score(i, o, depth):
        d = o["dist"]
        if d >= view.INF:
            return None
        pose = o["pose"]
        s = float(d)
        if d > 0:
            s += 0.5 * recent(i, pose)
        bc = 0.0
        for b in o["blocker_ids"]:
            if b == i:
                continue
            bc += 0.4
            if states[b]["at_goal"]:
                bc += 0.6
        s += bc * (2.0 if depth > 0 else 1.0)
        if o["wait"] and not states[i]["at_goal"]:
            s += 0.3
        fr = frustration(i)
        amp = 0.2 + min(2.0, fr / 15.0)
        s += rng.random() * amp
        return s

    def push(i, depth):
        if depth > 0 and (step.exhausted() or depth > MAXD):
            return False
        if budget[0] <= 0:
            return False
        opts = step.options(i)
        scored = []
        for o in opts:
            if depth > 0 and o["wait"]:
                continue
            sc = option_score(i, o, depth)
            if sc is None:
                continue
            scored.append((sc, o))
        scored.sort(key=lambda x: x[0])
        if depth > 0:
            scored = scored[:4]
        here_dist = states[i]["dist"]
        for sc, o in scored:
            if budget[0] <= 0:
                return False
            budget[0] -= 1
            pose = o["pose"]
            ok, blockers = step.check(i, pose)
            if not ok:
                if depth == 0 and o["turn"] and o["dist"] < here_dist:
                    sw = step.sweepers(i, pose)
                    if sw:
                        m = step.mark()
                        out = step.clear(i, pose)
                        if out is not None and push_all(out, 0):
                            return True
                        step.undo(m)
                continue
            m = step.mark()
            step.assign(i, pose)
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
        budget[0] = ROOT_CAP
        push_all(step.blockers_of(i), 0)

    for i in my_order:
        if step.assigned(i) is not None:
            continue
        budget[0] = ROOT_CAP if not step.exhausted() else 3
        if push(i, 0):
            continue
        here = step.pose(i)
        ok, blockers = step.check(i, here)
        if ok and not blockers:
            step.assign(i, here)
