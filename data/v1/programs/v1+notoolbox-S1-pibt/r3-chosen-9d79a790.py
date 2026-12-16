# v1+notoolbox-S1-pibt-r3: program 9d79a7908966aa0c (chosen on validation: 10 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random
from collections import deque

MEM = {}


def generate(order, step, view):
    n = step.n_agents
    t = step.time
    INF = view.INF
    if n == 0:
        return
    sig = (n, view.width, view.height, tuple(view.agents[0]["start"]),
           tuple(view.agents[n - 1]["start"]))
    last_t = MEM.get("t")
    if MEM.get("sig") != sig or last_t is None or t < last_t:
        MEM.clear()
        MEM["hist"] = {}
        MEM["cnt"] = {}
        MEM["prog"] = {}
        MEM["defer"] = {}
        MEM["leader"] = None
        MEM["lbest"] = None
        last_t = None
    MEM["sig"] = sig
    MEM["t"] = t
    HIST = MEM["hist"]
    CNT = MEM["cnt"]
    PROG = MEM["prog"]
    DEFER = MEM["defer"]

    rng = random.Random(t * 7919 + n * 104729 + 31)
    states = [step.state(i) for i in range(n)]
    WIN = 16
    if last_t is None or t != last_t:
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
            rec = PROG.get(i)
            if rec is None or d < rec[0] or states[i]["at_goal"]:
                PROG[i] = (d, t)

    def frustration(i):
        rec = PROG.get(i)
        if rec is None or states[i]["at_goal"]:
            return 0
        return max(0, t - rec[1])

    def path_of(i, pose, K):
        poses = [pose]
        p = pose
        d = view.dist(i, p)
        if d >= INF:
            return poses
        for _ in range(K):
            if d <= 0:
                break
            best = None
            for q in view.neighbours(i, p):
                if q == p:
                    continue
                dq_ = view.dist(i, q)
                if dq_ < d and (best is None or dq_ < best[0]):
                    best = (dq_, q)
            if best is None:
                break
            d, p = best
            poses.append(p)
        return poses

    # ---- leader management ----
    leader = MEM.get("leader")
    if leader is not None:
        if leader >= n or states[leader]["at_goal"]:
            leader = None
        else:
            lb = MEM.get("lbest")
            d = states[leader]["dist"]
            if lb is None or d < lb[0]:
                MEM["lbest"] = (d, t)
            elif t - lb[1] > 30:
                DEFER[leader] = t + 60
                leader = None

    if leader is None:
        parked = {}
        for j in range(n):
            if states[j]["at_goal"]:
                for c in view.cells(j, step.pose(j)):
                    parked[c] = j
        cands = [i for i in range(n)
                 if not states[i]["at_goal"] and DEFER.get(i, -1) <= t
                 and states[i]["dist"] < INF]
        if not cands:
            cands = [i for i in range(n)
                     if not states[i]["at_goal"] and states[i]["dist"] < INF]
        cands.sort(key=lambda i: (-frustration(i), states[i]["dist"], i))
        cands = cands[:10]
        best = None
        for i in cands:
            pth = path_of(i, step.pose(i), 60)
            hit = set()
            for p in pth:
                for c in view.cells(i, p):
                    j = parked.get(c)
                    if j is not None and j != i:
                        hit.add(j)
            key = (len(hit), -frustration(i), states[i]["dist"], i)
            if best is None or key < best[0]:
                best = (key, i)
        if best is not None:
            leader = best[1]
            MEM["lbest"] = (states[leader]["dist"], t)
    MEM["leader"] = leader

    # ---- corridor of the leader ----
    corr = {}
    KC = 24
    if leader is not None:
        pth = path_of(leader, step.pose(leader), 40)
        for k, p in enumerate(pth):
            for c in view.cells(leader, p):
                if c not in corr:
                    corr[c] = k

    def corridor_pen(i, pose):
        if not corr or i == leader:
            return 0.0
        s = 0.0
        for c in view.cells(i, pose):
            k = corr.get(c)
            if k is not None:
                if k < KC:
                    s += 2.0 * (1.0 - k / KC) + 0.3
                else:
                    s += 0.3
        return s

    # ---- priority ----
    def prio_key(i):
        if i == leader:
            return (-1, 0, 0, i)
        st = states[i]
        if st["at_goal"]:
            return (1, 0, 0, i)
        return (0, -st["elapsed"], -view.agents[i]["area"], i)

    my_order = sorted(range(n), key=prio_key)
    budget = [0]
    maxd = [6]

    def option_score(i, o, depth):
        d = o["dist"]
        if d >= INF:
            return None
        pose = o["pose"]
        s = float(d)
        if i != leader:
            if d > 0:
                s += 0.5 * CNT.get(i, {}).get(pose, 0)
            s += corridor_pen(i, pose)
        bc = 0.0
        for b in o["blocker_ids"]:
            if b == i:
                continue
            bc += 0.4
            if states[b]["at_goal"]:
                bc += 0.6
            if b == leader:
                bc += 5.0
        s += bc * (2.0 if depth > 0 else 1.0)
        if o["wait"] and not states[i]["at_goal"]:
            s += 0.3
        fr = frustration(i)
        s += rng.random() * (0.2 + min(1.5, fr / 20.0))
        return s

    def push(i, depth):
        if depth > 0 and (step.exhausted() or depth > maxd[0]):
            return False
        if budget[0] <= 0:
            return False
        scored = []
        for o in step.options(i):
            if depth > 0 and o["wait"]:
                continue
            sc = option_score(i, o, depth)
            if sc is None:
                continue
            scored.append((sc, o))
        scored.sort(key=lambda x: x[0])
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
        budget[0] = 70
        maxd[0] = 6
        m = step.mark()
        if not push_all(step.blockers_of(i), 0):
            step.undo(m)

    for i in my_order:
        if step.assigned(i) is not None:
            continue
        if step.exhausted():
            budget[0] = 3
            maxd[0] = 2
        elif i == leader:
            budget[0] = 400
            maxd[0] = 10
        else:
            budget[0] = 60
            maxd[0] = 6
        m = step.mark()
        if push(i, 0):
            continue
        step.undo(m)
        here = step.pose(i)
        ok, blockers = step.check(i, here)
        if ok and not blockers:
            step.assign(i, here)
