# v1+notoolbox-S1-pibt-r2: program d44ce7d2d5130b19 (most-covering on validation: 17 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random
from collections import deque

STATE = {}


def generate(order, step, view):
    n = step.n_agents
    t = step.time
    INF = view.INF
    sig = (n, view.width, view.height, tuple(tuple(view.agents[i]["start"]) for i in range(n)))
    if STATE.get("sig") != sig or STATE.get("t", -1) > t:
        STATE.clear()
        STATE["sig"] = sig
        STATE["t"] = -1
        STATE["best"] = {}
        STATE["stuck"] = {}
        STATE["detour"] = {}
        STATE["boost"] = {}
        STATE["cool"] = {}
        STATE["paths"] = {}
        STATE["visits"] = {}

    best = STATE["best"]
    stuck = STATE["stuck"]
    detour = STATE["detour"]
    boost = STATE["boost"]
    cool = STATE["cool"]
    paths = STATE["paths"]
    visits = STATE["visits"]

    states = [step.state(i) for i in range(n)]
    poses = [tuple(s["pose"]) for s in states]
    pos_in_order = {a: k for k, a in enumerate(order)}
    rng = random.Random(t * 1000003 + n * 7907 + 13)

    def tcells(i, pose):
        return [tuple(c) for c in view.cells(i, pose)]

    def corridor(i, pose, L):
        pose = tuple(pose)
        key = (i, pose, L)
        c = paths.get(key)
        if c is not None:
            return c
        cells = set(tcells(i, pose))
        p = pose
        d = view.dist(i, p)
        for _ in range(L):
            if d <= 0 or d >= INF:
                break
            bq = None
            bd = d
            for q in view.neighbours(i, p):
                q = tuple(q)
                if q == p:
                    continue
                dq = view.dist(i, q)
                if dq < bd and view.fits(i, q):
                    bd = dq
                    bq = q
            if bq is None:
                break
            p = bq
            d = bd
            cells.update(tcells(i, p))
        c = frozenset(cells)
        paths[key] = c
        return c

    occ = {}
    for i in range(n):
        for c in tcells(i, poses[i]):
            occ[c] = i

    def S(j):
        return 4 + (j % 3)

    def keyf(i):
        return (states[i]["elapsed"], states[i]["dist"], -i)

    def plan_detour(i, avoid, wall, R, noise):
        start = poses[i]
        seen = {start: 0}
        dq = deque([start])
        bestp = None
        bsc = None
        while dq:
            p = dq.popleft()
            dp = seen[p]
            if dp > 0:
                ov = 0
                oc = 0
                for c in tcells(i, p):
                    if c in avoid:
                        ov += 1
                    a = occ.get(c)
                    if a is not None and a != i:
                        oc += 1
                if ov == 0:
                    dg = view.dist(i, p)
                    if dg < INF:
                        sc = 3.0 * oc + dp + 0.1 * min(dg, 100) + noise * rng.random()
                        if bsc is None or sc < bsc:
                            bsc = sc
                            bestp = p
            if dp >= R:
                continue
            for q in view.neighbours(i, p):
                q = tuple(q)
                if q in seen or not view.fits(i, q):
                    continue
                if wall:
                    bad = False
                    for c in tcells(i, q):
                        if c in wall:
                            bad = True
                            break
                    if bad:
                        continue
                seen[q] = dp + 1
                dq.append(q)
        if bestp is None:
            return None
        table = {bestp: 0}
        dq = deque([bestp])
        lim = R + 6
        while dq:
            p = dq.popleft()
            dp = table[p]
            if dp >= lim:
                continue
            for q in view.neighbours(i, p):
                q = tuple(q)
                if q in table or not view.fits(i, q):
                    continue
                if wall:
                    bad = False
                    for c in tcells(i, q):
                        if c in wall:
                            bad = True
                            break
                    if bad:
                        continue
                table[q] = dp + 1
                dq.append(q)
        return bestp, table, seen[bestp]

    if STATE["t"] != t:
        STATE["t"] = t
        if len(paths) > 150000:
            paths.clear()
        if len(visits) > 300000:
            visits.clear()
        for i in range(n):
            s = states[i]
            if s["at_goal"]:
                best[i] = 0
                stuck[i] = 0
            else:
                d = s["dist"]
                b = best.get(i, INF)
                if b == 0:
                    best[i] = d
                    stuck[i] = 0
                elif d < b:
                    best[i] = d
                    stuck[i] = 0
                else:
                    stuck[i] = stuck.get(i, 0) + 1
                if i not in detour:
                    kv = (i, poses[i])
                    visits[kv] = visits.get(kv, 0) + 1
        # detour progress
        for i in list(detour.keys()):
            dt = detour[i]
            end = False
            if t > dt["until"]:
                end = True
            elif poses[i] == dt["target"]:
                j = dt["prot"]
                blocking = False
                if j is not None and not states[j]["at_goal"]:
                    cj = corridor(j, poses[j], 6)
                    for c in dt["orig"]:
                        if c in cj:
                            blocking = True
                            break
                if blocking:
                    dt["calm"] = 0
                else:
                    dt["calm"] += 1
                    if dt["calm"] >= 2:
                        end = True
            if end:
                del detour[i]
                cool[i] = t + 10
                best[i] = 0 if states[i]["at_goal"] else states[i]["dist"]
                stuck[i] = 0
        for j in list(boost.keys()):
            if boost[j] < t or states[j]["at_goal"]:
                del boost[j]
        # detour triggers
        cand = [j for j in range(n) if not states[j]["at_goal"] and j not in detour
                and stuck.get(j, 0) >= S(j)]
        cand.sort(key=lambda j: (-stuck.get(j, 0), j))
        planned = 0
        for j in cand:
            if planned >= 4:
                break
            if j in detour:
                continue
            Cj = corridor(j, poses[j], 8)
            obs = set()
            for c in Cj:
                a = occ.get(c)
                if a is not None and a != j:
                    obs.add(a)
            if not obs:
                if stuck.get(j, 0) >= 40 and cool.get(j, -1) < t:
                    res = plan_detour(j, frozenset(), None, 6, 2.0)
                    planned += 1
                    if res is not None:
                        tg, tb, dd = res
                        detour[j] = {"target": tg, "table": tb, "until": t + dd + 15,
                                     "prot": None, "orig": frozenset(tcells(j, poses[j])), "calm": 0}
                    else:
                        cool[j] = t + 5
                continue
            avoid = None
            wall = None
            for i in sorted(obs):
                if planned >= 4:
                    break
                if i in detour or cool.get(i, -1) >= t:
                    continue
                if i in boost and stuck.get(j, 0) < 25:
                    continue
                yld = (states[i]["at_goal"] or stuck.get(i, 0) < S(i)
                       or keyf(j) > keyf(i) or stuck.get(j, 0) >= 4 * S(j))
                if not yld:
                    continue
                if avoid is None:
                    avoid = corridor(j, poses[j], 12)
                    wall = frozenset(tcells(j, poses[j]))
                res = plan_detour(i, avoid, wall, 9, 0.3)
                planned += 1
                if res is None:
                    cool[i] = t + 3
                    continue
                tg, tb, dd = res
                detour[i] = {"target": tg, "table": tb, "until": t + dd + 20,
                             "prot": j, "orig": frozenset(tcells(i, poses[i])), "calm": 0}
                boost[j] = t + 20

    bcorr = set()
    for j in boost:
        if not states[j]["at_goal"]:
            bcorr |= corridor(j, poses[j], 8)

    MAX_DEPTH = 9

    def scored(i, depth, avoid):
        dt = detour.get(i)
        boosted = i in boost
        s_at = states[i]["at_goal"]
        res = []
        for o in step.options(i):
            if depth > 0 and o["wait"]:
                continue
            if o["dist"] >= INF:
                continue
            p = tuple(o["pose"])
            if dt is not None:
                v = dt["table"].get(p)
                d = (60 + 0.01 * o["dist"]) if v is None else v
            else:
                d = o["dist"]
            pen = (0.6 if depth > 0 else 0.4) * o["blockers"]
            ov = 0
            hb = 0
            if avoid or (bcorr and not boosted):
                for c in tcells(i, p):
                    if avoid and c in avoid:
                        ov += 1
                    if not boosted and c in bcorr:
                        hb += 1
            pen += (2.0 if depth > 0 else 0.5) * ov
            pen += (1.5 if depth > 0 else 0.6) * hb
            if dt is None and d > 0:
                pen += 0.15 * min(visits.get((i, p), 0), 20)
            if o["wait"] and d > 0:
                pen += 0.2
            if dt is None and d == 0 and s_at and depth == 0 and hb == 0:
                pen -= 0.5
            res.append((d + pen + rng.random() * 0.1, o))
        res.sort(key=lambda x: x[0])
        return [o for _, o in res]

    def child_avoid(i, p, avoid):
        if i in detour:
            extra = frozenset(tcells(i, p))
        else:
            extra = corridor(i, p, 6 if i in boost else 3)
        if avoid:
            return avoid | extra
        return extra

    def push_all(js, depth, avoid):
        for j in js:
            if step.assigned(j) is None and not push(j, depth + 1, avoid):
                return False
        return True

    def push(i, depth, avoid):
        if depth > 0 and (depth > MAX_DEPTH or step.exhausted()):
            return False
        here_dist = states[i]["dist"]
        for o in scored(i, depth, avoid):
            p = tuple(o["pose"])
            ok, blockers = step.check(i, p)
            if not ok:
                if depth == 0 and o["turn"] and o["dist"] < here_dist:
                    sw = step.sweepers(i, p)
                    if sw:
                        m = step.mark()
                        out = step.clear(i, p)
                        if out is not None and push_all(out, depth, child_avoid(i, p, avoid)):
                            return True
                        step.undo(m)
                continue
            m = step.mark()
            step.assign(i, p)
            if not blockers:
                return True
            if push_all(blockers, depth, child_avoid(i, p, avoid)):
                return True
            step.undo(m)
            if depth > 0 and step.exhausted():
                return False
        return False

    def boost_clear(i):
        here = poses[i]
        hd = states[i]["dist"]
        opts = [o for o in step.options(i) if not o["wait"] and o["dist"] < hd and o["blocker_ids"]]
        if not opts:
            return
        opts.sort(key=lambda o: (o["dist"], o["blockers"]))
        o = opts[0]
        corr = corridor(i, o["pose"], 6) | frozenset(tcells(i, here))
        for j in o["blocker_ids"]:
            if j == i or step.assigned(j) is not None:
                continue
            if step.exhausted():
                return
            m2 = step.mark()
            if not push(j, 1, corr):
                step.undo(m2)

    for i in step.constrained():
        m = step.mark()
        a = step.assigned(i)
        ca = corridor(i, a, 3) if a is not None else frozenset()
        if not push_all(step.blockers_of(i), 0, ca):
            step.undo(m)

    def prio(i):
        s = states[i]
        po = pos_in_order.get(i, n)
        if i in boost and not s["at_goal"]:
            return (0, -s["elapsed"], 0, po)
        if i in detour:
            return (1, 0, 0, po)
        if not s["at_goal"]:
            return (2, -s["elapsed"], -s["dist"], po)
        return (3, 0, 0, po)

    for i in sorted(range(n), key=prio):
        if step.assigned(i) is not None:
            continue
        if push(i, 0, frozenset()):
            if i in boost and not states[i]["at_goal"]:
                a = step.assigned(i)
                if a is not None and tuple(a) == poses[i]:
                    boost_clear(i)
            continue
        here = poses[i]
        ok, blockers = step.check(i, here)
        if ok and not blockers:
            step.assign(i, here)
            if i in boost and not states[i]["at_goal"]:
                boost_clear(i)
