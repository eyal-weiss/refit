# v1-S1-lacam-r2: program 96c076b86a0cdc7e (chosen on validation: 24 of 50 sets).
# Slot lacam.generator of family lacam; recipe v1. Exported by scripts/export_v1_data.py.
import random

HEAT = {}
SEEN = {}
NEXT = {}
GUIDE = {}
GPATH = {}
PST = {"calls": 0, "newcfg": 0, "next_at": 1, "off": 0, "tries": 0}


def generate(order, step, view):
    n = step.n_agents
    poses = tuple(tuple(step.pose(i)) for i in range(n))
    key = hash(poses)
    visits = SEEN.get(poses, 0)
    SEEN[poses] = visits + 1
    if visits == 0:
        PST["newcfg"] += 1
    rng = random.Random((key * 1000003 + visits * 7919 + step.time) & 0xFFFFFFFF)
    INF = view.INF
    MAX_DEPTH = 10
    MAX_PUSH_OPTS = 2

    areas = [view.agents[j]["area"] for j in range(n)]
    max_area = max(areas) if areas else 1

    SKIP = False
    GROW = 3
    if n <= 40:
        LIMIT = 7000
        ATTEMPTS = min(3 * n + 2, 40)
        CAP = 20000
        MAX_TRIES = 12
        HOLDS = [0, 3, 8, 1, 0, 5]
    elif n <= 60:
        LIMIT = 3500
        ATTEMPTS = 6
        CAP = 12000
        MAX_TRIES = 6
        HOLDS = [0, 3, 0, 8]
    elif n <= 100:
        LIMIT = 4000
        ATTEMPTS = 4
        CAP = 10000
        MAX_TRIES = 10
        HOLDS = [0]
        SKIP = True
        GROW = 2
    else:
        LIMIT = 3000
        ATTEMPTS = 3
        CAP = 6000
        MAX_TRIES = 9
        HOLDS = [0]
        SKIP = True
        GROW = 2
    HK = 15

    def record_gpath(paths):
        for i, p in paths.items():
            for t in range(len(p) - 1):
                if p[t] != p[t + 1]:
                    GPATH[(i, p[t])] = p[t + 1]

    def build_plan(start):
        tb = view.toolbox
        dists = []
        for i in range(n):
            d = view.dist(i, start[i])
            if d >= INF:
                return None
            dists.append(d)
        base = sorted(range(n), key=lambda i: (-areas[i], -dists[i], i))
        pord = list(base)
        prng = random.Random((key * 31 + PST["tries"] * 977) & 0xFFFFFFFF)
        best_partial = None
        for a in range(ATTEMPTS):
            if PST["calls"] >= LIMIT:
                break
            hold_k = HOLDS[a % len(HOLDS)]
            paths = {}
            failed = None
            failed_list = []
            out_of_budget = False
            if hold_k == 0:
                table = tb.new_table()
                for i in pord:
                    if PST["calls"] >= LIMIT:
                        out_of_budget = True
                        break
                    PST["calls"] += 1
                    p = table.path(i, start[i], cap=CAP)
                    if p:
                        p = [tuple(q) for q in p]
                        if p[0] != start[i]:
                            p = None
                    if not p:
                        if SKIP:
                            failed_list.append(i)
                            table.hold(i, start[i], HK)
                            continue
                        failed = i
                        break
                    table.add_path(i, p)
                    paths[i] = p
            else:
                for k, i in enumerate(pord):
                    if PST["calls"] >= LIMIT:
                        out_of_budget = True
                        break
                    PST["calls"] += 1
                    table = tb.new_table()
                    for j in pord[:k]:
                        table.add_path(j, paths[j])
                    for j in pord[k + 1:]:
                        table.hold(j, start[j], hold_k)
                    p = table.path(i, start[i], cap=CAP)
                    if not p:
                        failed = i
                        break
                    p = [tuple(q) for q in p]
                    if p[0] != start[i]:
                        failed = i
                        break
                    paths[i] = p
            if (failed is None and not failed_list and not out_of_budget
                    and len(paths) == n):
                return [paths[i] for i in range(n)]
            if paths:
                record_gpath(paths)
            if best_partial is None or len(paths) > len(best_partial):
                best_partial = dict(paths)
            if out_of_budget:
                break
            if failed_list:
                fs = set(failed_list)
                pord = failed_list + [x for x in pord if x not in fs]
                continue
            if failed is None:
                break
            if a % 3 == 2:
                rest = [x for x in base if x != failed]
                prng.shuffle(rest)
                pord = [failed] + rest
            else:
                pord = [failed] + [x for x in pord if x != failed]
        if best_partial:
            g = {}
            for i, p in best_partial.items():
                if len(p) > 1:
                    g[i] = p[1]
            if g:
                GUIDE[start] = g
        return None

    def store_plan(paths):
        L = max(len(p) for p in paths)
        prev = tuple(paths[i][0] for i in range(n))
        for t in range(1, L):
            cur = tuple(paths[i][min(t, len(paths[i]) - 1)] for i in range(n))
            if cur != prev:
                NEXT[prev] = cur
            prev = cur

    cons = step.constrained()

    if (not PST["off"] and visits == 0 and not cons and poses not in NEXT
            and PST["tries"] < MAX_TRIES and PST["calls"] < LIMIT
            and PST["newcfg"] >= PST["next_at"]):
        PST["tries"] += 1
        PST["next_at"] = PST["next_at"] * GROW + 1
        try:
            paths = build_plan(poses)
        except ValueError:
            paths = None
            PST["off"] = 1
        if paths is not None:
            store_plan(paths)

    nxt = NEXT.get(poses)
    if nxt is not None and visits == 0:
        good = True
        for i in cons:
            a = step.assigned(i)
            if a is not None and tuple(a) != nxt[i]:
                good = False
                break
        if good:
            m = step.mark()
            for i in range(n):
                if step.assigned(i) is not None:
                    continue
                ok, _ = step.check(i, nxt[i])
                if not ok:
                    good = False
                    break
                step.assign(i, nxt[i])
            if good:
                return
            step.undo(m)

    guide = {}
    if visits < 3:
        if nxt is not None:
            for i in range(n):
                guide[i] = nxt[i]
        else:
            g = GUIDE.get(poses)
            if g:
                guide = g
    use_gpath = visits < 4 and bool(GPATH)

    st_cache = {}
    opt_cache = {}

    def st(j):
        s = st_cache.get(j)
        if s is None:
            s = step.state(j)
            st_cache[j] = s
        return s

    def opts_of(j):
        o = opt_cache.get(j)
        if o is None:
            o = step.options(j)
            opt_cache[j] = o
        return o

    def blocker_cost(i, ids):
        c = 0.0
        for j in ids:
            if j == i or step.assigned(j) is not None:
                continue
            c += 0.6 + 0.4 * areas[j] / max_area
            if st(j)["at_goal"]:
                c += 1.2
        return c

    def scored(i, depth):
        opts = opts_of(i)
        here = st(i)["dist"]
        gp = guide.get(i)
        gp2 = None
        if gp is None and use_gpath:
            gp2 = GPATH.get((i, poses[i]))
        res = []
        for o in opts:
            if o["dist"] >= INF:
                continue
            if depth > 0 and o["wait"]:
                continue
            dd = float(o["dist"] - here)
            bc = blocker_cost(i, o["blocker_ids"])
            if depth == 0:
                c = dd + 0.8 * bc
            else:
                c = 0.5 * dd + 1.5 * bc
            if o["dist"] > 0:
                h = HEAT.get((i, o["pose"]), 0)
                if h > 400:
                    h = 400
                c += 0.25 * h ** 0.5
            if o["wait"] and here > 0:
                c += 0.3
            op = tuple(o["pose"])
            if gp is not None and op == gp:
                c -= 1.0
            elif gp2 is not None and op == gp2:
                c -= 0.8
            c += rng.random() * 0.05
            res.append((c, o))
        res.sort(key=lambda t: t[0])
        return res, here

    def push(i, depth):
        if depth > 0 and (step.exhausted() or depth > MAX_DEPTH):
            return False
        cand, here = scored(i, depth)
        tried_push = 0
        for _, o in cand:
            p = o["pose"]
            ok, blockers = step.check(i, p)
            if not ok:
                if depth == 0 and o["turn"] and o["dist"] < here:
                    sw = step.sweepers(i, p)
                    if sw:
                        m = step.mark()
                        out = step.clear(i, p)
                        if out is not None and push_all(out, 0):
                            return True
                        step.undo(m)
                continue
            if blockers:
                if depth > 0:
                    if tried_push >= MAX_PUSH_OPTS:
                        continue
                    tried_push += 1
                if step.exhausted():
                    continue
            m = step.mark()
            step.assign(i, p)
            if not blockers or push_all(blockers, depth):
                return True
            step.undo(m)
        return False

    def push_all(agents, depth):
        ag = [j for j in agents if step.assigned(j) is None]
        ag.sort(key=lambda j: (st(j)["at_goal"], areas[j]))
        for j in ag:
            if step.assigned(j) is None and not push(j, depth + 1):
                return False
        return True

    for i in cons:
        bl = step.blockers_of(i)
        if bl and not push_all(bl, 0):
            return

    idx = {a: k for k, a in enumerate(order)}

    def prio(a):
        s = st(a)
        if s["at_goal"]:
            return (1, 0.0, idx[a])
        return (0, -(min(s["elapsed"], 60) + 3.0 * areas[a] / max_area), idx[a])

    ordered = sorted(order, key=prio)

    for i in ordered:
        if step.assigned(i) is not None:
            continue
        if not push(i, 0):
            here = step.pose(i)
            ok, blockers = step.check(i, here)
            if not ok:
                break
            m = step.mark()
            step.assign(i, here)
            if blockers and not push_all(blockers, 0):
                step.undo(m)
                break

    for i in range(n):
        p = step.assigned(i)
        if p is not None:
            k = (i, p)
            HEAT[k] = HEAT.get(k, 0) + 1
