# v1-R-pibt-r1: program 1ff6d0285ed10214 (most-covering on validation: 30 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random
import heapq

STATE = {}

CAP, CAP_FULL, CAP_BIG = 4000, 5000, 10000
HOLD, GAP, RETRY, ATT, H, STAG = 10, 4, 3, 4, 5, 25


def generate(order, step, view):
    tb = view.toolbox
    T = step.time
    n = step.n_agents
    INF = view.INF
    cur = [tuple(step.pose(i)) for i in range(n)]
    S = STATE

    f = 48.0 / max(1, n)
    if f < 1.0:
        f = 1.0
    if f > 3.0:
        f = 3.0
    cap = int(CAP * f)
    cap_full = int(CAP_FULL * f)
    cap_big = int(CAP_BIG * f)
    att_base = ATT + int(4 * (f - 1.0))

    # ---------- per-run state ----------
    key = (n, view.width, view.height, tuple(tuple(view.agents[i]["start"]) for i in range(n)))
    if S.get("key") != key or T < S.get("lastT", -1):
        S.clear()
        gc = []
        for i in range(n):
            a = view.agents[i]
            g = a["goal"]
            h = g[2] if g[2] is not None else a["start"][2]
            gc.append(set(tuple(c) for c in view.cells(i, (g[0], g[1], h))))
        S.update(key=key, plans={}, failed=[], lastfull=-1000, lastretry=-1000,
                 prev=[None] * n, frozen=0, seenT=-1, pcache={}, visits={}, rank={},
                 bestprog=None, lastprog=T, nfull=0, gcells=gc,
                 tie=[random.Random(99991 + 7919 * i).random() for i in range(n)])
    S["lastT"] = T
    plans, pcache, visits = S["plans"], S["pcache"], S["visits"]
    gcells, tie, rank = S["gcells"], S["tie"], S["rank"]

    states = [step.state(i) for i in range(n)]
    dists = [s["dist"] for s in states]
    areas = [view.agents[i]["area"] for i in range(n)]

    # ---------- once per timestep: freeze / progress / visits ----------
    if S["seenT"] != T:
        S["seenT"] = T
        prev = S["prev"]
        moved = False
        for i in range(n):
            if prev[i] is not None and prev[i] != cur[i]:
                moved = True
            prev[i] = cur[i]
            if not states[i]["at_goal"]:
                visits[(i, cur[i])] = visits.get((i, cur[i]), 0) + 1
        if T > 0 and not moved and not all(s["at_goal"] for s in states):
            S["frozen"] += 1
            r = random.Random(T * 7919 + S["frozen"] * 31 + 3)
            for i in range(n):
                tie[i] = r.random()
        else:
            S["frozen"] = 0
        prog = (sum(1 for s in states if s["at_goal"]), -sum(d for d in dists if d < INF))
        if S["bestprog"] is None or prog > S["bestprog"]:
            S["bestprog"] = prog
            S["lastprog"] = T
    frozen = S["frozen"]
    stuck = T - S["lastprog"] >= STAG

    # ---------- priority ordering helpers ----------
    def spath(i):
        p = cur[i]
        k = (i, p)
        if k in pcache:
            return pcache[k]
        cells = set()
        d = view.dist(i, p)
        steps = 0
        while 0 < d < INF and steps < 3000:
            steps += 1
            cells.update(tuple(c) for c in view.cells(i, p))
            best, bd = None, d
            for q in view.neighbours(i, p):
                q = tuple(q)
                if q == p or not view.fits(i, q):
                    continue
                dq = view.dist(i, q)
                if dq < bd:
                    bd, best = dq, q
            if best is None:
                break
            p, d = best, bd
        cells.update(tuple(c) for c in view.cells(i, p))
        pcache[k] = cells
        return cells

    def topo(boost, ties, subset=None):
        members = list(range(n)) if subset is None else list(subset)
        mset = set(members)
        pc = {i: spath(i) for i in members}
        succ = {i: [] for i in members}
        indeg = {i: 0 for i in members}
        for i in members:
            for j in members:
                if j != i and not gcells[j].isdisjoint(pc[i]):
                    succ[i].append(j)
                    indeg[j] += 1

        def kf(i):
            return (0 if i in boost else 1, -areas[i], -dists[i], ties[i], i)

        heap = [(kf(i), i) for i in members if indeg[i] == 0]
        heapq.heapify(heap)
        done = set()
        out = []
        while len(out) < len(members):
            if not heap:
                c = min((i for i in members if i not in done), key=lambda i: (indeg[i], kf(i)))
                indeg[c] = 0
                heapq.heappush(heap, (kf(c), c))
            _, i = heapq.heappop(heap)
            if i in done:
                continue
            done.add(i)
            out.append(i)
            for j in succ[i]:
                if j not in done and j in mset:
                    indeg[j] -= 1
                    if indeg[j] == 0:
                        heapq.heappush(heap, (kf(j), j))
        return out

    def at(i, t):
        e = plans.get(i)
        if e is None or t < e[0]:
            return None
        p = e[1]
        return p[min(t - e[0], len(p) - 1)]

    # ---------- space-time planning ----------
    def plan_order(ordr, bigset):
        table = tb.new_table()
        new, failed = {}, []
        base_cap = cap_full if stuck else cap
        for i in ordr:
            p = table.path(i, cur[i], cap_big if i in bigset else base_cap)
            if not p:
                failed.append(i)
                table.hold(i, cur[i], HOLD)
                continue
            p = [tuple(q) for q in p]
            table.add_path(i, p)
            new[i] = p
        return new, failed

    def full_replan(prev_failed):
        S["nfull"] += 1
        rng = random.Random(T * 1000003 + 7 * n + 17 + frozen * 101 + S["nfull"] * 13)
        fs = set(prev_failed)
        bigset = set(prev_failed) if stuck else set()
        best = None
        mover_idx = 3 if stuck else 2
        for a in range(att_base + (4 if stuck else 0)):
            if a == 0:
                ordr = topo(set(), tie)
            elif a == 1:
                ordr = topo(fs, tie)
            elif stuck and a == 2:
                kk = lambda i: (-areas[i], -dists[i], i)
                ordr = sorted(fs, key=kk) + [i for i in sorted(range(n), key=kk) if i not in fs]
            elif a == mover_idx:
                f2 = sorted(fs, key=lambda i: (-areas[i], -dists[i], i))
                movers = [i for i in range(n) if i not in fs and not states[i]["at_goal"]]
                parked = [i for i in range(n) if i not in fs and states[i]["at_goal"]]
                ordr = f2 + (topo(set(), tie, movers) if movers else []) + \
                    (topo(set(), tie, parked) if parked else [])
            elif stuck and a % 2 == 0:
                ordr = list(range(n))
                rng.shuffle(ordr)
                f2 = sorted(fs, key=lambda i: (-areas[i], rng.random()))
                ordr = f2 + [i for i in ordr if i not in fs]
            else:
                rt = [rng.random() for _ in range(n)]
                f2 = list(fs)
                rng.shuffle(f2)
                ordr = f2 + [i for i in topo(set(), rt) if i not in fs]
            new, fl = plan_order(ordr, bigset)
            score = (len(fl), sum(len(p) for p in new.values()))
            if best is None or score < best[2]:
                best = (new, fl, score, ordr)
            if not fl:
                break
            fs |= set(fl)
        return best

    for i in list(plans):
        if at(i, T) != cur[i]:
            del plans[i]

    prev_failed = [i for i in S["failed"] if i not in plans]
    unplanned = [i for i in range(n) if i not in plans]
    if not rank:
        rank.update({a: r for r, a in enumerate(topo(set(), tie))})

    if unplanned:
        pfs = set(prev_failed)
        if T - S["lastretry"] >= RETRY or frozen >= 1:
            to_plan = list(unplanned)
            S["lastretry"] = T
        else:
            to_plan = [i for i in unplanned if i not in pfs]
        failed = []
        if to_plan:
            table = tb.new_table()
            for i, (s, p) in plans.items():
                k = T - s
                table.add_path(i, p[k:] if k < len(p) else [p[-1]])
            tps = set(to_plan)
            for i in unplanned:
                if i not in tps:
                    table.hold(i, cur[i], HOLD)
                    failed.append(i)
            to_plan.sort(key=lambda i: (rank.get(i, n), i))
            for i in to_plan:
                p = table.path(i, cur[i], cap_big if (stuck and i in pfs) else cap)
                if p:
                    p = [tuple(q) for q in p]
                    table.add_path(i, p)
                    plans[i] = (T, p)
                else:
                    failed.append(i)
                    table.hold(i, cur[i], HOLD)
        else:
            failed = list(unplanned)
        gap = GAP + 1 if stuck else GAP
        if failed and (T - S["lastfull"] >= gap or (frozen >= 2 and T - S["lastfull"] >= 2)):
            S["lastfull"] = T
            res = full_replan(failed)
            if res is not None:
                nf = len(res[1])
                if nf < len(failed) or ((frozen >= 2 or stuck) and nf <= len(failed)):
                    plans.clear()
                    for i, p in res[0].items():
                        plans[i] = (T, p)
                    failed = list(res[1])
                    rank.clear()
                    rank.update({a: r for r, a in enumerate(res[3])})
                    if stuck:
                        r = random.Random(T * 4421 + 77 + S["nfull"])
                        for i in range(n):
                            tie[i] = r.random()
        S["failed"] = failed
    else:
        S["failed"] = []

    # ---------- planned next poses and near-future occupancy ----------
    pref = {}
    for i in range(n):
        if at(i, T) == cur[i]:
            nx = at(i, T + 1)
            if nx is not None:
                pref[i] = nx

    fut = {}
    for i in pref:
        for k in range(1, H + 1):
            q = at(i, T + k)
            if q is None:
                break
            for c in view.cells(i, q):
                c = tuple(c)
                if fut.get(c, k + 1) > k:
                    fut[c] = k

    # ---------- PIBT ----------
    rng2 = random.Random(T * 7777 + 31)
    vw = 1.0 if stuck else 0.5

    def option_order(i, opts, depth):
        idx = list(step.rank(i, opts))
        want = pref.get(i)
        if want is not None:
            for k in range(len(opts)):
                if tuple(opts[k]["pose"]) == want:
                    return [k] + [j for j in idx if j != k]
            return idx
        pos = {k: r for r, k in enumerate(idx)}
        sc = {}
        for k in idx:
            o = opts[k]
            pz = tuple(o["pose"])
            hard = soft = 0
            if fut:
                for c in view.cells(i, pz):
                    v = fut.get(tuple(c))
                    if v is not None:
                        if v == 1:
                            hard += 1
                        else:
                            soft += H + 1 - v
            d = o["dist"]
            s = float(d)
            if d > 0:
                s += vw * visits.get((i, pz), 0)
            s += 0.3 * soft
            s += (1.0 if depth > 0 else 0.2) * len(o["blocker_ids"])
            s += 0.01 * rng2.random()
            sc[k] = (1 if hard else 0, s, pos[k])
        return sorted(idx, key=lambda k: sc[k])

    def push(i, depth):
        if depth > 0 and (step.exhausted() or depth > 12):
            return False
        opts = step.options(i)
        if not opts:
            return False
        for k in option_order(i, opts, depth):
            o = opts[k]
            if depth > 0 and o["wait"]:
                continue
            ok, blockers = step.check(i, o["pose"])
            if not ok:
                if depth == 0 and o["dist"] < dists[i] and step.sweepers(i, o["pose"]):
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

    rankpos = {a: r for r, a in enumerate(order)}
    planned_seq = sorted((i for i in range(n) if i in pref),
                         key=lambda i: (rank.get(i, n), rankpos.get(i, n)))
    rest = sorted((i for i in order if i not in pref),
                  key=lambda i: (1 if states[i]["at_goal"] else 0, -states[i]["elapsed"],
                                 tie[i], rankpos[i]))
    for i in planned_seq + rest:
        if step.assigned(i) is None and not push(i, 0):
            ok, blockers = step.check(i, step.pose(i))
            if not ok or blockers:
                return
            step.assign(i, step.pose(i))
