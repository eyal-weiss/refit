# v1+transfer-S2-pibt-r3: program 30674f8dae91ab26 (most-covering on validation: 33 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random
import heapq

STATE = {}


def generate(order, step, view):
    S = STATE
    T = step.time
    n = step.n_agents
    INF = view.INF
    sig = tuple(tuple(a["start"]) for a in view.agents)
    if S.get("sig") != sig or T < S.get("last_t", -1):
        S.clear()
        S["sig"] = sig
        S["boost"] = {}
        S["fail"] = {}
        S["next_try"] = {}
        S["visits"] = {}
        S["plans"] = None
        S["last_full"] = -100
        S["still"] = 0
        S["cfg"] = None
        S["best_sum"] = None
        S["best_t"] = T
        S["nfull"] = 0
        S["topo"] = None
        S["pp_order"] = None
        S["bigleft"] = 60
    new_t = S.get("last_t", -1) != T
    S["last_t"] = T
    tb = view.toolbox
    boost = S["boost"]
    fail = S["fail"]
    next_try = S["next_try"]
    visits = S["visits"]
    H = 6
    H_FAIL = 14
    KS = (3, 0, 6, 2, 0, 4)
    rng = random.Random(T * 7919 + n * 131 + 7)

    def compute_topo():
        goalcells = {}
        paths = {}
        for i in range(n):
            pose = tuple(view.agents[i]["start"])
            cells = set(view.cells(i, pose))
            for _ in range(400):
                d = view.dist(i, pose)
                if d <= 0 or d >= INF:
                    break
                best = None
                for nb in view.neighbours(i, pose):
                    nb = tuple(nb)
                    if nb == pose or not view.fits(i, nb):
                        continue
                    dn = view.dist(i, nb)
                    if dn < d and (best is None or dn < best[0]):
                        best = (dn, nb)
                if best is None:
                    break
                pose = best[1]
                cells.update(view.cells(i, pose))
            paths[i] = cells
            for c in view.cells(i, pose):
                goalcells.setdefault(c, set()).add(i)
        succ = {i: set() for i in range(n)}
        indeg = [0] * n
        for i in range(n):
            for c in paths[i]:
                for j in goalcells.get(c, ()):
                    if j != i and j not in succ[i]:
                        succ[i].add(j)
                        indeg[j] += 1
        sd = [min(view.agents[i]["start_dist"], 10 ** 6) for i in range(n)]
        heap = [(-sd[i], i) for i in range(n) if indeg[i] == 0]
        heapq.heapify(heap)
        out = []
        done = set()
        while len(out) < n:
            if not heap:
                rem = [i for i in range(n) if i not in done]
                k = min(rem, key=lambda i: (indeg[i], -sd[i], i))
                indeg[k] = 0
                heapq.heappush(heap, (-sd[k], k))
            _, i = heapq.heappop(heap)
            if i in done:
                continue
            done.add(i)
            out.append(i)
            for j in succ[i]:
                if j in done:
                    continue
                indeg[j] -= 1
                if indeg[j] == 0:
                    heapq.heappush(heap, (-sd[j], j))
        return {i: k for k, i in enumerate(out)}

    if S["topo"] is None:
        S["topo"] = compute_topo()
    topo = S["topo"]

    poses = [tuple(step.pose(i)) for i in range(n)]
    states = [step.state(i) for i in range(n)]
    if new_t:
        for i in range(n):
            if not states[i]["at_goal"]:
                key = (i, poses[i])
                visits[key] = visits.get(key, 0) + 1
    cfg = tuple(poses)
    if new_t:
        if S["cfg"] == cfg:
            S["still"] += 1
        else:
            S["still"] = 0
    S["cfg"] = cfg
    all_goal = all(s["at_goal"] for s in states)

    cur_sum = 0
    for s in states:
        d = s["dist"]
        cur_sum += d if d < INF else 1000
    if new_t:
        if S["best_sum"] is None or cur_sum < S["best_sum"]:
            S["best_sum"] = cur_sum
            S["best_t"] = T

    def build(fixed, held, exclude):
        table = tb.new_table()
        for j, p in fixed.items():
            if j == exclude:
                continue
            try:
                table.add_path(j, p)
            except ValueError:
                try:
                    table.hold(j, poses[j], H)
                except ValueError:
                    pass
        for j, k in held.items():
            if j == exclude or k <= 0:
                continue
            try:
                table.hold(j, poses[j], k)
            except ValueError:
                pass
        return table

    def plan_one(i, fixed, held, cap, big=None):
        table = build(fixed, held, i)
        try:
            p = table.path(i, poses[i], cap)
        except ValueError:
            p = None
        if (p is None or len(p) == 0) and big is not None and big[0] > 0 and S["bigleft"] > 0:
            big[0] -= 1
            S["bigleft"] -= 1
            try:
                p = table.path(i, poses[i], cap * 5)
            except ValueError:
                p = None
        if p is None or len(p) == 0:
            return None
        return [tuple(q) for q in p]

    def attempt(prio, cap, abort, k0, big=None):
        fixed = {}
        plans = {}
        failed = []
        held = {j: k0 for j in prio}
        for i in prio:
            held.pop(i, None)
            p = plan_one(i, fixed, held, cap, big)
            if p is None:
                failed.append(i)
                if abort:
                    return plans, failed
                held[i] = H_FAIL
                continue
            fixed[i] = p
            plans[i] = (T, p)
        return plans, failed

    def full_replan(max_attempts, cap):
        S["nfull"] += 1
        prng = random.Random(T * 104729 + S["nfull"] * 7 + n)
        base = S["pp_order"]
        if base is None:
            base = sorted(range(n), key=lambda i: (topo.get(i, n), i))
        prio = sorted(base, key=lambda i: -boost.get(i, 0))
        tried = set()
        best_prio = list(prio)
        best_np = -1
        best_k = KS[0]
        success = None
        for a in range(max_attempts):
            k0 = KS[(a + S["nfull"]) % len(KS)]
            if (tuple(prio), k0) in tried:
                head = prio[:1]
                rest = prio[1:]
                rest.sort(key=lambda i: prng.random())
                prio = head + rest
                if (tuple(prio), k0) in tried:
                    prio.sort(key=lambda i: prng.random())
            tried.add((tuple(prio), k0))
            plans, failed = attempt(prio, cap, True, k0)
            if not failed:
                success = (plans, list(prio))
                break
            if len(plans) > best_np:
                best_np = len(plans)
                best_prio = list(prio)
                best_k = k0
            f = failed[0]
            idx = prio.index(f)
            prio.remove(f)
            if idx == 0:
                prio.append(f)
            else:
                prio.insert(0, f)
                boost[f] = boost.get(f, 0) + 1
        if success is not None:
            plans, prio = success
        else:
            noise = {i: prng.random() for i in range(n)}
            alt = sorted(range(n), key=lambda i: (-boost.get(i, 0),
                                                  topo.get(i, n) * (0.5 + noise[i]), noise[i]))
            cands = [(best_prio, best_k), (alt, KS[S["nfull"] % len(KS)])]
            chosen = None
            for pr, k in cands:
                pl, fl = attempt(list(pr), cap, False, k, [2])
                cost = 0
                for _s, pp in pl.values():
                    cost += len(pp)
                sc = (len(fl), cost)
                if chosen is None or sc < chosen[0]:
                    chosen = (sc, pl, list(pr))
                if not fl:
                    break
            plans = chosen[1]
            prio = chosen[2]
        S["plans"] = plans
        S["pp_order"] = prio
        S["last_full"] = T
        for i in range(n):
            if i in plans:
                fail[i] = 0
                next_try[i] = T
            else:
                fail[i] = fail.get(i, 0) + 1
                next_try[i] = T + min(2 ** fail[i], 8)

    def expected(i):
        s, p = S["plans"][i]
        k = T - s
        return p[k] if k < len(p) else p[-1]

    def on_track(i):
        pl = S["plans"]
        return pl is not None and i in pl and poses[i] == expected(i)

    def remaining(i):
        s, p = S["plans"][i]
        k = T - s
        return p[k:] if k < len(p) else [p[-1]]

    def repair(cap, limit):
        plans = S["plans"]
        good = [i for i in plans if on_track(i)]
        gs = set(good)
        fixed = {}
        for i in good:
            fixed[i] = remaining(i)
        off = [i for i in range(n) if i not in gs]
        off.sort(key=lambda i: (-boost.get(i, 0), -states[i]["elapsed"], topo.get(i, n), i))
        for i in off:
            if i in plans:
                del plans[i]
        todo = []
        held = {}
        cnt = 0
        for i in off:
            if cnt < limit and next_try.get(i, -1) <= T:
                cnt += 1
                todo.append(i)
                held[i] = 3
            else:
                held[i] = H_FAIL
        for i in todo:
            held.pop(i, None)
            p = plan_one(i, fixed, held, cap)
            if p is None:
                fail[i] = fail.get(i, 0) + 1
                next_try[i] = T + min(2 ** fail[i], 8)
                held[i] = H_FAIL
                continue
            fixed[i] = p
            plans[i] = (T, p)
            fail[i] = 0
            next_try[i] = T

    if S["plans"] is None:
        full_replan(16, 20000)
    elif new_t:
        plans0 = S["plans"]
        off_any = any((not states[i]["at_goal"]) and not on_track(i) for i in range(n))
        unplanned = [i for i in range(n) if i not in plans0]
        stalled = (not all_goal) and S["still"] >= 4 and off_any
        stuck = any(fail.get(i, 0) >= 2 for i in range(n)) and T - S["last_full"] >= 3
        periodic = bool(unplanned) and T - S["last_full"] >= 10
        livelock = (not all_goal) and T - S["best_t"] >= 30 and T - S["last_full"] >= 10
        if stalled or stuck or livelock or periodic:
            if stalled or livelock:
                for i in range(n):
                    if not states[i]["at_goal"] and i not in plans0:
                        boost[i] = boost.get(i, 0) + 1
            if (stalled and rng.random() < 0.5) or livelock:
                cand = [i for i in range(n) if not states[i]["at_goal"]]
                if cand:
                    j = cand[rng.randrange(len(cand))]
                    boost[j] = boost.get(j, 0) + 2
            S["still"] = 0
            if livelock:
                S["best_t"] = T
                S["best_sum"] = cur_sum
            full_replan(8, 12000)
        else:
            if any(not on_track(i) for i in range(n)):
                repair(8000, 12)

    plans = S["plans"]

    def active(i):
        s, p = plans[i]
        return T - s + 1 < len(p)

    resv = {}
    for i in plans:
        if on_track(i):
            s, p = plans[i]
            k = T - s
            seg = p[k + 1:k + 6] if active(i) else [p[-1]]
            for q in seg:
                for c in view.cells(i, q):
                    resv[c] = i

    def want(i):
        s, p = plans[i]
        k = T - s
        return p[k + 1] if k + 1 < len(p) else p[-1]

    def ranked(i, opts, depth):
        bw = 0.25 if depth == 0 else 1.0
        keys = []
        for kk, o in enumerate(opts):
            d = o["dist"]
            if d >= INF:
                d = INF
            sc = d + 0.5 * visits.get((i, tuple(o["pose"])), 0) + bw * o["blockers"]
            if resv:
                for c in view.cells(i, tuple(o["pose"])):
                    r = resv.get(c)
                    if r is not None and r != i:
                        sc += 3.0
                        break
            keys.append((sc, rng.random(), kk))
        keys.sort()
        return [kk for _, _, kk in keys]

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        here_dist = states[i]["dist"]
        for kk in ranked(i, opts, depth):
            o = opts[kk]
            if depth > 0 and o["wait"]:
                continue
            ok, blockers = step.check(i, o["pose"])
            if not ok:
                if depth == 0 and o["dist"] < here_dist and step.sweepers(i, o["pose"]):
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
            if step.assigned(j) is not None:
                continue
            if j in plans and on_track(j) and active(j) and depth < 8 and follow(j, depth + 1):
                continue
            if not push(j, depth + 1):
                return False
        return True

    def follow(i, depth):
        if depth > 0 and step.exhausted():
            return False
        nxt = want(i)
        ok, bl = step.check(i, nxt)
        if not ok:
            return False
        m = step.mark()
        step.assign(i, nxt)
        if push_all(bl, depth):
            return True
        step.undo(m)
        return False

    def stay(i):
        here = step.pose(i)
        ok, blockers = step.check(i, here)
        if ok and not blockers:
            step.assign(i, here)
            return True
        return False

    for i in step.constrained():
        push_all(step.blockers_of(i), 0)

    exec_order = sorted([i for i in plans if on_track(i) and active(i)],
                        key=lambda i: (-boost.get(i, 0), -states[i]["elapsed"], i))
    for i in exec_order:
        if step.assigned(i) is None:
            if not follow(i, 0):
                if not stay(i):
                    push(i, 0)

    pos_in = {a: kk for kk, a in enumerate(order)}

    def prio_key(i):
        s = states[i]
        if s["at_goal"]:
            return (1, 0, pos_in.get(i, n))
        return (0, -boost.get(i, 0), -s["elapsed"], pos_in.get(i, n))

    for i in sorted(range(n), key=prio_key):
        if step.assigned(i) is not None:
            continue
        if states[i]["at_goal"] or (i in plans and on_track(i)):
            if stay(i):
                continue
        push(i, 0)
