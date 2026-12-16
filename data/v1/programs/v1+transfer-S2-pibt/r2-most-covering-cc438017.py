# v1+transfer-S2-pibt-r2: program cc438017bd19a02a (most-covering on validation: 23 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

STATE = {}
H, HF = 6, 10


def generate(order, step, view):
    S = STATE
    T, n, INF, tb = step.time, step.n_agents, view.INF, view.toolbox
    sig = tuple(tuple(a["start"]) for a in view.agents)
    if S.get("sig") != sig or T < S.get("last_t", -1):
        S.clear()
        S.update(sig=sig, boost={}, fail={}, visits={}, plans=None, last_full=-100,
                 still=0, cfg=None, best_sum=None, best_t=T, nfull=0,
                 prog_goal=-1, prog_sum=None, prog_t=T, last_deep=-1000, ndeep=0,
                 prio=sorted(range(n), key=lambda i: (-view.agents[i]["start_dist"], i)))
    new_t = S.get("last_t", -1) != T
    S["last_t"] = T
    boost, fail, visits = S["boost"], S["fail"], S["visits"]
    rng = random.Random(T * 7919 + n * 131 + 7)

    poses = [tuple(step.pose(i)) for i in range(n)]
    states = [step.state(i) for i in range(n)]
    cfg = tuple(poses)
    cur_sum = sum(s["dist"] if s["dist"] < INF else 1000 for s in states)
    n_goal = sum(1 for s in states if s["at_goal"])
    if new_t:
        for i in range(n):
            if not states[i]["at_goal"]:
                visits[(i, poses[i])] = visits.get((i, poses[i]), 0) + 1
        S["still"] = S["still"] + 1 if S["cfg"] == cfg else 0
        if S["best_sum"] is None or cur_sum < S["best_sum"]:
            S["best_sum"], S["best_t"] = cur_sum, T
        improved = False
        if n_goal > S["prog_goal"]:
            S["prog_goal"] = n_goal
            improved = True
        if S["prog_sum"] is None or cur_sum < S["prog_sum"]:
            S["prog_sum"] = cur_sum
            improved = True
        if improved:
            S["prog_t"] = T
    S["cfg"] = cfg
    all_goal = all(s["at_goal"] for s in states)

    # ---------- planning ----------
    def hold(table, i, k):
        try:
            table.hold(i, poses[i], k)
        except ValueError:
            pass

    def plan_into(table, i, cap):
        p = table.path(i, poses[i], cap)
        if not p:
            return None
        p = [tuple(q) for q in p]
        try:
            table.add_path(i, p)
        except ValueError:
            return None
        return p

    def apply_best(best):
        S["plans"], S["prio"], S["last_full"] = best[1], best[2], T
        for i in range(n):
            if i in best[1]:
                fail[i] = 0
            else:
                fail[i] = fail.get(i, 0) + 1
                boost[i] = boost.get(i, 0) + 1

    def attempt(prio, cap):
        table = tb.new_table()
        plans, failed, cost = {}, [], 0
        for i in prio:
            p = plan_into(table, i, cap)
            if p is None:
                failed.append(i)
                hold(table, i, HF)
                continue
            plans[i] = (T, p)
            cost += len(p)
        return (len(failed), cost), plans, failed

    route_cache = {}

    def route_info(i):
        if i in route_cache:
            return route_cache[i]
        cur = poses[i]
        d = view.dist(i, cur)
        cells = set(view.cells(i, cur))
        if d >= INF:
            res = (cells, set(cells))
            route_cache[i] = res
            return res
        steps = 0
        while d > 0 and steps < 400:
            steps += 1
            nxt = None
            nd = d
            for q in view.neighbours(i, cur):
                q = tuple(q)
                dq = view.dist(i, q)
                if dq < d:
                    nxt, nd = q, dq
                    break
            if nxt is None:
                break
            cur, d = nxt, nd
            for c in view.cells(i, cur):
                cells.add(c)
        res = (cells, set(view.cells(i, cur)))
        route_cache[i] = res
        return res

    def heuristic_order():
        routes, goals = [], []
        for i in range(n):
            r, g = route_info(i)
            routes.append(r)
            goals.append(g)
        block = [0] * n
        for j in range(n):
            for i in range(n):
                if i != j and goals[j] & routes[i]:
                    block[j] += 1
        return sorted(range(n), key=lambda j: (block[j], -states[j]["dist"], j))

    def reorder(prio, failed, plans):
        pc = {}

        def pcells(j):
            if j not in pc:
                s = set()
                last = None
                for q in plans[j][1]:
                    if q != last:
                        for c in view.cells(j, q):
                            s.add(c)
                        last = q
                pc[j] = s
            return pc[j]

        new = list(prio)
        for i in failed:
            if i not in new:
                continue
            idx = new.index(i)
            ri = route_info(i)[0]
            sc = set(view.cells(i, poses[i]))
            tgt = None
            for kk in range(idx):
                j = new[kk]
                if j in plans:
                    gj = set(view.cells(j, plans[j][1][-1]))
                else:
                    gj = route_info(j)[1]
                if gj & ri:
                    tgt = kk
                    break
                if j in plans and pcells(j) & sc:
                    tgt = kk
                    break
            new.pop(idx)
            new.insert(tgt if tgt is not None else 0, i)
        return new

    def search(cands, attempts, cap, seed):
        prng = random.Random(seed)
        queue = [list(c) for c in cands]
        prio = queue.pop(0)
        best, seen = None, set()
        k = 0
        while k < attempts:
            t = tuple(prio)
            if t in seen:
                rest = list(prio)
                prng.shuffle(rest)
                prio = rest
                if tuple(prio) in seen:
                    k += 1
                    continue
            seen.add(tuple(prio))
            score, plans, failed = attempt(prio, cap)
            k += 1
            if best is None or score < best[0]:
                best = (score, plans, list(prio))
            if not failed:
                break
            if queue:
                prio = queue.pop(0)
                continue
            fs = set(failed)
            nxt = reorder(prio, failed, plans)
            if tuple(nxt) in seen:
                nxt = list(failed) + [i for i in prio if i not in fs]
            tries = 0
            while tuple(nxt) in seen and tries < 5:
                rest = [i for i in best[2] if i not in fs]
                prng.shuffle(rest)
                fl = list(failed)
                if tries >= 2:
                    prng.shuffle(fl)
                if prng.random() < 0.5:
                    nxt = fl + rest
                else:
                    cut = prng.randrange(len(rest) + 1)
                    nxt = rest[:cut] + fl + rest[cut:]
                tries += 1
            prio = nxt
        apply_best(best)

    def full_replan(attempts, cap, with_heur=False):
        S["nfull"] += 1
        cands = [list(S["prio"])]
        if with_heur:
            cands.append(heuristic_order())
        search(cands, attempts, cap, T * 104729 + S["nfull"] * 7 + n)

    def deep_replan(attempts, cap):
        S["ndeep"] += 1
        search([list(S["prio"]), heuristic_order()], attempts, cap,
               T * 15485863 + S["ndeep"] * 31 + n * 3)
        S["last_deep"] = T

    def at(i, off):
        s, p = S["plans"][i]
        kk = T - s + off
        return p[kk] if kk < len(p) else p[-1]

    def on_track(i):
        pl = S["plans"]
        return pl is not None and i in pl and poses[i] == at(i, 0)

    def repair(cap, limit):
        plans = S["plans"]
        table = tb.new_table()
        good = set(i for i in plans if on_track(i))
        for i in good:
            s, p = plans[i]
            kk = T - s
            try:
                table.add_path(i, p[kk:] if kk < len(p) else [p[-1]])
            except ValueError:
                pass
        off = sorted((i for i in range(n) if i not in good),
                     key=lambda i: (-boost.get(i, 0), -states[i]["elapsed"], -states[i]["dist"], i))
        for i in off:
            plans.pop(i, None)
        for done, i in enumerate(off):
            if done >= limit:
                hold(table, i, H)
                continue
            p = plan_into(table, i, cap)
            if p is None:
                fail[i] = fail.get(i, 0) + 1
                hold(table, i, H)
            else:
                plans[i] = (T, p)
                fail[i] = 0

    if S["plans"] is None:
        full_replan(12, 25000, with_heur=True)
    elif new_t and not all_goal:
        incomplete = any(i not in S["plans"] for i in range(n))
        offtrack = any(not on_track(i) for i in range(n))
        troubled = incomplete or offtrack
        deep = troubled and T - S["prog_t"] >= 30 and T - S["last_deep"] >= 25
        if deep:
            S["still"] = 0
            S["best_t"], S["best_sum"] = T, cur_sum
            S["prog_t"] = T
            deep_replan(14, 50000)
        else:
            stalled = troubled and S["still"] >= 4
            stuck = any(fail.get(i, 0) >= 2 for i in range(n)) and T - S["last_full"] >= 3
            livelock = troubled and T - S["best_t"] >= 30 and T - S["last_full"] >= 10
            periodic = incomplete and T - S["last_full"] >= 6
            if stalled or stuck or livelock or periodic:
                if livelock or stalled:
                    cand = [i for i in range(n) if not states[i]["at_goal"]]
                    if cand:
                        j = cand[rng.randrange(len(cand))]
                        boost[j] = boost.get(j, 0) + 2
                        if j in S["prio"]:
                            S["prio"].remove(j)
                        S["prio"].insert(0, j)
                S["still"] = 0
                if livelock:
                    S["best_t"], S["best_sum"] = T, cur_sum
                full_replan(8, 20000)
            elif offtrack:
                repair(8000, 12)

    # ---------- execution (PIBT with plan following) ----------
    def ranked(i, opts, depth):
        bw = 0.25 if depth == 0 else 1.0
        keys = []
        for kk, o in enumerate(opts):
            d = min(o["dist"], INF)
            sc = d + 0.5 * visits.get((i, tuple(o["pose"])), 0) + bw * o["blockers"]
            keys.append((sc, rng.random(), kk))
        keys.sort()
        return [kk for _, _, kk in keys]

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        for kk in ranked(i, opts, depth):
            o = opts[kk]
            if depth > 0 and o["wait"]:
                continue
            ok, blockers = step.check(i, o["pose"])
            if not ok:
                if depth == 0 and o["dist"] < states[i]["dist"] and step.sweepers(i, o["pose"]):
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
            if on_track(j) and depth < 8 and follow(j, depth + 1):
                continue
            if not push(j, depth + 1):
                return False
        return True

    def follow(i, depth):
        if depth > 0 and step.exhausted():
            return False
        nxt = at(i, 1)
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
        ok, blockers = step.check(i, step.pose(i))
        if ok and not blockers:
            step.assign(i, step.pose(i))
            return True
        return False

    for i in step.constrained():
        push_all(step.blockers_of(i), 0)

    for i in sorted([i for i in S["plans"] if on_track(i)],
                    key=lambda i: (-boost.get(i, 0), -states[i]["elapsed"], i)):
        if step.assigned(i) is None and not follow(i, 0) and not stay(i):
            push(i, 0)

    pos_in = {a: kk for kk, a in enumerate(order)}

    def prio_key(i):
        s = states[i]
        if s["at_goal"]:
            return (1, 0, pos_in.get(i, n))
        return (0, -s["elapsed"], pos_in.get(i, n))

    for i in sorted(range(n), key=prio_key):
        if step.assigned(i) is not None:
            continue
        if states[i]["at_goal"]:
            if not stay(i):
                push(i, 0)
        elif not push(i, 0):
            stay(i)
