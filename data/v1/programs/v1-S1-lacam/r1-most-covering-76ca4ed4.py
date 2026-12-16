# v1-S1-lacam-r1: program 76ca4ed4d6c6a1b7 (most-covering on validation: 23 of 50 sets).
# Slot lacam.generator of family lacam; recipe v1. Exported by scripts/export_v1_data.py.
import random

STORE = {}


def generate(order, step, view):
    n = view.n_agents
    ags = view.agents
    tb = view.toolbox

    def to_t(p):
        return (int(p[0]), int(p[1]), p[2])

    ikey = (view.width, view.height, n,
            tuple(tuple(a["start"]) for a in ags),
            tuple(tuple(a["goal"]) for a in ags))
    S = STORE.get(ikey)
    if S is None:
        S = {"plan": None, "built": False, "calls": 0, "replans": 0,
             "gen": 0, "last": 0, "tried": set()}
        STORE[ikey] = S
    S["gen"] += 1

    GLOBAL_CAP = max(40 * n, 1600)
    MAX_REPLANS = 8
    COOLDOWN = 100

    def build_plan(cur, budget, seed_extra, prev):
        seed = 0
        for a in ags:
            s = a["start"]
            seed = (seed * 131 + int(s[0]) * 37 + int(s[1]) * 7 + a["area"]) % 1000003
        rng = random.Random(seed + n * 9973 + seed_extra * 7919)
        calls = [0]
        dnow = []
        for i in range(n):
            d = view.dist(i, cur[i])
            dnow.append(d if d < view.INF else 10 ** 6)

        def attempt(prio, fail_limit):
            table = tb.new_table()
            paths = {}
            failed = []
            for idx, i in enumerate(prio):
                if calls[0] >= budget:
                    failed.extend(prio[idx:])
                    return paths, failed
                calls[0] += 1
                p = table.path(i, cur[i])
                if p:
                    table.add_path(i, p)
                    paths[i] = [to_t(q) for q in p]
                else:
                    failed.append(i)
                    if len(failed) > fail_limit:
                        failed.extend(prio[idx + 1:])
                        return paths, failed
            return paths, failed

        def cost(paths):
            return sum(len(v) for v in paths.values())

        best = {}
        best_failed = list(range(n))
        best_order = list(range(n))
        tried = set()

        def consider(prio):
            nonlocal best, best_failed, best_order
            t = tuple(prio)
            if t in tried:
                return None
            tried.add(t)
            paths, failed = attempt(prio, len(best_failed))
            if len(failed) < len(best_failed) or (
                len(failed) == len(best_failed) and len(paths) == len(best)
                and cost(paths) < cost(best)
            ):
                best = paths
                best_failed = failed
                best_order = list(prio)
            return failed

        prio_a = sorted(range(n), key=lambda i: (-ags[i]["area"], -dnow[i], i))
        prio_b = sorted(range(n), key=lambda i: (dnow[i], -ags[i]["area"], i))
        cands = []
        if prev is not None:
            cands.append(prev)
        cands.append(prio_a)
        cands.append(prio_b)
        last_order, last_failed = None, None
        for pr in cands:
            if not best_failed and last_order is not None:
                break
            if calls[0] >= budget:
                break
            f = consider(pr)
            if f is not None and (last_failed is None or len(f) <= len(last_failed)):
                last_order, last_failed = pr, f
        if last_order is None:
            last_order, last_failed = prio_a, list(range(n))
        it = 0
        stall = 0
        while best_failed and it < 14 and calls[0] < budget:
            it += 1
            fset = set(last_failed)
            front = [i for i in last_order if i in fset]
            if stall >= 2:
                rng.shuffle(front)
            rest = [i for i in last_order if i not in fset]
            if stall >= 3 and len(rest) > 2:
                for _ in range(max(1, len(rest) // 10)):
                    a = rng.randrange(len(rest))
                    b = rng.randrange(len(rest))
                    rest[a], rest[b] = rest[b], rest[a]
            new_order = front + rest
            prev_best = len(best_failed)
            f = consider(new_order)
            if f is None:
                stall += 1
                rng.shuffle(front)
                new_order = front + rest
                f = consider(new_order)
                if f is None:
                    continue
            if len(best_failed) < prev_best:
                stall = 0
            else:
                stall += 1
            last_order, last_failed = new_order, f

        S["calls"] += calls[0]
        index = {}
        for i, p in best.items():
            d = {}
            for k, q in enumerate(p):
                d.setdefault(q, []).append(k)
            index[i] = d
        fset = set(best_failed)
        next_order = [i for i in best_order if i in fset] + [i for i in best_order if i not in fset]
        return {"T0": step.time, "paths": best, "index": index,
                "failed": len(best_failed), "order": next_order}

    cur_poses = [to_t(step.pose(i)) for i in range(n)]

    if not S["built"]:
        S["built"] = True
        S["tried"].add(tuple(cur_poses))
        S["plan"] = build_plan(cur_poses, max(10 * n, 400), 0, None)
        S["last"] = S["gen"]

    pref_cache = {}

    def preferred(i):
        if i in pref_cache:
            return pref_cache[i]
        res = (None, 2)
        plan = S["plan"]
        if plan is not None:
            p = plan["paths"].get(i)
            if p:
                t = step.time - plan["T0"]
                cur = cur_poses[i]
                L = len(p)
                if 0 <= t < L and p[t] == cur:
                    res = (p[min(t + 1, L - 1)], 0)
                elif t >= L and cur == p[-1]:
                    res = (p[-1], 0)
                else:
                    idxs = plan["index"][i].get(cur)
                    if idxs:
                        k = min(idxs, key=lambda x: (abs(x - t), -x))
                        res = (p[min(k + 1, L - 1)], 1)
        pref_cache[i] = res
        return res

    # replan when the configuration has drifted far from the plan
    if (S["plan"] is not None and S["replans"] < MAX_REPLANS
            and S["gen"] - S["last"] >= COOLDOWN
            and S["calls"] + 200 < GLOBAL_CAP):
        plan = S["plan"]
        dev = 0.0
        for i in range(n):
            if i in plan["paths"]:
                s = preferred(i)[1]
                if s == 2:
                    dev += 1.0
                elif s == 1:
                    dev += 0.5
            else:
                if not step.state(i)["at_goal"]:
                    dev += 0.25
        if dev > max(4.0, 0.12 * n):
            ck = tuple(cur_poses)
            if ck not in S["tried"]:
                S["tried"].add(ck)
                S["last"] = S["gen"]
                S["replans"] += 1
                budget = min(max(5 * n, 300), GLOBAL_CAP - S["calls"])
                newp = build_plan(cur_poses, budget, S["replans"], plan["order"])
                if newp["paths"]:
                    S["plan"] = newp
                pref_cache.clear()

    def ranked(i, opts):
        r = list(step.rank(i, opts))
        pp, _ = preferred(i)
        if pp is not None:
            for pos, k in enumerate(r):
                if to_t(opts[k]["pose"]) == pp:
                    if pos > 0:
                        r.pop(pos)
                        r.insert(0, k)
                    break
        return r

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        here_dist = step.state(i)["dist"]
        for k in ranked(i, opts):
            o = opts[k]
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
            if step.assigned(j) is None and not push(j, depth + 1):
                return False
        return True

    for i in step.constrained():
        if not push_all(step.blockers_of(i), 0):
            return

    pos_in_order = {a: k for k, a in enumerate(order)}
    seq = sorted(order, key=lambda a: (preferred(a)[1], pos_in_order[a]))

    for i in seq:
        if step.assigned(i) is None and not push(i, 0):
            here = step.pose(i)
            ok, blockers = step.check(i, here)
            if not ok or blockers:
                return
            step.assign(i, here)
