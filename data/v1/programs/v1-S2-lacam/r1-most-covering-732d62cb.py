# v1-S2-lacam-r1: program 732d62cb250c0cb7 (most-covering on validation: 28 of 50 sets).
# Slot lacam.generator of family lacam; recipe v1. Exported by scripts/export_v1_data.py.
import random

CACHE = {}
LAST = {}
PRIO = {}
CAPS = {}
STATS = {"calls": 0, "failed": set(), "plans": 0, "streak": 0, "skip": 0}
PATH_BUDGET = 40000
MAX_CACHE = 300000
WINDOW = 12
STORE_HORIZON = 400
BASE_CAP = 4000
MAX_CAP = 16000


def generate(order, step, view):
    n = step.n_agents
    key = tuple(tuple(int(v) for v in step.pose(i)) for i in range(n))
    cons = list(step.constrained())
    tb = view.toolbox

    def search(table, i):
        if STATS["calls"] >= PATH_BUDGET:
            return None
        STATS["calls"] += 1
        cap = CAPS.get(i, BASE_CAP)
        p = table.path(i, key[i], cap=cap)
        if not p:
            CAPS[i] = min(MAX_CAP, int(cap * 1.5))
            return None
        return [tuple(int(v) for v in q) for q in p]

    def valid(table, i, p, horizon):
        if not p or p[0] != key[i]:
            return False
        for t in range(len(p) - 1):
            if not table.step_ok(i, p[t], p[t + 1], t):
                return False
        g = p[-1]
        for t in range(len(p) - 1, horizon):
            if not table.step_ok(i, g, g, t):
                return False
        return True

    def plan_pass(pri, park, prev, abort):
        table = tb.new_table()
        horizon = 1
        for f in pri:
            if f in park:
                table.add_path(f, [key[f]])
        paths = {}
        failed = []
        cost = 0
        for i in pri:
            if i in park:
                continue
            p = prev.get(i)
            if p is not None and not valid(table, i, p, horizon):
                p = None
            if p is None:
                p = search(table, i)
            if p is None:
                failed.append(i)
                if abort:
                    return paths, failed, cost
                continue
            table.add_path(i, p)
            paths[i] = p
            if len(p) + 1 > horizon:
                horizon = len(p) + 1
            cost += len(p)
        return paths, failed, cost

    def old_suffixes():
        pl = LAST.get("plan")
        res = {}
        if pl is None:
            return res
        full, idxm = pl
        if len(full) != n:
            return res
        for i in range(n):
            k = idxm[i].get(key[i])
            if k is not None:
                res[i] = full[i][k:]
        return res

    def make_plan():
        pos = {a: k for k, a in enumerate(order)}
        dists = [view.dist(i, key[i]) for i in range(n)]
        moving = [i for i in range(n) if dists[i] != 0]
        if not moving:
            return None
        unreach = set(i for i in moving if dists[i] >= view.INF)
        done = [i for i in range(n) if dists[i] == 0]
        done.sort(key=lambda i: pos.get(i, n + i))
        mv = [i for i in moving if i not in unreach]
        root = STATS["plans"] == 0
        STATS["plans"] += 1
        budget = max(3000, 40 * n) if root else max(300, 8 * n)
        start_calls = STATS["calls"]
        seed = 12345
        for (x, y, h) in key:
            seed = (seed * 1000003 + x * 4099 + y * 67 + h) % 2147483647
        rng = random.Random(seed)
        inits = [
            sorted(mv, key=lambda i: (-PRIO.get(i, 0), pos.get(i, n + i))) + done,
            sorted(mv, key=lambda i: (-dists[i], i)) + done,
            sorted(mv, key=lambda i: (dists[i], i)) + done,
        ]
        prev = old_suffixes()
        tried = set()
        fails = {}
        best = None
        best_cnt = -1
        success = None
        cur = inits[0]
        attempt = 0
        guard = 0
        while (STATS["calls"] - start_calls < budget
               and STATS["calls"] < PATH_BUDGET and guard < 4000):
            guard += 1
            t = tuple(cur)
            if t in tried:
                cur = rng.sample(cur, len(cur))
                continue
            tried.add(t)
            paths, failed, cost = plan_pass(cur, unreach, prev, True)
            if not failed:
                success = (cur, paths)
                break
            f = failed[0]
            fails[f] = fails.get(f, 0) + 1
            PRIO[f] = PRIO.get(f, 0) + 1
            if len(paths) > best_cnt:
                best_cnt = len(paths)
                best = cur
            attempt += 1
            if attempt < len(inits):
                cur = inits[attempt]
            elif attempt % 6 == 0:
                cur = sorted(cur, key=lambda a: (-fails.get(a, 0) + rng.random() * 3.0))
            else:
                cur = [f] + [a for a in cur if a != f]
        if success is not None:
            pri, paths = success
            park = set(unreach)
        else:
            pri = best if best is not None else inits[0]
            paths, failed, cost = plan_pass(pri, set(unreach), prev, False)
            park = set(unreach) | set(failed)
            consistent = not failed
            for _ in range(n):
                if consistent:
                    break
                paths, nf, cost = plan_pass(pri, park, paths, False)
                if not nf:
                    consistent = True
                else:
                    for i in nf:
                        park.add(i)
                        PRIO[i] = PRIO.get(i, 0) + 1
            if not consistent:
                return None
        full = [paths.get(i, [key[i]]) for i in range(n)]
        if not any(len(p) > 1 for p in full):
            return None
        T = max(len(p) for p in full)
        limit = T - 1 if not park else min(T - 1, WINDOW)
        limit = max(1, min(limit, STORE_HORIZON))
        first = None
        for k in range(limit):
            cfg = tuple(p[min(k, len(p) - 1)] for p in full)
            nxt = {}
            for i in range(n):
                p = full[i]
                nxt[i] = p[min(k + 1, len(p) - 1)]
            if k == 0:
                first = nxt
                CACHE[cfg] = nxt
            elif len(CACHE) < MAX_CACHE:
                CACHE[cfg] = nxt
        idxm = []
        for p in full:
            d = {}
            for k, q in enumerate(p):
                if q not in d:
                    d[q] = k
            idxm.append(d)
        LAST["plan"] = (full, idxm)
        return first

    def soft():
        pl = LAST.get("plan")
        if pl is None:
            return {}
        full, idxm = pl
        if len(full) != n:
            return {}
        s = {}
        for i in range(n):
            k = idxm[i].get(key[i])
            if k is None:
                continue
            p = full[i]
            L = len(p)
            j = k + 1
            while j < L and p[j] == key[i]:
                j += 1
            if j < L:
                s[i] = p[j]
        return s

    sugg = CACHE.get(key)
    if sugg is None:
        if (not cons and key not in STATS["failed"]
                and STATS["calls"] < PATH_BUDGET):
            if STATS["skip"] > 0:
                STATS["skip"] -= 1
            else:
                sugg = make_plan()
                if sugg is None:
                    STATS["failed"].add(key)
                    STATS["streak"] += 1
                    STATS["skip"] = min(64, 2 ** min(STATS["streak"], 6))
                else:
                    STATS["streak"] = 0
        if sugg is None:
            sugg = soft()

    def ranked(i, opts):
        idx = list(step.rank(i, opts))
        want = sugg.get(i)
        if want is not None:
            for p_, k in enumerate(idx):
                if tuple(int(v) for v in opts[k]["pose"]) == want:
                    if p_ > 0:
                        idx.pop(p_)
                        idx.insert(0, k)
                    break
        return idx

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

    for i in cons:
        if not push_all(step.blockers_of(i), 0):
            return
    for i in order:
        if step.assigned(i) is None and not push(i, 0):
            here = step.pose(i)
            ok, blockers = step.check(i, here)
            if not ok or blockers:
                return
            step.assign(i, here)
