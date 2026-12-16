# v1-S3-pibt-r2: program 569a7659e61a878b (most-covering on validation: 33 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

STATE = {}
BUDGET = 10000
CAP = 30000


def generate(order, step, view):
    n, tb, T, st = view.n_agents, view.toolbox, step.time, STATE
    key = (view.width, view.height, n,
           tuple(tuple(a["start"]) for a in view.agents))
    if st.get("key") != key or T < st.get("lastT", -1):
        st.clear()
        st.update(key=key, plans={}, prio=[], next_inc=T, inc_cd=1,
                  next_scr=T, scr_cd=4, scr_n=0, calls=0, init=False,
                  gainT=T, base={}, dep=[])
    st["lastT"] = T
    plans = st["plans"]
    base = st["base"]
    rng = random.Random(T * 7919 + n * 31 + st["calls"])
    poses = {i: tuple(step.pose(i)) for i in range(n)}
    SMALL = n <= 40

    def idx(i, t):
        t0, p = plans[i]
        return min(max(0, t - t0), len(p) - 1)

    def at(i, t):
        return plans[i][1][idx(i, t)]

    def rem(i):
        return plans[i][1][idx(i, T):]

    for i in list(plans):
        if poses[i] != at(i, T):
            del plans[i]

    def area_key(i):
        return (-view.agents[i]["area"], -step.state(i)["dist"])

    def path_call(table, i):
        if st["calls"] >= BUDGET:
            return None
        st["calls"] += 1
        p = table.path(i, poses[i], cap=CAP)
        return [tuple(q) for q in p] if p else None

    empty_holder = []

    def base_path(i):
        k = (i, poses[i])
        if k in base:
            return base[k]
        if st["calls"] >= BUDGET:
            return None
        if not empty_holder:
            empty_holder.append(tb.new_table())
        p = path_call(empty_holder[0], i)
        base[k] = p
        return p

    def blockers_for(table, f):
        bp = base_path(f)
        out = set()
        if not bp:
            return out
        for t, q in enumerate(bp[:150]):
            for c in view.cells(f, q):
                for dt in (0, 1):
                    o = table.occupant(t + dt, c[0], c[1])
                    if o is not None and o != f:
                        out.add(o)
        return out

    def scratch(prio, k=0):
        parked, pset, res, info = [], set(), {}, {}
        for it in range(3):
            res, failed = {}, []
            active = [i for i in prio if i not in pset]
            if k == 0:
                table = tb.new_table()
                for f in parked:
                    table.add_path(f, [poses[f]])
                for i in active:
                    p = path_call(table, i)
                    if p is None:
                        failed.append(i)
                        if it == 0:
                            info[i] = blockers_for(table, i)
                    else:
                        table.add_path(i, p)
                        res[i] = p
            else:
                for i in active:
                    table = tb.new_table()
                    for f in parked:
                        table.add_path(f, [poses[f]])
                    for j, p in res.items():
                        table.add_path(j, p)
                    for j in active:
                        if j != i and j not in res:
                            table.hold(j, poses[j], k)
                    p = path_call(table, i)
                    if p is None:
                        failed.append(i)
                        if it == 0:
                            info[i] = blockers_for(table, i)
                    else:
                        res[i] = p
            if not failed or st["calls"] >= BUDGET:
                break
            for f in failed:
                pset.add(f)
                parked.append(f)
        return res, info

    def score(res):
        return (len(res), -sum(len(p) - 1 for p in res.values()))

    def repair_search(start_order, iters, ks):
        best, best_order = None, list(start_order)
        seen = set()
        cur = list(start_order)
        for a in range(iters):
            if st["calls"] >= BUDGET:
                break
            k = ks[a % len(ks)]
            res, info = scratch(cur, k)
            if best is None or score(res) > score(best):
                best, best_order = res, list(cur)
            if len(res) == n:
                break
            new = list(cur)
            fails = [f for f in cur if f in info]
            if not fails:
                fails = [f for f in cur if f not in res]
            for f in fails:
                bl = info.get(f, set())
                fi = new.index(f)
                bpos = [new.index(b) for b in bl if b in new]
                pos = min(bpos) if bpos else 0
                if pos >= fi:
                    pos = max(0, fi - 1) if bpos else 0
                new.pop(fi)
                new.insert(pos, f)
            t = tuple(new)
            if t in seen:
                rest = [i for i in new if i not in fails]
                rng.shuffle(rest)
                new = fails + rest
                t = tuple(new)
            seen.add(t)
            cur = new
        return best, best_order

    def dependency_order():
        pcells, idxmap = {}, {}
        for i in range(n):
            bp = base_path(i)
            s = set()
            if bp:
                for q in bp:
                    for c in view.cells(i, q):
                        s.add(tuple(c))
            pcells[i] = s
            for c in s:
                idxmap.setdefault(c, []).append(i)
        w = [dict() for _ in range(n)]  # w[j][i]: weight of "i before j"
        for j in range(n):
            bp = base_path(j)
            if bp:
                for c in view.cells(j, bp[-1]):
                    for i in idxmap.get(tuple(c), ()):
                        if i != j:
                            w[j][i] = w[j].get(i, 0) + 2
            for c in view.cells(j, poses[j]):
                for k2 in idxmap.get(tuple(c), ()):
                    if k2 != j:
                        w[k2][j] = w[k2].get(j, 0) + 1
        remaining = set(range(n))
        out = []
        while remaining:
            best = min(remaining, key=lambda j: (
                sum(v for i, v in w[j].items() if i in remaining),
                area_key(j), j))
            out.append(best)
            remaining.discard(best)
        return out

    def incremental(todo):
        fixed = {i: rem(i) for i in plans}
        newly, failed = {}, []
        for f in todo:
            table = tb.new_table()
            for i, p in list(fixed.items()) + list(newly.items()):
                table.add_path(i, p)
            for g in todo:
                if g != f and g not in newly:
                    table.add_path(g, [poses[g]])
            p = path_call(table, f)
            if p is None:
                failed.append(f)
            else:
                newly[f] = p
        return newly, failed

    def adopt(res, ordr):
        plans.clear()
        for i, p in res.items():
            plans[i] = (T, p)
        st["prio"] = [i for i in ordr if i in res]
        st["gainT"] = T

    if not st["init"]:
        st["init"] = True
        dep = dependency_order()
        st["dep"] = dep
        ks = [0, 0, 0, 0, 8, 0, 20, 0, 12, 0] if SMALL else [0] * 6
        best, bo = repair_search(dep, len(ks), ks)
        if best is None or len(best) < n:
            alt = sorted(range(n), key=area_key)
            b2, bo2 = repair_search(alt, 3 if SMALL else 2, [0, 10, 0])
            if b2 is not None and (best is None or score(b2) > score(best)):
                best, bo = b2, bo2
        if best is not None:
            adopt(best, bo)
    else:
        unplanned = [i for i in range(n) if i not in plans]
        if unplanned and T >= st["next_inc"] and st["calls"] < BUDGET:
            newly, failed = incremental(sorted(unplanned, key=area_key))
            for i, p in newly.items():
                plans[i] = (T, p)
                st["prio"].append(i)
            if newly:
                st["gainT"] = T
            if failed:
                st["next_inc"] = T + st["inc_cd"]
                st["inc_cd"] = min(st["inc_cd"] * 2, 8)
            else:
                st["inc_cd"] = 1
        unplanned = [i for i in range(n) if i not in plans]
        if unplanned and T >= st["next_scr"] and st["calls"] < BUDGET:
            st["scr_n"] += 1
            old = [i for i in st["prio"] if i in plans]
            tail = old + [i for i in range(n)
                          if i not in unplanned and i not in old]
            if st["scr_n"] % 2 == 0:
                rng.shuffle(tail)
            start_order = sorted(unplanned, key=area_key) + tail
            ks = [0, 10, 0, 25] if SMALL else [0, 0]
            res, ro = repair_search(start_order, 4 if SMALL else 2, ks)
            cur = score({i: rem(i) for i in plans})
            if res is not None and score(res) > cur:
                adopt(res, ro)
                st["scr_cd"] = 4
                st["next_scr"] = T + 2
            else:
                st["next_scr"] = T + st["scr_cd"]
                st["scr_cd"] = min(st["scr_cd"] * 2, 64)

    nxt = {i: at(i, T + 1) for i in plans}
    all_done = all(len(plans[i][1]) - 1 <= T - plans[i][0] for i in plans)
    free_mode = len(plans) < n and all_done and T - st["gainT"] > 40

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        here_dist = step.state(i)["dist"]
        ranked = list(step.rank(i, opts))
        pn = nxt.get(i)
        if pn is not None:
            ranked.sort(key=lambda k: tuple(opts[k]["pose"]) != pn)
        else:
            ranked.sort(key=lambda k: any(
                j != i and j in nxt and step.assigned(j) is None
                for j in opts[k]["blocker_ids"]))
        for k in ranked:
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

    def stay(i):
        here = step.pose(i)
        ok, blockers = step.check(i, here)
        if ok and not blockers:
            step.assign(i, here)
            return True
        return False

    def settle(i):
        if step.assigned(i) is None and not push(i, 0):
            stay(i)

    def hold(i):
        if step.assigned(i) is None and not stay(i):
            settle(i)

    for i in step.constrained():
        push_all(step.blockers_of(i), 0)

    pending = [i for i in st["prio"] if i in nxt]
    pset = set(pending)
    pending += [i for i in nxt if i not in pset]
    progress = True
    while progress and pending:
        progress = False
        rest = []
        for i in pending:
            if step.assigned(i) is not None:
                continue
            ok, bl = step.check(i, nxt[i])
            if ok and not bl:
                step.assign(i, nxt[i])
                progress = True
            else:
                rest.append(i)
        pending = rest

    for i in pending:
        settle(i)
    for i in order:
        if i in plans or free_mode:
            settle(i)
        else:
            hold(i)
