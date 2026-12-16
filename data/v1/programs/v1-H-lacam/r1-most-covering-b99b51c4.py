# v1-H-lacam-r1: program b99b51c4c3ea6a41 (most-covering on validation: 26 of 45 sets).
# Slot lacam.generator of family lacam; recipe v1. Exported by scripts/export_v1_data.py.
import random

STATE = {}


def generate(order, step, view):
    n = view.n_agents
    tb = view.toolbox
    sig = (n, view.width, view.height,
           tuple(tuple(a["start"]) for a in view.agents),
           tuple(tuple(a["goal"][:2]) for a in view.agents))
    st = STATE.setdefault(sig, {"nxt": {}, "attempts": 0, "calls": 0,
                                "tried": set(), "ends": set(), "guide": {}})
    nxt, guide = st["nxt"], st["guide"]
    MAX_ATTEMPTS, MAX_CALLS = 40, 8000
    SCHED = ((3, 3000), (1, 12000))      # (hold steps for unplanned agents, search cap)
    BUDGET = -1
    cur = tuple(tuple(step.pose(i)) for i in range(n))

    def budget_left():
        return st["calls"] < MAX_CALLS

    def make_table(starts, parked, paths, planned):
        table = tb.new_table()
        for j in parked:
            table.add_path(j, [starts[j]])
        for j in planned:
            table.add_path(j, paths[j])
        return table

    def plan_pass(starts, prio, parked, paths, planned):
        for i in prio:
            if i in parked or i in paths:
                continue
            found = None
            for K, cap in SCHED:
                if not budget_left():
                    return BUDGET
                table = make_table(starts, parked, paths, planned)
                for j in prio:
                    if j != i and j not in paths and j not in parked:
                        table.hold(j, starts[j], K)
                st["calls"] += 1
                p = table.path(i, starts[i], cap)
                if p:
                    found = [tuple(q) for q in p]
                    break
            if found is None:
                return i
            paths[i] = found
            planned.append(i)
        return None

    def conflicts_with_parked(f, starts, paths, planned):
        # planned agents whose paths collide with agent f standing at its start for good
        t2 = tb.new_table()
        t2.add_path(f, [starts[f]])
        bad = set()
        for j in planned:
            p = paths[j]
            L = len(p)
            for t in range(L):
                a = p[t]
                b = p[t + 1] if t + 1 < L else p[t]
                if not t2.step_ok(j, a, b, t):
                    bad.add(j)
                    break
        return bad

    def make_plan(starts):
        st["tried"].add(starts)
        st["attempts"] += 1
        rng = random.Random(st["attempts"] * 7919 + 13 * step.time + n)
        dists = [view.dist(i, starts[i]) for i in range(n)]
        if all(d == 0 for d in dists):
            return
        prio = sorted(range(n), key=lambda i: (-view.agents[i]["area"], -dists[i], i))
        if st["attempts"] > 1:
            for _ in range(n // 5):
                a, b = rng.randrange(n), rng.randrange(n)
                prio[a], prio[b] = prio[b], prio[a]
        parked = set()
        final = None
        for _ in range(6 if st["attempts"] <= 2 else 3):
            paths, planned = {}, []
            fail = plan_pass(starts, prio, parked, paths, planned)
            if fail == BUDGET:
                return
            if fail is None:
                final = paths
                break
            prio.remove(fail)
            prio.insert(0, fail)
        if final is None:
            paths, planned = {}, []
            for _ in range(n + 1):
                fail = plan_pass(starts, prio, parked, paths, planned)
                if fail == BUDGET:
                    return
                if fail is None:
                    final = paths
                    break
                parked.add(fail)
                bad = conflicts_with_parked(fail, starts, paths, planned)
                if bad:
                    for j in bad:
                        del paths[j]
                    planned[:] = [j for j in planned if j not in bad]
            if final is None:
                return
        record({i: final.get(i, [starts[i]]) for i in range(n)})

    def record(full):
        L = max(len(p) for p in full.values())
        cfgs = []
        for t in range(L):
            c = tuple(full[i][min(t, len(full[i]) - 1)] for i in range(n))
            if not cfgs or cfgs[-1] != c:
                cfgs.append(c)
        if len(cfgs) < 2:
            return
        for a, b in zip(cfgs, cfgs[1:]):
            nxt.setdefault(a, b)
        st["ends"].add(cfgs[-1])
        for i, p in full.items():
            seen = set()
            for a, b in zip(p, p[1:]):
                if a != b and a not in seen:
                    seen.add(a)
                    guide[(i, a)] = b

    def follow(target):
        for i in step.constrained():
            a = step.assigned(i)
            if a is not None and tuple(a) != target[i]:
                return False
        m = step.mark()
        for i in range(n):
            if step.assigned(i) is None:
                ok, _ = step.check(i, target[i])
                if not ok:
                    step.undo(m)
                    return False
                step.assign(i, target[i])
        return True

    if (cur not in nxt and cur not in st["tried"]
            and st["attempts"] < MAX_ATTEMPTS and budget_left()
            and (st["attempts"] == 0 or cur in st["ends"] or step.time % 8 == 0)):
        make_plan(cur)

    target = nxt.get(cur)
    if target is not None and follow(target):
        return

    # ---- fallback: large-agent PIBT, preferring the planned move (incl. waits) ----
    def ranked(i, opts):
        ks = list(step.rank(i, opts))
        prefs = []
        if target is not None:
            prefs.append(tuple(target[i]))
        g = guide.get((i, tuple(step.pose(i))))
        if g is not None:
            prefs.append(tuple(g))
        for p in reversed(prefs):
            for idx, k in enumerate(ks):
                if tuple(opts[k]["pose"]) == p:
                    ks.insert(0, ks.pop(idx))
                    break
        return ks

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
            m = step.mark()
            if not ok:
                if depth == 0 and o["dist"] < here_dist and step.sweepers(i, o["pose"]):
                    out = step.clear(i, o["pose"])
                    if out is not None and push_all(out, 0):
                        return True
                    step.undo(m)
                continue
            step.assign(i, o["pose"])
            if push_all(blockers, depth):
                return True
            step.undo(m)
        return False

    def push_all(agents, depth):
        return all(step.assigned(j) is not None or push(j, depth + 1) for j in agents)

    for i in step.constrained():
        if not push_all(step.blockers_of(i), 0):
            return
    for i in order:
        if step.assigned(i) is None and not push(i, 0):
            here = step.pose(i)
            ok, blockers = step.check(i, here)
            if not ok or blockers:
                return
            step.assign(i, here)
