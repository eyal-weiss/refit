# v1-S3-pibt-r1: program d9c03188051d3305 (most-covering on validation: 25 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

STATE = {}

W, FULL_INT, CAP, RCAP, GCAP, BUDGET = 6, 6, 24000, 8000, 12000, 100000
FREEZE = 4
BONUS = 15000
MAX_BONUS = 3


def trace_route(view, i, pose, max_steps=400):
    INF = view.INF
    pose = tuple(pose)
    d = view.dist(i, pose)
    if d >= INF:
        return [], pose, False
    cells = [tuple(c) for c in view.cells(i, pose)]
    seen = set(cells)
    steps = 0
    while d > 0 and steps < max_steps:
        best = None
        for q in view.neighbours(i, pose):
            q = tuple(q)
            dq = view.dist(i, q)
            if dq < d and (best is None or dq < best[0]):
                best = (dq, q)
        if best is None:
            break
        d, pose = best
        steps += 1
        for c in view.cells(i, pose):
            c = tuple(c)
            if c not in seen:
                seen.add(c)
                cells.append(c)
    return cells, pose, d == 0


def initial_priority(view):
    n = view.n_agents
    routes = []
    for i in range(n):
        a = view.agents[i]
        routes.append(trace_route(view, i, tuple(a["start"])))
    goal_owner = {}
    start_owner = {}
    for j in range(n):
        cells, fin, okj = routes[j]
        if okj:
            for c in view.cells(j, fin):
                goal_owner.setdefault(tuple(c), set()).add(j)
        a = view.agents[j]
        for c in view.cells(j, tuple(a["start"])):
            start_owner.setdefault(tuple(c), set()).add(j)
    gscore = [0] * n
    sscore = [0] * n
    for i in range(n):
        gs, ss = set(), set()
        for c in routes[i][0]:
            o = goal_owner.get(c)
            if o:
                gs |= o
            o = start_owner.get(c)
            if o:
                ss |= o
        gs.discard(i)
        ss.discard(i)
        for j in gs:
            gscore[j] += 1
        for j in ss:
            sscore[j] += 1
    return sorted(range(n), key=lambda i: (gscore[i], -view.agents[i]["area"], -sscore[i],
                                           -view.agents[i]["start_dist"], i))


def generate(order, step, view):
    S = STATE
    n, t, tb = view.n_agents, step.time, view.toolbox
    INF = view.INF

    sig = (n, view.width, view.height,
           tuple(tuple(a["start"]) for a in view.agents),
           tuple(tuple(a["goal"]) if a["goal"] is not None else None for a in view.agents))
    if S.get("sig") != sig or t < S.get("t", -1):
        S.clear()
        try:
            prio0 = initial_priority(view)
        except Exception:
            prio0 = sorted(range(n), key=lambda i: (-view.agents[i]["area"],
                                                    -view.agents[i]["start_dist"], i))
        S.update(sig=sig, plans={}, held=set(), work=0, cool=0, last_full=-10 ** 9,
                 stuck=0, visits={}, first=True, last_poses=None, frozen=0,
                 bonus=0, nbonus=0, hcount=[0] * n, gfail=[0] * n, gretry=[0] * n,
                 prio=prio0)
    S["t"] = t
    visits, plans = S["visits"], S["plans"]
    poses = {i: tuple(step.pose(i)) for i in range(n)}
    for i in range(n):
        key = (i, poses[i])
        visits[key] = visits.get(key, 0) + 1

    def lim():
        return BUDGET + S["bonus"]

    def ppose(i, tt):
        t0, p = plans[i]
        return p[min(max(tt - t0, 0), len(p) - 1)]

    def remaining(i):
        t0, p = plans[i]
        k = max(0, t - t0)
        return p[k:] if k < len(p) else [p[-1]]

    # ---------------- PIBT pieces ----------------
    def ranked(i, opts):
        base = step.rank(i, opts)
        pos = {k: r for r, k in enumerate(base)}
        want = ppose(i, t + 1) if i in plans else None
        return sorted(base, key=lambda k: (
            0 if tuple(opts[k]["pose"]) == want else 1,
            opts[k]["dist"] + 0.3 * min(visits.get((i, tuple(opts[k]["pose"])), 0), 10),
            pos[k]))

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
            if ok:
                m = step.mark()
                step.assign(i, o["pose"])
                if push_all(blockers, depth):
                    return True
                step.undo(m)
            elif depth == 0 and o["dist"] < here_dist and step.sweepers(i, o["pose"]):
                m = step.mark()
                out = step.clear(i, o["pose"])
                if out is not None and push_all(out, 0):
                    return True
                step.undo(m)
        return False

    def push_all(agents, depth):
        for j in agents:
            if step.assigned(j) is None and not push(j, depth + 1):
                return False
        return True

    def run_pibt():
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

    if step.constrained():
        run_pibt()
        return

    # ---------------- global freeze detection ----------------
    cur = tuple(poses[i] for i in range(n))
    if S["last_poses"] == cur and not all(step.state(i)["at_goal"] for i in range(n)):
        S["frozen"] += 1
    else:
        S["frozen"] = 0
    S["last_poses"] = cur
    frozen_now = S["frozen"]
    if S["frozen"] >= FREEZE:
        S["frozen"] = 0
        S["stuck"] += 1
        oldheld = [i for i in S["prio"] if i in S["held"] or not step.state(i)["at_goal"]]
        if oldheld:
            hs = set(oldheld)
            S["prio"] = oldheld + [i for i in S["prio"] if i not in hs]
        plans.clear()
        S["held"] = set()
        S["cool"] = 0
        S["last_full"] = -10 ** 9
        if S["work"] >= lim() and S["nbonus"] < MAX_BONUS:
            S["nbonus"] += 1
            S["bonus"] = S["work"] - BUDGET + BONUS

    hw = W + 2 * min(S["stuck"], 4)

    invalid_now = [i for i in list(plans) if ppose(i, t) != poses[i]]
    for i in invalid_now:
        del plans[i]

    def get_path(table, i, cap):
        p = table.path(i, poses[i], cap)
        if not p:
            S["work"] += max(5, cap // 400)
            return None
        S["work"] += 1
        return [tuple(q) for q in p]

    def plan_all(todo, pre, keep, cap):
        table = tb.new_table()
        for h in pre:
            table.hold(h, poses[h], hw)
        for i in keep:
            table.add_path(i, remaining(i))
        new, failed = {}, []
        for i in todo:
            if i in pre:
                continue
            p = None
            if cap == CAP or S["work"] < lim():
                p = get_path(table, i, cap)
            if p is None:
                failed.append(i)
                table.hold(i, poses[i], hw)
            else:
                table.add_path(i, p)
                new[i] = p
        return new, failed

    def full_replan():
        S["last_full"] = t
        R = 8 if S["first"] else 3
        S["first"] = False
        prio = list(S["prio"])
        if S["stuck"] >= 2 and len(prio) > 2:
            tail = prio[1:]
            random.Random(t * 1000003 + n * 31 + S["stuck"]).shuffle(tail)
            prio = prio[:1] + tail
        best = None
        for _ in range(R):
            pl, failed = plan_all(prio, set(), (), CAP)
            if best is None or len(failed) < len(best[1]):
                best = (pl, failed)
            if not failed or not pl:
                break
            fs = set(failed)
            prio = failed + [i for i in prio if i not in fs]
            if S["work"] >= lim():
                break
        S["prio"] = prio
        pl, failed = best
        if not pl:
            return None
        held = set(failed)
        if failed:
            pl2, f2 = plan_all(prio, held, (), CAP)
            if pl2:
                pl, held = pl2, held | set(f2)
        return pl, held

    def repair(bad):
        prio, badset = S["prio"], set(bad)
        keep = [i for i in prio if i in plans]
        new, failed = plan_all([i for i in prio if i in badset], set(), keep, RCAP)
        if failed:
            ht = tb.new_table()
            for h in failed:
                ht.hold(h, poses[h], hw)
            conflicted = set()
            for i, path in [(i, remaining(i)) for i in keep] + list(new.items()):
                path = list(path) + [path[-1]] * max(0, hw + 1 - len(path))
                for k in range(hw):
                    if not ht.step_ok(i, path[k], path[k + 1], k):
                        conflicted.add(i)
                        break
            if conflicted and S["work"] < lim():
                pre = set(failed)
                for i in conflicted:
                    plans.pop(i, None)
                todo = [i for i in prio if (i in badset or i in conflicted) and i not in pre]
                new, f2 = plan_all(todo, pre, [i for i in keep if i not in conflicted], RCAP)
                failed = list(pre) + f2
        for i, p in new.items():
            plans[i] = (t, p)
        S["held"] = set(failed)

    def install(pl, held):
        plans.clear()
        for i, p in pl.items():
            plans[i] = (t, p)
        S["held"] = held

    # ---------------- neighbourhood group repair ----------------
    def neighbourhood(s, limit=4):
        route, fin, okr = trace_route(view, s, poses[s], 200)
        if not route:
            return []
        own = set(tuple(c) for c in view.cells(s, poses[s]))
        route = [c for c in route if c not in own]
        if not route:
            return []
        occ = {}
        for j in range(n):
            if j == s:
                continue
            for c in view.cells(j, poses[j]):
                occ[tuple(c)] = j
        for j in plans:
            if j == s:
                continue
            g = view.agents[j]["goal"]
            if g is None or g[2] is None:
                continue
            g = tuple(g)
            if g == poses[j]:
                continue
            for c in view.cells(j, g):
                occ.setdefault(tuple(c), j)
        N = []
        for c in route:
            j = occ.get(c)
            if j is not None and j != s and j not in N:
                N.append(j)
                if len(N) >= limit:
                    break
        return N

    def group_repair(s):
        N = neighbourhood(s)
        if not N:
            return False
        Nset = set(N)
        Nset.add(s)
        table = tb.new_table()
        for j in range(n):
            if j in Nset:
                continue
            if j in plans:
                table.add_path(j, remaining(j))
            else:
                table.hold(j, poses[j], hw)
        got = {}
        for j in [s] + N:
            if S["work"] >= lim():
                return False
            p = get_path(table, j, GCAP)
            if p is None:
                return False
            table.add_path(j, p)
            got[j] = p
        for j, p in got.items():
            plans[j] = (t, p)
        return True

    try:
        if S["work"] < lim():
            if not plans:
                if t >= S["cool"]:
                    res = full_replan()
                    if res is None:
                        S["cool"], S["held"] = t + 5, set()
                    else:
                        install(*res)
            else:
                bad = [i for i in S["prio"] if i not in plans]
                if bad and (invalid_now or t % 2 == 0):
                    repair(bad)
                hc = S["hcount"]
                cands = [i for i in S["held"] if i not in plans and hc[i] >= 3
                         and S["gretry"][i] <= t]
                cands.sort(key=lambda i: (S["gfail"][i], -hc[i], i))
                tries = 0
                for s in cands:
                    if tries >= 2 or S["work"] >= lim():
                        break
                    if s in plans:
                        continue
                    tries += 1
                    if group_repair(s):
                        S["gfail"][s] = 0
                    else:
                        S["gfail"][s] += 1
                        S["gretry"][s] = t + min(2 + 2 * S["gfail"][s], 12)
                S["held"] = set(i for i in S["held"] if i not in plans)
                if S["held"] and t - S["last_full"] >= FULL_INT and S["work"] < lim():
                    res = full_replan()
                    if res is not None:
                        pl, held = res
                        if len(held) <= len(S["held"]):
                            if held and held == S["held"]:
                                S["stuck"] += 1
                            install(pl, held)
                        else:
                            S["stuck"] += 1
                if not S["held"]:
                    S["stuck"] = 0
    except Exception:
        S["cool"] = t + 3

    S["held"] = set(i for i in S["held"] if i not in plans)
    held = S["held"]
    hc = S["hcount"]
    for i in range(n):
        if i in plans:
            hc[i] = 0
        else:
            hc[i] += 1

    if not plans:
        run_pibt()
        return

    # ---------------- execute plans ----------------
    def assign_planned(i):
        if step.assigned(i) is not None:
            return True
        target = ppose(i, t + 1)
        ok, bl = step.check(i, target)
        if not ok:
            return False
        m = step.mark()
        step.assign(i, target)
        for j in bl:
            if step.assigned(j) is not None:
                continue
            if j in plans:
                if not assign_planned(j):
                    step.undo(m)
                    return False
            else:
                if not push(j, 1):
                    step.undo(m)
                    return False
        return True

    for _ in range(2):
        for i in S["prio"]:
            if i in plans and step.assigned(i) is None:
                assign_planned(i)
    jiggle = frozen_now >= 2
    for i in S["prio"]:
        if i in plans or step.assigned(i) is not None:
            continue
        wiggle = hc[i] >= 12 and (hc[i] + i) % 4 == 0
        if (S["work"] >= lim() and i not in held) or (jiggle and i in held) or wiggle:
            if push(i, 0):
                continue
        here = step.pose(i)
        ok, bl = step.check(i, here)
        if ok and not bl:
            step.assign(i, here)
