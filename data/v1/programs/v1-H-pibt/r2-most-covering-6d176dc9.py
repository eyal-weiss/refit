# v1-H-pibt-r2: program 6d176dc9a6e59e50 (most-covering on validation: 14 of 45 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

MEM = {}


def generate(order, step, view):
    n = view.n_agents
    t = step.time
    tb = view.toolbox
    key = (n, view.width, view.height,
           tuple(tuple(view.agents[i]["start"]) for i in range(n)))
    if MEM.get("key") != key or t < MEM.get("last_t", -1):
        MEM.clear()
        MEM["key"] = key
        MEM["fulls"] = 0
    MEM["last_t"] = t

    def cur(i):
        return tuple(step.pose(i))

    def dist_now(i):
        return step.state(i)["dist"]

    def blocks_future(table, i, pose, horizon):
        cells = view.cells(i, pose)
        for tt in range(1, horizon + 1):
            for c in cells:
                o = table.occupant(tt, c[0], c[1])
                if o is not None and o != i:
                    return True
        return False

    def build(base, todo, parked):
        table = tb.new_table()
        plans = {}
        horizon = 1
        for i, poses in base:
            table.add_path(i, poses)
            plans[i] = (t, poses)
            horizon = max(horizon, len(poses))
        failed = []
        for j in parked:
            pp = [cur(j)]
            table.add_path(j, pp)
            plans[j] = (t, pp)
            failed.append(j)
        conflicted = False
        for i in todo:
            p = table.path(i, cur(i))
            if p:
                poses = [tuple(q) for q in p]
                table.add_path(i, poses)
                plans[i] = (t, poses)
                horizon = max(horizon, len(poses))
            else:
                if not conflicted and blocks_future(table, i, cur(i), horizon):
                    conflicted = True
                pp = [cur(i)]
                table.add_path(i, pp)
                plans[i] = (t, pp)
                failed.append(i)
        return table, plans, failed, conflicted

    def evaluate(o):
        parked = []
        res = None
        for _ in range(3):
            ps = set(parked)
            todo = [i for i in o if i not in ps]
            res = build([], todo, parked)
            if not res[3]:
                break
            parked = list(res[2])
        return res

    def score(res):
        fs = set(res[2])
        tot = 0
        for i in res[1]:
            if i not in fs:
                tot += len(res[1][i][1])
        return (1 if res[3] else 0, len(res[2]), tot)

    def plan_full(init_orders, rounds):
        rng = random.Random(t * 7919 + n * 31 + 17)
        best = None
        best_o = None
        tried = set()
        for o in init_orders:
            to = tuple(o)
            if to in tried:
                continue
            tried.add(to)
            res = evaluate(o)
            if best is None or score(res) < score(best):
                best, best_o = res, list(o)
            if not best[2] and not best[3]:
                return best, best_o
        cur_o = list(best_o)
        cur_failed = list(best[2])
        for r in range(rounds):
            if not best[2] and not best[3]:
                break
            fs = set(cur_failed)
            o = list(cur_failed) + [i for i in cur_o if i not in fs]
            if tuple(o) in tried:
                f = list(cur_failed)
                rest = [i for i in cur_o if i not in fs]
                rng.shuffle(f)
                for _ in range(max(1, len(rest) // 4)):
                    if len(rest) >= 2:
                        a = rng.randrange(len(rest))
                        b = rng.randrange(len(rest))
                        rest[a], rest[b] = rest[b], rest[a]
                o = f + rest
                if tuple(o) in tried:
                    continue
            tried.add(tuple(o))
            res = evaluate(o)
            cur_o = o
            cur_failed = list(res[2])
            if score(res) < score(best):
                best, best_o = res, list(o)
        return best, best_o

    def install(res, o):
        MEM["table"] = res[0]
        MEM["tT0"] = t
        MEM["plans"] = res[1]
        MEM["prio"] = list(o)
        MEM["failed"] = set(res[2])
        MEM["retry"] = {i: t + 4 for i in res[2]}
        MEM["back"] = {i: 4 for i in res[2]}
        MEM["force"] = False

    if "plans" not in MEM:
        ids = list(range(n))
        o1 = sorted(ids, key=lambda i: -dist_now(i))
        o2 = sorted(ids, key=lambda i: (-view.agents[i]["area"], -dist_now(i)))
        o3 = sorted(ids, key=lambda i: dist_now(i))
        best, best_o = plan_full([o1, o2, o3], 8)
        install(best, best_o)
        MEM["last_full"] = t
        MEM["gap"] = 15

    plans = MEM["plans"]
    failed = MEM["failed"]

    def remaining(i):
        T0, poses = plans[i]
        k = t - T0
        if k >= len(poses):
            return [poses[-1]]
        return poses[k:]

    def expected(i):
        T0, poses = plans[i]
        k = t - T0
        return poses[k] if k < len(poses) else poses[-1]

    def schedule_fail(i):
        failed.add(i)
        b = MEM["back"].get(i, 2) * 2
        if b > 32:
            b = 32
        MEM["back"][i] = b
        MEM["retry"][i] = t + b

    def replan_one(i):
        table = tb.new_table()
        horizon = 1
        for j in plans:
            if j == i:
                continue
            r = remaining(j)
            table.add_path(j, r)
            horizon = max(horizon, len(r))
        p = table.path(i, cur(i))
        if p:
            plans[i] = (t, [tuple(q) for q in p])
            return True, False
        conf = blocks_future(table, i, cur(i), horizon)
        plans[i] = (t, [cur(i)])
        return False, conf

    changed = False
    for i in range(n):
        if i not in plans:
            plans[i] = (t, [cur(i)])
            failed.add(i)
            MEM["retry"][i] = t
            MEM["back"][i] = 2
            changed = True
    dropped = [i for i in range(n) if cur(i) != expected(i)]
    if dropped:
        for i in dropped:
            plans[i] = (t, [cur(i)])
        pr = {i: k for k, i in enumerate(MEM["prio"])}
        dropped.sort(key=lambda i: pr.get(i, n))
        for i in dropped:
            ok, conf = replan_one(i)
            if ok:
                failed.discard(i)
            else:
                schedule_fail(i)
                if conf:
                    MEM["force"] = True
        changed = True

    since = t - MEM["last_full"]
    need_full = bool(failed) and (since >= MEM["gap"] or (MEM.get("force") and since >= 3))
    if need_full:
        MEM["fulls"] += 1
        fl = sorted(failed, key=lambda i: -dist_now(i))
        fs = set(fl)
        oa = fl + [i for i in MEM["prio"] if i not in fs]
        sa = set(oa)
        oa += [i for i in range(n) if i not in sa]
        ob = sorted(range(n), key=lambda i: -dist_now(i))
        best, best_o = plan_full([oa, ob], 3)
        cur_sc = (1 if MEM.get("force") else 0, len(failed))
        new_sc = (1 if best[3] else 0, len(best[2]))
        if new_sc <= cur_sc:
            improved = new_sc[1] < cur_sc[1]
            install(best, best_o)
            plans = MEM["plans"]
            failed = MEM["failed"]
            MEM["gap"] = 15 if improved else min(MEM["gap"] + 10, 60)
            changed = False
        else:
            MEM["gap"] = min(MEM["gap"] + 10, 60)
            MEM["force"] = False
        MEM["last_full"] = t
    else:
        due = sorted([i for i in failed if MEM["retry"].get(i, 0) <= t],
                     key=lambda i: MEM["retry"].get(i, 0))[:3]
        for i in due:
            ok, conf = replan_one(i)
            changed = True
            if ok:
                failed.discard(i)
                MEM["back"][i] = 4
            else:
                schedule_fail(i)
                if conf:
                    MEM["force"] = True

    if changed:
        table = tb.new_table()
        for j in plans:
            table.add_path(j, remaining(j))
        MEM["table"] = table
        MEM["tT0"] = t

    table = MEM["table"]
    tr = t - MEM["tT0"]

    def planned_next(i):
        T0, poses = plans[i]
        k = t - T0 + 1
        return poses[k] if k < len(poses) else poses[-1]

    def pen(i, here, q):
        c = 0
        if not table.step_ok(i, here, q, tr):
            c += 4
        for k in range(1, 4):
            if not table.step_ok(i, q, q, tr + k):
                c += 1
        return c

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        here = cur(i)
        if i in plans:
            p = planned_next(i)
            if not (depth > 0 and p == here):
                ok, bl = step.check(i, p)
                if ok:
                    m = step.mark()
                    step.assign(i, p)
                    if push_all(bl, depth):
                        return True
                    step.undo(m)
        opts = step.options(i)
        rk = list(step.rank(i, opts))
        here_dist = step.state(i)["dist"]
        pos = {k: r for r, k in enumerate(rk)}
        pens = {k: pen(i, here, opts[k]["pose"]) for k in rk}
        rk.sort(key=lambda k: (pens[k], pos[k]))
        for k in rk:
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
        push_all(step.blockers_of(i), 0)

    seen = set()
    exec_order = []
    for i in MEM["prio"]:
        if i not in failed and i not in seen:
            exec_order.append(i)
            seen.add(i)
    for i in MEM["prio"]:
        if i not in seen:
            exec_order.append(i)
            seen.add(i)
    for i in order:
        if i not in seen:
            exec_order.append(i)
            seen.add(i)
    for i in exec_order:
        if step.assigned(i) is None:
            push(i, 0)
