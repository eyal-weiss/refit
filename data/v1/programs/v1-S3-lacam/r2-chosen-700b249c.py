# v1-S3-lacam-r2: program 700b249c4b30222c (chosen on validation: 22 of 50 sets).
# Slot lacam.generator of family lacam; recipe v1. Exported by scripts/export_v1_data.py.
import random

plan_state = {"anchors": {}, "plans": [], "replans": 0, "paths": 0, "order": None,
              "topo": None}

REPLAN_CAP = 160
PATH_CAP = 5000
ROOT_CAP = 1800
HOLD = 2


def plan_in_order(view, poses, order, limit):
    """Sequential prioritized planning; returns (plans, failed agents)."""
    tb = view.toolbox
    plans, failed = {}, []
    for i in order:
        if plan_state["paths"] >= limit:
            failed.append(i)
            continue
        table = tb.new_table()
        for j, p in plans.items():
            table.add_path(j, p)
        for j in range(view.n_agents):
            if j != i and j not in plans:
                table.hold(j, poses[j], HOLD)
        plan_state["paths"] += 1
        p = table.path(i, poses[i])
        p = [tuple(q) for q in p] if p else None
        if not p or p[0] != poses[i]:
            failed.append(i)
        else:
            plans[i] = p
    return plans, failed


def make_plan(view, poses, base_orders, retries, limit):
    best, best_key, best_order = None, None, None
    n = view.n_agents
    for base in base_orders:
        if plan_state["paths"] >= limit:
            break
        order = list(base)
        for _ in range(retries):
            plans, failed = plan_in_order(view, poses, order, limit)
            k = (len(plans), -sum(len(p) - 1 for p in plans.values()))
            if best is None or k > best_key:
                best, best_key, best_order = plans, k, list(order)
            if not failed or plan_state["paths"] >= limit:
                break
            fs = set(failed)
            order = failed + [i for i in order if i not in fs]
        if best is not None and len(best) == n:
            break
    return best or {}, best_order


def topo_order(view, poses):
    """Order from solo paths: starts blocking others go early, goals blocking others go late."""
    n = view.n_agents
    ag = view.agents
    tb = view.toolbox
    pcells, scells, gcells = [], [], []
    for i in range(n):
        sc = set(view.cells(i, poses[i]))
        p = None
        if plan_state["paths"] < PATH_CAP:
            plan_state["paths"] += 1
            t = tb.new_table()
            p = t.path(i, poses[i])
        if p:
            pc = set()
            for q in p:
                pc.update(view.cells(i, tuple(q)))
            gc = set(view.cells(i, tuple(p[-1])))
        else:
            pc, gc = set(sc), set()
        pcells.append(pc)
        scells.append(sc)
        gcells.append(gc)
    before = [[False] * n for _ in range(n)]
    for j in range(n):
        for i in range(n):
            if i == j:
                continue
            if scells[j] & pcells[i] or gcells[i] & pcells[j]:
                before[j][i] = True
    remaining = set(range(n))
    order = []
    while remaining:
        best, bkey = None, None
        for i in remaining:
            indeg = sum(1 for j in remaining if j != i and before[j][i])
            outdeg = sum(1 for j in remaining if j != i and before[i][j])
            key = (indeg, -outdeg, -ag[i]["area"], -ag[i]["start_dist"], i)
            if bkey is None or key < bkey:
                best, bkey = i, key
        order.append(best)
        remaining.discard(best)
    return order


def replan(view, poses):
    n = view.n_agents
    ag = view.agents
    if plan_state["order"] is None:
        topo = topo_order(view, poses)
        plan_state["topo"] = topo
        bases = [topo,
                 sorted(range(n), key=lambda i: (-ag[i]["area"], -ag[i]["start_dist"], i)),
                 sorted(range(n), key=lambda i: (-ag[i]["start_dist"], -ag[i]["area"], i))]
        best, od = make_plan(view, poses, bases, 6, ROOT_CAP)
        if len(best) < n:
            rng = random.Random(n * 7919 + view.width * 31 + view.height)
            for _ in range(6):
                if plan_state["paths"] >= ROOT_CAP:
                    break
                o = list(od if od is not None else topo)
                for _ in range(max(1, n // 3)):
                    a = rng.randrange(n)
                    b = min(n - 1, a + rng.randint(1, 3))
                    o[a], o[b] = o[b], o[a]
                pl, od2 = make_plan(view, poses, [o], 3, ROOT_CAP)
                kb = (len(best), -sum(len(p) - 1 for p in best.values()))
                kp = (len(pl), -sum(len(p) - 1 for p in pl.values()))
                if kp > kb:
                    best, od = pl, od2
                if len(best) == n:
                    break
        return best, od
    d = [view.dist(i, poses[i]) for i in range(n)]
    alt = sorted(range(n), key=lambda i: (d[i] == 0, -ag[i]["area"], -d[i], i))
    bases = [plan_state["order"], alt]
    if plan_state["topo"] is not None:
        bases.append(plan_state["topo"])
    return make_plan(view, poses, bases, 2, PATH_CAP)


def generate(order, step, view):
    n = step.n_agents
    anchors, plans = plan_state["anchors"], plan_state["plans"]
    key = tuple(tuple(step.pose(i)) for i in range(n))
    anc = anchors.get(key)

    if anc is None and plan_state["replans"] < REPLAN_CAP and plan_state["paths"] < PATH_CAP:
        plan_state["replans"] += 1
        try:
            pl, od = replan(view, list(key))
            if pl:
                plans.append(pl)
                anc = (len(plans) - 1, 0)
                anchors[key] = anc
                if od is not None:
                    plan_state["order"] = od
            elif od is not None and plan_state["order"] is None:
                plan_state["order"] = od
        except ValueError:
            anc = None

    plan, kidx = (plans[anc[0]], anc[1]) if anc is not None else ({}, 0)

    def at(p, k):
        return p[min(k, len(p) - 1)]

    pref = {i: at(p, kidx + 1) for i, p in plan.items() if at(p, kidx) == key[i]}

    def ranked(i, opts):
        idx = list(step.rank(i, opts))
        nxt = pref.get(i)
        for pos, k in enumerate(idx):
            if tuple(opts[k]["pose"]) == nxt:
                idx.insert(0, idx.pop(pos))
                break
        return idx

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        here_dist = step.state(i)["dist"]
        for k in ranked(i, opts):
            o = opts[k]
            pose = o["pose"]
            if depth > 0 and o["wait"]:
                continue
            ok, blockers = step.check(i, pose)
            m = step.mark()
            if ok:
                step.assign(i, pose)
                if push_all(blockers, depth):
                    return True
                step.undo(m)
            elif (depth == 0 and (o["dist"] < here_dist or pref.get(i) == tuple(pose))
                  and step.sweepers(i, pose)):
                out = step.clear(i, pose)
                if out is not None and push_all(out, 0):
                    return True
                step.undo(m)
        return False

    def push_all(agents, depth):
        return all(step.assigned(j) is not None or push(j, depth + 1) for j in agents)

    def main():
        for i in step.constrained():
            if not push_all(step.blockers_of(i), 0):
                return False
        for i in order:
            if step.assigned(i) is None and not push(i, 0):
                ok, blockers = step.check(i, step.pose(i))
                if not ok or blockers:
                    return False
                step.assign(i, step.pose(i))
        return True

    if not main() or not plan:
        return

    succ = tuple(tuple(step.assigned(i)) if step.assigned(i) is not None else key[i]
                 for i in range(n))
    if all(succ[i] == at(p, kidx + 1) for i, p in plan.items()) and succ not in anchors:
        anchors[succ] = (anc[0], kidx + 1)
