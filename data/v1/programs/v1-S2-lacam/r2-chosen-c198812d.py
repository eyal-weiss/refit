# v1-S2-lacam-r2: program c198812d83cfedcc (chosen on validation: 9 of 50 sets).
# Slot lacam.generator of family lacam; recipe v1. Exported by scripts/export_v1_data.py.
import random

STATE = {"plans": {}, "guide": {}, "paths": 0, "replans": 0, "fails": {}}
PATH_LIMIT = 10000
REPLAN_LIMIT = 550
FIRST_ATT = 6
MAX_ATT = 3
HOLDS = (2, 4, 3)
PARTIAL_MAX = 12
FAIL_HOLD = PARTIAL_MAX + 2
MAXD = 7
GUIDE_SLACK = 2


def plan_round(view, cfg, pp_order, hold):
    n = len(cfg)
    paths, failed = {}, []
    for i in pp_order:
        if STATE["paths"] >= PATH_LIMIT:
            failed.append(i)
            continue
        d = view.dist(i, cfg[i])
        if d >= view.INF:
            failed.append(i)
            continue
        t = view.toolbox.new_table()
        for j, p in paths.items():
            t.add_path(j, p)
        for f in failed:
            t.hold(f, cfg[f], FAIL_HOLD)
        fs = set(failed)
        for j in range(n):
            if j != i and j not in paths and j not in fs:
                t.hold(j, cfg[j], hold)
        STATE["paths"] += 1
        cap = int(min(9000, 2500 + 90 * d))
        p = t.path(i, cfg[i], cap)
        if p:
            paths[i] = [tuple(q) for q in p]
        else:
            failed.append(i)
    return paths, failed


def safe_prefix(view, paths, failed):
    L = max(len(p) for p in paths.values())
    if not failed:
        return L - 1
    blocked = set()
    for f, pose in failed:
        blocked.update(tuple(c) for c in view.cells(f, pose))

    def hits(i, pose):
        return any(tuple(c) in blocked for c in view.cells(i, pose))

    last = 0
    for t in range(1, min(L - 1, PARTIAL_MAX) + 1):
        for i, p in paths.items():
            a, b = p[min(t, len(p) - 1)], p[min(t - 1, len(p) - 1)]
            if hits(i, a) or (a != b and hits(i, b)):
                return last
        last = t
    return last


def record_guides(paths):
    guide = STATE["guide"]
    for i, p in paths.items():
        g = guide.get(i)
        if g is None:
            g = {}
            guide[i] = g
        for t in range(len(p) - 1):
            if p[t + 1] != p[t]:
                g[p[t]] = p[t + 1]


def make_plan(view, cfg):
    n = len(cfg)
    INF = view.INF
    fails = STATE["fails"]
    base = sorted(range(n), key=lambda i: (-min(fails.get(i, 0), 3),
                                           -min(view.dist(i, cfg[i]), INF),
                                           -view.agents[i]["area"], i))
    max_att = FIRST_ATT if STATE["replans"] <= 1 else MAX_ATT
    rng = random.Random(hash(cfg) & 0xffffffff)
    pp_order = base
    best, best_key = None, None
    stale = 0
    for att in range(max_att):
        if STATE["paths"] >= PATH_LIMIT:
            break
        paths, failed = plan_round(view, cfg, pp_order, HOLDS[att % len(HOLDS)])
        key = (len(failed), sum(len(p) for p in paths.values()))
        if best is None or key < best_key:
            best, best_key = (paths, failed, list(pp_order)), key
            stale = 0
        else:
            stale += 1
        if not failed or stale >= 2:
            break
        if stale == 0:
            fs = set(failed)
            pp_order = failed + [i for i in pp_order if i not in fs]
        else:
            bf = list(best[1])
            fs = set(bf)
            rest = [i for i in best[2] if i not in fs]
            rng.shuffle(bf)
            for _ in range(max(1, len(rest) // 4)):
                if len(rest) > 1:
                    k = rng.randrange(len(rest) - 1)
                    rest[k], rest[k + 1] = rest[k + 1], rest[k]
            pp_order = bf + rest
    if best is None:
        return
    paths, failed, _o = best
    for f in failed:
        fails[f] = fails.get(f, 0) + 1
    if not paths or max(len(p) for p in paths.values()) < 2:
        return
    record_guides(paths)
    last = safe_prefix(view, paths, [(f, cfg[f]) for f in failed])
    if last < 1:
        return

    def conf_at(t):
        return tuple(paths[i][min(t, len(paths[i]) - 1)] if i in paths else cfg[i]
                     for i in range(n))

    prev = conf_at(0)
    for t in range(1, last + 1):
        cur = conf_at(t)
        if cur != prev:
            STATE["plans"][prev] = cur
            prev = cur


def generate(order, step, view):
    n = step.n_agents
    cfg = tuple(tuple(step.pose(i)) for i in range(n))
    plans = STATE["plans"]
    guide = STATE["guide"]

    nxt = plans.get(cfg)
    if (nxt is None and not step.constrained()
            and STATE["paths"] < PATH_LIMIT and STATE["replans"] < REPLAN_LIMIT):
        STATE["replans"] += 1
        make_plan(view, cfg)
        nxt = plans.get(cfg)

    def follow(i, depth):
        if step.assigned(i) is not None:
            return True
        if nxt is None or depth > 60:
            return False
        tgt = tuple(nxt[i])
        ok, bl = step.check(i, tgt)
        if not ok:
            return False
        m = step.mark()
        step.assign(i, tgt)
        for b in bl:
            if step.assigned(b) is None and not follow(b, depth + 1):
                step.undo(m)
                return False
        return True

    budget = [0]

    def out_of_work():
        return budget[0] <= 0 or step.exhausted()

    def push(i, depth):
        if depth > 0 and (depth > MAXD or out_of_work()):
            return False
        budget[0] -= 1
        opts = step.options(i)
        rk = step.rank(i, opts)
        pos = {k: r for r, k in enumerate(rk)}
        here_dist = step.state(i)["dist"]
        if depth == 0:
            idx = sorted(rk, key=lambda k: (opts[k]["dist"], opts[k]["blockers"], pos[k]))
        else:
            idx = sorted((k for k in rk if not opts[k]["wait"]),
                         key=lambda k: (opts[k]["blockers"] > 0, opts[k]["dist"],
                                        opts[k]["blockers"], pos[k]))
        for k in idx:
            o = opts[k]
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
            if depth > 0 and out_of_work():
                return False
        return False

    def push_all(agents, depth):
        for j in agents:
            if step.assigned(j) is None and not push(j, depth + 1):
                return False
        return True

    def move_away(b):
        if step.assigned(b) is not None:
            return True
        if nxt is not None and tuple(nxt[b]) != cfg[b] and follow(b, 1):
            return True
        if step.assigned(b) is not None:
            return True
        return push(b, 1)

    def try_guide(i):
        g = guide.get(i)
        if not g:
            return False
        here = cfg[i]
        tgt = g.get(here)
        if tgt is None:
            return False
        st = step.state(i)
        if st["at_goal"]:
            return False
        if view.dist(i, tgt) > st["dist"] + GUIDE_SLACK:
            return False
        ok, blockers = step.check(i, tgt)
        if not ok:
            return False
        m = step.mark()
        step.assign(i, tgt)
        budget[0] = 60
        if push_all(blockers, 0):
            return True
        step.undo(m)
        return False

    # 1) follow the cached cooperative plan where consistent
    if nxt is not None:
        for i in order:
            if step.assigned(i) is None:
                follow(i, 0)

    # 2) make room for LaCAM's constrained agents (prefer plan moves)
    for c in step.constrained():
        bl = [b for b in step.blockers_of(c) if step.assigned(b) is None]
        if bl:
            budget[0] = 400
            for b in bl:
                if step.assigned(b) is None and not move_away(b):
                    return

    # 3) guided move, then bounded PIBT; failures wait
    for i in order:
        if step.assigned(i) is not None:
            continue
        if try_guide(i):
            continue
        budget[0] = 120
        if push(i, 0):
            continue
        here = step.pose(i)
        ok, blockers = step.check(i, here)
        if not ok:
            return
        m = step.mark()
        step.assign(i, here)
        if blockers:
            budget[0] = 120
            if not push_all(blockers, 0):
                step.undo(m)
                return
