# v1-H-lacam-r2: program 30224c8c2c2703b4 (chosen on validation: 29 of 45 sets).
# Slot lacam.generator of family lacam; recipe v1. Exported by scripts/export_v1_data.py.
import math
import random

VISITS = {}
SEEN = set()
CONF = {}
PLANS = []
TRIED = set()
REPT = set()
ENDS = {}
GUIDES = {}
ACTIVE = {}
STATE = {"calls": 0, "last": -10 ** 9, "attempts": 0, "root": 0, "pc": 0, "rep": 0}
BUDGET = 40000
REP_CAP = 400
HOLD = 4
RCAP = 8000


def as_path(p):
    return [tuple(int(v) for v in q) for q in p]


def table_with(view, paths, routed, held, poses, hold_len):
    table = view.toolbox.new_table()
    for j in routed:
        table.add_path(j, paths[j])
    for j in held:
        table.hold(j, poses[j], hold_len)
    return table


def rescue(poses, view, hold_len, paths, planned, waiters):
    remaining = list(waiters)
    rescued = []
    for i in list(waiters):
        if STATE["pc"] >= BUDGET:
            break
        STATE["pc"] += 1
        held = [j for j in remaining if j != i]
        p = table_with(view, paths, planned + rescued, held, poses, hold_len).path(i, poses[i])
        if p:
            paths[i] = as_path(p)
            rescued.append(i)
            remaining.remove(i)
    return remaining


def attempt(order, poses, view, hold_len):
    paths = [None] * len(poses)
    planned, waiters = [], []
    inc = view.toolbox.new_table() if hold_len <= 0 else None
    for idx, i in enumerate(order):
        STATE["pc"] += 1
        if inc is None:
            table = table_with(view, paths, planned, waiters + list(order[idx + 1:]), poses, hold_len)
        else:
            table = inc
        p = table.path(i, poses[i])
        if not p:
            if inc is not None:
                return None, [i]
            waiters.append(i)
            paths[i] = [poses[i]]
            continue
        paths[i] = as_path(p)
        planned.append(i)
        if inc is not None:
            inc.add_path(i, paths[i])
    if waiters:
        waiters = rescue(poses, view, hold_len, paths, planned, waiters)
    return paths, waiters


def plan_from(poses, view, restarts, rng, order, modes):
    n = len(poses)
    d0 = [view.dist(i, poses[i]) for i in range(n)]
    if any(d >= view.INF for d in d0):
        return None
    order = list(order)
    seen_orders, fails = set(), {}
    best, best_key = None, None
    for r in range(restarts):
        if STATE["pc"] >= BUDGET:
            break
        if tuple(order) in seen_orders and n > 2:
            tail = order[1:]
            rng.shuffle(tail)
            order = [order[0]] + tail
        seen_orders.add(tuple(order))
        hold_len = modes[r % len(modes)]
        try:
            paths, waiters = attempt(order, poses, view, hold_len)
        except ValueError:
            if hold_len > 0:
                continue
            return best
        if paths is not None:
            if not waiters:
                return (paths, None, 0, order)
            tp = [[p[min(t, len(p) - 1)] for t in range(hold_len)] for p in paths]
            end = tuple(p[-1] for p in tp)
            wset = set(waiters)
            order = list(waiters) + [j for j in order if j not in wset]
            if end != poses:
                prog = sum(d0[i] - view.dist(i, end[i]) for i in range(n))
                key = (len(waiters), -prog)
                if best_key is None or key < best_key:
                    best_key, best = key, (tp, waiters, hold_len, list(order))
            continue
        failed = waiters[0]
        fails[failed] = fails.get(failed, 0) + 1
        if order[0] == failed:
            if fails[failed] > 4:
                return best
            tail = order[1:]
            rng.shuffle(tail)
            order = [failed] + tail
        else:
            order.remove(failed)
            order.insert(0, failed)
    return best


def register(paths, upto, end_order=None):
    pid = len(PLANS)
    PLANS.append(paths)
    for t in range(upto):
        conf = tuple(p[min(t, len(p) - 1)] for p in paths)
        if conf not in CONF:
            CONF[conf] = (pid, t)
    if end_order is not None:
        end = tuple(p[-1] for p in paths)
        if end not in CONF and end not in ENDS:
            ENDS[end] = list(end_order)
    return pid


def clash(chk, i, s, H):
    L = len(s) - 1
    for t in range(min(L, H)):
        if not chk.step_ok(i, s[t], s[t + 1], t):
            return True
    if L < H:
        return not chk.step_ok(i, s[L], s[L], L)
    return False


def repair(poses, view, n, now):
    """LNS-style repair: keep the last plan's suffix for agents on it, replan the rest."""
    act = ACTIVE.get("a")
    if act is None:
        return False
    pid, T0 = act
    P = PLANS[pid]
    if any(view.dist(i, poses[i]) >= view.INF for i in range(n)):
        return False
    plen = max(len(p) for p in P)
    exp = now - T0
    best_t, best_c = -1, -1
    for t in range(plen):
        c = 0
        for i in range(n):
            p = P[i]
            if p[t if t < len(p) else len(p) - 1] == poses[i]:
                c += 1
        if c > best_c or (c == best_c and abs(t - exp) < abs(best_t - exp)):
            best_c, best_t = c, t
    limit = max(3, n // 3)
    big = max(4, n // 2)
    if n - best_c > limit:
        return False
    t0 = best_t
    suffix = {}
    R = []
    for i in range(n):
        p = P[i]
        if p[min(t0, len(p) - 1)] == poses[i]:
            suffix[i] = list(p[t0:]) if t0 < len(p) else [p[-1]]
        else:
            R.append(i)
    tb = view.toolbox

    def closure():
        changed = True
        while changed:
            changed = False
            chk = tb.new_table()
            for j in R:
                chk.hold(j, poses[j], HOLD)
            for i in list(suffix.keys()):
                if clash(chk, i, suffix[i], HOLD):
                    del suffix[i]
                    R.append(i)
                    changed = True
            if len(R) > big:
                return False
        return True

    if not closure():
        return False
    if not R:
        register([suffix[i] for i in range(n)], max(len(s) for s in suffix.values()))
        return True
    prio = []
    for rnd in range(3):
        if STATE["pc"] >= BUDGET:
            return False
        pset = set(prio)
        rest = [j for j in R if j not in pset]
        rest.sort(key=lambda j: (-view.agents[j]["area"], -view.dist(j, poses[j]), j))
        order = [j for j in prio if j in R] + rest
        planned = {}
        fail = None
        ftable = None
        for idx, r in enumerate(order):
            table = tb.new_table()
            for i, s in suffix.items():
                table.add_path(i, s)
            for j, s in planned.items():
                table.add_path(j, s)
            for j in order[idx + 1:]:
                table.hold(j, poses[j], HOLD)
            STATE["pc"] += 1
            p = table.path(r, poses[r], RCAP)
            if not p:
                fail = r
                ftable = table
                break
            planned[r] = as_path(p)
        if fail is None:
            paths = []
            for i in range(n):
                paths.append(suffix[i] if i in suffix else planned[i])
            register(paths, max(len(p) for p in paths))
            return True
        STATE["pc"] += 1
        ideal = tb.new_table().path(fail, poses[fail], RCAP)
        if ideal:
            ideal = as_path(ideal)
            horizon = max([len(s) for s in suffix.values()] + [len(ideal)])
            for t, q in enumerate(ideal):
                for c in view.cells(fail, q):
                    o = ftable.occupant(t, c[0], c[1])
                    if o is not None and o in suffix:
                        del suffix[o]
                        R.append(o)
            gc = view.cells(fail, ideal[-1])
            for t in range(len(ideal), horizon + 2):
                for c in gc:
                    o = ftable.occupant(t, c[0], c[1])
                    if o is not None and o in suffix:
                        del suffix[o]
                        R.append(o)
        if len(R) > big:
            return False
        if not closure():
            return False
        prio = [fail] + [j for j in prio if j != fail]
    return False


def maybe_plan(poses, view, n, now):
    if poses in CONF or STATE["pc"] >= BUDGET:
        return
    order = None
    if STATE["root"] == 0:
        STATE["root"] = 1
        restarts, modes = 40, (0, 4, 0, 6)
    elif poses in ENDS and poses not in TRIED:
        restarts, modes, order = 4, (0, 6, 8, 6), ENDS[poses]
    else:
        if poses not in REPT and STATE["rep"] < REP_CAP and "a" in ACTIVE:
            REPT.add(poses)
            STATE["rep"] += 1
            try:
                if repair(poses, view, n, now):
                    return
            except ValueError:
                pass
            if poses in CONF:
                return
        if poses in TRIED:
            return
        if STATE["calls"] - STATE["last"] >= 40 and STATE["attempts"] < 200:
            restarts, modes = 6, (0, 4, 0, 6)
        else:
            return
    if order is None:
        dist = [view.dist(i, poses[i]) for i in range(n)]
        order = sorted(range(n), key=lambda i: (dist[i] == 0, -view.agents[i]["area"], -dist[i], i))
    TRIED.add(poses)
    STATE["last"] = STATE["calls"]
    STATE["attempts"] += 1
    rng = random.Random(len(TRIED) * 7919 + n)
    res = plan_from(poses, view, restarts, rng, order, modes)
    if res is None:
        return
    paths, waiters, hold_len, new_order = res
    if waiters is None:
        register(paths, max(len(p) for p in paths))
    else:
        register(paths, hold_len - 1, new_order)


def get_guide(pid, n):
    G = GUIDES.get(pid)
    if G is None:
        P = PLANS[pid]
        G = []
        for i in range(n):
            Q, sched = [], []
            for q in P[i]:
                q = tuple(q)
                if not Q or q != Q[-1]:
                    Q.append(q)
                sched.append(len(Q) - 1)
            im = {}
            for j, q in enumerate(Q):
                im[q] = j
            G.append((Q, im, sched))
        GUIDES[pid] = G
    return G


def follow_plan(nxt, step, n):
    if nxt is None:
        return False
    for i in range(n):
        a = step.assigned(i)
        if a is not None and tuple(a) != nxt[i]:
            return False
    m = step.mark()
    for i in range(n):
        if step.assigned(i) is None:
            ok, _ = step.check(i, nxt[i])
            if not ok:
                step.undo(m)
                return False
            step.assign(i, nxt[i])
    return True


def generate(order, step, view):
    n = step.n_agents
    poses = tuple(tuple(step.pose(i)) for i in range(n))
    STATE["calls"] += 1

    maybe_plan(poses, view, n, step.time)
    nxt = None
    entry = CONF.get(poses)
    if entry is not None:
        pid, t = entry
        ACTIVE["a"] = (pid, step.time - t)
        nxt = [p[min(t + 1, len(p) - 1)] for p in PLANS[pid]]
    if follow_plan(nxt, step, n):
        return

    if poses not in SEEN:
        SEEN.add(poses)
        for i in range(n):
            VISITS[(i, poses[i])] = VISITS.get((i, poses[i]), 0) + 1

    guide = None
    tt = -1
    if nxt is None and "a" in ACTIVE:
        gpid, T0 = ACTIVE["a"]
        tt = step.time - T0
        plen = max(len(p) for p in PLANS[gpid])
        if 0 <= tt <= plen + 20:
            guide = get_guide(gpid, n)

    cache = {}

    def ranked(i):
        if i not in cache:
            opts = step.options(i)
            pos = {k: idx for idx, k in enumerate(step.rank(i, opts))}
            want = nxt[i] if nxt is not None else None
            gpref = None
            gwait = False
            if want is None and guide is not None:
                Q, im, sched = guide[i]
                c = im.get(poses[i])
                if c is not None and c < len(Q) - 1:
                    gpref = Q[c + 1]
                    dn = sched[min(tt + 1, len(sched) - 1)]
                    if dn <= c:
                        gwait = True
            keys = []
            for k, o in enumerate(opts):
                if k not in pos:
                    continue
                pose = tuple(o["pose"])
                pen = 0.0
                c2 = VISITS.get((i, pose), 0)
                if o["dist"] > 0 and c2 > 3:
                    pen = 1.5 * math.log1p((c2 - 3) / 3.0)
                if want is not None:
                    cls = 0 if pose == want else 2
                elif gwait and o["wait"]:
                    cls = 0
                elif gpref is not None and pose == gpref:
                    cls = 0 if not gwait else 1
                else:
                    cls = 2
                keys.append((cls, o["dist"] + pen, o["blockers"], pos[k], k))
            keys.sort()
            cache[i] = (opts, [kk[4] for kk in keys])
        return cache[i]

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts, idxs = ranked(i)
        here_dist = step.state(i)["dist"]
        for k in idxs:
            o = opts[k]
            if depth > 0 and o["wait"]:
                continue
            ok, blockers = step.check(i, o["pose"])
            m = step.mark()
            if ok:
                step.assign(i, o["pose"])
                if push_all(blockers, depth):
                    return True
                step.undo(m)
            elif depth == 0 and o["dist"] < here_dist and step.sweepers(i, o["pose"]):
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

    for i in step.constrained():
        if not push_all(step.blockers_of(i), 0):
            return

    base = step.mark()
    cur = list(order)
    promoted = set()
    for _ in range(4):
        failed = None
        for i in cur:
            if step.assigned(i) is not None or push(i, 0):
                continue
            ok, blockers = step.check(i, step.pose(i))
            if ok and not blockers:
                step.assign(i, step.pose(i))
                continue
            failed = i
            break
        if failed is None or failed in promoted or step.exhausted():
            return
        promoted.add(failed)
        step.undo(base)
        cur = [failed] + [j for j in cur if j != failed]
