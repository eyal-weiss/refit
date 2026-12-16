# v1-R-pibt-r3: program ef2bf0d01248b4a8 (most-covering on validation: 31 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

STATE = {}


def generate(order, step, view):
    T = step.time
    st = STATE
    if st.get("view") is not view or T < st.get("last_t", -1):
        st.clear()
        st["view"] = view
        st["plans"] = {}
        st["prio"] = None
        st["last_plan"] = -10 ** 9
        st["last_full"] = -10 ** 9
        st["table"] = None
        st["tbase"] = 0
        st["prev"] = None
        st["stall"] = 0
        st["nfull"] = 0
        st["best"] = None
        st["last_imp"] = T
        st["slevel"] = 0
    st["last_t"] = T
    n = view.n_agents
    plans = st["plans"]
    tb = view.toolbox
    cap = max(3000, min(20000, 8 * view.width * view.height))

    def expected(i, t):
        p = plans.get(i)
        if p is None:
            return None
        base, poses = p
        k = t - base
        if k < 0:
            return None
        return poses[min(k, len(poses) - 1)]

    cur = [step.pose(i) for i in range(n)]
    curt = tuple(cur)
    states = [step.state(i) for i in range(n)]
    all_goal = all(s["at_goal"] for s in states)
    if st["prev"] == curt and not all_goal:
        st["stall"] += 1
    else:
        st["stall"] = 0
    st["prev"] = curt
    stalled = st["stall"] >= 2

    ngoal = sum(1 for s in states if s["at_goal"])
    sdist = sum(min(s["dist"], 10 ** 6) for s in states)
    key_now = (-ngoal, sdist)
    if st["best"] is None or key_now < st["best"]:
        st["best"] = key_now
        st["last_imp"] = T
        st["slevel"] = 0
    patience = 12 + min(20, n // 8)
    livelock = (not all_goal) and (T - st["last_imp"] >= patience)
    if livelock:
        stalled = True

    on_plan = set(i for i in plans if expected(i, T) == cur[i])
    drifted = [i for i in plans if i not in on_plan]
    unplanned = [i for i in range(n) if i not in plans]

    def run_pp(seq, kept):
        table = tb.new_table()
        newplans = {}
        cost = 0
        for i in kept:
            base, poses = plans[i]
            suf = list(poses[min(max(T - base, 0), len(poses) - 1):])
            table.add_path(i, suf)
            newplans[i] = (T, suf)
            cost += len(suf)
        failed = []
        fdist = 0
        for i in seq:
            path = table.path(i, cur[i], cap)
            if path:
                path = list(path)
                table.add_path(i, path)
                newplans[i] = (T, path)
                cost += len(path)
            else:
                failed.append(i)
                fdist += states[i]["dist"]
        key = (len(failed), fdist, cost)
        return key, table, newplans, failed, list(kept) + list(seq)

    prio = st["prio"]
    if prio is None:
        prio = sorted(range(n), key=lambda a: (-view.agents[a]["area"],
                                               -states[a]["dist"], a))
        st["prio"] = prio
        do_full = True
    else:
        do_full = False

    if stalled and T - st["last_full"] >= 2:
        do_full = True
        if livelock:
            st["slevel"] += 1
            st["last_imp"] = T
            st["best"] = key_now

    best = None
    try:
        if not do_full and (drifted or (unplanned and T - st["last_plan"] >= 3)):
            kept = [i for i in prio if i in on_plan]
            need = [i for i in prio if i not in on_plan]
            st["last_plan"] = T
            best = run_pp(need, kept)
            if best[3] and T - st["last_full"] >= 6:
                do_full = True
        if do_full:
            st["last_full"] = T
            st["last_plan"] = T
            st["nfull"] += 1
            base_seq = list(prio)
            seq = list(base_seq)
            rng = random.Random(T * 7919 + n * 31 + 7 + st["nfull"] * 104729
                                + st["stall"] * 13 + st["slevel"] * 577)
            if stalled:
                # also evaluate the unshuffled order so a bad shuffle cannot hurt
                res0 = run_pp(base_seq, [])
                if best is None or res0[0] < best[0]:
                    best = res0
                head = [i for i in seq if not states[i]["at_goal"]]
                tail = [i for i in seq if states[i]["at_goal"]]
                swaps = max(1, len(head) // 3) * (1 + min(st["slevel"], 3))
                for _ in range(swaps):
                    if len(head) >= 2:
                        a = rng.randrange(len(head))
                        b = rng.randrange(len(head))
                        head[a], head[b] = head[b], head[a]
                seq = head + tail
            if best is None or best[3]:
                for att in range(4):
                    res = run_pp(seq, [])
                    if best is None or res[0] < best[0]:
                        best = res
                    if not res[3]:
                        break
                    fs = set(res[3])
                    fl = list(res[3])
                    rest = [i for i in seq if i not in fs]
                    if att >= 1:
                        rng.shuffle(fl)
                        for _ in range(2):
                            if len(rest) >= 2:
                                a = rng.randrange(len(rest) - 1)
                                rest[a], rest[a + 1] = rest[a + 1], rest[a]
                    seq = fl + rest
    except ValueError:
        pass

    if best is not None:
        key, table, newplans, failed, seqorder = best
        plans.clear()
        plans.update(newplans)
        fs = set(failed)
        newprio = list(failed) + [i for i in seqorder if i not in fs]
        seenp = set(newprio)
        for i in range(n):
            if i not in seenp:
                newprio.append(i)
        st["prio"] = newprio
        st["table"] = table
        st["tbase"] = T

    prio = st["prio"] if st["prio"] is not None else list(order)
    table = st["table"]
    tbase = st["tbase"]

    def want_of(i):
        if i not in plans:
            return None
        if expected(i, T) != cur[i]:
            return None
        return expected(i, T + 1)

    def conflict_score(i, pose):
        s = 0
        if table is None:
            return 0
        try:
            cells = view.cells(i, pose)
            for d in (1, 2, 3):
                off = T + d - tbase
                if off < 0:
                    continue
                w = 4 - d
                for (x, y) in cells:
                    occ = table.occupant(off, x, y)
                    if occ is not None and occ != i:
                        s += w
        except ValueError:
            return 0
        return s

    def ranked_opts(i, opts):
        r = list(step.rank(i, opts))
        w = want_of(i)
        if table is not None:
            sc = {}
            for pos, k in enumerate(r):
                sc[k] = (conflict_score(i, opts[k]["pose"]), pos)
            r.sort(key=lambda k: sc[k])
        if w is not None:
            for idx, k in enumerate(r):
                if opts[k]["pose"] == w:
                    r.pop(idx)
                    r.insert(0, k)
                    break
        return r

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        here_dist = states[i]["dist"]
        ranked = ranked_opts(i, opts)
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

    for i in step.constrained():
        if not push_all(step.blockers_of(i), 0):
            return

    movers = []
    parked = []
    for i in prio:
        w = want_of(i)
        if w is None:
            continue
        if w == cur[i] and states[i]["at_goal"]:
            parked.append(i)
        else:
            movers.append(i)
    exec_order = list(movers)
    seen = set(exec_order) | set(parked)
    for i in prio:
        if i not in seen:
            exec_order.append(i)
            seen.add(i)
    for i in order:
        if i not in seen:
            exec_order.append(i)
            seen.add(i)
    exec_order.extend(parked)

    for i in exec_order:
        if step.assigned(i) is None and not push(i, 0):
            here = cur[i]
            ok, blockers = step.check(i, here)
            if not ok or blockers:
                return
            step.assign(i, here)
