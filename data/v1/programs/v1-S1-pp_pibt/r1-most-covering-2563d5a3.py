# v1-S1-pp_pibt-r1: program 2563d5a3c9fa2a93 (most-covering on validation: 23 of 50 sets).
# Slot pp_pibt.replan of family pp_pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

MEM = {}
GC = {}


def replan(view, state):
    t = state["time"]
    n = view.n_agents
    poses = state["poses"]
    at_goal = state["at_goal"]
    INF = view.INF
    tu = state["time_used"]
    m = MEM

    if t == 0 or m.get("n") != n or m.get("last_t", -1) > t:
        m.clear()
        GC.clear()
        m["n"] = n
        m["bestd"] = [INF] * n
        m["imp"] = [0] * n
        m["best_total"] = INF * (n + 1)
        m["last_improve"] = 0
        m["last_stall"] = 0
        m["last_local"] = 0
        m["local_k"] = 0
        m["fulls"] = 0
        m["streak"] = 0
        m["pin"] = []
        m["pin_bl"] = []
        m["pin_until"] = -1
        m["last_tu"] = tu
        m["last_kind"] = "none"
        m["full_cost"] = None
        m["inc_cost"] = 0.0
        m["last_inc"] = 0
    m["last_t"] = t

    delta = max(0.0, tu - m["last_tu"])
    if t > 0:
        if m["last_kind"] == "full":
            fc0 = m["full_cost"]
            m["full_cost"] = delta if fc0 is None else max(delta, 0.5 * fc0 + 0.5 * delta)
        elif m["last_kind"] == "inc":
            m["inc_cost"] = 0.5 * m["inc_cost"] + 0.5 * delta

    def done_(res, k):
        m["last_tu"] = tu
        m["last_kind"] = k
        if k == "inc":
            m["last_inc"] = t
        return res

    order_now = list(state["order"])
    if t == 0:
        return done_({"order": order_now, "keep": False}, "full")

    big = 10 ** 6
    dists = [0] * n
    total = 0
    bestd = m["bestd"]
    imp = m["imp"]
    for i in range(n):
        if at_goal[i]:
            d = 0
        else:
            d = view.dist(i, tuple(poses[i]))
            if d >= INF:
                d = big
        dists[i] = d
        total += d
        if d < bestd[i]:
            bestd[i] = d
            imp[i] = t
    if total < m["best_total"]:
        m["best_total"] = total
        m["last_improve"] = t
        m["streak"] = 0

    def greedy_cells(a, pose, steps=24):
        key = (a, pose)
        c = GC.get(key)
        if c is not None:
            return c
        cells = []
        p = pose
        d = view.dist(a, p)
        k = 0
        while k < steps and 0 < d < INF:
            best = None
            bd = d
            for q in view.neighbours(a, p):
                if q == p or not view.fits(a, q):
                    continue
                dq = view.dist(a, q)
                if dq < bd:
                    best = q
                    bd = dq
            if best is None:
                break
            p = best
            d = bd
            cells.extend(view.cells(a, p))
            k += 1
        if len(GC) > 20000:
            GC.clear()
        GC[key] = cells
        return cells

    def occ_map():
        occ = {}
        for b in range(n):
            for c in view.cells(b, tuple(poses[b])):
                occ[c] = b
        return occ

    def blockers_of(agents, occ, exclude, per=3, total_=30):
        res = []
        seen = set(exclude)
        for a in agents:
            if len(res) >= total_:
                break
            cnt = 0
            for c in greedy_cells(a, tuple(poses[a])):
                b = occ.get(c)
                if b is None or b == a or b in seen:
                    continue
                seen.add(b)
                res.append(b)
                cnt += 1
                if cnt >= per or len(res) >= total_:
                    break
        return res

    def akey(i):
        return (-view.agents[i]["area"], -dists[i], i)

    def compose(head, mid):
        hs = set(head)
        out = list(head)
        for b in mid:
            if b not in hs:
                hs.add(b)
                out.append(b)
        rest = [i for i in order_now if i not in hs]
        unf = [i for i in rest if not at_goal[i]]
        fin = [i for i in rest if at_goal[i]]
        return out + unf + fin

    def pinned_order():
        if t > m["pin_until"] or not m["pin"]:
            return order_now
        pin = [i for i in m["pin"] if not at_goal[i]]
        if not pin:
            return order_now
        return compose(pin, m["pin_bl"])

    retry = max(1, state["retry"])
    off = list(state["off_plan"])
    unpl = list(state["unplanned"])
    fc = m["full_cost"] if m["full_cost"] is not None else 0.0
    remaining = 1.0 - tu

    if not all(at_goal):
        stall_lim = max(10, 2 * retry)
        if tu > 0.5:
            stall_lim = int(stall_lim * 1.5)
        stalled = t - m["last_improve"]
        full_ok = tu < 0.87 and remaining > 3.0 * fc + 0.025
        if (full_ok and stalled >= stall_lim and t - m["last_stall"] >= stall_lim):
            m["fulls"] += 1
            m["streak"] += 1
            m["last_improve"] = t
            m["last_stall"] = t
            m["last_local"] = t
            streak = m["streak"]
            rng = random.Random(t * 7919 + state["replans"] * 31 + m["fulls"] * 101 + n)
            stuck = [i for i in range(n) if not at_goal[i] and t - imp[i] >= 4]
            if not stuck:
                stuck = [i for i in range(n) if not at_goal[i]]
            if streak >= 2:
                stuck.sort(key=lambda i: (imp[i], -view.agents[i]["area"], -dists[i], i))
            else:
                stuck.sort(key=akey)
            p = min(0.6, 0.2 + 0.1 * (streak - 1))
            for k in range(len(stuck) - 1):
                if rng.random() < p:
                    stuck[k], stuck[k + 1] = stuck[k + 1], stuck[k]
            if streak >= 3 and len(stuck) > 2 and rng.random() < 0.5:
                rng.shuffle(stuck)
            occ = occ_map()
            bl = blockers_of(stuck[:40], occ, set(stuck), per=3, total_=60)
            order = compose(stuck, bl)
            m["pin"] = stuck
            m["pin_bl"] = bl
            m["pin_until"] = t + stall_lim
            return done_({"order": order, "keep": False}, "full")

        # cheap local neighbourhood repair while stalled
        local_lim = max(5, stall_lim // 2)
        if (tu < 0.96 and stalled >= local_lim and t - m["last_local"] >= local_lim
                and t - m["last_stall"] >= local_lim):
            cand = [i for i in range(n) if not at_goal[i] and t - imp[i] >= local_lim]
            if cand:
                cand.sort(key=lambda i: (imp[i], -view.agents[i]["area"], -dists[i], i))
                gsz = 12 if tu < 0.7 else 8
                k0 = m["local_k"]
                m["local_k"] = k0 + 1
                if len(cand) > gsz:
                    start = (k0 * gsz) % len(cand)
                    sel = (cand + cand)[start:start + gsz]
                else:
                    sel = list(cand)
                rng = random.Random(t * 104729 + k0 * 17 + n)
                for k in range(len(sel) - 1):
                    if rng.random() < 0.3:
                        sel[k], sel[k + 1] = sel[k + 1], sel[k]
                occ = occ_map()
                bl = blockers_of(sel, occ, set(sel), per=4, total_=30 if tu < 0.7 else 16)
                order = list(sel)
                sset = set(sel)
                for b in bl:
                    if b not in sset:
                        sset.add(b)
                        order.append(b)
                for i in off:
                    if i not in sset:
                        sset.add(i)
                        order.append(i)
                m["last_local"] = t
                return done_({"order": order, "keep": True}, "inc")

    want_unpl = bool(unpl) and t - state["last_plan"] >= retry
    if not (off or want_unpl):
        return done_(None, "none")

    # baseline: full replan (pinned order if a stall recovery is active) while budget allows
    if tu < 0.75 or remaining > 8 * fc + 0.05:
        return done_({"order": pinned_order(), "keep": False}, "full")

    if tu > 0.95:
        return done_(None, "none")

    # low budget: cheap incremental replans of the agents that need it
    gap = 1 if tu < 0.85 else 4
    if m["inc_cost"] > 0.02:
        gap = max(gap, 3)
    if t - m["last_inc"] < gap and not (off and gap <= 2):
        return done_(None, "none")
    seen = set()
    offl = []
    for i in off:
        if i not in seen:
            seen.add(i)
            offl.append(i)
    offl.sort(key=lambda i: (1 if at_goal[i] else 0,) + akey(i))
    wu = [a for a in unpl if not at_goal[a] and a not in seen] if want_unpl else []
    ul = sorted(set(wu), key=akey)[:15]
    order = offl + ul
    if not order:
        return done_(None, "none")
    stuck = [a for a in order if not at_goal[a]]
    if stuck:
        occ = occ_map()
        bl = blockers_of(stuck, occ, set(order), per=2, total_=12)
        order = order + bl
    return done_({"order": order, "keep": True}, "inc")
