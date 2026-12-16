# v1+whrandom-S1-pibt-r1: program 635bb96b3e711887 (chosen on validation: 48 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

S = {}


def generate(order, step, view):
    tb = view.toolbox
    n = step.n_agents
    T = step.time
    W = 40
    RETRY = 3

    def tp(p):
        return (p[0], p[1], p[2])

    def here(i):
        return tp(step.pose(i))

    def safe(f, *a):
        try:
            f(*a)
        except ValueError:
            pass

    sig = (n, tuple(tuple(view.agents[i]["start"]) for i in range(min(n, 8))))
    if T == 0 or S.get("sig") != sig or S.get("last_T", -1) >= T:
        S.clear()
        S.update(sig=sig, plans={}, fail=[0] * n, last_try=[-1000] * n,
                 last_full=-1000, nfull=0, rejects=0, init=False,
                 prio=sorted(range(n), key=lambda i: -view.agents[i]["start_dist"]))
    S["last_T"] = T
    plans, fail, last_try = S["plans"], S["fail"], S["last_try"]

    def plan_index(i):
        """Index into agent i's plan for now, or None if it is off its plan."""
        T0, p = plans[i]
        idx = min(T - T0, len(p) - 1)
        if T - T0 < 0 or here(i) != p[idx]:
            return None
        return idx

    # ---------- planning helpers ----------
    def full_replan(prio, cap, big=None):
        table = tb.new_table()
        newplans, failed, cost = {}, [], 0
        for i in prio:
            pose = here(i)
            p = table.path(i, pose, 20000 if big and i in big else cap)
            if p:
                p = [tp(q) for q in p]
                safe(table.add_path, i, p)
                newplans[i] = (T, p)
                cost += len(p)
            else:
                failed.append(i)
                cost += 1000
                safe(table.hold, i, pose, W)
        return newplans, failed, cost

    def multi_replan(orders, cap, attempts, big=None):
        best = None
        queue = [list(o) for o in orders]
        tried = set()
        k = 0
        while k < attempts and queue:
            prio = queue.pop(0)
            if tuple(prio) in tried:
                continue
            tried.add(tuple(prio))
            k += 1
            newplans, failed, cost = full_replan(prio, cap, big)
            if best is None or (len(failed), cost) < best[0]:
                best = ((len(failed), cost), newplans, failed, list(prio))
            if not failed:
                break
            fs = set(failed)
            queue.insert(0, failed + [i for i in prio if i not in fs])
        return best[1], best[2], best[3]

    def adopt(newplans, failed, prio):
        plans.clear()
        plans.update(newplans)
        S["prio"] = list(prio)
        for i in range(n):
            if i in newplans:
                fail[i] = 0
            last_try[i] = T
        for i in failed:
            fail[i] += 1

    # ---------- planning ----------
    if not S["init"]:
        S["init"] = True
        adopt(*multi_replan([S["prio"]], 20000, 3))
        S["last_full"] = T
    else:
        ontrack = {}
        for i in list(plans):
            idx = plan_index(i)
            if idx is None:
                del plans[i]
                last_try[i] = -1000
            else:
                ontrack[i] = plans[i][1][idx:]
        prio = S["prio"]
        stuck = [i for i in prio if i not in ontrack and fail[i] >= 3]
        did_full = False
        gap = 10 if S["nfull"] < 20 else 20
        if stuck and T - S["last_full"] >= gap and S["nfull"] < 120:
            S["nfull"] += 1
            S["last_full"] = T
            rng = random.Random(T * 7919 + S["nfull"] * 104729 + n)
            ss = set(stuck)
            stuck.sort(key=lambda i: -fail[i])
            rest = [i for i in prio if i not in ss]
            orders = [stuck + rest]
            esc = S["rejects"]
            if esc >= 1:
                r2 = list(rest)
                rng.shuffle(r2)
                orders.append(stuck + r2)
            if esc >= 2:
                s2 = list(stuck)
                rng.shuffle(s2)
                orders.append(s2 + sorted(rest, key=lambda i: -step.state(i)["dist"]))
            big = set(stuck[:3]) if esc >= 1 else None
            newplans, failed, nprio = multi_replan(orders, 8000, 2 + min(esc, 3), big)
            offtrack = n - len(ontrack)
            if len(failed) <= offtrack:
                adopt(newplans, failed, nprio)
                did_full = True
                S["rejects"] = 0 if len(failed) < offtrack else S["rejects"] + 1
            else:
                S["rejects"] += 1
        if not did_full:
            prio = S["prio"]
            need = [i for i in prio if i not in ontrack and T - last_try[i] >= RETRY]
            if need:
                need.sort(key=lambda i: (-fail[i], prio.index(i)))
                needset = set(need)
                table = tb.new_table()
                for i in prio:
                    if i in ontrack:
                        safe(table.add_path, i, ontrack[i])
                for i in prio:
                    if i not in ontrack and i not in needset:
                        safe(table.hold, i, here(i), W)
                for i in need:
                    pose = here(i)
                    p = table.path(i, pose, 10000)
                    last_try[i] = T
                    if p:
                        p = [tp(q) for q in p]
                        safe(table.add_path, i, p)
                        plans[i] = (T, p)
                        fail[i] = 0
                    else:
                        fail[i] += 1
                        safe(table.hold, i, pose, W)

    # ---------- execution ----------
    live = {}
    for i in plans:
        idx = plan_index(i)
        if idx is not None:
            p = plans[i][1]
            live[i] = p[min(idx + 1, len(p) - 1)]

    def handle_blockers(agents, depth):
        for j in agents:
            if step.assigned(j) is not None:
                continue
            if j in live and exec_plan(j, depth + 1):
                continue
            if not push(j, depth + 1):
                return False
        return True

    def try_assign(i, pose, blockers, depth):
        m = step.mark()
        step.assign(i, pose)
        if handle_blockers(blockers, depth):
            return True
        step.undo(m)
        return False

    def exec_plan(i, depth):
        if depth > 0 and step.exhausted():
            return False
        desired = live[i]
        if depth > 0 and desired == here(i):
            return False
        ok, bl = step.check(i, desired)
        return ok and try_assign(i, desired, bl, depth)

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        here_dist = step.state(i)["dist"]
        for k in step.rank(i, opts):
            o = opts[k]
            if depth > 0 and o["wait"]:
                continue
            ok, blockers = step.check(i, o["pose"])
            if ok:
                if try_assign(i, o["pose"], blockers, depth):
                    return True
            elif depth == 0 and o["dist"] < here_dist and step.sweepers(i, o["pose"]):
                m = step.mark()
                out = step.clear(i, o["pose"])
                if out is not None and handle_blockers(out, 0):
                    return True
                step.undo(m)
        return False

    def wait_here(i):
        ok, bl = step.check(i, here(i))
        if ok and not bl:
            step.assign(i, here(i))
            return True
        return False

    for i in step.constrained():
        if not handle_blockers(step.blockers_of(i), 0):
            return

    for i in S["prio"]:
        if i in live and step.assigned(i) is None:
            if not exec_plan(i, 0) and not push(i, 0):
                wait_here(i)

    for i in order:
        if step.assigned(i) is None and not wait_here(i):
            if not push(i, 0):
                wait_here(i)
