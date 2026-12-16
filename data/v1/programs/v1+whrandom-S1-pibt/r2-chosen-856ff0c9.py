# v1+whrandom-S1-pibt-r2: program 856ff0c9dfe3c5f5 (chosen on validation: 50 of 50 sets).
# Slot pibt.generator of family pibt; recipe v1. Exported by scripts/export_v1_data.py.
import random

STATE = {}


def generate(order, step, view):
    tb = view.toolbox
    n = step.n_agents
    t_now = step.time
    st = STATE
    if "prio" not in st:
        st["prio"] = sorted(
            range(n),
            key=lambda i: (-view.agents[i]["area"], -view.agents[i]["start_dist"], i),
        )
        st["plans"] = {}
        st["T0"] = None
        st["last_try"] = -1000
        st["first"] = True
        st["ucool"] = 8
        st["nfail"] = 0
        st["fails"] = [0] * n
        st["best_goal"] = -1
        st["last_improve"] = t_now
        st["last_perturb"] = -1000

    poses = [tuple(step.pose(i)) for i in range(n)]
    states = [step.state(i) for i in range(n)]
    at_goal = [states[i]["dist"] <= 0 for i in range(n)]
    ngoal = sum(1 for v in at_goal if v)

    if ngoal > st["best_goal"]:
        st["best_goal"] = ngoal
        st["last_improve"] = t_now
    if t_now < st["last_improve"]:
        st["last_improve"] = t_now

    force = False
    if (t_now - st["last_improve"] > 40 and t_now - st["last_perturb"] > 40
            and ngoal < n):
        rng = random.Random(t_now * 7919 + ngoal * 31 + n)
        unf = [i for i in range(n) if not at_goal[i]]
        rng.shuffle(unf)
        us = set(unf)
        st["prio"] = unf + [x for x in st["prio"] if x not in us]
        st["last_perturb"] = t_now
        st["last_improve"] = t_now
        st["best_goal"] = ngoal
        st["ucool"] = 8
        force = True

    def expected(i, k):
        p = st["plans"][i]
        if k < 0:
            return None
        return p[min(k, len(p) - 1)]

    def compute_sync():
        T0 = st["T0"]
        ins = set()
        if T0 is None or t_now < T0:
            return ins, -1
        kk = t_now - T0
        for i in st["plans"]:
            if expected(i, kk) == poses[i]:
                ins.add(i)
        return ins, kk

    insync, kk = compute_sync()
    need = force or st["T0"] is None or t_now < st["T0"]
    since = t_now - st["last_try"]
    if not need:
        dev = False
        unpl = False
        for i in range(n):
            if i in insync or at_goal[i]:
                continue
            if i in st["plans"]:
                dev = True
            else:
                unpl = True
        if dev and since >= 3:
            need = True
        elif unpl and since >= st["ucool"]:
            need = True

    if need:
        st["last_try"] = t_now
        cap = 20000 if st["first"] else 8000
        rounds = 3 if st["first"] else 2
        st["first"] = False
        fails = st["fails"]

        def plan_round(prio):
            table = tb.new_table()
            plans = {}
            failed = []
            cost = 0
            for i in prio:
                path = table.path(i, poses[i], cap=cap)
                if path is None or len(path) == 0:
                    failed.append(i)
                    continue
                path = [tuple(p) for p in path]
                table.add_path(i, path)
                plans[i] = path
                cost += len(path)
            return plans, failed, cost

        try:
            prio = list(st["prio"])
            best = None
            next_prio = prio
            for r in range(rounds):
                plans, failed, cost = plan_round(prio)
                key = (len(failed), cost)
                if best is None or key < best[0]:
                    best = (key, plans, prio)
                if not failed:
                    next_prio = prio
                    break
                for f in failed:
                    fails[f] += 1
                fs = set(failed)
                prio = failed + [x for x in prio if x not in fs]
                pos = {x: k for k, x in enumerate(prio)}
                prio = sorted(prio, key=lambda x: (-fails[x], pos[x]))
                next_prio = prio
            st["plans"] = best[1]
            if best[0][0] == 0:
                st["prio"] = best[2]
            else:
                st["prio"] = next_prio
            st["T0"] = t_now
            nf = best[0][0]
            if nf == 0:
                st["ucool"] = 8
            elif nf >= st["nfail"]:
                st["ucool"] = min(st["ucool"] * 2, 32)
            else:
                st["ucool"] = max(8, st["ucool"] // 2)
            st["nfail"] = nf
        except ValueError:
            st["plans"] = {}
            st["T0"] = t_now
        insync, kk = compute_sync()

    plans = st["plans"]
    nxt = {}
    moving = []
    parked = []
    if kk >= 0:
        for i in st["prio"]:
            if i not in plans:
                continue
            e = expected(i, kk + 1)
            if i not in insync:
                # off-plan agent: still bias toward the planned pose if adjacent
                if not at_goal[i]:
                    nxt[i] = e
                continue
            nxt[i] = e
            p = plans[i]
            if kk + 1 >= len(p) - 1 and e == poses[i]:
                parked.append(i)
            else:
                moving.append(i)

    def ranked(i):
        opts = step.options(i)
        idx = list(step.rank(i, opts))
        e = nxt.get(i)
        if e is not None:
            for pos, k in enumerate(idx):
                if tuple(opts[k]["pose"]) == e:
                    idx.pop(pos)
                    idx.insert(0, k)
                    break
        return opts, idx

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts, idx = ranked(i)
        here_dist = states[i]["dist"]
        for k in idx:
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

    seq = list(moving)
    seen = set(seq)
    pset = set(parked)
    for i in order:
        if i not in seen and i not in pset:
            seq.append(i)
            seen.add(i)
    for i in parked:
        if i not in seen:
            seq.append(i)
            seen.add(i)

    for i in seq:
        if step.assigned(i) is None and not push(i, 0):
            here = step.pose(i)
            ok, blockers = step.check(i, here)
            if ok and not blockers:
                step.assign(i, here)
