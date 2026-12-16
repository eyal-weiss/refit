# v1-S3-lacam-r1: program f983e2154c6d2410 (chosen on validation: 22 of 50 sets).
# Slot lacam.generator of family lacam; recipe v1. Exported by scripts/export_v1_data.py.
import random

S = {'plans': [], 'byconf': {}, 'tried': set(), 'calls': [0]}
BUDGET = 4500


def generate(order, step, view):
    n = view.n_agents
    tb = view.toolbox
    now = step.time
    poses = [tuple(step.pose(i)) for i in range(n)]
    key = tuple(poses)

    def prio_key(starts):
        return lambda i: (-view.agents[i]['area'], -view.dist(i, starts[i]), i)

    def path_call(table, i, start):
        S['calls'][0] += 1
        p = table.path(i, start)
        if p:
            return [tuple(q) for q in p]
        return None

    def score_of(paths):
        return (len(paths), -sum(len(p) for p in paths.values()))

    def plan_from(starts, attempts, rng):
        cur = sorted(range(n), key=prio_key(starts))
        best, best_score, seen = {}, None, set()
        for a in range(attempts):
            if S['calls'][0] > BUDGET:
                break
            if tuple(cur) in seen:
                for _ in range(6):
                    rng.shuffle(cur)
                    if tuple(cur) not in seen:
                        break
                if tuple(cur) in seen:
                    break
            seen.add(tuple(cur))
            hold = 3 if a % 2 == 0 else 1
            paths, failed = {}, []
            for idx, i in enumerate(cur):
                table = tb.new_table()
                for j, p in paths.items():
                    table.add_path(j, p)
                for j in failed + cur[idx + 1:]:
                    table.hold(j, starts[j], hold)
                p = path_call(table, i, starts[i])
                if p:
                    paths[i] = p
                else:
                    failed.append(i)
            sc = score_of(paths)
            if best_score is None or sc > best_score:
                best, best_score = paths, sc
            if not failed:
                break
            fs = set(failed)
            cur = failed + [i for i in cur if i not in fs]
        return best

    def repair(plan):
        base, paths = plan
        d = now - base
        if d < 0:
            return {}
        kept = {}
        for i, p in paths.items():
            k = min(d, len(p) - 1)
            if p[k] == poses[i]:
                kept[i] = p[k:]
        if not kept:
            return {}
        others = sorted([i for i in range(n) if i not in kept], key=prio_key(poses))
        new = dict(kept)
        failed = []
        for idx, i in enumerate(others):
            if S['calls'][0] > BUDGET:
                break
            table = tb.new_table()
            for j, p in new.items():
                table.add_path(j, p)
            for j in failed:
                table.hold(j, poses[j], 3)
            for j in others[idx + 1:]:
                if j not in new:
                    table.hold(j, poses[j], 2)
            p = path_call(table, i, poses[i])
            if p:
                new[i] = p
            else:
                failed.append(i)
        return new

    def targets_of(plan):
        base, paths = plan
        d = now - base
        tg = {}
        if d < 0:
            return tg
        for i, p in paths.items():
            k = min(d, len(p) - 1)
            if p[k] == poses[i]:
                tg[i] = p[min(k + 1, len(p) - 1)]
        return tg

    plan = S['byconf'].get(key) or (S['plans'][-1] if S['plans'] else None)
    targets = targets_of(plan) if plan is not None else {}

    if len(targets) < n and key not in S['tried'] and S['calls'][0] <= BUDGET:
        S['tried'].add(key)
        seed = 0
        for idx, (x, y, h) in enumerate(poses):
            seed = (seed * 1000003 + (idx + 1) * (x * 131 + y * 7 + h + 1)) % 2147483647
        rng = random.Random(seed + now)
        cand = None
        if plan is not None:
            rp = repair(plan)
            if rp:
                cand = rp
        if cand is None or len(cand) < n:
            full = plan_from(poses, 3 if S['plans'] else 12, rng)
            if cand is None or score_of(full) > score_of(cand):
                cand = full
        newplan = (now, cand)
        new_t = targets_of(newplan)
        if len(new_t) >= len(targets):
            S['plans'].append(newplan)
            S['byconf'][key] = newplan
            targets = new_t

    def push_all(agents, depth):
        return all(step.assigned(j) is not None or push(j, depth + 1)
                   for j in agents)

    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        here_dist = step.state(i)["dist"]
        ranked = list(step.rank(i, opts))
        tg = targets.get(i)
        if tg is not None:
            for k, o in enumerate(opts):
                if tuple(o["pose"]) == tg:
                    ranked = [k] + [x for x in ranked if x != k]
                    break
        for k in ranked:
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

    def follow(i):
        ok, blockers = step.check(i, targets[i])
        if not ok:
            return
        m = step.mark()
        step.assign(i, targets[i])
        if not push_all(blockers, 0):
            step.undo(m)

    for i in step.constrained():
        if not push_all(step.blockers_of(i), 0):
            return

    for i in order:
        if step.assigned(i) is None and i in targets:
            follow(i)

    for i in order:
        if step.assigned(i) is None and not push(i, 0):
            here = step.pose(i)
            ok, blockers = step.check(i, here)
            if not ok or blockers:
                return
            step.assign(i, here)
