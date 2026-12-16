# v1-S3-lacam-r1: program ac3858ca6ded328c (most-covering on validation: 27 of 50 sets).
# Slot lacam.generator of family lacam; recipe v1. Exported by scripts/export_v1_data.py.
import random

S = {'plans': [], 'byconf': {}, 'tried': set(), 'replans': [0],
     'calls': [0], 'big': [0]}

CALLMAX = 3000
BIGMAX = 60
REPLANMAX = 80


def generate(order, step, view):
    n = view.n_agents
    tb = view.toolbox
    now = step.time
    poses = [tuple(step.pose(i)) for i in range(n)]
    key = tuple(poses)

    def find_path(table, i, start):
        S['calls'][0] += 1
        p = table.path(i, start)
        if not p and S['big'][0] < BIGMAX:
            S['big'][0] += 1
            p = table.path(i, start, cap=150000)
        return p

    def plan_from(starts, attempts):
        cur = sorted(range(n), key=lambda i: (-view.agents[i]['area'],
                                              -view.dist(i, starts[i]), i))
        best, best_score, seen = {}, None, set()
        rng = random.Random(1000003 * len(S['plans']) + 7 * n + now)
        holds = [3, 1, 6]
        for a in range(attempts):
            if S['calls'][0] > CALLMAX:
                break
            if tuple(cur) in seen:
                cur = list(cur)
                rng.shuffle(cur)
                if tuple(cur) in seen:
                    continue
            seen.add(tuple(cur))
            hold = holds[a % 3]
            paths, failed = {}, []
            for idx, i in enumerate(cur):
                table = tb.new_table()
                for j, p in paths.items():
                    table.add_path(j, p)
                for j in failed + cur[idx + 1:]:
                    table.hold(j, starts[j], hold)
                p = find_path(table, i, starts[i])
                if p:
                    paths[i] = [tuple(q) for q in p]
                else:
                    failed.append(i)
            score = (len(paths), -sum(len(p) for p in paths.values()))
            if best_score is None or score > best_score:
                best, best_score = paths, score
            if not failed:
                break
            fs = set(failed)
            cur = failed + [i for i in cur if i not in fs]
        return best

    def targets_of(paths, d):
        tg = {}
        if d < 0:
            return tg
        for i, p in paths.items():
            k = min(d, len(p) - 1)
            if p[k] == poses[i]:
                tg[i] = p[min(k + 1, len(p) - 1)]
        return tg

    targets = {}
    cur_plan, cur_d = None, 0
    entry = S['byconf'].get(key)
    if entry is not None:
        cur_plan, cur_d = entry
        targets = targets_of(cur_plan, cur_d)
    else:
        for base, paths in reversed(S['plans'][-8:]):
            d = now - base
            tg = targets_of(paths, d)
            if len(tg) > len(targets):
                targets, cur_plan, cur_d = tg, paths, d
                if len(tg) == n:
                    break

    if (len(targets) < n and key not in S['tried']
            and S['replans'][0] < REPLANMAX and S['calls'][0] < CALLMAX):
        S['tried'].add(key)
        S['replans'][0] += 1
        paths = plan_from(poses, 4 if S['plans'] else 10)
        new_t = targets_of(paths, 0)
        if len(new_t) >= len(targets):
            S['plans'].append((now, paths))
            S['byconf'][key] = (paths, 0)
            targets, cur_plan, cur_d = new_t, paths, 0

    if cur_plan is not None and len(targets) == n:
        nk = tuple(targets[i] for i in range(n))
        if nk not in S['byconf']:
            S['byconf'][nk] = (cur_plan, cur_d + 1)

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
