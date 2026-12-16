// Native core for the planners that plan one agent at a time against reservations (PP, LNS, pp_pibt).
//
// A line-by-line port of `Reservations` and `space_time_astar` in advevolve/planners/common.py, which stay the
// reference implementation: same conflict rules (vertex, swap/following, sweep, parking), same search order
// (heap of (f, -g, pose, t), first-generated parent kept), so both return identical paths. Tests compare them
// (tests/test_stcore.py). The pose graph of each agent kind is exported once from core/cspace.py as flat arrays
// (cells per pose; successors per pose in Python order; sweep cells per transition).
//
// Built by scripts/build_stcore.sh; loaded by advevolve/planners/native.py.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <limits>
#include <vector>

namespace py = pybind11;

static const int32_t UNREACHABLE = 1073741823;  // core/cspace.py: np.iinfo(np.int32).max // 2

static std::vector<int32_t> vec(py::array_t<int32_t, py::array::c_style | py::array::forcecast> a) {
    auto r = a.unchecked<1>();
    std::vector<int32_t> v(r.shape(0));
    for (py::ssize_t k = 0; k < r.shape(0); ++k) v[k] = r(k);
    return v;
}

// Pose graph of one agent kind: cells per pose, successors per pose, sweep cells per transition.
struct Table {
    int32_t P;
    std::vector<int32_t> cell_off, cell_data, succ_off, succ_q, sw_off, sw_data;
    Table(int32_t P_, py::array_t<int32_t> co, py::array_t<int32_t> cd, py::array_t<int32_t> so, py::array_t<int32_t> sq,
          py::array_t<int32_t> wo, py::array_t<int32_t> wd)
        : P(P_), cell_off(vec(co)), cell_data(vec(cd)), succ_off(vec(so)), succ_q(vec(sq)), sw_off(vec(wo)), sw_data(vec(wd)) {}
    int transition(int32_t a, int32_t b) const {  // index of a -> b in succ(a), or -1
        for (int32_t k = succ_off[a]; k < succ_off[a + 1]; ++k)
            if (succ_q[k] == b) return k;
        return -1;
    }
};

struct Res {
    std::vector<std::shared_ptr<Table>> tab;  // per agent
    bool following;
    int32_t HW;                                // number of map cells (cell ids are below it)
    // Per timestep, dense over cells (-1 = none): occupant, turning agent, touching agent.
    std::vector<std::vector<int32_t>> occ, sweep, touch;
    std::vector<int32_t> sweep_n;              // entries in sweep[t] (Python tests `if sweep[t]`)
    std::vector<std::unordered_map<int32_t, std::vector<int32_t>>> moves;  // moves[t][agent] = end cells
    std::vector<int32_t> park_agent, park_from, last_use;                  // dense over cells

    Res(std::vector<std::shared_ptr<Table>> t, bool f, int32_t hw)
        : tab(std::move(t)), following(f), HW(hw), park_agent(hw, -1), park_from(hw, 0), last_use(hw, -1) {}

    int horizon() const { return (int)occ.size(); }
    void grow(int t) {
        while ((int)occ.size() <= t) {
            occ.emplace_back(HW, -1); sweep.emplace_back(HW, -1); touch.emplace_back(HW, -1);
            sweep_n.push_back(0); moves.emplace_back();
        }
    }
    void bump(int32_t c, int32_t t) { if (t > last_use[c]) last_use[c] = t; }

    int32_t occupant(int t, int32_t c) const {
        if (t < (int)occ.size() && occ[t][c] >= 0) return occ[t][c];
        if (park_agent[c] >= 0 && t >= park_from[c]) return park_agent[c];
        return -1;
    }
    int32_t toucher(int t, int32_t c) const {
        if (t < (int)touch.size() && touch[t][c] >= 0) return touch[t][c];
        if (park_agent[c] >= 0 && t >= park_from[c]) return park_agent[c];
        return -1;
    }

    void add_path(int32_t i, const std::vector<int32_t>& path) {
        const Table& T = *tab[i];
        grow((int)path.size());
        for (int t = 0; t < (int)path.size(); ++t)
            for (int32_t k = T.cell_off[path[t]]; k < T.cell_off[path[t] + 1]; ++k) {
                int32_t c = T.cell_data[k];
                occ[t][c] = i; bump(c, t);
            }
        for (int t = 0; t + 1 < (int)path.size(); ++t) {
            int32_t a = path[t], b = path[t + 1];
            int k = T.transition(a, b);
            bool moving = a != b;
            if (moving)
                moves[t][i] = std::vector<int32_t>(T.cell_data.begin() + T.cell_off[b], T.cell_data.begin() + T.cell_off[b + 1]);
            if (k >= 0 && moving)
                for (int32_t s = T.sw_off[k]; s < T.sw_off[k + 1]; ++s) {
                    int32_t c = T.sw_data[s];
                    if (sweep[t][c] < 0) ++sweep_n[t];
                    sweep[t][c] = i; bump(c, t);
                }
            for (int32_t s = T.cell_off[a]; s < T.cell_off[a + 1]; ++s) touch[t][T.cell_data[s]] = i;
            for (int32_t s = T.cell_off[b]; s < T.cell_off[b + 1]; ++s) touch[t][T.cell_data[s]] = i;
            if (k >= 0 && moving)
                for (int32_t s = T.sw_off[k]; s < T.sw_off[k + 1]; ++s) touch[t][T.sw_data[s]] = i;
        }
        int32_t tf = (int32_t)path.size() - 1, last = path.back();
        for (int32_t s = T.cell_off[last]; s < T.cell_off[last + 1]; ++s) {
            park_agent[T.cell_data[s]] = i; park_from[T.cell_data[s]] = tf;
        }
    }

    void hold(int32_t i, int32_t pid, int k) {  // pp_pibt: an unplanned agent's cells stay reserved for k steps
        const Table& T = *tab[i];
        grow(k);
        for (int32_t s = T.cell_off[pid]; s < T.cell_off[pid + 1]; ++s) {
            int32_t c = T.cell_data[s];
            for (int t = 0; t < k; ++t) { if (occ[t][c] < 0) occ[t][c] = i; bump(c, t); }
        }
    }

    // May agent i step a -> b during step t -> t+1? k is the index of a -> b among a's successors (for its sweep), or
    // -1 when it is not a legal transition (then, as in Python's profile, there is no sweep).
    bool check(int32_t i, int32_t a, int32_t b, int k, int t) const {
        const Table& T = *tab[i];
        bool moving = a != b;
        bool has_sw = k >= 0 && moving && T.sw_off[k + 1] > T.sw_off[k];
        auto A0 = T.cell_off[a], A1 = T.cell_off[a + 1], B0 = T.cell_off[b], B1 = T.cell_off[b + 1];
        if (!following) {
            for (auto s = A0; s < A1; ++s) { int32_t j = toucher(t, T.cell_data[s]); if (j >= 0 && j != i) return false; }
            for (auto s = B0; s < B1; ++s) { int32_t j = toucher(t, T.cell_data[s]); if (j >= 0 && j != i) return false; }
            if (has_sw)
                for (auto s = T.sw_off[k]; s < T.sw_off[k + 1]; ++s) { int32_t j = toucher(t, T.sw_data[s]); if (j >= 0 && j != i) return false; }
            return true;
        }
        for (auto s = B0; s < B1; ++s) { int32_t j = occupant(t + 1, T.cell_data[s]); if (j >= 0 && j != i) return false; }
        bool in_range = t < (int)occ.size();
        if (moving && in_range) {
            for (auto s = B0; s < B1; ++s) {
                int32_t j = occ[t][T.cell_data[s]];
                if (j < 0 || j == i) continue;
                auto e = moves[t].find(j);
                if (e == moves[t].end()) continue;
                for (int32_t c : e->second)
                    for (auto u = A0; u < A1; ++u)
                        if (T.cell_data[u] == c) return false;
            }
        }
        if (has_sw) {
            for (auto s = T.sw_off[k]; s < T.sw_off[k + 1]; ++s) {
                int32_t c = T.sw_data[s];
                int32_t j = occupant(t, c); if (j >= 0 && j != i) return false;
                j = occupant(t + 1, c); if (j >= 0 && j != i) return false;
                if (in_range) { j = sweep[t][c]; if (j >= 0 && j != i) return false; }
            }
        }
        if (in_range && sweep_n[t] > 0) {
            for (auto s = A0; s < A1; ++s) { int32_t j = sweep[t][T.cell_data[s]]; if (j >= 0 && j != i) return false; }
            for (auto s = B0; s < B1; ++s) { int32_t j = sweep[t][T.cell_data[s]]; if (j >= 0 && j != i) return false; }
        }
        return true;
    }
    bool step_ok(int32_t i, int32_t a, int32_t b, int t) const { return check(i, a, b, tab[i]->transition(a, b), t); }

    bool can_park(int32_t i, int32_t p, int t) const {
        const Table& T = *tab[i];
        for (auto s = T.cell_off[p]; s < T.cell_off[p + 1]; ++s) {
            int32_t c = T.cell_data[s];
            if (park_agent[c] >= 0 && park_agent[c] != i) return false;
            if (last_use[c] >= t) return false;
        }
        return true;
    }
};

// Space-time A* for agent i from pose s (common.py: space_time_astar). Returns the path or None.
static py::object astar(Res& res, int32_t i, int32_t s, py::array_t<int32_t, py::array::c_style | py::array::forcecast> dist_a,
                        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> goal_a, int64_t max_expansions,
                        int64_t extra_horizon, double seconds) {
    auto dist = dist_a.unchecked<1>();
    auto goal = goal_a.unchecked<1>();
    const Table& T = *res.tab[i];
    if (dist(s) >= UNREACHABLE) return py::none();
    if (extra_horizon < 0) extra_horizon = 4 * ((int64_t)dist(s) + 10);
    int64_t t_max = res.horizon() + extra_horizon;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    typedef std::array<int64_t, 4> Node;  // (f, -g, pose, t)
    std::priority_queue<Node, std::vector<Node>, std::greater<Node>> open;
    open.push({(int64_t)dist(s), 0, s, 0});
    auto key = [](int64_t p, int64_t t) { return ((uint64_t)p << 32) | (uint64_t)t; };
    std::unordered_map<uint64_t, uint64_t> parent;
    std::unordered_set<uint64_t> closed;
    parent.reserve(1 << 16);
    closed.reserve(1 << 16);
    int64_t expansions = 0;
    while (!open.empty()) {
        Node n = open.top(); open.pop();
        int64_t p = n[2], t = n[3];
        uint64_t kp = key(p, t);
        if (closed.count(kp)) continue;
        closed.insert(kp);
        ++expansions;
        if (expansions > max_expansions || ((expansions & 1023) == 0 && std::chrono::steady_clock::now() > deadline))
            return py::none();
        if (goal(p) && res.can_park(i, (int32_t)p, (int)t)) {
            std::vector<int32_t> path{(int32_t)p};
            uint64_t k = kp;
            for (auto it = parent.find(k); it != parent.end(); it = parent.find(k)) {
                k = it->second;
                path.push_back((int32_t)(k >> 32));
            }
            std::reverse(path.begin(), path.end());
            return py::cast(path);
        }
        if (t >= t_max) continue;
        for (int32_t k = T.succ_off[p]; k < T.succ_off[p + 1]; ++k) {
            int32_t q = T.succ_q[k];
            uint64_t kq = key(q, t + 1);
            if (closed.count(kq)) continue;
            int32_t dq = dist(q);
            if (dq >= UNREACHABLE || !res.check(i, (int32_t)p, q, k, (int)t)) continue;
            parent.emplace(kq, kp);
            open.push({t + 1 + (int64_t)dq, -(t + 1), q, t + 1});
        }
    }
    return py::none();
}

// ---------------------------------------------------------------------------------------------------------------
// Soft reservations and the soft space-time A* of the LNS2 baseline: a line-by-line port of `SoftReservations` and
// `soft_astar` in advevolve/planners/lns2.py (the reference; tests/test_lns2.py checks that both agree). Several agents
// may share a cell and time; queries return the agents a step or a parking collides with, under Res::check's rules.
// ---------------------------------------------------------------------------------------------------------------
static void add_once(std::vector<int32_t>& v, int32_t i) {
    if (std::find(v.begin(), v.end(), i) == v.end()) v.push_back(i);
}
static void remove_all(std::vector<int32_t>& v, int32_t i) { v.erase(std::remove(v.begin(), v.end(), i), v.end()); }
static void set_max(std::vector<std::pair<int32_t, int32_t>>& v, int32_t i, int32_t t) {
    for (auto& e : v)
        if (e.first == i) { if (t > e.second) e.second = t; return; }
    v.emplace_back(i, t);
}
static void erase_agent(std::vector<std::pair<int32_t, int32_t>>& v, int32_t i) {
    v.erase(std::remove_if(v.begin(), v.end(), [i](const std::pair<int32_t, int32_t>& e) { return e.first == i; }), v.end());
}

struct SoftRes {
    std::vector<std::shared_ptr<Table>> tab;
    bool following;
    int32_t HW;
    std::vector<std::vector<std::vector<int32_t>>> occ, sweep, touch;   // [t][cell] -> agents
    std::vector<int32_t> sweep_n;                                         // non-empty sweep cells at t
    std::vector<std::unordered_map<int32_t, std::vector<int32_t>>> moves; // [t][agent] = end cells
    std::vector<std::vector<std::pair<int32_t, int32_t>>> parked, last_use;  // [cell] -> (agent, from / last time)
    std::unordered_map<int32_t, std::vector<int32_t>> paths;

    SoftRes(std::vector<std::shared_ptr<Table>> t, bool f, int32_t hw)
        : tab(std::move(t)), following(f), HW(hw), parked(hw), last_use(hw) {}

    void grow(int t) {
        while ((int)occ.size() <= t) {
            occ.emplace_back(HW); sweep.emplace_back(HW); touch.emplace_back(HW);
            sweep_n.push_back(0); moves.emplace_back();
        }
    }
    int static_from() const {
        int m = 0;
        for (auto& kv : paths) m = std::max(m, (int)kv.second.size() - 1);
        return m;
    }
    int sweep_index(const Table& T, int32_t a, int32_t b) const {   // transition index with sweep cells, or -1
        if (a == b) return -1;
        int k = T.transition(a, b);
        return (k >= 0 && T.sw_off[k + 1] > T.sw_off[k]) ? k : -1;
    }

    void add_path(int32_t i, const std::vector<int32_t>& path) {
        const Table& T = *tab[i];
        grow((int)path.size());
        for (int t = 0; t < (int)path.size(); ++t)
            for (int32_t s = T.cell_off[path[t]]; s < T.cell_off[path[t] + 1]; ++s) {
                int32_t c = T.cell_data[s];
                add_once(occ[t][c], i); set_max(last_use[c], i, t);
            }
        for (int t = 0; t + 1 < (int)path.size(); ++t) {
            int32_t a = path[t], b = path[t + 1];
            int k = sweep_index(T, a, b);
            if (k >= 0)
                for (int32_t s = T.sw_off[k]; s < T.sw_off[k + 1]; ++s) {
                    int32_t c = T.sw_data[s];
                    if (sweep[t][c].empty()) ++sweep_n[t];
                    add_once(sweep[t][c], i); set_max(last_use[c], i, t);
                    add_once(touch[t][c], i);
                }
            for (int32_t s = T.cell_off[a]; s < T.cell_off[a + 1]; ++s) add_once(touch[t][T.cell_data[s]], i);
            for (int32_t s = T.cell_off[b]; s < T.cell_off[b + 1]; ++s) add_once(touch[t][T.cell_data[s]], i);
            if (a != b)
                moves[t][i] = std::vector<int32_t>(T.cell_data.begin() + T.cell_off[b], T.cell_data.begin() + T.cell_off[b + 1]);
        }
        int32_t tf = (int32_t)path.size() - 1, last = path.back();
        for (int32_t s = T.cell_off[last]; s < T.cell_off[last + 1]; ++s) {
            auto& v = parked[T.cell_data[s]];
            erase_agent(v, i);
            v.emplace_back(i, tf);
        }
        paths[i] = path;
    }

    void remove_path(int32_t i) {
        auto it = paths.find(i);
        if (it == paths.end()) return;
        std::vector<int32_t> path = it->second;
        paths.erase(it);
        const Table& T = *tab[i];
        for (int t = 0; t < (int)path.size(); ++t)
            for (int32_t s = T.cell_off[path[t]]; s < T.cell_off[path[t] + 1]; ++s) {
                int32_t c = T.cell_data[s];
                remove_all(occ[t][c], i); erase_agent(last_use[c], i);
            }
        for (int t = 0; t + 1 < (int)path.size(); ++t) {
            int32_t a = path[t], b = path[t + 1];
            int k = sweep_index(T, a, b);
            if (k >= 0)
                for (int32_t s = T.sw_off[k]; s < T.sw_off[k + 1]; ++s) {
                    int32_t c = T.sw_data[s];
                    if (!sweep[t][c].empty()) {
                        remove_all(sweep[t][c], i);
                        if (sweep[t][c].empty()) --sweep_n[t];
                    }
                    erase_agent(last_use[c], i);
                    remove_all(touch[t][c], i);
                }
            for (int32_t s = T.cell_off[a]; s < T.cell_off[a + 1]; ++s) remove_all(touch[t][T.cell_data[s]], i);
            for (int32_t s = T.cell_off[b]; s < T.cell_off[b + 1]; ++s) remove_all(touch[t][T.cell_data[s]], i);
            moves[t].erase(i);
        }
        int32_t last = path.back();
        for (int32_t s = T.cell_off[last]; s < T.cell_off[last + 1]; ++s) erase_agent(parked[T.cell_data[s]], i);
    }

    void occupants(int t, int32_t c, std::vector<int32_t>& out) const {
        if (t < (int)occ.size()) out.insert(out.end(), occ[t][c].begin(), occ[t][c].end());
        for (auto& e : parked[c]) if (t >= e.second) out.push_back(e.first);
    }
    void touchers(int t, int32_t c, std::vector<int32_t>& out) const {
        if (t < (int)touch.size()) out.insert(out.end(), touch[t][c].begin(), touch[t][c].end());
        for (auto& e : parked[c]) if (t >= e.second) out.push_back(e.first);
    }
    static void finish(std::vector<int32_t>& v, int32_t i) {
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        v.erase(std::remove(v.begin(), v.end(), i), v.end());
    }

    // The agents that agent i's step a -> b during t -> t+1 collides with (Res::check's rules); sorted, unique.
    std::vector<int32_t> step_conflicts(int32_t i, int32_t a, int32_t b, int t) const {
        const Table& T = *tab[i];
        std::vector<int32_t> out;
        bool moving = a != b;
        int k = sweep_index(T, a, b);
        auto A0 = T.cell_off[a], A1 = T.cell_off[a + 1], B0 = T.cell_off[b], B1 = T.cell_off[b + 1];
        if (!following) {
            for (auto s = A0; s < A1; ++s) touchers(t, T.cell_data[s], out);
            for (auto s = B0; s < B1; ++s) touchers(t, T.cell_data[s], out);
            if (k >= 0) for (auto s = T.sw_off[k]; s < T.sw_off[k + 1]; ++s) touchers(t, T.sw_data[s], out);
            finish(out, i);
            return out;
        }
        for (auto s = B0; s < B1; ++s) occupants(t + 1, T.cell_data[s], out);
        bool in_range = t < (int)occ.size();
        if (moving && in_range) {
            for (auto s = B0; s < B1; ++s)
                for (int32_t j : occ[t][T.cell_data[s]]) {
                    auto e = moves[t].find(j);
                    if (e == moves[t].end()) continue;
                    bool hit = false;
                    for (int32_t c : e->second)
                        for (auto u = A0; u < A1 && !hit; ++u) hit = T.cell_data[u] == c;
                    if (hit) out.push_back(j);
                }
        }
        if (k >= 0) {
            for (auto s = T.sw_off[k]; s < T.sw_off[k + 1]; ++s) {
                int32_t c = T.sw_data[s];
                occupants(t, c, out);
                occupants(t + 1, c, out);
                if (in_range) out.insert(out.end(), sweep[t][c].begin(), sweep[t][c].end());
            }
        }
        if (in_range && sweep_n[t] > 0) {
            for (auto s = A0; s < A1; ++s) { auto& v = sweep[t][T.cell_data[s]]; out.insert(out.end(), v.begin(), v.end()); }
            for (auto s = B0; s < B1; ++s) { auto& v = sweep[t][T.cell_data[s]]; out.insert(out.end(), v.begin(), v.end()); }
        }
        finish(out, i);
        return out;
    }

    std::vector<int32_t> park_conflicts(int32_t i, int32_t p, int t) const {
        const Table& T = *tab[i];
        std::vector<int32_t> out;
        for (auto s = T.cell_off[p]; s < T.cell_off[p + 1]; ++s) {
            int32_t c = T.cell_data[s];
            for (auto& e : parked[c]) out.push_back(e.first);
            for (auto& e : last_use[c]) if (e.second >= t) out.push_back(e.first);
        }
        finish(out, i);
        return out;
    }

    std::vector<int32_t> path_conflicts(int32_t i, const std::vector<int32_t>& path) const {
        std::vector<int32_t> out;
        for (int t = 0; t + 1 < (int)path.size(); ++t) {
            auto v = step_conflicts(i, path[t], path[t + 1], t);
            out.insert(out.end(), v.begin(), v.end());
        }
        auto v = park_conflicts(i, path.back(), (int)path.size() - 1);
        out.insert(out.end(), v.begin(), v.end());
        finish(out, i);
        return out;
    }

    std::vector<int32_t> occupants_at(int t, int32_t c) const {   // sorted, unique
        std::vector<int32_t> out;
        occupants(t, c, out);
        finish(out, -1);
        return out;
    }
    std::vector<int32_t> parked_on(int32_t c) const {
        std::vector<int32_t> out;
        for (auto& e : parked[c]) out.push_back(e.first);
        finish(out, -1);
        return out;
    }
    std::vector<std::pair<int32_t, int32_t>> occ_history(const std::vector<int32_t>& cells) const {  // (t, agent)
        std::vector<std::pair<int32_t, int32_t>> out;
        for (int t = 0; t < (int)occ.size(); ++t)
            for (int32_t c : cells)
                for (int32_t j : occ[t][c]) out.emplace_back(t, j);
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }
};

// Soft space-time A* (lns2.py: soft_astar): minimises (collisions, length); same order and tie-breaks as Python.
static py::tuple soft_astar(SoftRes& res, int32_t i, int32_t s,
                            py::array_t<int32_t, py::array::c_style | py::array::forcecast> dist_a,
                            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> goal_a, int64_t max_expansions,
                            int64_t extra_horizon, double seconds) {
    auto dist = dist_a.unchecked<1>();
    auto goal = goal_a.unchecked<1>();
    const Table& T = *res.tab[i];
    if (dist(s) >= UNREACHABLE) return py::make_tuple(py::none(), 0);
    int64_t TS = res.static_from();
    // no horizon by default (lns2.py: soft_astar); the state space is finite since times > TS are one state
    int64_t t_max = extra_horizon < 0 ? std::numeric_limits<int64_t>::max() : TS + extra_horizon;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    // (collisions, f, h, tie, pose, t, final, parent pose, parent t); parent -1 = none
    typedef std::array<int64_t, 9> Node;
    auto cmp = [](const Node& x, const Node& y) {
        for (int k = 0; k < 4; ++k) if (x[k] != y[k]) return x[k] > y[k];
        return false;
    };
    std::priority_queue<Node, std::vector<Node>, decltype(cmp)> open(cmp);
    int64_t tie = 0, h0 = dist(s);
    open.push({0, h0, h0, tie, s, 0, 0, -1, -1});
    auto key = [](int64_t p, int64_t t) { return ((uint64_t)p << 32) | (uint64_t)t; };
    std::unordered_map<uint64_t, uint64_t> parent;
    std::unordered_set<uint64_t> closed;
    parent.reserve(1 << 16);
    closed.reserve(1 << 16);
    int64_t expansions = 0;
    while (!open.empty()) {
        Node n = open.top(); open.pop();
        int64_t coll = n[0], p = n[4], t = n[5];
        if (n[6]) {
            std::vector<int32_t> path{(int32_t)p};
            uint64_t k = key(p, t);
            for (auto it = parent.find(k); it != parent.end(); it = parent.find(k)) {
                k = it->second;
                path.push_back((int32_t)(k >> 32));
            }
            std::reverse(path.begin(), path.end());
            return py::make_tuple(py::cast(path), expansions);
        }
        uint64_t kc = key(p, std::min(t, TS + 1));
        if (closed.count(kc)) continue;
        closed.insert(kc);
        if (n[7] >= 0) parent[key(p, t)] = key(n[7], n[8]);
        ++expansions;
        if (expansions > max_expansions || ((expansions & 1023) == 0 && std::chrono::steady_clock::now() > deadline))
            return py::make_tuple(py::none(), expansions);
        if (goal(p)) {
            int64_t k = (int64_t)res.park_conflicts(i, (int32_t)p, (int)t).size();
            ++tie;
            open.push({coll + k, t, 0, tie, p, t, 1, -1, -1});
        }
        if (t >= t_max) continue;
        for (int32_t k = T.succ_off[p]; k < T.succ_off[p + 1]; ++k) {
            int32_t q = T.succ_q[k];
            int32_t dq = dist(q);
            if (dq >= UNREACHABLE || closed.count(key(q, std::min(t + 1, TS + 1)))) continue;
            int64_t c = coll + (int64_t)res.step_conflicts(i, (int32_t)p, q, (int)t).size();
            ++tie;
            open.push({c, t + 1 + (int64_t)dq, (int64_t)dq, tie, q, t + 1, 0, p, t});
        }
    }
    return py::make_tuple(py::none(), expansions);
}

PYBIND11_MODULE(_stcore, m) {
    m.doc() = "Native reservation table and space-time A* (see advevolve/planners/common.py for the reference)";
    py::class_<Table, std::shared_ptr<Table>>(m, "Table")
        .def(py::init<int32_t, py::array_t<int32_t>, py::array_t<int32_t>, py::array_t<int32_t>, py::array_t<int32_t>,
                      py::array_t<int32_t>, py::array_t<int32_t>>());
    py::class_<Res>(m, "Reservations")
        .def(py::init<std::vector<std::shared_ptr<Table>>, bool, int32_t>())
        .def_property_readonly("horizon", &Res::horizon)
        .def("add_path", &Res::add_path)
        .def("hold", &Res::hold)
        .def("step_ok", &Res::step_ok)
        .def("can_park", &Res::can_park)
        .def("occupant", [](const Res& r, int t, int32_t c) -> py::object {
            int32_t j = r.occupant(t, c);
            return j < 0 ? py::none() : py::cast(j);
        });
    m.def("astar", &astar);
    py::class_<SoftRes>(m, "SoftReservations")
        .def(py::init<std::vector<std::shared_ptr<Table>>, bool, int32_t>())
        .def("add_path", &SoftRes::add_path)
        .def("remove_path", &SoftRes::remove_path)
        .def("static_from", &SoftRes::static_from)
        .def("step_conflicts", &SoftRes::step_conflicts)
        .def("park_conflicts", &SoftRes::park_conflicts)
        .def("path_conflicts", &SoftRes::path_conflicts)
        .def("occupants", &SoftRes::occupants_at)
        .def("parked_on", &SoftRes::parked_on)
        .def("occ_history", &SoftRes::occ_history);
    m.def("soft_astar", &soft_astar);
}
