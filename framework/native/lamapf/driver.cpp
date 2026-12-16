// AdvEvolve driver for LA-MAPF (Zhuo Yao, github.com/JoeYao-bit/LayeredMAPF, MIT).
//
// Solves one instance with LA-LaCAM, LA-CBS or LA-CBSH2-RTC, alone or inside one of the author's instance
// decompositions: bp-* = bipartition (Layered LA-MAPF), bl-* = Break Loops, solved level by level with
// layeredLargeAgentMAPF, as in the upstream tests (test/large_agent_test/common_interfaces.h). Agents are "table agents": their
// footprints, legal steps and the cells each step touches (start, end and rotation sweep) come
// from AdvEvolve (planners/lamapf.py), so the solver plans in AdvEvolve's exact semantics
// instead of its own block-agent model. Orientation is an abstract index here (AdvEvolve's
// heading), because every geometric fact goes through the tables.
//
// Usage: lamapf_driver <instance file>; the format is written by planners/lamapf.py.
// Output on stdout: "precompute_s", "solvable", "status", "time_s", then one "path" line per agent.
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "algorithm/precomputation_for_mapf.h"
#include "algorithm/LA-MAPF/CBS/layered_large_agent_CBS.h"
#include "algorithm/LA-MAPF/CBSH2-RTC/layered_large_agent_CBS.h"
#include "algorithm/LA-MAPF/LaCAM/layered_large_agent_LaCAM.h"
#include "algorithm/LA-MAPF/block_shaped_agent.h"
#include "algorithm/LA-MAPF/laryered_large_agent_mapf.h"
#include "algorithm/precomputation_for_decomposition.h"
#include "algorithm/break_loop_decomposition/break_loop_decomposition.h"
#include "algorithm/break_loop_decomposition/biparition_decomposition.h"

using namespace freeNav;
using namespace freeNav::LayeredMAPF;
using namespace freeNav::LayeredMAPF::LA_MAPF;

namespace {

Pointi<2> pt(int x, int y) {
    Pointi<2> p;
    p[0] = x;
    p[1] = y;
    return p;
}

struct Table {
    Pointis<2> fp[4];                                          // footprint offsets per heading
    std::map<std::tuple<int, int, int, int>, Pointis<2>> step; // (h, dx, dy, h') -> touched offsets
    float radius = 0;                                          // max distance pivot -> touched cell
    bool native = false;  // upstream BlockAgent_2D instead (for cross-checking this driver)
    float mn[2] = {0, 0}, mx[2] = {0, 0};
};

struct TableAgent : public Agent<2> {
    std::shared_ptr<const Table> t_;

    TableAgent(std::shared_ptr<const Table> t, int id, DimensionLength *dim)
            : Agent<2>(t->radius + 1e-3f, 0.f, id, dim, "Table"), t_(std::move(t)) {}

    std::shared_ptr<Agent<2>> copy() const override { return std::make_shared<TableAgent>(*this); }

    static bool blocked(const Pointis<2> &offs, const Pointi<2> &at, const IS_OCCUPIED_FUNC<2> &isoc) {
        for (const auto &o : offs) {
            if (isoc(at + o)) { return true; }
        }
        return false;
    }

    const Pointis<2> *touched(const Pose<int, 2> &a, const Pose<int, 2> &b) const {
        auto it = t_->step.find({a.orient_, b.pt_[0] - a.pt_[0], b.pt_[1] - a.pt_[1], b.orient_});
        return it == t_->step.end() ? nullptr : &it->second;
    }

    bool isCollide(const Pose<int, 2> &p, DimensionLength *, const IS_OCCUPIED_FUNC<2> &isoc,
                   const DistanceMapUpdater<2> &) const override {
        return blocked(t_->fp[p.orient_], p.pt_, isoc);
    }

    // Also how the precomputation learns which steps exist: an illegal step "collides".
    bool isCollide(const Pose<int, 2> &a, const Pose<int, 2> &b, DimensionLength *, const IS_OCCUPIED_FUNC<2> &isoc,
                   const DistanceMapUpdater<2> &) const override {
        const Pointis<2> *s = touched(a, b);
        return s == nullptr || blocked(*s, a.pt_, isoc);
    }

    bool isCollide(const Pointi<2> &p, DimensionLength *, const IS_OCCUPIED_FUNC<2> &isoc,
                   const DistanceMapUpdater<2> &) const override {
        return isoc(p);
    }

    bool isCollide(const Pointi<2> &a, const Pointi<2> &b, DimensionLength *, const IS_OCCUPIED_FUNC<2> &isoc,
                   const DistanceMapUpdater<2> &) const override {
        return isoc(a) || isoc(b);
    }

    Pointis<2> getTransferOccupiedGrid(const Pose<int, 2> &a, const Pose<int, 2> &b) const override {
        Pointis<2> out;
        const Pointis<2> *s = (a.pt_ == b.pt_ && a.orient_ == b.orient_) ? &t_->fp[a.orient_] : touched(a, b);
        if (s == nullptr) {  // not a legal step (never planned): both footprints
            for (const auto &o : t_->fp[a.orient_]) { out.push_back(a.pt_ + o); }
            for (const auto &o : t_->fp[b.orient_]) { out.push_back(b.pt_ + o); }
            return out;
        }
        for (const auto &o : *s) { out.push_back(a.pt_ + o); }
        return out;
    }

    std::pair<Pointis<2>, Pointis<2>> getPoseOccupiedGrid(const Pose<int, 2> &p) const override {
        Pointis<2> out;
        for (const auto &o : t_->fp[p.orient_]) { out.push_back(p.pt_ + o); }
        return {out, {}};
    }

    std::string serialize() const override { return "Table"; }

    std::string serialize(const Pose<int, 2> &, const Pose<int, 2> &) const override { return "Table"; }
};

Pointis<2> read_offsets(std::istream &in) {
    int n;
    in >> n;
    Pointis<2> out;
    for (int k = 0; k < n; k++) {
        int dx, dy;
        in >> dx >> dy;
        out.push_back(pt(dx, dy));
    }
    return out;
}

[[noreturn]] void fail(const std::string &why) {
    std::cout << "status error " << why << std::endl;
    std::exit(2);
}

}  // namespace

int main(int argc, char **argv) {
    if (argc != 2) { fail("usage: lamapf_driver <instance file>"); }
    std::ifstream in(argv[1]);
    std::string tok, solver;
    int version, W, H, seed, threads, n_kinds, n_agents;
    double time_limit;
    in >> tok >> version;
    if (tok != "advevolve-lamapf" || version != 1) { fail("bad header"); }
    in >> tok >> W >> H;
    std::vector<std::string> rows(H);
    for (auto &r : rows) { in >> r; }
    in >> tok >> solver >> tok >> time_limit >> tok >> seed >> tok >> threads >> tok >> n_kinds;
    std::vector<std::shared_ptr<Table>> kinds(n_kinds);
    for (auto &k : kinds) {
        k = std::make_shared<Table>();
        int id, n_steps;
        in >> tok >> id >> tok;
        if (tok == "block") {
            k->native = true;
            in >> k->mn[0] >> k->mn[1] >> k->mx[0] >> k->mx[1];
            continue;
        }
        in >> k->radius;
        for (int h = 0; h < 4; h++) {
            int hh;
            in >> tok >> hh;
            k->fp[hh] = read_offsets(in);
        }
        in >> tok >> n_steps;
        for (int s = 0; s < n_steps; s++) {
            int h, dx, dy, h2;
            in >> tok >> h >> dx >> dy >> h2;
            k->step[{h, dx, dy, h2}] = read_offsets(in);
        }
    }
    in >> tok >> n_agents;
    if (!in) { fail("truncated instance"); }

    DimensionLength dim[2] = {W, H};
    IS_OCCUPIED_FUNC<2> isoc = [&](const Pointi<2> &p) {
        return p[0] < 0 || p[1] < 0 || p[0] >= W || p[1] >= H || rows[p[1]][p[0]] != '.';
    };
    AgentPtrs<2> agents;
    std::vector<std::pair<Pose<int, 2>, Pose<int, 2>>> instances;
    for (int i = 0; i < n_agents; i++) {
        int k, sx, sy, sh, gx, gy, gh;
        in >> k >> sx >> sy >> sh >> gx >> gy >> gh;
        const auto &kind = kinds.at(k);
        if (kind->native) {
            Pointf<2> mn, mx;
            mn[0] = kind->mn[0], mn[1] = kind->mn[1], mx[0] = kind->mx[0], mx[1] = kind->mx[1];
            agents.push_back(std::make_shared<BlockAgent_2D>(mn, mx, i, dim));
        } else {
            agents.push_back(std::make_shared<TableAgent>(kind, i, dim));
        }
        instances.push_back({Pose<int, 2>(pt(sx, sy), sh), Pose<int, 2>(pt(gx, gy), gh)});
    }
    if (!in) { fail("truncated agents"); }

    srand(seed);  // CBS tie-breaking uses rand()
    if (solver.rfind("bp-", 0) == 0 || solver.rfind("bl-", 0) == 0) {   // decomposition-wrapped LA-MAPF
        using State = Pose<int, 2>;
        std::string inner = solver.substr(3);
        LA_MAPF_FUNC<2, State> func;
        if (inner == "cbs") { func = CBS::LargeAgentCBS_func<2, State>; }
        else if (inner == "lacam") { func = LargeAgentLaCAMPose_func<2>; }  // upstream seeds its RNG itself
        else { fail("unknown solver " + solver); }
        auto t0d = std::chrono::steady_clock::now();
        auto pre_dec = std::make_shared<PrecomputationOfLAMAPFDecomposition<2, HyperGraphNodeDataRaw<2>>>(
                instances, agents, dim, isoc);
        auto elapsed = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0d).count(); };
        std::cout << "precompute_s " << elapsed() << "\nsolvable " << pre_dec->solvable_ << std::endl;
        if (!pre_dec->solvable_) {
            std::cout << "status failed" << std::endl;
            return 0;
        }
        std::vector<std::set<int>> levels;
        double left = std::max(0.01, time_limit - elapsed());
        if (solver[1] == 'p') {
            MAPFInstanceDecompositionBipartition<2, HyperGraphNodeDataRaw<2>, State> d(
                    dim, pre_dec->connect_graphs_, pre_dec->agent_sub_graphs_, pre_dec->heuristic_tables_sat_,
                    pre_dec->heuristic_tables_, left, 3);
            levels = d.all_levels_;
        } else {
            MAPFInstanceDecompositionBreakLoop<2, HyperGraphNodeDataRaw<2>, State> d(
                    dim, pre_dec->connect_graphs_, pre_dec->agent_sub_graphs_, pre_dec->heuristic_tables_sat_,
                    pre_dec->heuristic_tables_, true, left);
            levels = d.all_levels_;
        }
        size_t largest = 0;
        for (const auto &l : levels) { largest = std::max(largest, l.size()); }
        std::cout << "levels " << levels.size() << "\nlargest_level " << largest << std::endl;
        bool lost = false;
        std::vector<std::vector<int>> visits;
        auto t1 = std::chrono::steady_clock::now();
        std::vector<LAMAPF_Path> paths = layeredLargeAgentMAPF<2, State>(
                levels, func, visits, lost, pre_dec, std::max(0.01, time_limit - elapsed()), false);
        double t_solve = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        std::cout << "status " << (paths.empty() ? "failed" : "solved") << "\ntime_s " << t_solve << "\n";
        for (size_t i = 0; i < paths.size(); i++) {
            std::cout << "path " << i << " " << paths[i].size();
            for (size_t id : paths[i]) {
                const auto &p = *pre_dec->all_poses_[id];
                std::cout << " " << p.pt_[0] << " " << p.pt_[1] << " " << p.orient_;
            }
            std::cout << "\n";
        }
        std::cout << std::flush;
        return 0;
    }
    auto t0 = std::chrono::steady_clock::now();
    PrecomputationOfLAMAPF<2> pre(instances, agents, dim, isoc, true, true, threads);
    double t_pre = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "precompute_s " << t_pre << "\nsolvable " << pre.solvable_ << std::endl;
    if (!pre.solvable_) {
        std::cout << "status failed" << std::endl;
        return 0;
    }
    double budget = std::max(0.01, time_limit - t_pre);
    std::vector<std::vector<int>> visits;
    std::vector<LAMAPF_Path> paths;
    auto t1 = std::chrono::steady_clock::now();
    if (solver == "lacam") {
        LargeAgentLaCAMPose<2, LargeAgentConstraints<2, Pose<int, 2>>> s(
                instances, agents, dim, isoc, nullptr, pre.instance_node_ids_, pre.all_poses_,
                pre.distance_map_updater_, pre.agent_sub_graphs_, pre.agents_heuristic_tables_,
                pre.agents_heuristic_tables_ignore_rotate_, budget);
        delete s.MT;  // upstream seeds from random_device; make runs reproducible
        s.MT = new std::mt19937(seed);
        if (s.solve()) { paths = s.getSolution(); }
    } else if (solver == "cbs") {
        paths = CBS::LargeAgentCBS_func<2, Pose<int, 2>>(
                instances, agents, dim, isoc, nullptr, visits, budget, pre.instance_node_ids_, pre.all_poses_,
                pre.distance_map_updater_, pre.agent_sub_graphs_, pre.agents_heuristic_tables_,
                pre.agents_heuristic_tables_ignore_rotate_, nullptr);
    } else if (solver == "cbsh2rtc") {
        paths = CBSH2_RTC::LargeAgentCBS_func<2, Pose<int, 2>>(
                instances, agents, dim, isoc, nullptr, visits, budget, pre.instance_node_ids_, pre.all_poses_,
                pre.distance_map_updater_, pre.agent_sub_graphs_, pre.agents_heuristic_tables_,
                pre.agents_heuristic_tables_ignore_rotate_, nullptr);
    } else {
        fail("unknown solver " + solver);
    }
    double t_solve = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    std::cout << "status " << (paths.empty() ? "failed" : "solved") << "\ntime_s " << t_solve << "\n";
    for (size_t i = 0; i < paths.size(); i++) {
        std::cout << "path " << i << " " << paths[i].size();
        for (size_t id : paths[i]) {
            const auto &p = *pre.all_poses_[id];
            std::cout << " " << p.pt_[0] << " " << p.pt_[1] << " " << p.orient_;
        }
        std::cout << "\n";
    }
    std::cout << std::flush;
    return 0;
}
