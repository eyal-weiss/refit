#!/usr/bin/env bash
# Build the LA-MAPF driver (framework/native/lamapf/driver.cpp) against a pinned LayeredMAPF commit.
#
#   bash scripts/build_lamapf.sh            # clones into <project>/external/LayeredMAPF-min if missing
#
# Needs g++ (C++17) plus Boost and Eigen headers; no other LayeredMAPF dependency (no OpenCV, Qt,
# glog, gtest). The binary goes to framework/native/lamapf/build/lamapf_driver; planners/lamapf.py
# finds it there or through $ADVEVOLVE_LAMAPF.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${LAMAPF_SRC:-$HERE/../external/LayeredMAPF-min}"
BRANCH=minimize_dependency_remote_250621_breakloop
COMMIT=a2b22fcdaf15db96e06ceec5f18e16c348508a22
if [ ! -d "$SRC/algorithm/LA-MAPF" ]; then
  # Fetch exactly the tested commit (on $BRANCH), not whatever the branch points to today.
  git init -q "$SRC"
  git -C "$SRC" remote add origin https://github.com/JoeYao-bit/LayeredMAPF.git
  git -C "$SRC" fetch -q --depth 1 origin "$COMMIT"
  git -C "$SRC" checkout -q FETCH_HEAD
  git -C "$SRC" submodule update --init --depth 1 freeNav-base   # the submodule commit is pinned by $COMMIT
fi
have="$(git -C "$SRC" rev-parse HEAD)"
if [ "$have" != "$COMMIT" ]; then
  echo "error: $SRC is at $have, but the driver and its patches are tested with $COMMIT" >&2
  echo "       (delete $SRC to fetch the tested commit, or update COMMIT here after re-validating)" >&2
  exit 1
fi
# Fixes to upstream, applied once (see the patch headers).
for p in "$HERE"/native/lamapf/patches/*.patch; do
  if git -C "$SRC" apply --reverse --check "$p" 2>/dev/null; then continue; fi
  git -C "$SRC" apply "$p"
  echo "applied $(basename "$p")"
done
OUT="$HERE/native/lamapf/build"
mkdir -p "$OUT"
# Upstream starts a thread that reads /proc/self/status every 1 ms for the process lifetime (memory
# statistics the raw solvers never use). Compile a copy that samples once an hour instead.
sed 's/MemoryRecorder memory_recorder(1);/MemoryRecorder memory_recorder(3600000);/' \
  "$SRC/algorithm/LA-MAPF/common.cpp" > "$OUT/common_patched.cpp"
grep -q "memory_recorder(3600000)" "$OUT/common_patched.cpp"
JOBS="${JOBS:-2}"
srcs=("$HERE/native/lamapf/driver.cpp" "$OUT/common_patched.cpp"
      "$SRC/algorithm/basic.cpp" "$SRC/freeNav-base/basic_elements/point.cpp"
      "$SRC/algorithm/LA-MAPF/block_shaped_agent.cpp" "$SRC/algorithm/LA-MAPF/circle_shaped_agent.cpp")
objs=()
for s in "${srcs[@]}"; do objs+=("$OUT/$(basename "${s%.cpp}").o"); done
for s in "${srcs[@]}"; do
  o="$OUT/$(basename "${s%.cpp}").o"
  echo "g++ -O2 -std=c++17 -w -I$SRC -I$SRC/algorithm -I$SRC/algorithm/LA-MAPF -I$SRC/third_party -I/usr/include/eigen3 -c $s -o $o"
done | xargs -P "$JOBS" -I{} sh -c "{}"
g++ -O2 -o "$OUT/lamapf_driver" "${objs[@]}" -lpthread
echo "built $OUT/lamapf_driver"
