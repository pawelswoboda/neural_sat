#!/bin/bash
# Builds tools/bin/cadical_trace: CaDiCaL rel-1.9.5 (cloned to third_party/) + the decision
# tracer. Needs git, make and g++.   bash tools/build_cadical_trace.sh
set -euo pipefail
cd "$(dirname "$0")/.."
C=third_party/cadical
[ -d $C ] || git clone -q --depth 1 --branch rel-1.9.5 https://github.com/arminbiere/cadical.git $C
[ -f $C/build/libcadical.a ] || (cd $C && ./configure >/dev/null && make -j"$(nproc)" >/dev/null)
FLAGS=$(sed -n 's/^CXXFLAGS=//p' $C/build/makefile)
mkdir -p tools/bin
g++ $FLAGS -I$C/src -I$C/build tools/cadical_trace.cpp $C/build/libcadical.a -o tools/bin/cadical_trace
echo "built tools/bin/cadical_trace"
