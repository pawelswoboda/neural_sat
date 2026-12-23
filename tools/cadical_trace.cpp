// Decision tracer for the imitation teacher: runs CaDiCaL (rel-1.9.5) under a cube given as
// assumptions and writes its search as a stream of int32 pairs (type, value):
//   0 lit   new decision level with decision literal `lit` (DIMACS; 0 = pseudo level of an
//           assumption that already holds)
//   1 lvl   backtrack to level `lvl`
//   2 lit   literal of a learned clause of width <= max_width, 0 terminates the clause
//   3 size  a clause of this size was learned (every conflict, before its backtrack)
//   4 res   end of the run: 10 SAT, 20 UNSAT (under the cube), 0 conflict limit
//   5 x     decision state, one record per variable 1..n, written before the first decision
//           after every backtrack: |x| - 1 is the position of the variable in the decision
//           order (0 = decided first if unassigned: VMTF queue, or scores in stable mode),
//           the sign of x is the phase it would get
//
// IPASIR-UP reports assignments lazily, so a decision whose propagation runs straight into a
// conflict is never notified. The level is announced first though, and at that point the
// decision is already on the control stack; we read it there (hence the internal header).
//
//   cadical_trace <cnf> <out> <conflict limit> <seed> <max_width> [assumption literals...]
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <unistd.h>

#define private public
#include "cadical.hpp"
#undef private
#include "internal.hpp"

using namespace CaDiCaL;

struct DecisionTrace : ExternalPropagator, Learner {
  Internal *in = 0;
  FILE *f = 0;
  int max_width = 0;
  int vars = 0;
  bool exporting = false;
  bool fresh = true; // no state written since the last backtrack
  std::vector<int> order, state;

  void write_state () {
    const int m = in->max_var;
    order.resize (m);
    for (int i = 0; i < m; i++)
      order[i] = i + 1;
    if (in->stable)
      std::sort (order.begin (), order.end (), [&] (int a, int b) {
        return in->stab[a] > in->stab[b] || (in->stab[a] == in->stab[b] && a < b);
      });
    else
      std::sort (order.begin (), order.end (),
                 [&] (int a, int b) { return in->btab[a] > in->btab[b]; });
    const bool target = in->opts.target > 1 || (in->stable && in->opts.target);
    state.assign (vars + 1, vars); // variables unknown to the solver come last
    for (int r = 0; r < m; r++) {
      const int idx = order[r], e = in->externalize (idx);
      if (e >= 1 && e <= vars)
        state[e] = in->decide_phase (idx, target) > 0 ? r + 1 : -(r + 1); // returns a literal
    }
    for (int v = 1; v <= vars; v++)
      ev (5, state[v]);
  }

  void ev (int type, int value) {
    int32_t r[2] = {type, value};
    fwrite (r, sizeof (int32_t), 2, f);
  }

  void notify_assignment (int, bool) override {}
  void notify_new_decision_level () override {
    if (fresh)
      write_state ();
    fresh = false;
    const int d = in->control.back ().decision;
    ev (0, d ? in->externalize (d) : 0);
  }
  void notify_backtrack (size_t level) override {
    ev (1, (int) level);
    fresh = true;
  }
  bool cb_check_found_model (const std::vector<int> &) override { return true; }
  bool cb_has_external_clause () override { return false; }
  int cb_add_external_clause_lit () override { return 0; }

  bool learning (int size) override {
    ev (3, size);
    return exporting = size >= 1 && size <= max_width;
  }
  void learn (int lit) override {
    if (exporting)
      ev (2, lit);
  }
};

int main (int argc, char **argv) {
  if (argc < 6) {
    fprintf (stderr, "usage: cadical_trace <cnf> <out> <conflicts> <seed> <max_width> [lits]\n");
    return 1;
  }
  Solver s;
  // plain CDCL on the original clauses: no inprocessing, no local search, no lucky phases,
  // non-chronological backtracking so that levels are the usual decision levels, and no
  // on-the-fly strengthening so that every conflict learns (and exports) a clause
  s.set ("inprocessing", 0);
  s.set ("lucky", 0);
  s.set ("walk", 0);
  s.set ("chrono", 0);
  s.set ("otfs", 0);
  s.set ("quiet", 1);
  s.set ("seed", atoi (argv[4]));
  int vars = 0;
  if (const char *err = s.read_dimacs (argv[1], vars, 1)) {
    fprintf (stderr, "%s\n", err);
    return 1;
  }
  DecisionTrace t;
  t.in = s.internal;
  t.vars = vars;
  t.max_width = atoi (argv[5]);
  t.f = fopen (argv[2], "wb");
  if (!t.f) {
    perror (argv[2]);
    return 1;
  }
  s.connect_external_propagator (&t);
  for (int v = 1; v <= vars; v++)
    s.add_observed_var (v);
  s.connect_learner (&t);
  for (int i = 6; i < argc; i++)
    s.assume (atoi (argv[i]));
  s.limit ("conflicts", atoi (argv[3]));
  const int res = s.solve ();
  t.ev (4, res);
  fclose (t.f);
  // The trace is complete. Leave without tearing the solver down: with a propagator and
  // assumptions attached the teardown of rel-1.9.5 sporadically aborts in free().
  _exit (0);
}
