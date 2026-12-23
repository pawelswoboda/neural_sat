// CUDA kernels of the batched CDCL engine (see nsat/engine.py for the reference semantics).
//
// Propagation runs wave by wave over a flat frontier of (trail, newly true literal) keys.
// One wave = six grid-wide phases:
//   S1/S2  exclusive scan of the occurrence-list lengths of the negated frontier literals
//          (two-level: per-block chunk sums, then a block scan inside each chunk)
//   P1     load-balanced expansion (binary search of the item in the scan) + atomicAdd fcnt
//   P2     classify every item with the *final* counter of the wave (as the reference does):
//          count >= w  -> conflict: atomicMin(best[b], level*M + c)
//          count == w-1 and an unassigned literal remains -> claim (b,var) with
//          atomicMin(claim, clause<<32 | item) (smallest clause id, then first item)
//   P3     re-derive the same items: losers of the conflict selection and all implications of
//          trails that got a conflict this wave go to the pending list; the unique claim
//          winner of every other (b,var) computes level = max antecedent level and assigns
//   P4     per trail: conflict[b] = winning clause; global counters, frontier swap
// Items are re-derived instead of stored, so no buffer proportional to the expansion is needed;
// they are dealt out round-robin, so a warp reads adjacent occurrences.
// The same phase functions run either inside one cooperative kernel (waves looped on device,
// grid.sync() between phases) or as separate kernels launched from a host loop.
//
// Further down: conflict analysis (k_analyze; k_bfs for the hook path), backjump, the
// deduplicating clause append and the counters of new clauses. Each is one or two launches with
// a single read-back of a counter block.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;
typedef long long i64;
typedef unsigned long long u64;

#define NT 256
static const i64 BIG = 1LL << 62;  // = engine.BIG: "no claim", "no conflict"

// counters (int64 tensor on device)
enum { C_F, C_NCAND, C_NWIN, C_WAVE, C_WAVES, C_PROPS, C_CONFL, C_PEND, C_PAR, C_DONE, C_T, C_NUM };

struct Prop {
  const i64 *lits, *start, *width, *occ, *occ_start, *occ_len;
  int8_t* assign;
  i64 *level, *reason, *wave, *conflict, *claim, *best;
  int* fcnt;
  int* fr0;
  int* fr1;  // frontier keys b*2n + lit (double buffered, parity in C_PAR)
  i64* off;  // exclusive scan of the occurrence counts of the current frontier
  i64* bsum;  // per-block chunk sums
  const i64 *cand_b, *cand_c;
  i64* pend;  // (b, c) pairs
  i64 pend_cap;
  i64* ctr;
  i64 n, B, M;  // M = row stride of fcnt (= m_cap)
};

__device__ __forceinline__ i64 vload(const i64* p) { return *(volatile const i64*)p; }

// ------------------------------------------------------------------ block primitives
__device__ i64 block_sum(i64 v, i64* sh) {
  for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  __syncthreads();
  if (lane == 0) sh[wid] = v;
  __syncthreads();
  if (threadIdx.x == 0) {
    i64 s = 0;
    for (int w = 0; w < (int)(blockDim.x >> 5); w++) s += sh[w];
    sh[32] = s;
  }
  __syncthreads();
  return sh[32];
}

// exclusive scan within the block; returns the block total in *tot
__device__ i64 block_excl_scan(i64 v, i64* sh, i64* tot) {
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  i64 x = v;
  for (int o = 1; o < 32; o <<= 1) {
    i64 y = __shfl_up_sync(0xffffffff, x, o);
    if (lane >= o) x += y;
  }
  __syncthreads();
  if (lane == 31) sh[wid] = x;
  __syncthreads();
  if (threadIdx.x == 0) {
    i64 s = 0;
    for (int w = 0; w < (int)(blockDim.x >> 5); w++) {
      i64 t = sh[w];
      sh[w] = s;
      s += t;
    }
    sh[32] = s;
  }
  __syncthreads();
  *tot = sh[32];
  return sh[wid] + x - v;
}

// ------------------------------------------------------------------ item decoding
__device__ __forceinline__ int* cur_fr(const Prop& p) { return vload(p.ctr + C_PAR) ? p.fr1 : p.fr0; }
__device__ __forceinline__ int* next_fr(const Prop& p) { return vload(p.ctr + C_PAR) ? p.fr0 : p.fr1; }

// number of items a frontier key b*2n + lit expands to: the clauses of ~lit (propagation), or
// those of ~lit followed by those of lit (backjump)
struct OccCount {
  const i64* occ_len;
  i64 n2;
  bool both;
  __device__ __forceinline__ i64 operator()(int key) const {
    i64 l = key % n2;
    return occ_len[l ^ 1] + (both ? occ_len[l] : 0);
  }
};

// Exclusive scan of cnt(fr[i]), i < F, into off; two grid-wide phases. Block g owns the entries
// [g*chunk, (g+1)*chunk): S1 writes its chunk sum, S2 prefixes the chunk sums and scans the chunk.
__device__ void scan_s1(const OccCount& cnt, const int* fr, i64 F, i64* bsum, i64* sh) {
  i64 chunk = (F + gridDim.x - 1) / gridDim.x, lo = blockIdx.x * chunk, hi = min(F, lo + chunk);
  i64 s = 0;
  for (i64 i = lo + threadIdx.x; i < hi; i += blockDim.x) s += cnt(fr[i]);
  s = block_sum(s, sh);
  if (threadIdx.x == 0) bsum[blockIdx.x] = s;
}

__device__ void scan_s2(const OccCount& cnt, const int* fr, i64 F, i64* off, const i64* bsum, i64* total, i64* sh) {
  i64 chunk = (F + gridDim.x - 1) / gridDim.x, lo = blockIdx.x * chunk, hi = min(F, lo + chunk);
  i64 pre = 0, tot = 0;
  for (i64 g = threadIdx.x; g < gridDim.x; g += blockDim.x) {
    i64 v = vload(bsum + g);
    tot += v;
    if (g < blockIdx.x) pre += v;
  }
  pre = block_sum(pre, sh);
  tot = block_sum(tot, sh);
  if (blockIdx.x == 0 && threadIdx.x == 0) *total = tot;
  for (i64 t0 = lo; t0 < hi; t0 += blockDim.x) {
    i64 i = t0 + threadIdx.x, ttot;
    i64 v = i < hi ? cnt(fr[i]) : 0;
    i64 ex = block_excl_scan(v, sh, &ttot);
    if (i < hi) off[i] = pre + ex;
    pre += ttot;
  }
}

// last entry lo < F with off[lo] <= k
__device__ __forceinline__ i64 scan_find(const i64* off, i64 F, i64 k) {
  i64 lo = 0, hi = F;
  while (hi - lo > 1) {
    i64 mid = (lo + hi) >> 1;
    if (off[mid] <= k) lo = mid; else hi = mid;
  }
  return lo;
}

// Items are dealt out round-robin: thread tid takes k = tid, tid + nth, ..., so the lanes of a warp
// handle adjacent items, search the same part of the scan and read adjacent occurrences
// (coalesced). Contiguous shares, searched once and then walked forward, were measured slower:
// by 1.4x per thread (32 unrelated streams per warp) and by 1.15x per warp with striding lanes.
#define FOR_MY_ITEMS(k, N) for (i64 k = tid; k < (N); k += nth)

// item k -> (trail, clause): k < T expands the frontier (entry e owns the items [off[e], off[e+1]),
// the clauses of its negated literal), T <= k < T + ncand are candidates
__device__ __forceinline__ void decode(const Prop& p, const int* fr, i64 F, i64 T, i64 k, i64& b, i64& c) {
  if (k >= T) {
    b = p.cand_b[k - T];
    c = p.cand_c[k - T];
    return;
  }
  i64 e = scan_find(p.off, F, k);
  int key = fr[e];
  b = key / (2 * p.n);
  c = p.occ[p.occ_start[(key % (2 * p.n)) ^ 1] + (k - p.off[e])];
}

__device__ __forceinline__ i64 clause_level(const Prop& p, i64 b, i64 c, i64 skip_var) {
  i64 s = p.start[c], w = p.width[c], lv = 0;
  for (i64 j = 0; j < w; j++) {
    i64 v = p.lits[s + j] >> 1;
    if (v != skip_var) lv = max(lv, p.level[b * p.n + v]);
  }
  return lv;
}

// the unassigned literal of a clause with count w-1, or -1 if the clause is satisfied/false
__device__ __forceinline__ i64 unit_lit(const Prop& p, i64 b, i64 c) {
  i64 s = p.start[c], w = p.width[c], u = -1;
  for (i64 j = 0; j < w; j++) {
    i64 L = p.lits[s + j];
    int a = p.assign[b * p.n + (L >> 1)];
    if (a < 0) u = L;
    else if (a == 1 - (int)(L & 1)) return -1;
  }
  return u;
}

__device__ __forceinline__ void push_pend(const Prop& p, i64 b, i64 c) {
  i64 i = (i64)atomicAdd((u64*)(p.ctr + C_PEND), 1ULL);
  if (i < p.pend_cap) { p.pend[2 * i] = b; p.pend[2 * i + 1] = c; }
}

// ------------------------------------------------------------------ phases
// S1/S2: scan of the occurrence counts of the frontier
__device__ void phase_s1(const Prop& p, i64* sh) {
  scan_s1(OccCount{p.occ_len, 2 * p.n, false}, cur_fr(p), vload(p.ctr + C_F), p.bsum, sh);
}

__device__ void phase_s2(const Prop& p, i64* sh) {
  scan_s2(OccCount{p.occ_len, 2 * p.n, false}, cur_fr(p), vload(p.ctr + C_F), p.off, p.bsum, p.ctr + C_T, sh);
}

__device__ void phase_p1(const Prop& p, i64 tid, i64 nth) {
  i64 F = vload(p.ctr + C_F), T = vload(p.ctr + C_T);
  const int* fr = cur_fr(p);
  i64 b, c;
  FOR_MY_ITEMS(k, T) {
    decode(p, fr, F, T, k, b, c);
    atomicAdd(p.fcnt + b * p.M + c, 1);
  }
}

__device__ void phase_p2(const Prop& p, i64 tid, i64 nth) {
  i64 F = vload(p.ctr + C_F), T = vload(p.ctr + C_T), N = T + vload(p.ctr + C_NCAND);
  const int* fr = cur_fr(p);
  i64 b, c;
  FOR_MY_ITEMS(k, N) {
    decode(p, fr, F, T, k, b, c);
    if (p.conflict[b] >= 0) continue;  // stopped in an earlier wave
    i64 f = p.fcnt[b * p.M + c], w = p.width[c];
    if (f >= w) {
      atomicMin((u64*)(p.best + b), (u64)(clause_level(p, b, c, -1) * p.M + c));
    } else if (f == w - 1) {
      i64 L = unit_lit(p, b, c);
      if (L >= 0) atomicMin((u64*)(p.claim + b * p.n + (L >> 1)), (u64)((c << 32) | (k & 0xffffffffLL)));
    }
  }
}

// P3 reads best/claim (final after P2) and only writes assign/level of claim winners, which
// are unassigned variables of non-stopped trails: no other item of the wave depends on them
// (a losing item that sees the winner's assignment simply produces nothing, as it would).
__device__ void phase_p3(const Prop& p, i64 tid, i64 nth) {
  i64 F = vload(p.ctr + C_F), T = vload(p.ctr + C_T), N = T + vload(p.ctr + C_NCAND);
  i64 wave = vload(p.ctr + C_WAVE) + 1;
  const int* fr = cur_fr(p);
  int* nf = next_fr(p);
  i64 b, c;
  FOR_MY_ITEMS(k, N) {
    decode(p, fr, F, T, k, b, c);
    if (p.conflict[b] >= 0) continue;
    i64 f = p.fcnt[b * p.M + c], w = p.width[c];
    bool stopped = p.best[b] != BIG;
    if (f >= w) {
      if (clause_level(p, b, c, -1) * p.M + c != p.best[b]) push_pend(p, b, c);
    } else if (f == w - 1) {
      i64 L = unit_lit(p, b, c);
      if (L < 0) continue;
      i64 v = L >> 1, *cl = p.claim + b * p.n + v;
      if (stopped) {
        push_pend(p, b, c);
        *cl = BIG;
      } else if (*cl == ((c << 32) | (k & 0xffffffffLL))) {
        *cl = BIG;
        i64 lv = clause_level(p, b, c, v);
        i64 bv = b * p.n + v;
        p.assign[bv] = (int8_t)(1 - (L & 1));
        p.reason[bv] = c;
        p.level[bv] = lv;
        p.wave[bv] = wave;
        i64 i = (i64)atomicAdd((u64*)(p.ctr + C_NWIN), 1ULL);
        nf[i] = (int)(b * 2 * p.n + L);
      }
    }
  }
}

// P4: per-trail conflict selection result + counters. Counter updates by global thread 0;
// everyone reads them only after the next barrier.
__device__ void phase_p4(const Prop& p, i64 tid, i64 nth) {
  i64 hits = 0;
  for (i64 b = tid; b < p.B; b += nth) {
    i64 k = p.best[b];
    if (k != BIG) { p.conflict[b] = k % p.M; p.best[b] = BIG; hits++; }
  }
  if (hits) atomicAdd((u64*)(p.ctr + C_CONFL), (u64)hits);
  if (tid == 0) {
    i64 nw = vload(p.ctr + C_NWIN);
    if (nw) { p.ctr[C_WAVE] += 1; p.ctr[C_WAVES] += 1; p.ctr[C_PROPS] += nw; }
    p.ctr[C_F] = nw;
    p.ctr[C_NWIN] = 0;
    p.ctr[C_NCAND] = 0;
    p.ctr[C_PAR] ^= 1;
    if (!nw) p.ctr[C_DONE] = 1;
  }
}

// ------------------------------------------------------------------ kernels
__global__ void __launch_bounds__(NT) k_persistent(Prop p) {
  __shared__ i64 sh[33];
  cg::grid_group g = cg::this_grid();
  i64 tid = (i64)blockIdx.x * blockDim.x + threadIdx.x, nth = (i64)gridDim.x * blockDim.x;
  while (!vload(p.ctr + C_DONE)) {
    phase_s1(p, sh); g.sync();
    phase_s2(p, sh); g.sync();
    phase_p1(p, tid, nth); g.sync();
    phase_p2(p, tid, nth); g.sync();
    phase_p3(p, tid, nth); g.sync();
    phase_p4(p, tid, nth); g.sync();
  }
}

template <int PH>
__global__ void __launch_bounds__(NT) k_phase(Prop p) {
  __shared__ i64 sh[33];
  if (vload(p.ctr + C_DONE)) return;
  i64 tid = (i64)blockIdx.x * blockDim.x + threadIdx.x, nth = (i64)gridDim.x * blockDim.x;
  if (PH == 0) phase_s1(p, sh);
  if (PH == 1) phase_s2(p, sh);
  if (PH == 2) phase_p1(p, tid, nth);
  if (PH == 3) phase_p2(p, tid, nth);
  if (PH == 4) phase_p3(p, tid, nth);
  if (PH == 5) phase_p4(p, tid, nth);
}

// ------------------------------------------------------------------ host side
#define CHK(x) TORCH_CHECK((x).is_cuda() && (x).is_contiguous(), #x " must be a contiguous CUDA tensor")

#define P64(t) reinterpret_cast<i64*>((t).data_ptr<int64_t>())

static int g_coop_blocks = 0;

int coop_grid() {
  if (!g_coop_blocks) {
    int dev, sms, per;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k_persistent, NT, 0);
    g_coop_blocks = sms * per;
  }
  return g_coop_blocks;
}

// db: [lits, start, width, occ_buf, occ_start, occ_len]; st: [assign(int8), level, reason, wave,
// conflict, claim, best, fcnt(int32)]; work: [fr0, fr1 (int32), off, bsum, pend, ctr]
// mode 0: persistent cooperative kernel; mode k>0: host loop, checks for the fixpoint every k waves
void propagate(std::vector<torch::Tensor> db, std::vector<torch::Tensor> st, std::vector<torch::Tensor> work,
               torch::Tensor cand_b, torch::Tensor cand_c, int64_t n, int64_t M, int64_t mode, int64_t grid) {
  for (auto& t : db) CHK(t);
  for (auto& t : st) CHK(t);
  for (auto& t : work) CHK(t);
  CHK(cand_b); CHK(cand_c);
  const at::cuda::CUDAGuard guard(st[0].device());
  Prop p;
  p.lits = P64(db[0]); p.start = P64(db[1]); p.width = P64(db[2]);
  p.occ = P64(db[3]); p.occ_start = P64(db[4]); p.occ_len = P64(db[5]);
  p.assign = st[0].data_ptr<int8_t>(); p.level = P64(st[1]); p.reason = P64(st[2]);
  p.wave = P64(st[3]); p.conflict = P64(st[4]); p.claim = P64(st[5]);
  p.best = P64(st[6]); p.fcnt = st[7].data_ptr<int>();
  p.fr0 = work[0].data_ptr<int>(); p.fr1 = work[1].data_ptr<int>(); p.off = P64(work[2]);
  p.bsum = P64(work[3]); p.pend = P64(work[4]); p.pend_cap = work[4].numel() / 2;
  p.ctr = P64(work[5]);
  p.cand_b = P64(cand_b); p.cand_c = P64(cand_c);
  p.n = n; p.B = st[4].numel(); p.M = M;
  auto stream = at::cuda::getCurrentCUDAStream();
  int G = (int)std::min<int64_t>(grid > 0 ? grid : coop_grid(), work[3].numel());
  if (mode == 0) {
    G = std::min(G, coop_grid());
    void* args[] = {&p};
    C10_CUDA_CHECK(cudaLaunchCooperativeKernel((void*)k_persistent, G, NT, args, 0, stream));
    return;
  }
  i64 done = 0;
  while (!done) {
    for (int64_t r = 0; r < mode; r++) {
      k_phase<0><<<G, NT, 0, stream>>>(p);
      k_phase<1><<<G, NT, 0, stream>>>(p);
      k_phase<2><<<G, NT, 0, stream>>>(p);
      k_phase<3><<<G, NT, 0, stream>>>(p);
      k_phase<4><<<G, NT, 0, stream>>>(p);
      k_phase<5><<<G, NT, 0, stream>>>(p);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    C10_CUDA_CHECK(cudaMemcpyAsync(&done, p.ctr + C_DONE, sizeof(i64), cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
}

// ------------------------------------------------------------------ analysis: backward BFS
// The whole level-L closure of analyze() in one cooperative kernel, BFS levels looped on device.
// A node (i, v) of depth t with reason r and wave s classifies every antecedent u != v of r:
//   level == Lc[i]      -> edge (i, u, s); first visit (atomicExch stamp != ep) -> node (i, u, t+1)
//   0 < level < Lc[i]   -> lower-level antecedent (i, u, s)
// One warp per node (reasons can be long learned clauses). Nodes, edges and lower antecedents are
// appended in arbitrary order; the host restores the reference's node order by sorting on
// (depth, i*n+u). Any buffer overflow stops the kernel; the host grows buffers and retries with
// a fresh stamp epoch (the kernel has no other side effects).
// Q_OVF is raised by any thread mid-level; the loop exit reads only Q_STOP, which thread 0 sets
// between the two barriers -- reading Q_OVF at the loop top would let a fast block raise it
// while a slow block is still deciding whether to exit, and the grid would deadlock in sync().
enum { Q_QS, Q_QE, Q_TAIL, Q_NE, Q_NL, Q_OVF, Q_STOP, Q_NUM };

struct Bfs {
  const i64 *lits, *start, *width, *trails, *Lc, *level, *reason, *wave;
  i64* stamp;
  i64 ep, n;
  i64 *ni, *nv, *nd, ncap;
  i64 *ei, *ev, *es, ecap;
  i64 *li, *lv, *ls, lcap;
  i64* ctr;
};

__device__ __forceinline__ i64 bfs_slot(const Bfs& q, int which, i64 cap) {
  i64 j = (i64)atomicAdd((u64*)(q.ctr + which), 1ULL);
  if (j >= cap) q.ctr[Q_OVF] = 1;
  return j;
}

__global__ void __launch_bounds__(NT) k_bfs(Bfs q) {
  cg::grid_group g = cg::this_grid();
  i64 tid = (i64)blockIdx.x * blockDim.x + threadIdx.x, nth = (i64)gridDim.x * blockDim.x;
  i64 gw = tid >> 5, nw = nth >> 5;
  int lane = threadIdx.x & 31;
  while (true) {
    i64 qs = vload(q.ctr + Q_QS), qe = vload(q.ctr + Q_QE);
    if (qs >= qe || vload(q.ctr + Q_STOP)) break;
    for (i64 x = qs + gw; x < qe; x += nw) {
      i64 i = q.ni[x], v = q.nv[x], b = q.trails[i], bv = b * q.n + v, r = q.reason[bv];
      if (r < 0) continue;
      i64 s = q.wave[bv], st = q.start[r], w = q.width[r], L = q.Lc[i], d = q.nd[x] + 1;
      for (i64 j = lane; j < w; j += 32) {
        i64 u = q.lits[st + j] >> 1;
        if (u == v) continue;
        i64 lu = q.level[b * q.n + u];
        if (lu == L) {
          i64 e = bfs_slot(q, Q_NE, q.ecap);
          if (e < q.ecap) { q.ei[e] = i; q.ev[e] = u; q.es[e] = s; }
          if ((i64)atomicExch((u64*)(q.stamp + b * q.n + u), (u64)q.ep) != q.ep) {
            i64 k = bfs_slot(q, Q_TAIL, q.ncap);
            if (k < q.ncap) { q.ni[k] = i; q.nv[k] = u; q.nd[k] = d; }
          }
        } else if (lu > 0 && lu < L) {
          i64 e = bfs_slot(q, Q_NL, q.lcap);
          if (e < q.lcap) { q.li[e] = i; q.lv[e] = u; q.ls[e] = s; }
        }
      }
    }
    g.sync();
    if (tid == 0) {
      q.ctr[Q_QS] = qe;
      q.ctr[Q_QE] = min(vload(q.ctr + Q_TAIL), q.ncap);
      if (vload(q.ctr + Q_OVF)) q.ctr[Q_STOP] = 1;
    }
    g.sync();
  }
}

static int g_bfs_blocks = 0;

// db: [lits, start, width]; st: [trails, Lc, level, reason, wave, stamp];
// buf: [ni, nv, nd, ei, ev, es, li, lv, ls, ctr]; the first ctr[Q_QE] nodes (depth 0) are given
void bfs(std::vector<torch::Tensor> db, std::vector<torch::Tensor> st, std::vector<torch::Tensor> buf,
         int64_t ep, int64_t n) {
  const at::cuda::CUDAGuard guard(st[0].device());
  for (auto& t : buf) CHK(t);
  Bfs q;
  q.lits = P64(db[0]); q.start = P64(db[1]); q.width = P64(db[2]);
  q.trails = P64(st[0]); q.Lc = P64(st[1]); q.level = P64(st[2]); q.reason = P64(st[3]);
  q.wave = P64(st[4]); q.stamp = P64(st[5]); q.ep = ep; q.n = n;
  q.ni = P64(buf[0]); q.nv = P64(buf[1]); q.nd = P64(buf[2]); q.ncap = buf[0].numel();
  q.ei = P64(buf[3]); q.ev = P64(buf[4]); q.es = P64(buf[5]); q.ecap = buf[3].numel();
  q.li = P64(buf[6]); q.lv = P64(buf[7]); q.ls = P64(buf[8]); q.lcap = buf[6].numel();
  q.ctr = P64(buf[9]);
  if (!g_bfs_blocks) {
    int dev, sms, per;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k_bfs, NT, 0);
    g_bfs_blocks = sms * per;
  }
  void* args[] = {&q};
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel((void*)k_bfs, g_bfs_blocks, NT, args, 0,
                                             at::cuda::getCurrentCUDAStream()));
}

// ------------------------------------------------------------------ cooperative launches
template <class Kern, class Arg>
static void launch_coop(Kern kern, Arg& arg, int& blocks) {
  if (!blocks) {
    int dev, sms, per;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kern, NT, 0);
    blocks = sms * per;
  }
  void* args[] = {&arg};
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel((void*)kern, blocks, NT, args, 0, at::cuda::getCurrentCUDAStream()));
}

// sequential in-place sort for one thread: insertion sort while the input is nearly sorted (the
// usual case: analysis emits sorted literals), heapsort once it has shifted too much
__device__ void seq_sort(i64* a, i64 m) {
  i64 budget = 8 * m + 64, i = 1;
  for (; i < m && budget >= 0; i++) {
    i64 x = a[i], j = i;
    while (j > 0 && a[j - 1] > x) { a[j] = a[j - 1]; j--; budget--; }
    a[j] = x;
  }
  if (i >= m) return;
  for (i64 st = m / 2 - 1, end = m; end > 1;) {  // heapify (st >= 0), then extract
    i64 root;
    if (st >= 0) root = st--;
    else {
      end--;
      i64 t = a[0]; a[0] = a[end]; a[end] = t;
      root = 0;
    }
    i64 x = a[root];
    for (i64 ch; (ch = 2 * root + 1) < end; root = ch) {
      if (ch + 1 < end && a[ch + 1] > a[ch]) ch++;
      if (a[ch] <= x) break;
      a[root] = a[ch];
    }
    a[root] = x;
  }
}

// ------------------------------------------------------------------ analysis: 1UIP for all conflicts
// The sequential first-UIP derivation, run for all conflicts at once: every conflict i keeps its
// open nodes (level-Lc[i] variables of the current resolvent) in a shared worklist. One iteration
//   L1  cur[i] = largest wave among the open nodes of i
//   L2  the nodes at that wave (never antecedents of each other) are resolved if more than one
//       node is open, i.e. replaced by the antecedents of their reasons: same level -> open
//       (once, by stamp ep), lower level -> literal of the learned clause (once, by stamp ep+1);
//       a single open node is the first UIP; nodes below cur[i] are carried over
//   L3  per conflict: snapshot of the open count; worklist swap
// so only nodes after the UIP are visited and nothing is sorted. Then the lower-level literals are
// minimised (a literal is dropped if every other literal of its reason is in the clause or at
// level 0) and the clauses are written as [asserting literal, others by increasing literal].
// One warp per node in L2 (reasons can be long learned clauses). Any buffer overflow aborts; the
// host grows the buffers and retries with fresh epochs (only stamps were written). Early exits
// read A_STOP / A_ABORT only, which thread 0 writes between two barriers (see k_bfs).
enum { A_NW, A_NNEXT, A_NCUT, A_NEXP, A_NRES, A_NLIT, A_OVF, A_UNSAT, A_PAR, A_STOP, A_ABORT, A_NUM };
enum { P_LC, P_CUR, P_OCNT, P_OSNAP, P_USTAR, P_LEN, P_OFF, P_BJ, P_FILL, P_NUM };

struct Ana {
  const i64 *lits, *start, *width, *trails, *conflict, *level, *reason, *wave;
  const int8_t* assign;
  i64* stamp;
  i64 ep, n, K;
  int minimize;
  i64* pc;  // per conflict: P_NUM rows of K
  i64 *wl0, *wl1, wcap;  // open nodes, keys i*n + v
  i64 *cut, ccap;  // lower-level literals, keys i*n + v (-1 - key once minimised away)
  i64 *er, *ei, ecap;  // reasons resolved on
  i64 *flat, fcap;
  i64* ctr;
};

#define PC(f) (q.pc + (f) * q.K)

__device__ __forceinline__ void ana_push(const Ana& q, int which, i64* buf, i64 cap, i64 key) {
  i64 j = (i64)atomicAdd((u64*)(q.ctr + which), 1ULL);
  if (j < cap) buf[j] = key; else q.ctr[A_OVF] = 1;
}

__device__ __forceinline__ void ana_exp(const Ana& q, i64 i, i64 r) {
  i64 j = (i64)atomicAdd((u64*)(q.ctr + A_NEXP), 1ULL);
  if (j < q.ecap) { q.er[j] = r; q.ei[j] = i; } else q.ctr[A_OVF] = 1;
  atomicAdd((u64*)(q.ctr + A_NRES), 1ULL);
}

// antecedent u of a resolved node (or of the conflict clause) of conflict i
__device__ __forceinline__ void ana_antecedent(const Ana& q, i64 i, i64 b, i64 u, i64 L, int next) {
  i64 bu = b * q.n + u, lu = q.level[bu];
  if (lu == L) {
    if ((i64)atomicExch((u64*)(q.stamp + bu), (u64)q.ep) != q.ep) {
      ana_push(q, next ? A_NNEXT : A_NW, next ? (vload(q.ctr + A_PAR) ? q.wl0 : q.wl1) : q.wl0, q.wcap, i * q.n + u);
      atomicAdd((u64*)(PC(P_OCNT) + i), 1ULL);
    }
  } else if (lu > 0) {
    if ((i64)atomicExch((u64*)(q.stamp + bu), (u64)(q.ep + 1)) != q.ep + 1) ana_push(q, A_NCUT, q.cut, q.ccap, i * q.n + u);
  }
}

__global__ void __launch_bounds__(NT) k_analyze(Ana q) {
  cg::grid_group g = cg::this_grid();
  i64 tid = (i64)blockIdx.x * blockDim.x + threadIdx.x, nth = (i64)gridDim.x * blockDim.x;
  i64 gw = tid >> 5, nwp = nth >> 5;
  int lane = threadIdx.x & 31;
  // seed: conflict level and the literals of the conflict clause
  for (i64 i = tid; i < q.K; i += nth) {
    i64 b = q.trails[i], c = q.conflict[b], s = q.start[c], w = q.width[c], L = 0;
    for (i64 j = 0; j < w; j++) L = max(L, q.level[b * q.n + (q.lits[s + j] >> 1)]);
    PC(P_LC)[i] = L; PC(P_CUR)[i] = 0; PC(P_OCNT)[i] = 0; PC(P_USTAR)[i] = -1;
    PC(P_LEN)[i] = 0; PC(P_BJ)[i] = 0; PC(P_FILL)[i] = 0;
    if (L == 0) { q.ctr[A_UNSAT] = 1; continue; }
    for (i64 j = 0; j < w; j++) ana_antecedent(q, i, b, q.lits[s + j] >> 1, L, 0);
  }
  g.sync();
  for (i64 i = tid; i < q.K; i += nth) PC(P_OSNAP)[i] = PC(P_OCNT)[i];
  if (tid == 0) {
    if (vload(q.ctr + A_OVF) || vload(q.ctr + A_UNSAT)) q.ctr[A_STOP] = q.ctr[A_ABORT] = 1;
    if (!vload(q.ctr + A_NW)) q.ctr[A_STOP] = 1;
  }
  g.sync();
  while (!vload(q.ctr + A_STOP)) {
    i64 nw = vload(q.ctr + A_NW);
    const i64* W = vload(q.ctr + A_PAR) ? q.wl1 : q.wl0;
    i64* Wn = vload(q.ctr + A_PAR) ? q.wl0 : q.wl1;
    for (i64 x = tid; x < nw; x += nth) {  // L1 (cur holds wave + 1, 0 = none)
      i64 i = W[x] / q.n, v = W[x] % q.n;
      atomicMax((u64*)(PC(P_CUR) + i), (u64)(q.wave[q.trails[i] * q.n + v] + 1));
    }
    g.sync();
    for (i64 x = gw; x < nw; x += nwp) {  // L2
      i64 key = W[x], i = key / q.n, v = key % q.n, b = q.trails[i], bv = b * q.n + v;
      if (q.wave[bv] + 1 < PC(P_CUR)[i]) {
        if (lane == 0) ana_push(q, A_NNEXT, Wn, q.wcap, key);
        continue;
      }
      i64 r = q.reason[bv];
      if (PC(P_OSNAP)[i] == 1 || r < 0) {
        if (lane == 0) PC(P_USTAR)[i] = v;
        continue;
      }
      if (lane == 0) {
        ana_exp(q, i, r);
        atomicAdd((u64*)(PC(P_OCNT) + i), (u64)-1LL);
      }
      i64 s = q.start[r], w = q.width[r], L = PC(P_LC)[i];
      for (i64 j = lane; j < w; j += 32) {
        i64 u = q.lits[s + j] >> 1;
        if (u != v) ana_antecedent(q, i, b, u, L, 1);
      }
    }
    g.sync();
    for (i64 i = tid; i < q.K; i += nth) { PC(P_OSNAP)[i] = PC(P_OCNT)[i]; PC(P_CUR)[i] = 0; }  // L3
    if (tid == 0) {
      i64 nn = min(vload(q.ctr + A_NNEXT), q.wcap);
      q.ctr[A_NW] = nn;
      q.ctr[A_NNEXT] = 0;
      q.ctr[A_PAR] ^= 1;
      if (vload(q.ctr + A_OVF)) q.ctr[A_STOP] = q.ctr[A_ABORT] = 1;
      if (!nn) q.ctr[A_STOP] = 1;
    }
    g.sync();
  }
  if (vload(q.ctr + A_ABORT)) return;
  // minimisation of the lower-level literals (all stamped ep + 1 by now)
  i64 nc = vload(q.ctr + A_NCUT);
  for (i64 x = tid; x < nc; x += nth) {
    i64 key = q.cut[x], i = key / q.n, u = key % q.n, b = q.trails[i], bu = b * q.n + u;
    i64 r = q.minimize ? q.reason[bu] : -1;
    bool rem = r >= 0;
    if (rem) {
      i64 s = q.start[r], w = q.width[r];
      for (i64 j = 0; j < w; j++) {
        i64 u2 = q.lits[s + j] >> 1, bu2 = b * q.n + u2;
        if (u2 != u && q.stamp[bu2] != q.ep + 1 && q.level[bu2] != 0) { rem = false; break; }
      }
    }
    if (rem) {
      ana_exp(q, i, r);
      q.cut[x] = -1 - key;
    } else {
      atomicAdd((u64*)(PC(P_LEN) + i), 1ULL);
      atomicMax((u64*)(PC(P_BJ) + i), (u64)q.level[bu]);
    }
  }
  g.sync();
  if (tid == 0) {  // clause offsets
    i64 s = 0;
    for (i64 i = 0; i < q.K; i++) { PC(P_OFF)[i] = s; s += PC(P_LEN)[i] + 1; }
    q.ctr[A_NLIT] = s;
    if (s > q.fcap) q.ctr[A_OVF] = 1;
    if (vload(q.ctr + A_OVF)) q.ctr[A_ABORT] = 1;
  }
  g.sync();
  if (vload(q.ctr + A_ABORT)) return;
  for (i64 i = tid; i < q.K; i += nth) {
    i64 bu = q.trails[i] * q.n + PC(P_USTAR)[i];
    q.flat[PC(P_OFF)[i]] = 2 * PC(P_USTAR)[i] + q.assign[bu];
  }
  for (i64 x = tid; x < nc; x += nth) {
    i64 key = q.cut[x];
    if (key < 0) continue;
    i64 i = key / q.n, u = key % q.n;
    i64 pos = PC(P_OFF)[i] + 1 + (i64)atomicAdd((u64*)(PC(P_FILL) + i), 1ULL);
    q.flat[pos] = 2 * u + q.assign[q.trails[i] * q.n + u];
  }
  g.sync();
  for (i64 i = tid; i < q.K; i += nth) {
    seq_sort(q.flat + PC(P_OFF)[i] + 1, PC(P_LEN)[i]);
    PC(P_LEN)[i] += 1;
  }
}

static int g_ana_blocks = 0;

// db: [lits, start, width]; st: [trails, conflict, level, reason, wave, assign(int8), stamp];
// buf: [wl0, wl1, cut, er, ei, flat, pc, ctr]
void analyze(std::vector<torch::Tensor> db, std::vector<torch::Tensor> st, std::vector<torch::Tensor> buf,
             int64_t ep, int64_t n, int64_t minimize) {
  const at::cuda::CUDAGuard guard(st[0].device());
  for (auto& t : buf) CHK(t);
  for (auto& t : st) CHK(t);
  Ana q;
  q.lits = P64(db[0]); q.start = P64(db[1]); q.width = P64(db[2]);
  q.trails = P64(st[0]); q.conflict = P64(st[1]); q.level = P64(st[2]); q.reason = P64(st[3]);
  q.wave = P64(st[4]); q.assign = st[5].data_ptr<int8_t>(); q.stamp = P64(st[6]);
  q.ep = ep; q.n = n; q.K = st[0].numel(); q.minimize = (int)minimize;
  q.wl0 = P64(buf[0]); q.wl1 = P64(buf[1]); q.wcap = std::min(buf[0].numel(), buf[1].numel());
  q.cut = P64(buf[2]); q.ccap = buf[2].numel();
  q.er = P64(buf[3]); q.ei = P64(buf[4]); q.ecap = std::min(buf[3].numel(), buf[4].numel());
  q.flat = P64(buf[5]); q.fcap = buf[5].numel();
  q.pc = P64(buf[6]); q.ctr = P64(buf[7]);
  TORCH_CHECK(buf[6].numel() >= P_NUM * q.K && buf[7].numel() >= A_NUM);
  launch_coop(k_analyze, q, g_ana_blocks);
}

// ------------------------------------------------------------------ backjump
// Everything of backjump() in one cooperative kernel:
//   B0  dense scan of the K trails: every variable above the target level becomes a frontier key
//       b*2n + (its true literal) and is unassigned (its phase saved)
//   S   scan of the item counts: the clauses of ~t (they lose a false literal), then those of t
//   B1  decrement the counters of the clauses of ~t
//   B2  emit (b, c) for every item still at count >= w-1 (unit or falsified candidates)
// sel_only reruns B2 after the host has grown the output buffers (frontier and scan are kept).
enum { J_F, J_T, J_NC, J_NUM };

struct Bj {
  const i64 *occ, *occ_start, *occ_len, *width, *trails, *targets;
  int8_t *assign, *phase;
  i64 *level, *reason, *wave, *dl;
  int* fcnt;
  int* fr;
  i64 *off, *bsum, *ob, *oc, cap, *ctr;
  i64 n, K, M;
  int sel_only;
};

__global__ void __launch_bounds__(NT) k_backjump(Bj q) {
  __shared__ i64 sh[33];
  cg::grid_group g = cg::this_grid();
  i64 tid = (i64)blockIdx.x * blockDim.x + threadIdx.x, nth = (i64)gridDim.x * blockDim.x;
  OccCount cnt{q.occ_len, 2 * q.n, true};
  if (!q.sel_only) {
    for (i64 x = tid; x < q.K * q.n; x += nth) {
      i64 k = x / q.n, v = x % q.n, b = q.trails[k], bv = b * q.n + v;
      if (q.level[bv] <= q.targets[k]) continue;
      int a = q.assign[bv];
      i64 j = (i64)atomicAdd((u64*)(q.ctr + J_F), 1ULL);
      q.fr[j] = (int)(b * 2 * q.n + 2 * v + 1 - a);
      q.phase[bv] = (int8_t)a;
      q.assign[bv] = -1;
      q.level[bv] = q.reason[bv] = q.wave[bv] = -1;
    }
    for (i64 k = tid; k < q.K; k += nth) q.dl[q.trails[k]] = q.targets[k];
    g.sync();
    scan_s1(cnt, q.fr, vload(q.ctr + J_F), q.bsum, sh);
    g.sync();
    scan_s2(cnt, q.fr, vload(q.ctr + J_F), q.off, q.bsum, q.ctr + J_T, sh);
    g.sync();
  }
  i64 F = vload(q.ctr + J_F), T = vload(q.ctr + J_T);
  // items dealt out as in the propagation phases: pass 0 decrements, pass 1 selects
  for (int pass = q.sel_only ? 1 : 0; pass < 2; pass++) {
    FOR_MY_ITEMS(k, T) {
      i64 e = scan_find(q.off, F, k), key = q.fr[e], b = key / (2 * q.n), t = key % (2 * q.n);
      i64 nn = q.occ_len[t ^ 1], j = k - q.off[e];
      if (pass == 0) {
        if (j < nn) atomicAdd(q.fcnt + b * q.M + q.occ[q.occ_start[t ^ 1] + j], -1);
        continue;
      }
      i64 c = j < nn ? q.occ[q.occ_start[t ^ 1] + j] : q.occ[q.occ_start[t] + j - nn];
      if (q.fcnt[b * q.M + c] >= q.width[c] - 1) {
        i64 i = (i64)atomicAdd((u64*)(q.ctr + J_NC), 1ULL);
        if (i < q.cap) { q.ob[i] = b; q.oc[i] = c; }
      }
    }
    if (pass == 0) g.sync();
  }
}

static int g_bj_blocks = 0;

// db: [occ_buf, occ_start, occ_len, width]; st: [assign, phase (int8), level, reason, wave, dl, fcnt];
// work: [fr (int32), off, bsum, ob, oc, ctr]
void backjump(std::vector<torch::Tensor> db, std::vector<torch::Tensor> st, std::vector<torch::Tensor> work,
              torch::Tensor trails, torch::Tensor targets, int64_t n, int64_t M, int64_t sel_only) {
  const at::cuda::CUDAGuard guard(trails.device());
  for (auto& t : work) CHK(t);
  CHK(trails); CHK(targets);
  Bj q;
  q.occ = P64(db[0]); q.occ_start = P64(db[1]); q.occ_len = P64(db[2]); q.width = P64(db[3]);
  q.trails = P64(trails); q.targets = P64(targets);
  q.assign = st[0].data_ptr<int8_t>(); q.phase = st[1].data_ptr<int8_t>();
  q.level = P64(st[2]); q.reason = P64(st[3]); q.wave = P64(st[4]); q.dl = P64(st[5]);
  q.fcnt = st[6].data_ptr<int>();
  q.fr = work[0].data_ptr<int>(); q.off = P64(work[1]); q.bsum = P64(work[2]);
  q.ob = P64(work[3]); q.oc = P64(work[4]); q.cap = std::min(work[3].numel(), work[4].numel());
  q.ctr = P64(work[5]);
  q.n = n; q.K = trails.numel(); q.M = M; q.sel_only = (int)sel_only;
  if (!g_bj_blocks) {
    int dev, sms, per;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k_backjump, NT, 0);
    g_bj_blocks = sms * per;
  }
  TORCH_CHECK(work[2].numel() >= g_bj_blocks, "bsum too small");
  launch_coop(k_backjump, q, g_bj_blocks);
}

// ------------------------------------------------------------------ clause DB: add
// Deduplicating append of a batch of clauses, in two launches around one host sync (the host
// needs the sizes and rebuilds the occurrence layout if a list overflows).
// Clauses are found through an open-addressing hash table ht (linear probing): 0 = empty,
// tag << 32 | id + 1 = clause id of the DB, -(k + 1) = clause k of the batch being added.
//   prepare  R0 offsets; R1 per clause: sort the literals, hash, probe: equal DB clause -> its id,
//            else claim a slot; equal batch clauses meet in one slot and the smallest k keeps it
//            R2 the slot owners are the new clauses: count their occurrences per literal
//            R3 new ids in order of first occurrence, sizes, occurrence-list overflow
//   commit   append literals / widths / starts / occurrences, final table entries
// Capacities for the worst case (all clauses new) are the host's job.
enum { D_KN, D_NL, D_RELAY, D_NUM };

struct Add {
  const i64 *flat, *len;
  i64 *offs, *L, *h, *eid, *slot, *ids, *newoff;
  i64 *lits, *start, *width, *occ, *occ_start, *occ_len, *occ_cap, *ocnt;
  i64 *ht, P, m, nnz, K, n2;
  i64* ctr;
};

__device__ __forceinline__ u64 mix64(u64 x) {
  x = (x ^ (x >> 31)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 29)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 32);
}

__device__ u64 clause_hash(const i64* a, i64 w) {
  u64 h = 0;
  for (i64 j = 0; j < w; j++) h += mix64((u64)a[j] * 0x9e3779b97f4a7c15ULL + (u64)j * 0xbf58476d1ce4e5b9ULL + 1);
  return mix64(h);
}

__device__ __forceinline__ bool same_lits(const i64* a, const i64* b, i64 w) {
  for (i64 j = 0; j < w; j++)
    if (a[j] != b[j]) return false;
  return true;
}

__device__ __forceinline__ i64 ht_entry(u64 h, i64 id) { return (i64)((h >> 33) << 32) | (id + 1); }

__global__ void __launch_bounds__(NT) k_add_prepare(Add q) {
  cg::grid_group g = cg::this_grid();
  i64 tid = (i64)blockIdx.x * blockDim.x + threadIdx.x, nth = (i64)gridDim.x * blockDim.x;
  if (tid == 0) {
    i64 s = 0;
    for (i64 k = 0; k < q.K; k++) { q.offs[k] = s; s += q.len[k]; }
  }
  g.sync();
  for (i64 k = tid; k < q.K; k += nth) {
    i64 w = q.len[k], *L = q.L + q.offs[k];
    for (i64 j = 0; j < w; j++) L[j] = q.flat[q.offs[k] + j];
    seq_sort(L, w);
    u64 h = clause_hash(L, w);
    q.h[k] = (i64)h;
    q.eid[k] = -1;
    q.newoff[k] = -1;
    for (i64 s = (i64)(h & (u64)(q.P - 1));;) {
      i64 e = vload(q.ht + s);
      if (e == 0) {
        e = (i64)atomicCAS((u64*)(q.ht + s), 0ULL, (u64)(-(k + 1)));
        if (e == 0) { q.slot[k] = s; break; }
      }
      if (e > 0) {
        i64 c = (e & 0xffffffffLL) - 1;
        if ((e >> 32) == (i64)(h >> 33) && q.width[c] == w && same_lits(q.lits + q.start[c], L, w)) {
          q.eid[k] = c;
          break;
        }
      } else {
        i64 k2 = -e - 1;
        if (k2 == k) { q.slot[k] = s; break; }
        if (vload(q.h + k2) == (i64)h && q.len[k2] == w && same_lits(q.L + q.offs[k2], L, w)) {
          if (k < k2 && (i64)atomicCAS((u64*)(q.ht + s), (u64)e, (u64)(-(k + 1))) != e) continue;  // reread
          q.slot[k] = s;
          break;
        }
      }
      s = (s + 1) & (q.P - 1);
    }
  }
  g.sync();
  for (i64 k = tid; k < q.K; k += nth) {
    if (q.eid[k] >= 0) { q.ids[k] = q.eid[k]; continue; }
    i64 rep = -q.ht[q.slot[k]] - 1;
    q.ids[k] = rep == k ? -2 : -3 - rep;
    if (rep == k)
      for (i64 j = 0; j < q.len[k]; j++) atomicAdd((u64*)(q.ocnt + q.L[q.offs[k] + j]), 1ULL);
  }
  g.sync();
  if (tid == 0) {
    i64 kn = 0, nl = 0;
    for (i64 k = 0; k < q.K; k++) {
      if (q.ids[k] == -2) {
        q.newoff[k] = nl;
        q.ids[k] = q.m + kn++;
        nl += q.len[k];
      } else if (q.ids[k] <= -3) {
        q.ids[k] = q.ids[-3 - q.ids[k]];  // the representative comes first
      }
    }
    q.ctr[D_KN] = kn;
    q.ctr[D_NL] = nl;
  }
  for (i64 l = tid; l < q.n2; l += nth)
    if (q.occ_len[l] + q.ocnt[l] > q.occ_cap[l]) q.ctr[D_RELAY] = 1;
}

__global__ void k_add_commit(Add q) {
  i64 tid = (i64)blockIdx.x * blockDim.x + threadIdx.x, nth = (i64)gridDim.x * blockDim.x;
  for (i64 k = tid; k < q.K; k += nth) {
    if (q.newoff[k] < 0) continue;
    i64 id = q.ids[k], w = q.len[k], s = q.nnz + q.newoff[k], *L = q.L + q.offs[k];
    q.width[id] = w;
    q.start[id] = s;
    for (i64 j = 0; j < w; j++) {
      i64 l = L[j];
      q.lits[s + j] = l;
      q.occ[q.occ_start[l] + (i64)atomicAdd((u64*)(q.occ_len + l), 1ULL)] = id;
    }
    q.ht[q.slot[k]] = ht_entry((u64)q.h[k], id);
  }
  for (i64 l = tid; l < q.n2; l += nth) q.ocnt[l] = 0;
}

// table entries for the clauses [lo, m) of the DB
__global__ void k_ht_build(const i64* lits, const i64* start, const i64* width, i64* ht, i64 P, i64 lo, i64 m) {
  for (i64 c = lo + (i64)blockIdx.x * blockDim.x + threadIdx.x; c < m; c += (i64)gridDim.x * blockDim.x) {
    u64 h = clause_hash(lits + start[c], width[c]);
    for (i64 s = (i64)(h & (u64)(P - 1));; s = (s + 1) & (P - 1))
      if (vload(ht + s) == 0 && atomicCAS((u64*)(ht + s), 0ULL, (u64)ht_entry(h, c)) == 0) break;
  }
}

static int g_add_blocks = 0;

static Add add_args(std::vector<torch::Tensor>& in, std::vector<torch::Tensor>& work, std::vector<torch::Tensor>& db,
                    int64_t m, int64_t nnz) {
  for (auto& t : in) CHK(t);
  for (auto& t : work) CHK(t);
  for (auto& t : db) CHK(t);
  Add q;
  q.flat = P64(in[0]); q.len = P64(in[1]);
  q.offs = P64(work[0]); q.L = P64(work[1]); q.h = P64(work[2]); q.eid = P64(work[3]); q.slot = P64(work[4]);
  q.ids = P64(work[5]); q.newoff = P64(work[6]); q.ctr = P64(work[7]);
  q.lits = P64(db[0]); q.start = P64(db[1]); q.width = P64(db[2]); q.occ = P64(db[3]);
  q.occ_start = P64(db[4]); q.occ_len = P64(db[5]); q.occ_cap = P64(db[6]); q.ocnt = P64(db[7]);
  q.ht = P64(db[8]); q.P = db[8].numel();
  q.m = m; q.nnz = nnz; q.K = in[1].numel(); q.n2 = db[5].numel();
  TORCH_CHECK((q.P & (q.P - 1)) == 0 && q.P >= 2 * (m + q.K), "hash table too small");
  return q;
}

// in: [flat, lengths]; work: [offs, L, h, eid, slot, ids, newoff, ctr];
// db: [lits, start, width, occ_buf, occ_start, occ_len, occ_cap, ocnt, ht] (capacity buffers)
void add_prepare(std::vector<torch::Tensor> in, std::vector<torch::Tensor> work, std::vector<torch::Tensor> db,
                 int64_t m, int64_t nnz) {
  const at::cuda::CUDAGuard guard(in[0].device());
  Add q = add_args(in, work, db, m, nnz);
  launch_coop(k_add_prepare, q, g_add_blocks);
}

void add_commit(std::vector<torch::Tensor> in, std::vector<torch::Tensor> work, std::vector<torch::Tensor> db,
                int64_t m, int64_t nnz) {
  const at::cuda::CUDAGuard guard(in[0].device());
  Add q = add_args(in, work, db, m, nnz);
  int G = (int)std::min<int64_t>((std::max(q.K, q.n2) + NT - 1) / NT, 8192);
  k_add_commit<<<G, NT, 0, at::cuda::getCurrentCUDAStream()>>>(q);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ht_build(torch::Tensor lits, torch::Tensor start, torch::Tensor width, torch::Tensor ht, int64_t lo, int64_t m) {
  const at::cuda::CUDAGuard guard(ht.device());
  CHK(ht);
  if (m <= lo) return;
  int G = (int)std::min<int64_t>((m - lo + NT - 1) / NT, 8192);
  k_ht_build<<<G, NT, 0, at::cuda::getCurrentCUDAStream()>>>(P64(lits), P64(start), P64(width), P64(ht),
                                                              ht.numel(), lo, m);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ------------------------------------------------------------------ counters of new clauses
// False-literal counts of the clauses [m0, m1) in every trail; (b, c) at count >= w-1 are
// candidates, as are the given (owner, id) pairs. Retried by the host if the output overflows.
__global__ void k_init_counts(const i64* lits, const i64* start, const i64* width, const int8_t* assign, int* fcnt,
                              const i64* owners, const i64* ids, i64 K, i64 B, i64 n, i64 M, i64 m0, i64 m1,
                              i64* ob, i64* oc, i64 cap, u64* cnt) {
  i64 tid = (i64)blockIdx.x * blockDim.x + threadIdx.x, nth = (i64)gridDim.x * blockDim.x, kn = m1 - m0;
  for (i64 x = tid; x < B * kn; x += nth) {
    i64 b = x / kn, c = m0 + x % kn, s = start[c], w = width[c];
    int f = 0;
    for (i64 j = 0; j < w; j++) {
      i64 L = lits[s + j];
      f += assign[b * n + (L >> 1)] == (int)(L & 1);
    }
    fcnt[b * M + c] = f;
    if (f >= w - 1) {
      i64 i = (i64)atomicAdd(cnt, 1ULL);
      if (i < cap) { ob[i] = b; oc[i] = c; }
    }
  }
  for (i64 k = tid; k < K; k += nth) {
    i64 i = (i64)atomicAdd(cnt, 1ULL);
    if (i < cap) { ob[i] = owners[k]; oc[i] = ids[k]; }
  }
}

// db: [lits, start, width]; out: [ob, oc, cnt]
void init_counts(std::vector<torch::Tensor> db, torch::Tensor assign, torch::Tensor fcnt, torch::Tensor owners,
                 torch::Tensor ids, int64_t n, int64_t M, int64_t m0, int64_t m1, std::vector<torch::Tensor> out) {
  const at::cuda::CUDAGuard guard(assign.device());
  CHK(owners); CHK(ids);
  for (auto& t : out) CHK(t);
  i64 B = assign.size(0), items = std::max<i64>(B * (m1 - m0), owners.numel());
  if (!items) return;
  int G = (int)std::min<int64_t>((items + NT - 1) / NT, 16384);
  k_init_counts<<<G, NT, 0, at::cuda::getCurrentCUDAStream()>>>(
      P64(db[0]), P64(db[1]), P64(db[2]), assign.data_ptr<int8_t>(), fcnt.data_ptr<int>(), P64(owners), P64(ids),
      owners.numel(), B, n, M, m0, m1, P64(out[0]), P64(out[1]), std::min(out[0].numel(), out[1].numel()),
      (u64*)P64(out[2]));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("propagate", &propagate);
  m.def("bfs", &bfs);
  m.def("backjump", &backjump);
  m.def("analyze", &analyze);
  m.def("add_prepare", &add_prepare);
  m.def("add_commit", &add_commit);
  m.def("init_counts", &init_counts);
  m.def("ht_build", &ht_build);
  m.def("coop_grid", &coop_grid);
}
