// ink2-fuse.inc: chains of small Inkling 2 ops run as one CPU node while decoding one token (GGML_INK2_FUSE, default
// 1; 0 = off). #included into ggml-cpu.c by patches/0003 (copied there by apply.sh).
//
// Decoding, the graph has ~5,000 nodes per token and each one ends with a barrier of all threads; most of them work on
// one row of 2,304 floats, so they cost their barrier and little else. The CUDA backend fuses the same chains
// (upstream #33060). Here a fused chain runs exactly the float operations its unfused nodes would, in the same order,
// with the same functions (ggml_vec_dot_f32, tanhf, the RMS norm's double sum): the output is bit-identical. What goes
// away is the barriers that guarded data the next step reads only from its own thread.
//
// One token only: with more, the unfused F32 matmuls go through llamafile's sgemm, whose sums are ordered differently.

static int ink2_fuse_on(void) {
    static int on = -1;
    if (on < 0) {
        const char * e = getenv("GGML_INK2_FUSE");
        on = e ? atoi(e) : 1;
    }
    return on;
}

static inline bool ink2_overlap(const struct ggml_tensor * a, const struct ggml_tensor * b) {
    const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// rows [i0, i1) of n split over the threads, contiguous
static inline void ink2_range(int64_t n, int ith, int nth, int64_t * i0, int64_t * i1) {
    *i0 = n * ith / nth;
    *i1 = n * (ith + 1) / nth;
}

// ggml_compute_forward_rms_norm_f32 for one row, the same operations in the same order
static void ink2_rms_norm_row(int64_t n, const float * x, float * y, float eps) {
    ggml_float sum = 0.0;
    for (int64_t i = 0; i < n; i++) {
        sum += (ggml_float)(x[i] * x[i]);
    }
    const float mean  = sum/n;
    const float scale = 1.0f/sqrtf(mean + eps);
    memcpy(y, x, n * sizeof(float));
    ggml_vec_scale_f32(n, y, scale);
}

// ---------------------------------------------------------------------------------------------------- loop controller
// control(cur, msg) = (cur - tanh(Wf.d)*cur) + tanh(Wg.d)*msg, d = Wd.rms_norm([cur; msg]), all F32 (inkling2.cpp):
//   CONCAT(cur, msg) -> RMS_NORM -> RESHAPE -> MUL_MAT(Wd) -> MUL_MAT(Wf) -> TANH -> MUL(cur) -> SUB(cur),
//   MUL_MAT(Wg) -> TANH -> MUL(msg) -> ADD
// 12 nodes and 12 barriers become 3 barriers: the norms, then d, then each thread's rows of the output from start to end.

// each product and sum rounded on its own, as the unfused MUL, SUB and ADD nodes do: no FMA contraction here
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
static void ink2_ctrl_rows(int64_t i0, int64_t i1, int64_t rank, const char * wf, size_t nbf, const char * wg, size_t nbg,
                           const float * d, const float * cur, const float * msg, float * dst) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    for (int64_t i = i0; i < i1; ++i) {
        float f, g;
        ggml_vec_dot_f32((int) rank, &f, 0, (const float *) (wf + i * nbf), 0, d, 0, 1);
        ggml_vec_dot_f32((int) rank, &g, 0, (const float *) (wg + i * nbg), 0, d, 0, 1);
        const float forget = tanhf(f);
        const float gain   = tanhf(g);
        const float kept   = forget * cur[i];
        const float rest   = cur[i] - kept;
        const float added  = gain * msg[i];
        dst[i] = rest + added;
    }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

// the chain at node i, or 0; the checks only, so that other code can tell where a fused chain starts
static int ink2_match_loop_ctrl(const struct ggml_cgraph * cgraph, int i) {
    static const enum ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_SUB, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
    };
    const int n = (int) (sizeof(ops) / sizeof(ops[0]));
    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    struct ggml_tensor * const * nd = cgraph->nodes + i;
    for (int k = 0; k < n; ++k) {
        if (nd[k]->op != ops[k]) {
            return 0;
        }
    }
    const struct ggml_tensor * cc = nd[0];
    if (ggml_get_op_params_i32(cc, 0) != 1 || cc->src[0]->op != GGML_OP_RESHAPE || cc->src[1]->op != GGML_OP_RESHAPE) {
        return 0;
    }
    const struct ggml_tensor * cur  = cc->src[0]->src[0];
    const struct ggml_tensor * msg  = cc->src[1]->src[0];
    const struct ggml_tensor * down = nd[3];
    const struct ggml_tensor * wd   = down->src[0];
    const struct ggml_tensor * wf   = nd[4]->src[0];
    const struct ggml_tensor * wg   = nd[8]->src[0];
    struct ggml_tensor *       dst  = nd[11];
    if (nd[1]->src[0] != cc || nd[2]->src[0] != nd[1] || down->src[1] != nd[2] || nd[4]->src[1] != down ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_TANH || nd[5]->src[0] != nd[4] ||
        nd[6]->src[0] != nd[5] || nd[6]->src[1] != cur || nd[7]->src[0] != cur || nd[7]->src[1] != nd[6] ||
        nd[8]->src[1] != down || ggml_get_unary_op(nd[9]) != GGML_UNARY_OP_TANH || nd[9]->src[0] != nd[8] ||
        nd[10]->src[0] != nd[9] || nd[10]->src[1] != msg || dst->src[0] != nd[7] || dst->src[1] != nd[10]) {
        return 0;
    }
    const int64_t ne   = cur->ne[0];
    const int64_t rank = wd->ne[1];
    // one token, everything F32 and contiguous, the shapes inkling2.cpp builds
    if (ggml_nrows(cur) != 1 || !ggml_are_same_shape(cur, msg) || !ggml_are_same_shape(cur, dst) ||
        !ggml_is_contiguous(cur) || !ggml_is_contiguous(msg) || !ggml_is_contiguous(dst) ||
        !ggml_is_contiguous(nd[1]) || !ggml_is_contiguous(down) || ggml_nelements(down) != rank ||
        wd->ne[0] != 2 * ne || wf->ne[0] != rank || wg->ne[0] != rank || wf->ne[1] != ne || wg->ne[1] != ne ||
        ggml_nrows(wd) != rank || ggml_nrows(wf) != ne || ggml_nrows(wg) != ne) {
        return 0;
    }
    const struct ggml_tensor * f32s[] = { cur, msg, wd, wf, wg, nd[1], down, dst };
    for (size_t k = 0; k < sizeof(f32s) / sizeof(f32s[0]); ++k) {
        if (f32s[k]->type != GGML_TYPE_F32 || f32s[k]->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    // the norms and d are written to their own nodes, which the rest of the graph does not read (checked here); the
    // output must not share memory with d, which is still being read while the output rows are written
    const int outs[] = { i + 1, i + 3, i + n - 1 };   // node indices in the graph
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, outs, 3) || ink2_overlap(dst, down) || ink2_overlap(nd[1], cur) ||
        ink2_overlap(nd[1], msg)) {
        return 0;
    }
    return n;
}

static int ink2_try_loop_ctrl(const struct ggml_cgraph * cgraph, int i, const struct ggml_compute_params * params) {
    const int n = ink2_match_loop_ctrl(cgraph, i);
    if (n == 0) {
        return 0;
    }
    struct ggml_tensor * const * nd = cgraph->nodes + i;
    const struct ggml_tensor * cur  = nd[0]->src[0]->src[0];
    const struct ggml_tensor * msg  = nd[0]->src[1]->src[0];
    const struct ggml_tensor * down = nd[3];
    const struct ggml_tensor * wd   = down->src[0];
    const struct ggml_tensor * wf   = nd[4]->src[0];
    const struct ggml_tensor * wg   = nd[8]->src[0];
    struct ggml_tensor *       dst  = nd[11];
    const int64_t ne   = cur->ne[0];
    const int64_t rank = wd->ne[1];

    const int ith = params->ith, nth = params->nth;
    float eps;
    memcpy(&eps, nd[1]->op_params, sizeof(float));
    float * gate = (float *) nd[1]->data;   // [norm(cur), norm(msg)]
    for (int r = ith; r < 2; r += nth) {
        ink2_rms_norm_row(ne, (const float *) (r == 0 ? cur : msg)->data, gate + r * ne, eps);
    }
    ggml_barrier(params->threadpool);

    int64_t j0, j1;
    ink2_range(rank, ith, nth, &j0, &j1);
    for (int64_t j = j0; j < j1; ++j) {
        ggml_vec_dot_f32((int) (2 * ne), (float *) down->data + j, 0, (const float *) ((const char *) wd->data + j * wd->nb[1]),
                         0, gate, 0, 1);
    }
    ggml_barrier(params->threadpool);

    int64_t r0, r1;
    ink2_range(ne, ith, nth, &r0, &r1);
    ink2_ctrl_rows(r0, r1, rank, (const char *) wf->data, wf->nb[1], (const char *) wg->data, wg->nb[1],
                   (const float *) down->data, (const float *) cur->data, (const float *) msg->data, (float *) dst->data);
    return n - 1;
}

// the number of nodes of the fused chain that starts at node i, or 0 (no ops run)
static int ink2_match(const struct ggml_cgraph * cgraph, int i) {
    if (!ink2_fuse_on()) {
        return 0;
    }
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_CONCAT: return ink2_match_loop_ctrl(cgraph, i);
        default:             return 0;
    }
}

// all Inkling 2 fusions; returns the number of nodes consumed after node i, or 0
static int ink2_try_fuse(const struct ggml_cgraph * cgraph, int i, const struct ggml_compute_params * params) {
    if (!ink2_fuse_on()) {
        return 0;
    }
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_CONCAT: return ink2_try_loop_ctrl(cgraph, i, params);
        default:             return 0;
    }
}
