// decode-mm.inc: one-token MUL_MAT and MUL_MAT_ID with the activation quantized by every thread into its own buffer
// (GGML_DECODE_MM, default 1; 0 = off). #included into ggml-cpu.c by patches/0004 (copied there by apply.sh).
//
// Upstream quantizes the activation (src1, F32 -> the weights' vec_dot type) once per matmul into the shared work
// buffer, every thread a slice of it, then a barrier, then every thread reads all of it for every weight row. That
// buffer is written anew by all threads at every matmul, and reading it back costs far more than computing it: on a
// dual-socket Xeon Gold 6152, a graph of one-token Q8_0 matmuls (2304 -> 3072) read its weights at 44.8 GB/s with
// 22 threads over both sockets, and at 98.3 GB/s with the activation quantized beforehand (one socket, 11 threads:
// 46.6 and 55.8 GB/s). Here every thread quantizes the whole activation (one row: about a microsecond) into a buffer
// of its own, so nothing is shared, and computes an equal, fixed share of the rows: no shared chunk counter and no
// barrier before the compute. Quantizing a block gives the same bytes whichever thread does it, and every output is
// the same vec_dot of the same row and activation as upstream's: bit-identical.
//
// The rows are split evenly by thread (thread i: rows [n*i/nth, n*(i+1)/nth)), so with the threads of each socket
// numbered together, each socket reads one contiguous part of every matrix.

static int dmm_on(void) {
    static int on = -1;
    if (on < 0) {
        const char * e = getenv("GGML_DECODE_MM");
        on = e ? atoi(e) : 1;
    }
    return on;
}

// this thread's buffer, at least n bytes (allocated and first touched by the thread: on its own NUMA node)
static void * dmm_buf(size_t n) {
    static _Thread_local void * buf = NULL;
    static _Thread_local size_t cap = 0;
    if (n > cap) {
        free(buf);
        buf = NULL;
        cap = 0;
        GGML_ASSERT(posix_memalign(&buf, 64, n) == 0);
        cap = n;
    }
    return buf;
}

// ---------------------------------------------------------------------------------------- weights next to their thread
// GGML_DECODE_MM_PLACE (default 1; 0 = off): the first time a thread computes its rows of a weight matrix (of one
// expert, for MUL_MAT_ID), it moves the whole pages of those rows to its own NUMA node (mbind, MPOL_MF_MOVE). No other
// thread reads them, so no one waits for it; pages shared with the neighbouring thread's rows stay where they are. On
// one socket every page already is on the threads' node and nothing moves. With the threads of each socket numbered
// together (OMP_PLACES), each socket ends up holding the part of every matrix its threads read. Pages that cannot
// move (a file mapping another process shares) stay where they are: only the speed depends on this, never the result.
#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

static int dmm_place_on(void) {
    static int on = -1;
    if (on < 0) {
        const char * e = getenv("GGML_DECODE_MM_PLACE");
        on = e ? atoi(e) : 1;
    }
    return on;
}

#define DMM_SEEN_CAP 32768   // per thread: the row ranges placed so far (dense matrices + the experts in use)

static bool dmm_seen(const void * key) {
    static _Thread_local const void ** set = NULL;
    static _Thread_local int n = 0;
    if (!set) {
        set = (const void **) calloc(DMM_SEEN_CAP, sizeof(void *));
        if (!set) {
            return true;   // no memory for the record: do not place
        }
    }
    if (n >= DMM_SEEN_CAP / 2) {
        return true;       // the record is full: leave the rest where it is
    }
    size_t h = ((uintptr_t) key >> 6) * 0x9E3779B97F4A7C15ull;
    for (size_t i = h % DMM_SEEN_CAP;; i = (i + 1) % DMM_SEEN_CAP) {
        if (set[i] == key) {
            return true;
        }
        if (!set[i]) {
            set[i] = key;
            ++n;
            return false;
        }
    }
}

static void dmm_place(const void * base, size_t row_bytes, int64_t r0, int64_t r1) {
#if defined(__linux__) && defined(SYS_mbind) && defined(SYS_getcpu)
    if (!dmm_place_on() || r1 <= r0) {
        return;
    }
    const char * start = (const char *) base + r0 * row_bytes;
    if (dmm_seen(start)) {
        return;
    }
    unsigned cpu = 0, node = 0;
    if (syscall(SYS_getcpu, &cpu, &node, NULL) != 0 || node >= 64) {
        return;
    }
    const uintptr_t pg = 4096;
    const uintptr_t a = ((uintptr_t) start + pg - 1) & ~(pg - 1);
    const uintptr_t b = ((uintptr_t) base + r1 * row_bytes) & ~(pg - 1);
    if (b > a) {
        unsigned long mask = 1ul << node;
        syscall(SYS_mbind, (void *) a, b - a, 2 /* MPOL_BIND */, &mask, 64, 2 /* MPOL_MF_MOVE */);   // best effort
    }
#else
    (void) base; (void) row_bytes; (void) r0; (void) r1;
#endif
}

// the conditions both paths share: F32 activation of one token, a quantized (or BF16/F16) vec_dot type, one row per
// vec_dot call; the same on every thread, so all of them take the same path
static bool dmm_eligible(const struct ggml_compute_params * params, const struct ggml_tensor * src0, const struct ggml_tensor * src1) {
    const enum ggml_type vdt = type_traits_cpu[src0->type].vec_dot_type;
    return dmm_on() && !params->use_ref && src1->type == GGML_TYPE_F32 && vdt != GGML_TYPE_F32 &&
           type_traits_cpu[src0->type].nrows == 1 && src1->nb[0] == sizeof(float) && ggml_is_contiguous_rows(src1) &&
           src0->ne[3] == 1 && src1->ne[3] == 1;
}

// MUL_MAT, one token: true when computed here (the caller still applies the scale step, as upstream does)
static bool dmm_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    if (!dmm_eligible(params, src0, src1) || src1->ne[1] != 1 || src1->ne[2] != 1 || src0->ne[2] != 1) {
        return false;
    }
    const enum ggml_type vdt = type_traits_cpu[src0->type].vec_dot_type;
    const size_t row_size = ggml_row_size(vdt, src1->ne[0]);
    void * y = dmm_buf(row_size);
    type_traits_cpu[vdt].from_float((const float *) src1->data, y, src1->ne[0]);

    struct ggml_compute_params p = *params;
    p.wdata = y;
    p.wsize = row_size;
    const int64_t nr = dst->ne[0];
    const int64_t r0 = nr * params->ith / params->nth, r1 = nr * (params->ith + 1) / params->nth;
    dmm_place(src0->data, src0->nb[1], r0, r1);
    ggml_compute_forward_mul_mat_one_chunk(&p, dst, src0->type, 1, r0, r1, 0, 1);
    return true;
}

// MUL_MAT_ID, one token: for each chosen expert, rows of that expert times the activation row it reads
static bool dmm_mul_mat_id(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * ids  = dst->src[2];
    if (!dmm_eligible(params, src0, src1) || ids->ne[1] != 1 || src1->ne[2] != 1 || ids->type != GGML_TYPE_I32 ||
        dst->nb[0] != sizeof(float)) {
        return false;
    }
    const enum ggml_type vdt = type_traits_cpu[src0->type].vec_dot_type;
    const int64_t ne00 = src0->ne[0], ne01 = src0->ne[1], ne10 = src1->ne[0], ne11 = src1->ne[1];
    const size_t row_size = ggml_row_size(vdt, ne10);
    char * y = (char *) dmm_buf(row_size * ne11);
    for (int64_t i11 = 0; i11 < ne11; ++i11) {
        type_traits_cpu[vdt].from_float((const float *) ((const char *) src1->data + i11 * src1->nb[1]), y + i11 * row_size, ne10);
    }

    ggml_vec_dot_t const vec_dot = type_traits_cpu[src0->type].vec_dot;
    const int64_t r0 = ne01 * params->ith / params->nth, r1 = ne01 * (params->ith + 1) / params->nth;
    for (int64_t id = 0; id < ids->ne[0]; ++id) {
        const int32_t e = *(const int32_t *) ((const char *) ids->data + id * ids->nb[0]);
        float * d = (float *) ((char *) dst->data + id * dst->nb[1]);
        if (e < 0) {   // upstream writes zeros for an unused slot
            memset(d + r0, 0, (r1 - r0) * sizeof(float));
            continue;
        }
        GGML_ASSERT(e < src0->ne[2]);
        const char * w = (const char *) src0->data + e * src0->nb[2];
        const char * yy = y + (id % ne11) * row_size;
        dmm_place(w, src0->nb[1], r0, r1);
        for (int64_t r = r0; r < r1; ++r) {
            vec_dot((int) ne00, &d[r], 0, w + r * src0->nb[1], 0, yy, 0, 1);
        }
    }
    return true;
}
