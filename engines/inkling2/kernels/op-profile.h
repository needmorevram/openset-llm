// op-profile.h: where a CPU graph's time goes, node by node (GGML_OP_PROFILE=1; unset or 0 = off, one getenv).
// #included into ggml-cpu.c by patches/0001 (copied there by apply.sh).
//
// Thread 0 times every node from the start of its compute to the end of the barrier after it, so a node's time
// includes waiting for the slowest thread and the barrier itself. Times are summed by kind: the op, the weight type
// and shape for MUL_MAT (the type for MUL_MAT_ID), and the node's name with the layer numbers taken out ("ffn_moe_down-#"). At exit the
// table goes to stderr, sorted by time, with the weight bytes each matmul kind read and the rate it read them at
// (MUL_MAT_ID counts only the experts the ids select). The first graph is left out: it runs cold (first touch of
// the caches and buffers) and would inflate every row. GGML_OP_PROFILE=2 also prints each graph's node count.
#pragma once
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define OPP_MAX_ROWS 1024

struct opp_row {
    char      key[112];
    double    us;
    long long calls;
    double    bytes;
};

static struct opp_row opp_rows[OPP_MAX_ROWS];
static int    opp_n_rows;
static int    opp_state = -1;   // -1 unknown, 0 off, 1 on, 2 on + per-graph lines
static long   opp_graphs;
static long   opp_seen;     // graphs seen, the first one included
static long   opp_skip(void);
static double opp_graph_us;

static double opp_now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double) t.tv_sec * 1e6 + (double) t.tv_nsec * 1e-3;
}

static int opp_cmp(const void * a, const void * b) {
    const double x = ((const struct opp_row *) a)->us, y = ((const struct opp_row *) b)->us;
    return x < y ? 1 : x > y ? -1 : 0;
}

static void opp_dump(void) {
    if (opp_graphs == 0) {
        return;
    }
    qsort(opp_rows, (size_t) opp_n_rows, sizeof(opp_rows[0]), opp_cmp);
    double total = 0;
    for (int i = 0; i < opp_n_rows; ++i) {
        total += opp_rows[i].us;
    }
    fprintf(stderr, "\nop profile: %ld graphs, %.3f ms per graph in nodes, %.3f ms per graph in all (thread 0)\n",
            opp_graphs, total / 1e3 / (double) opp_graphs, opp_graph_us / 1e3 / (double) opp_graphs);
    fprintf(stderr, "%-64s %9s %7s %8s %9s %9s %8s\n", "kind", "ms/graph", "%", "n/graph", "us/call", "MB/graph", "GB/s");
    for (int i = 0; i < opp_n_rows; ++i) {
        const struct opp_row * r = &opp_rows[i];
        const double ms = r->us / 1e3 / (double) opp_graphs;
        fprintf(stderr, "%-64s %9.3f %6.1f%% %8.1f %9.2f", r->key, ms, 100.0 * r->us / total,
                (double) r->calls / (double) opp_graphs, r->us / (double) r->calls);
        if (r->bytes > 0) {
            fprintf(stderr, " %9.1f %8.1f", r->bytes / 1e6 / (double) opp_graphs, r->bytes / 1e3 / r->us);
        }
        fprintf(stderr, "\n");
    }
}

static inline int opp_enabled(void) {
    if (opp_state < 0) {
        const char * e = getenv("GGML_OP_PROFILE");
        opp_state = e ? atoi(e) : 0;
        if (opp_state > 0) {
            atexit(opp_dump);
        }
    }
    return opp_state > 0;
}

// the node's name with each run of digits replaced by '#'
static void opp_name(const char * name, char * out, size_t n) {
    size_t o = 0;
    for (const char * p = name; *p && o + 1 < n; ++p) {
        if (*p >= '0' && *p <= '9') {
            if (o == 0 || out[o - 1] != '#') {
                out[o++] = '#';
            }
        } else {
            out[o++] = *p;
        }
    }
    out[o] = 0;
}

static void opp_add_key(const char * key, double us, double bytes);

static void opp_add(const struct ggml_tensor * node, int n_fused, double us) {
    char name[64], key[112];
    opp_name(node->name, name, sizeof(name));
    double bytes = 0;
    const struct ggml_tensor * w = node->src[0];
    if (node->op == GGML_OP_MUL_MAT && w) {
        snprintf(key, sizeof(key), "MUL_MAT %s %lldx%lld [%s]", ggml_type_name(w->type), (long long) w->ne[0],
                 (long long) w->ne[1], name);
        bytes = (double) ggml_nbytes(w);
    } else if (node->op == GGML_OP_MUL_MAT_ID && w) {
        const struct ggml_tensor * ids = node->src[2];
        const double used = ids ? (double) (ids->ne[0] * ids->ne[1]) : (double) w->ne[2];
        snprintf(key, sizeof(key), "MUL_MAT_ID %s [%s]", ggml_type_name(w->type), name);
        bytes = (double) ggml_nbytes(w) * (used < (double) w->ne[2] ? used : (double) w->ne[2]) / (double) w->ne[2];
    } else {
        snprintf(key, sizeof(key), "%s%s [%s]", ggml_op_name(node->op), n_fused > 0 ? " +fused" : "", name);
    }
    opp_add_key(key, us, bytes);
}

static void opp_add_key(const char * key, double us, double bytes) {
    if (opp_seen < opp_skip()) {
        return;   // the first graphs: left out (cold, or still moving pages)
    }
    int i = 0;
    while (i < opp_n_rows && strcmp(opp_rows[i].key, key) != 0) {
        ++i;
    }
    if (i == opp_n_rows) {
        if (opp_n_rows == OPP_MAX_ROWS) {
            i = OPP_MAX_ROWS - 1;
            snprintf(opp_rows[i].key, sizeof(opp_rows[i].key), "(other)");
        } else {
            snprintf(opp_rows[i].key, sizeof(opp_rows[i].key), "%s", key);
            ++opp_n_rows;
        }
    }
    opp_rows[i].us    += us;
    opp_rows[i].calls += 1;
    opp_rows[i].bytes += bytes;
}

// the graphs left out at the start: GGML_OP_PROFILE_SKIP (default 1, the cold first graph)
static long opp_skip(void) {
    static long skip = -1;
    if (skip < 0) {
        const char * e = getenv("GGML_OP_PROFILE_SKIP");
        skip = e ? atol(e) : 1;
    }
    return skip;
}

// called by thread 0 at the end of each graph
static void opp_graph_done(double us, int n_nodes) {
    if (opp_seen++ >= opp_skip()) {
        opp_graph_us += us;
        opp_graphs++;
    }
    if (opp_state == 2) {
        fprintf(stderr, "op profile: graph of %d nodes\n", n_nodes);
    }
}
