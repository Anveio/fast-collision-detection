// Link against FastCollisionC (Metal) or FastCollisionCUDA after building the library.
#include "fast_collision.h"
#include <stdio.h>

// Two 48 x 2 mm triangles cross at their middles. At 1 mm separation each long
// side is within radius of both opposing long sides. No vertex is near the other face.
static void crossed_strips(float pos[18], const float offset[3], float gap) {
    const float xy[6][2] = {
        {-0.024f, -0.001f}, {0.024f, -0.001f}, {-0.024f, 0.001f},
        {-0.001f, -0.024f}, {-0.001f, 0.024f}, {0.001f, -0.024f}
    };
    for (int v = 0; v < 6; ++v) {
        pos[3 * v] = xy[v][0] + offset[0];
        pos[3 * v + 1] = xy[v][1] + offset[1];
        pos[3 * v + 2] = (v < 3 ? 0 : gap) + offset[2];
    }
}

static int long_side(const uint32_t edge[2]) {
    const uint32_t ends[4][2] = {{0, 1}, {1, 2}, {3, 4}, {4, 5}};
    for (int s = 0; s < 4; ++s) {
        if ((edge[0] == ends[s][0] && edge[1] == ends[s][1]) ||
            (edge[0] == ends[s][1] && edge[1] == ends[s][0])) return s;
    }
    return -1;
}

static int matches(FcdDetectStats stats, const uint32_t edge0[], const uint32_t edge1[],
                   const int sides[6], unsigned expected) {
    if (stats.vt_count != 0 || stats.ee_count != expected) return 0;
    unsigned seen = 0;
    for (uint32_t i = 0; i < stats.ee_count; ++i) {
        if (edge0[i] >= 6 || edge1[i] >= 6) return 0;
        int a = sides[edge0[i]], b = sides[edge1[i]];
        int first = a < b ? a : b, second = a < b ? b : a;
        if (first < 0 || first > 1 || second < 2) return 0;
        seen |= 1u << (2 * first + second - 2);
    }
    return seen == (expected ? 0xfu : 0u);
}

int main(void) {
    const uint32_t orders[][6] = {{0, 1, 2, 3, 4, 5}, {3, 4, 5, 0, 1, 2}};
    const float offsets[][3] = {
        {0, 0, 0}, {0.007f, -0.011f, 0.004f},
        {-0.012f, 0.007f, -0.009f}, {0.053f, 0.019f, 0.031f}
    };
    const float radius = 0.0075f;
    // The middle frame also exercises removal of a previously cached pair.
    const float gaps[] = {0.001f, 0.012f, 0.001f};
    unsigned failures = 0;
    for (uint32_t stride = 1; stride <= 2; ++stride) {
        FcdConfig config;
        fcd_default_config(FCD_BACKEND_ST_KNN, radius, &config);
        config.hash_stride = stride;
        config.max_ee_pairs = 24;
        for (size_t order = 0; order < sizeof orders / sizeof orders[0]; ++order) {
            float pos[18];
            crossed_strips(pos, offsets[0], gaps[0]);
            FcdDetector* detector = fcd_create(pos, 6, orders[order], 2, &config);
            if (!detector || fcd_edge_count(detector) != 6) return 2;
            uint32_t edges[12];
            int sides[6];
            fcd_get_edges(detector, edges);
            for (int e = 0; e < 6; ++e) sides[e] = long_side(&edges[2 * e]);
            for (size_t offset = 0; offset < sizeof offsets / sizeof offsets[0]; ++offset) {
                fcd_reset(detector);
                for (size_t frame = 0; frame < sizeof gaps / sizeof gaps[0]; ++frame) {
                    uint32_t edge0[24], edge1[24];
                    FcdDetectStats stats;
                    const unsigned expected = gaps[frame] < radius ? 4u : 0u;
                    crossed_strips(pos, offsets[offset], gaps[frame]);
                    if (fcd_detect(detector, pos, radius, NULL, NULL, edge0, edge1, &stats) != 0) return 2;
                    if (!matches(stats, edge0, edge1, sides, expected)) {
                        fprintf(stderr, "stride %u, order %zu, offset %zu, frame %zu: incorrect pair set "
                                "(expected 0 VT, %u EE; got %u VT, %u EE)\n",
                                stride, order, offset, frame, expected, stats.vt_count, stats.ee_count);
                        ++failures;
                    }
                }
            }
            fcd_destroy(detector);
        }
    }
    return failures != 0;
}
