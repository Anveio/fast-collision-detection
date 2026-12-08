// Build the shared library first, then link this C99 test against FastCollisionC
// (Metal) or FastCollisionCUDA. The fourth vertex is the only possible VT query.
#include "fast_collision.h"
#include <stdio.h>

int main(void) {
    const float rest[] = {-0.04f, -0.03f, 0, 0.04f, -0.03f, 0, 0.02f, 0.04f, 0, 0, 0, 0};
    const uint32_t orders[][3] = {
        {0, 1, 2}, {1, 2, 0}, {2, 0, 1}, {0, 2, 1}, {2, 1, 0}, {1, 0, 2}
    };
    // The first two corners coincide at the origin. Coordinates below are in mm.
    const struct { float tipX, tipY, probeX, probeY, probeZ; uint32_t expected; } cases[] = {
        {20, 0, 8, 0, 1, 1},    // 1 mm above the segment
        {20, 0, 8, 0, 4, 0},    // outside the 3 mm radius
        {20, 0, 21, 0, 0, 1},   // within radius of the end
        {20, 0, 24, 0, 0, 0},   // beyond the end
        {16, 12, 8, 6, 1, 1},   // oblique segment
        {16, 12, 8, 6, 4, 0},
        {0, 0, 0, 0, 1, 1},     // all three corners coincide
        {0, 0, 0, 0, 4, 0}
    };
    const float radius = 0.003f;
    unsigned failures = 0;
    for (int backend = FCD_BACKEND_ST_KNN; backend <= FCD_BACKEND_BVH8; ++backend) {
        FcdConfig config;
        fcd_default_config((FcdBackend)backend, radius, &config);
        config.hash_stride = 1;
        for (size_t i = 0; i < sizeof orders / sizeof orders[0]; ++i) {
            FcdDetector* detector = fcd_create(rest, 4, orders[i], 1, &config);
            if (!detector) return 2;
            for (size_t j = 0; j < sizeof cases / sizeof cases[0]; ++j) {
                float pos[] = {0, 0, 0, 0, 0, 0, cases[j].tipX * 0.001f, cases[j].tipY * 0.001f, 0,
                               cases[j].probeX * 0.001f, cases[j].probeY * 0.001f, cases[j].probeZ * 0.001f};
                FcdDetectStats stats;
                fcd_reset(detector);
                if (fcd_detect(detector, pos, radius, NULL, NULL, NULL, NULL, &stats) != 0) return 2;
                if (stats.vt_count != cases[j].expected) {
                    fprintf(stderr, "backend %d, order %zu, case %zu: expected %u VT pairs, got %u\n",
                            backend, i, j, cases[j].expected, stats.vt_count);
                    ++failures;
                }
            }
            fcd_destroy(detector);
        }
    }
    return failures != 0;
}
