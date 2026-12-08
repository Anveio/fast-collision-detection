// Standalone reference benchmark for upstream GIPC Morton LBVH (KemengHuang/GPU_IPC, MPL-2.0).
// Compiles directly against upstream GPU_IPC/mlbvh.cu and GPU_IPC/cuda_cub_wrappers.cu with ZERO
// modifications to upstream code, running the exact 9 Suite v2 cloth self-collision trajectories.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "mlbvh.cuh"

struct Scenario {
    std::string name;
    std::vector<float> restPos;
    std::vector<uint32_t> faces;
    float queryRadius = 0.0075f;
    int steps = 30;
    std::function<std::vector<float>(int)> makeFrame;
};

static std::pair<std::vector<float>, std::vector<uint32_t>> makeTwoLayerCloth(
    int gridN, float size = 0.6f, float gap = 0.0045f
) {
    std::vector<float> pos;
    std::vector<uint32_t> faces;
    const int vertsPerLayer = gridN * gridN;
    pos.reserve(static_cast<size_t>(vertsPerLayer) * 2 * 3);
    faces.reserve(static_cast<size_t>(gridN - 1) * (gridN - 1) * 4 * 3);
    for (int layer = 0; layer < 2; ++layer) {
        const float yBase = static_cast<float>(layer) * gap;
        for (int j = 0; j < gridN; ++j) {
            for (int i = 0; i < gridN; ++i) {
                const float u = static_cast<float>(i) / static_cast<float>(gridN - 1) - 0.5f;
                const float v = static_cast<float>(j) / static_cast<float>(gridN - 1) - 0.5f;
                pos.push_back(u * size);
                pos.push_back(yBase);
                pos.push_back(v * size);
            }
        }
        const uint32_t vOff = static_cast<uint32_t>(layer * vertsPerLayer);
        for (int j = 0; j < gridN - 1; ++j) {
            for (int i = 0; i < gridN - 1; ++i) {
                const uint32_t a = vOff + static_cast<uint32_t>(j * gridN + i);
                const uint32_t b = a + 1u;
                const uint32_t c = a + static_cast<uint32_t>(gridN);
                const uint32_t d = c + 1u;
                faces.insert(faces.end(), {a, c, b, b, c, d});
            }
        }
    }
    return {std::move(pos), std::move(faces)};
}

static std::pair<std::vector<float>, std::vector<uint32_t>> makeSingleLayerCloth(
    int gridN, float size = 0.6f
) {
    std::vector<float> pos;
    std::vector<uint32_t> faces;
    pos.reserve(static_cast<size_t>(gridN) * gridN * 3);
    faces.reserve(static_cast<size_t>(gridN - 1) * (gridN - 1) * 2 * 3);
    for (int j = 0; j < gridN; ++j) {
        for (int i = 0; i < gridN; ++i) {
            const float u = static_cast<float>(i) / static_cast<float>(gridN - 1) - 0.5f;
            const float v = static_cast<float>(j) / static_cast<float>(gridN - 1) - 0.5f;
            pos.push_back(u * size);
            pos.push_back(0.0f);
            pos.push_back(v * size);
        }
    }
    for (int j = 0; j < gridN - 1; ++j) {
        for (int i = 0; i < gridN - 1; ++i) {
            const uint32_t a = static_cast<uint32_t>(j * gridN + i);
            const uint32_t b = a + 1u;
            const uint32_t c = a + static_cast<uint32_t>(gridN);
            const uint32_t d = c + 1u;
            faces.insert(faces.end(), {a, c, b, b, c, d});
        }
    }
    return {std::move(pos), std::move(faces)};
}

static std::vector<Scenario> makeScenarios() {
    const float dt = 1.0f / 300.0f;
    std::vector<Scenario> out;

    // S1: 8K Two-Layer Shear
    auto [r8, f8] = makeTwoLayerCloth(64, 0.6f, 0.0045f);
    out.push_back(Scenario{
        "8K Two-Layer Shear", r8, f8, 0.0075f, 30,
        [r8, dt](int step) {
            std::vector<float> p = r8;
            const float t = static_cast<float>(step) * dt;
            const int n = 64 * 64;
            for (int layer = 0; layer < 2; ++layer) {
                const float sign = (layer == 0) ? 1.0f : -1.0f;
                for (int idx = 0; idx < n; ++idx) {
                    const int v = layer * n + idx;
                    const float x = r8[v * 3], z = r8[v * 3 + 2];
                    p[v * 3 + 0] = x + sign * 0.15f * t;
                    p[v * 3 + 1] = r8[v * 3 + 1] + 0.0032f * std::sin(12.0f * x + 18.0f * t * sign) * std::cos(10.0f * z);
                    p[v * 3 + 2] = z + sign * 0.08f * std::sin(6.0f * t);
                }
            }
            return p;
        }
    });

    // S2: 8K Folding Impact
    out.push_back(Scenario{
        "8K Folding Impact", r8, f8, 0.0075f, 30,
        [r8, dt](int step) {
            std::vector<float> p = r8;
            const float t = static_cast<float>(step) * dt;
            const int n = 64 * 64;
            const float drop = std::max(0.0f, 0.016f - 0.35f * t);
            for (int idx = 0; idx < n; ++idx) {
                const int v = n + idx;
                const float x = r8[v * 3], z = r8[v * 3 + 2];
                p[v * 3 + 1] = r8[v * 3 + 1] + drop + 0.0022f * std::sin(14.0f * x + 22.0f * t) * std::cos(10.0f * z);
            }
            return p;
        }
    });

    // S3: 8K Single-Layer Fold
    auto [rFold, fFold] = makeSingleLayerCloth(90, 0.6f);
    out.push_back(Scenario{
        "8K Single-Layer Fold", rFold, fFold, 0.0075f, 30,
        [rFold, dt](int step) {
            std::vector<float> p = rFold;
            const float t = static_cast<float>(step) * dt;
            const int vCnt = 90 * 90;
            const float bendR = 0.0022f;
            const float slide = 0.06f * std::sin(10.0f * t);
            const float pi = 3.14159265358979323846f;
            for (int v = 0; v < vCnt; ++v) {
                const float x = rFold[v * 3], z = rFold[v * 3 + 2];
                if (x < -bendR) {
                    p[v * 3 + 0] = -x - bendR;
                    p[v * 3 + 1] = 0.0f;
                } else if (x <= bendR) {
                    const float ang = ((x + bendR) / (2.0f * bendR)) * pi;
                    p[v * 3 + 0] = -std::sin(ang) * bendR;
                    p[v * 3 + 1] = (1.0f - std::cos(ang)) * bendR;
                } else {
                    p[v * 3 + 0] = (x - bendR) + slide;
                    p[v * 3 + 1] = 2.0f * bendR + 0.0018f * std::sin(14.0f * x + 16.0f * t) * std::cos(10.0f * z);
                }
                p[v * 3 + 2] = z;
            }
            return p;
        }
    });

    // S4: 8K Rotated Crossing
    auto [rRotBase, fRot] = makeTwoLayerCloth(64, 0.42f, 0.0032f);
    const float cosA = 0.70710678f, sinA = 0.70710678f;
    const float cosB = 0.86602540f, sinB = 0.5f;
    auto rotPoint = [cosA, sinA, cosB, sinB](float x, float y, float z, float& ox, float& oy, float& oz) {
        const float x1 = x * cosA - y * sinA;
        const float y1 = x * sinA + y * cosA;
        const float y2 = y1 * cosB - z * sinB;
        const float z2 = y1 * sinB + z * cosB;
        ox = x1; oy = y2; oz = z2;
    };
    std::vector<float> rRot = rRotBase;
    for (size_t v = 0; v < rRotBase.size() / 3; ++v) {
        rotPoint(rRotBase[v * 3], rRotBase[v * 3 + 1], rRotBase[v * 3 + 2],
                 rRot[v * 3], rRot[v * 3 + 1], rRot[v * 3 + 2]);
    }
    out.push_back(Scenario{
        "8K Rotated Crossing", rRot, fRot, 0.0050f, 30,
        [rRotBase, rRot, dt, rotPoint](int step) {
            std::vector<float> p = rRot;
            const float t = static_cast<float>(step) * dt;
            const int n = 64 * 64;
            for (int layer = 0; layer < 2; ++layer) {
                const float sign = (layer == 0) ? 1.0f : -1.0f;
                for (int idx = 0; idx < n; ++idx) {
                    const int v = layer * n + idx;
                    const float bx = rRotBase[v * 3], by = rRotBase[v * 3 + 1], bz = rRotBase[v * 3 + 2];
                    const float lx = bx + sign * 0.24f * t;
                    const float ly = by + 0.0022f * std::sin(18.0f * bx + 26.0f * t * sign) * std::cos(14.0f * bz);
                    const float lz = bz - sign * 0.16f * t;
                    rotPoint(lx, ly, lz, p[v * 3], p[v * 3 + 1], p[v * 3 + 2]);
                }
            }
            return p;
        }
    });

    // S5: 32K Two-Layer Shear
    auto [r32, f32] = makeTwoLayerCloth(128, 0.6f, 0.0045f);
    out.push_back(Scenario{
        "32K Two-Layer Shear", r32, f32, 0.0075f, 25,
        [r32, dt](int step) {
            std::vector<float> p = r32;
            const float t = static_cast<float>(step) * dt;
            const int n = 128 * 128;
            for (int layer = 0; layer < 2; ++layer) {
                const float sign = (layer == 0) ? 1.0f : -1.0f;
                for (int idx = 0; idx < n; ++idx) {
                    const int v = layer * n + idx;
                    const float x = r32[v * 3], z = r32[v * 3 + 2];
                    p[v * 3 + 0] = x + sign * 0.15f * t;
                    p[v * 3 + 1] = r32[v * 3 + 1] + 0.0032f * std::sin(12.0f * x + 18.0f * t * sign) * std::cos(10.0f * z);
                    p[v * 3 + 2] = z + sign * 0.08f * std::sin(6.0f * t);
                }
            }
            return p;
        }
    });

    // S6: 32K Single-Layer Fold
    auto [rFold32, fFold32] = makeSingleLayerCloth(180, 0.6f);
    out.push_back(Scenario{
        "32K Single-Layer Fold", rFold32, fFold32, 0.0075f, 25,
        [rFold32, dt](int step) {
            std::vector<float> p = rFold32;
            const float t = static_cast<float>(step) * dt;
            const int vCnt = 180 * 180;
            const float bendR = 0.0022f;
            const float slide = 0.06f * std::sin(10.0f * t);
            const float pi = 3.14159265358979323846f;
            for (int v = 0; v < vCnt; ++v) {
                const float x = rFold32[v * 3], z = rFold32[v * 3 + 2];
                if (x < -bendR) {
                    p[v * 3 + 0] = -x - bendR;
                    p[v * 3 + 1] = 0.0f;
                } else if (x <= bendR) {
                    const float ang = ((x + bendR) / (2.0f * bendR)) * pi;
                    p[v * 3 + 0] = -std::sin(ang) * bendR;
                    p[v * 3 + 1] = (1.0f - std::cos(ang)) * bendR;
                } else {
                    p[v * 3 + 0] = (x - bendR) + slide;
                    p[v * 3 + 1] = 2.0f * bendR + 0.0018f * std::sin(14.0f * x + 16.0f * t) * std::cos(10.0f * z);
                }
                p[v * 3 + 2] = z;
            }
            return p;
        }
    });

    // S7: 8K Tight Twist
    out.push_back(Scenario{
        "8K Tight Twist", rFold, fFold, 0.0075f, 30,
        [rFold, dt](int step) {
            std::vector<float> p = rFold;
            const float t = static_cast<float>(step) * dt;
            const int vCnt = 90 * 90;
            const float twistRate = 14.0f * t;
            for (int v = 0; v < vCnt; ++v) {
                const float x = rFold[v * 3], z = rFold[v * 3 + 2];
                const float u = (x + 0.3f) / 0.15f;
                const int pleat = std::min(3, std::max(0, static_cast<int>(std::floor(u))));
                const float frac = u - static_cast<float>(pleat);
                const float localX = (((pleat & 1) == 0) ? (frac - 0.5f) : (0.5f - frac)) * 0.14f;
                const float localY = (static_cast<float>(pleat) - 1.5f) * 0.0038f + 0.0012f * std::sin(20.0f * z + 15.0f * t);
                const float ang = twistRate * (z / 0.3f);
                const float c = std::cos(ang), s = std::sin(ang);
                const float pinch = 1.0f - 0.18f * (1.0f - (z / 0.3f) * (z / 0.3f)) * std::min(1.0f, t * 10.0f);
                p[v * 3 + 0] = (c * localX - s * localY) * pinch;
                p[v * 3 + 1] = (s * localX + c * localY) * pinch;
                p[v * 3 + 2] = z;
            }
            return p;
        }
    });

    // S8: 8K Fast Flick
    out.push_back(Scenario{
        "8K Fast Flick", r8, f8, 0.0075f, 30,
        [r8, dt](int step) {
            std::vector<float> p = r8;
            const float t = static_cast<float>(step) * dt;
            const int n = 64 * 64;
            for (int layer = 0; layer < 2; ++layer) {
                const float sign = (layer == 0) ? 1.0f : -1.0f;
                for (int idx = 0; idx < n; ++idx) {
                    const int v = layer * n + idx;
                    const float x = r8[v * 3], z = r8[v * 3 + 2];
                    p[v * 3 + 0] = x + sign * 1.2f * t;
                    p[v * 3 + 1] = r8[v * 3 + 1] + 0.0030f * std::sin(16.0f * x + 65.0f * t * sign) * std::cos(12.0f * z);
                    p[v * 3 + 2] = z + sign * 0.45f * std::sin(28.0f * t);
                }
            }
            return p;
        }
    });

    // S9: Coarse X-Crossing
    auto [rCoarse, fCoarse] = makeTwoLayerCloth(24, 0.6f, 0.0035f);
    out.push_back(Scenario{
        "Coarse X-Crossing", rCoarse, fCoarse, 0.0075f, 30,
        [rCoarse, dt](int step) {
            std::vector<float> p = rCoarse;
            const float t = static_cast<float>(step) * dt;
            const int n = 24 * 24;
            const float c45 = 0.70710678f, s45 = 0.70710678f;
            for (int layer = 0; layer < 2; ++layer) {
                for (int idx = 0; idx < n; ++idx) {
                    const int v = layer * n + idx;
                    const float x = rCoarse[v * 3], z = rCoarse[v * 3 + 2];
                    if (layer == 0) {
                        p[v * 3 + 0] = x + 0.18f * t;
                        p[v * 3 + 1] = rCoarse[v * 3 + 1] + 0.0016f * std::sin(10.0f * x + 16.0f * t);
                        p[v * 3 + 2] = z;
                    } else {
                        const float rx = c45 * x - s45 * z;
                        const float rz = s45 * x + c45 * z;
                        p[v * 3 + 0] = rx - 0.18f * t;
                        p[v * 3 + 1] = rCoarse[v * 3 + 1] + 0.0016f * std::cos(10.0f * rz - 16.0f * t);
                        p[v * 3 + 2] = rz;
                    }
                }
            }
            return p;
        }
    });

    return out;
}

static std::vector<uint2> extractUniqueEdges(const std::vector<uint32_t>& faces) {
    std::vector<uint2> edges;
    std::unordered_map<uint64_t, uint32_t> seen;
    const size_t fCount = faces.size() / 3;
    edges.reserve(fCount * 2);
    seen.reserve(fCount * 3);
    for (size_t f = 0; f < fCount; ++f) {
        const uint32_t tri[3] = {faces[f * 3], faces[f * 3 + 1], faces[f * 3 + 2]};
        for (int k = 0; k < 3; ++k) {
            uint32_t a = tri[k], b = tri[(k + 1) % 3];
            if (a > b) std::swap(a, b);
            const uint64_t key = (static_cast<uint64_t>(a) << 32) | b;
            if (seen.emplace(key, static_cast<uint32_t>(edges.size())).second) {
                edges.push_back(make_uint2(a, b));
            }
        }
    }
    return edges;
}

int main() {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("# Upstream GIPC Morton LBVH Reference Benchmark (`%s`)\n", prop.name);
    std::printf("Source: KemengHuang/GPU_IPC (`mlbvh.cu`, MPL-2.0, unmodified) | Suite v2 (9 scenes)\n\n");
    std::printf("| Scene | V / F / E | Construct ms | Query ms | Total ms/step | Emitted Pairs |\n");
    std::printf("|---|---:|---:|---:|---:|---:|\n");

    const auto scenarios = makeScenarios();
    double sumConstruct = 0.0, sumQuery = 0.0, sumTotal = 0.0;

    cudaEvent_t ev0, ev1, ev2;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventCreate(&ev2);

    for (const auto& sc : scenarios) {
        const uint32_t vCount = static_cast<uint32_t>(sc.restPos.size() / 3);
        const uint32_t fCount = static_cast<uint32_t>(sc.faces.size() / 3);
        const auto hEdges = extractUniqueEdges(sc.faces);
        const uint32_t eCount = static_cast<uint32_t>(hEdges.size());

        std::vector<double3> hRest(vCount);
        for (uint32_t i = 0; i < vCount; ++i) {
            hRest[i] = make_double3(sc.restPos[i * 3], sc.restPos[i * 3 + 1], sc.restPos[i * 3 + 2]);
        }
        std::vector<uint3> hFaces(fCount);
        for (uint32_t i = 0; i < fCount; ++i) {
            hFaces[i] = make_uint3(sc.faces[i * 3], sc.faces[i * 3 + 1], sc.faces[i * 3 + 2]);
        }
        std::vector<uint32_t> hSurfVerts(vCount);
        for (uint32_t i = 0; i < vCount; ++i) hSurfVerts[i] = i;
        std::vector<int> hBtype(vCount, 0);

        // Precompute frames on host as double3 (upstream GIPC uses FP64)
        std::vector<std::vector<double3>> frames(sc.steps);
        for (int s = 0; s < sc.steps; ++s) {
            auto fpos = sc.makeFrame(s);
            frames[s].resize(vCount);
            for (uint32_t i = 0; i < vCount; ++i) {
                frames[s][i] = make_double3(fpos[i * 3], fpos[i * 3 + 1], fpos[i * 3 + 2]);
            }
        }

        // Device allocations
        double3* dVerts = nullptr;
        double3* dRest = nullptr;
        uint3* dFaces = nullptr;
        uint2* dEdges = nullptr;
        uint32_t* dSurfVerts = nullptr;
        int* dBtype = nullptr;
        const uint32_t pairCapacity = std::max<uint32_t>(4u * 1024u * 1024u, (vCount + eCount) * 32u);
        int4* dPairs = nullptr;
        int4* dCcdPairs = nullptr;
        int* dMatIdx = nullptr;
        uint32_t* dCpNum = nullptr;

        cudaMalloc(&dVerts, vCount * sizeof(double3));
        cudaMalloc(&dRest, vCount * sizeof(double3));
        cudaMalloc(&dFaces, fCount * sizeof(uint3));
        cudaMalloc(&dEdges, eCount * sizeof(uint2));
        cudaMalloc(&dSurfVerts, vCount * sizeof(uint32_t));
        cudaMalloc(&dBtype, vCount * sizeof(int));
        cudaMalloc(&dPairs, pairCapacity * sizeof(int4));
        cudaMalloc(&dCcdPairs, pairCapacity * sizeof(int4));
        cudaMalloc(&dMatIdx, pairCapacity * sizeof(int));
        cudaMalloc(&dCpNum, 8 * sizeof(uint32_t));

        cudaMemcpy(dRest, hRest.data(), vCount * sizeof(double3), cudaMemcpyHostToDevice);
        cudaMemcpy(dFaces, hFaces.data(), fCount * sizeof(uint3), cudaMemcpyHostToDevice);
        cudaMemcpy(dEdges, hEdges.data(), eCount * sizeof(uint2), cudaMemcpyHostToDevice);
        cudaMemcpy(dSurfVerts, hSurfVerts.data(), vCount * sizeof(uint32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(dBtype, hBtype.data(), vCount * sizeof(int), cudaMemcpyHostToDevice);

        lbvh_f bvhF;
        lbvh_e bvhE;
        bvhF.init(dBtype, dVerts, dFaces, dSurfVerts, static_cast<int>(fCount), static_cast<int>(vCount));
        bvhE.init(dBtype, dVerts, dRest, dEdges, static_cast<int>(eCount), static_cast<int>(vCount));

        const double dHat = static_cast<double>(sc.queryRadius) * static_cast<double>(sc.queryRadius);

        // Warmup on frame 0
        cudaMemcpy(dVerts, frames[0].data(), vCount * sizeof(double3), cudaMemcpyHostToDevice);
        cudaMemset(dCpNum, 0, 8 * sizeof(uint32_t));
        bvhF.Construct();
        bvhE.Construct();
        bvhF.SelfCollitionDetect(dHat, dPairs, dCcdPairs, dCpNum, dMatIdx, pairCapacity);
        bvhE.SelfCollitionDetect(dHat, dPairs, dCcdPairs, dCpNum, dMatIdx, pairCapacity);
        cudaDeviceSynchronize();

        // Median of 3 full-trajectory runs (device-only timing, excluding host->device memcpy)
        double medConstruct[3], medQuery[3], medTotal[3];
        uint32_t lastPairs = 0;
        for (int run = 0; run < 3; ++run) {
            double cSum = 0.0, qSum = 0.0;
            for (int s = 0; s < sc.steps; ++s) {
                cudaMemcpy(dVerts, frames[s].data(), vCount * sizeof(double3), cudaMemcpyHostToDevice);
                cudaMemset(dCpNum, 0, 8 * sizeof(uint32_t));
                cudaDeviceSynchronize();

                cudaEventRecord(ev0);
                bvhF.Construct();
                bvhE.Construct();
                cudaEventRecord(ev1);
                bvhF.SelfCollitionDetect(dHat, dPairs, dCcdPairs, dCpNum, dMatIdx, pairCapacity);
                bvhE.SelfCollitionDetect(dHat, dPairs, dCcdPairs, dCpNum, dMatIdx, pairCapacity);
                cudaEventRecord(ev2);
                cudaEventSynchronize(ev2);

                float cMs = 0.0f, qMs = 0.0f;
                cudaEventElapsedTime(&cMs, ev0, ev1);
                cudaEventElapsedTime(&qMs, ev1, ev2);
                cSum += cMs;
                qSum += qMs;
                if (run == 2 && s == sc.steps - 1) {
                    cudaMemcpy(&lastPairs, dCpNum, sizeof(uint32_t), cudaMemcpyDeviceToHost);
                }
            }
            medConstruct[run] = cSum / sc.steps;
            medQuery[run] = qSum / sc.steps;
            medTotal[run] = (cSum + qSum) / sc.steps;
        }
        std::sort(medConstruct, medConstruct + 3);
        std::sort(medQuery, medQuery + 3);
        std::sort(medTotal, medTotal + 3);

        sumConstruct += medConstruct[1];
        sumQuery += medQuery[1];
        sumTotal += medTotal[1];

        std::printf("| %-21s | %uV / %uF / %uE | %8.3f | %8.3f | **%8.3f** | %u |\n",
                    sc.name.c_str(), vCount, fCount, eCount,
                    medConstruct[1], medQuery[1], medTotal[1], lastPairs);

        cudaFree(dVerts);
        cudaFree(dRest);
        cudaFree(dFaces);
        cudaFree(dEdges);
        cudaFree(dSurfVerts);
        cudaFree(dBtype);
        cudaFree(dPairs);
        cudaFree(dCcdPairs);
        cudaFree(dMatIdx);
        cudaFree(dCpNum);
    }

    std::printf("\n**Sum GPU ms (9 scenes):** Construct = `%.3f ms`, Query = `%.3f ms`, **Total = `%.3f ms`**\n",
                sumConstruct, sumQuery, sumTotal);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaEventDestroy(ev2);
    return 0;
}
