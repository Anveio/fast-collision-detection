#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../src/collision_mesh.hpp"

namespace fcd_bench {

// Oracle Top-K entries whose distance ties (within float tolerance) with other in-radius hits.
// `slots` is how many Top-K entries the tie group holds; any `slots` of its `members` are equally correct.
struct TieGroup {
    int slots = 0;
    std::vector<uint64_t> members;
};

struct ExactOracleResult {
    std::unordered_set<uint64_t> vtTopK;
    std::unordered_set<uint64_t> vtCrit;
    std::unordered_set<uint64_t> eeTopK;
    std::unordered_set<uint64_t> eeCrit;
    std::vector<TieGroup> vtTopKGroups;
    std::vector<TieGroup> vtCritGroups;
    std::vector<TieGroup> eeTopKGroups;
    std::vector<TieGroup> eeCritGroups;
    int vtAllCount = 0;
    int eeAllCount = 0;
};

namespace oracle {

static constexpr float CREASE_R2 = 0.0024f * 0.0024f;

static inline uint64_t packKey(uint32_t a, uint32_t b) {
    return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
}

// Relative tolerance under which two squared distances count as a tie. Regular grids put many
// targets at exactly the same distance, and a detector's float arithmetic may order them
// differently from the oracle's sort.
static constexpr float TIE_REL_TOL = 1.0e-5f;

// Groups the first `lim` entries of distance-sorted `hits` into tie groups, each with every
// in-radius hit at the same distance as a member.
static inline void appendTieGroups(
    uint32_t query,
    const std::vector<std::pair<float, uint32_t>>& hits,
    int lim,
    float critR2,
    std::vector<TieGroup>& topKGroups,
    std::vector<TieGroup>& critGroups
) {
    const int n = static_cast<int>(hits.size());
    int i = 0;
    while (i < lim) {
        const float d = hits[i].first;
        const float tol = d * TIE_REL_TOL;
        int lo = i;
        while (lo > 0 && d - hits[lo - 1].first <= tol) --lo;
        int hi = i;
        while (hi + 1 < n && hits[hi + 1].first - d <= tol) ++hi;
        TieGroup top, crit;
        for (int j = lo; j <= hi; ++j) {
            const uint64_t k = packKey(query, hits[j].second);
            top.members.push_back(k);
            crit.members.push_back(k);
            if (j >= i && j < lim) {
                ++top.slots;
                if (hits[j].first < critR2) ++crit.slots;
            }
        }
        topKGroups.push_back(std::move(top));
        if (crit.slots > 0) critGroups.push_back(std::move(crit));
        i = std::max(i + 1, std::min(hi + 1, lim));
    }
}

struct V3 {
    float x, y, z;
};

static inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline V3 operator*(float s, V3 a) { return {s * a.x, s * a.y, s * a.z}; }
static inline V3 operator*(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static inline float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline float lenSq(V3 a) { return dot(a, a); }
static inline V3 vmin(V3 a, V3 b) { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
static inline V3 vmax(V3 a, V3 b) { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }

static inline V3 readV3(const std::vector<float>& pos, uint32_t i) {
    const size_t o = static_cast<size_t>(i) * 3;
    return {pos[o], pos[o + 1], pos[o + 2]};
}

static inline float triDistSq(V3 a, V3 b, V3 c, V3 p) {
    const V3 ab = b - a, ac = c - a, ap = p - a;
    const float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return lenSq(ap);
    const V3 bp = p - b;
    const float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return lenSq(bp);
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        return lenSq(ap - (d1 / (d1 - d3)) * ab);
    }
    const V3 cp = p - c;
    const float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return lenSq(cp);
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        return lenSq(ap - (d2 / (d2 - d6)) * ac);
    }
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return lenSq(bp - w * (c - b));
    }
    const float denom = 1.0f / (va + vb + vc);
    const V3 diff = ap - ab * (vb * denom) - ac * (vc * denom);
    return lenSq(diff);
}

static inline float edgeDistSq(V3 p1, V3 q1, V3 p2, V3 q2) {
    const V3 d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
    const float a = dot(d1, d1), e = dot(d2, d2), f = dot(d2, r);
    float s = 0.0f, t = 0.0f;
    const float eps = 1e-12f;
    if (a <= eps && e <= eps) return lenSq(r);
    if (a <= eps) {
        t = std::min(std::max(f / std::max(e, eps), 0.0f), 1.0f);
    } else {
        const float c = dot(d1, r);
        if (e <= eps) {
            s = std::min(std::max(-c / std::max(a, eps), 0.0f), 1.0f);
        } else {
            const float b = dot(d1, d2);
            const float denom = a * e - b * b;
            s = (denom > 1e-12f * a * e) ? std::min(std::max((b * f - c * e) / denom, 0.0f), 1.0f) : 0.0f;
            t = (b * s + f) / e;
            if (t < 0.0f) { t = 0.0f; s = std::min(std::max(-c / a, 0.0f), 1.0f); }
            else if (t > 1.0f) { t = 1.0f; s = std::min(std::max((b - c) / a, 0.0f), 1.0f); }
        }
    }
    return lenSq((p1 + d1 * s) - (p2 + d2 * t));
}

static inline int64_t cellKey(int32_t x, int32_t y, int32_t z) {
    return (static_cast<int64_t>(x & 0x1FFFFF) << 42)
         | (static_cast<int64_t>(y & 0x1FFFFF) << 21)
         | static_cast<int64_t>(z & 0x1FFFFF);
}

static inline bool is1Ring(const std::vector<uint32_t>& adj8, uint32_t v, uint32_t target) {
    const size_t base = static_cast<size_t>(v) * 8;
    for (size_t k = 0; k < 8; ++k) {
        const uint32_t nb = adj8[base + k];
        if (nb == UINT32_MAX) return false;
        if (nb == target) return true;
    }
    return false;
}

/// Exact CPU spatial-hash oracle (1:1 port of `Sources/fcd-bench/Oracle.swift`).
static inline ExactOracleResult evaluate(
    const fcd::CollisionMesh& mesh,
    const std::vector<float>& pos,
    float queryRadius,
    int topK = 4
) {
    const uint32_t vCount = mesh.vertexCount;
    const uint32_t fCount = mesh.faceCount;
    const uint32_t eCount = mesh.edgeCount;
    const float r = queryRadius;
    const float r2 = r * r;
    const float critR2 = (0.5f * r) * (0.5f * r);
    const float cell = std::max(r * 1.5f, mesh.avgEdgeLen * 1.5f);
    const float invCell = 1.0f / cell;

    ExactOracleResult res;

    // 1) Exact Face Hash
    std::unordered_map<int64_t, std::vector<uint32_t>> faceGrid;
    faceGrid.reserve(static_cast<size_t>(fCount) * 2);
    for (uint32_t f = 0; f < fCount; ++f) {
        const V3 a = readV3(pos, mesh.faces[f * 3 + 0]);
        const V3 b = readV3(pos, mesh.faces[f * 3 + 1]);
        const V3 c = readV3(pos, mesh.faces[f * 3 + 2]);
        const V3 lo = vmin(a, vmin(b, c));
        const V3 hi = vmax(a, vmax(b, c));
        const int32_t x0 = static_cast<int32_t>(std::floor(lo.x * invCell));
        const int32_t x1 = static_cast<int32_t>(std::floor(hi.x * invCell));
        const int32_t y0 = static_cast<int32_t>(std::floor(lo.y * invCell));
        const int32_t y1 = static_cast<int32_t>(std::floor(hi.y * invCell));
        const int32_t z0 = static_cast<int32_t>(std::floor(lo.z * invCell));
        const int32_t z1 = static_cast<int32_t>(std::floor(hi.z * invCell));
        for (int32_t gz = z0; gz <= z1; ++gz) {
            for (int32_t gy = y0; gy <= y1; ++gy) {
                for (int32_t gx = x0; gx <= x1; ++gx) {
                    faceGrid[cellKey(gx, gy, gz)].push_back(f);
                }
            }
        }
    }

    // Exact VT query
    std::vector<int32_t> seenStamp(fCount, -1);
    std::vector<std::pair<float, uint32_t>> hits;
    for (uint32_t v = 0; v < vCount; ++v) {
        const V3 p = readV3(pos, v);
        const int32_t x0 = static_cast<int32_t>(std::floor((p.x - r) * invCell));
        const int32_t x1 = static_cast<int32_t>(std::floor((p.x + r) * invCell));
        const int32_t y0 = static_cast<int32_t>(std::floor((p.y - r) * invCell));
        const int32_t y1 = static_cast<int32_t>(std::floor((p.y + r) * invCell));
        const int32_t z0 = static_cast<int32_t>(std::floor((p.z - r) * invCell));
        const int32_t z1 = static_cast<int32_t>(std::floor((p.z + r) * invCell));

        hits.clear();
        const int32_t stamp = static_cast<int32_t>(v);
        for (int32_t gz = z0; gz <= z1; ++gz) {
            for (int32_t gy = y0; gy <= y1; ++gy) {
                for (int32_t gx = x0; gx <= x1; ++gx) {
                    auto it = faceGrid.find(cellKey(gx, gy, gz));
                    if (it == faceGrid.end()) continue;
                    for (uint32_t f : it->second) {
                        if (seenStamp[f] == stamp) continue;
                        seenStamp[f] = stamp;
                        const uint32_t f0 = mesh.faces[f * 3 + 0];
                        const uint32_t f1 = mesh.faces[f * 3 + 1];
                        const uint32_t f2 = mesh.faces[f * 3 + 2];
                        if (f0 == v || f1 == v || f2 == v) continue;
                        const V3 a = readV3(pos, f0), b = readV3(pos, f1), c = readV3(pos, f2);
                        const float d2 = triDistSq(a, b, c, p);
                        if (d2 >= r2) continue;
                        const bool isAdj = is1Ring(mesh.vertAdj8, v, f0)
                                        || is1Ring(mesh.vertAdj8, v, f1)
                                        || is1Ring(mesh.vertAdj8, v, f2);
                        if (isAdj && d2 >= CREASE_R2) continue;
                        hits.emplace_back(d2, f);
                    }
                }
            }
        }
        if (hits.empty()) continue;
        res.vtAllCount += static_cast<int>(hits.size());
        std::sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        const int lim = std::min<int>(topK, static_cast<int>(hits.size()));
        for (int i = 0; i < lim; ++i) {
            const uint64_t k = packKey(v, hits[i].second);
            res.vtTopK.insert(k);
            if (hits[i].first < critR2) res.vtCrit.insert(k);
        }
        appendTieGroups(v, hits, lim, critR2, res.vtTopKGroups, res.vtCritGroups);
    }

    // 2) Exact Edge Hash
    std::unordered_map<int64_t, std::vector<uint32_t>> edgeGrid;
    edgeGrid.reserve(static_cast<size_t>(eCount) * 2);
    for (uint32_t e = 0; e < eCount; ++e) {
        const V3 a = readV3(pos, mesh.edges[e * 2 + 0]);
        const V3 b = readV3(pos, mesh.edges[e * 2 + 1]);
        const V3 lo = vmin(a, b), hi = vmax(a, b);
        const int32_t x0 = static_cast<int32_t>(std::floor(lo.x * invCell));
        const int32_t x1 = static_cast<int32_t>(std::floor(hi.x * invCell));
        const int32_t y0 = static_cast<int32_t>(std::floor(lo.y * invCell));
        const int32_t y1 = static_cast<int32_t>(std::floor(hi.y * invCell));
        const int32_t z0 = static_cast<int32_t>(std::floor(lo.z * invCell));
        const int32_t z1 = static_cast<int32_t>(std::floor(hi.z * invCell));
        for (int32_t gz = z0; gz <= z1; ++gz) {
            for (int32_t gy = y0; gy <= y1; ++gy) {
                for (int32_t gx = x0; gx <= x1; ++gx) {
                    edgeGrid[cellKey(gx, gy, gz)].push_back(e);
                }
            }
        }
    }

    // Exact EE query (canonical e0 < e1)
    std::vector<int32_t> seenE(eCount, -1);
    for (uint32_t e = 0; e < eCount; ++e) {
        const uint32_t u0 = mesh.edges[e * 2 + 0];
        const uint32_t u1 = mesh.edges[e * 2 + 1];
        const V3 p0 = readV3(pos, u0), p1 = readV3(pos, u1);
        const V3 lo = vmin(p0, p1), hi = vmax(p0, p1);
        const int32_t x0 = static_cast<int32_t>(std::floor((lo.x - r) * invCell));
        const int32_t x1 = static_cast<int32_t>(std::floor((hi.x + r) * invCell));
        const int32_t y0 = static_cast<int32_t>(std::floor((lo.y - r) * invCell));
        const int32_t y1 = static_cast<int32_t>(std::floor((hi.y + r) * invCell));
        const int32_t z0 = static_cast<int32_t>(std::floor((lo.z - r) * invCell));
        const int32_t z1 = static_cast<int32_t>(std::floor((hi.z + r) * invCell));

        hits.clear();
        const int32_t stamp = static_cast<int32_t>(e);
        for (int32_t gz = z0; gz <= z1; ++gz) {
            for (int32_t gy = y0; gy <= y1; ++gy) {
                for (int32_t gx = x0; gx <= x1; ++gx) {
                    auto it = edgeGrid.find(cellKey(gx, gy, gz));
                    if (it == edgeGrid.end()) continue;
                    for (uint32_t o : it->second) {
                        if (o <= e || seenE[o] == stamp) continue;
                        seenE[o] = stamp;
                        const uint32_t v0 = mesh.edges[o * 2 + 0];
                        const uint32_t v1 = mesh.edges[o * 2 + 1];
                        if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) continue;
                        const V3 q0 = readV3(pos, v0), q1 = readV3(pos, v1);
                        const float d2 = edgeDistSq(p0, p1, q0, q1);
                        if (d2 >= r2) continue;
                        const bool isAdj = is1Ring(mesh.vertAdj8, u0, v0) || is1Ring(mesh.vertAdj8, u0, v1)
                                        || is1Ring(mesh.vertAdj8, u1, v0) || is1Ring(mesh.vertAdj8, u1, v1);
                        if (isAdj && d2 >= CREASE_R2) continue;
                        hits.emplace_back(d2, o);
                    }
                }
            }
        }
        if (hits.empty()) continue;
        res.eeAllCount += static_cast<int>(hits.size());
        std::sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        const int lim = std::min<int>(topK, static_cast<int>(hits.size()));
        for (int i = 0; i < lim; ++i) {
            const uint64_t k = packKey(e, hits[i].second);
            res.eeTopK.insert(k);
            if (hits[i].first < critR2) res.eeCrit.insert(k);
        }
        appendTieGroups(e, hits, lim, critR2, res.eeTopKGroups, res.eeCritGroups);
    }

    return res;
}

} // namespace oracle
} // namespace fcd_bench
