#include "fcd_mesh.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace fcd {

static inline uint64_t makeEdgeKey(uint32_t a, uint32_t b) {
    uint32_t lo = a < b ? a : b;
    uint32_t hi = a < b ? b : a;
    return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
}

static inline bool containsU32(const std::vector<uint32_t>& vec, uint32_t val) {
    return std::find(vec.begin(), vec.end(), val) != vec.end();
}

// ID-independent adjacency tables. Mirrors the "ID-independent adjacency tables" section of
// CollisionMesh.swift rule for rule; see the comments there. Ties compare exact values, so keep the
// arithmetic in the same order as the Swift code and do not let the compiler fuse multiply-adds.
// GCC ignores this pragma; its default x86-64 flags emit no FMA here (build with -ffp-contract=off
// when targeting FMA hardware to keep the tables bit-identical to the Swift builder).
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
namespace {
struct Pt3 {
    double x, y, z;
};

inline Pt3 operator-(const Pt3& p, const Pt3& q) { return {p.x - q.x, p.y - q.y, p.z - q.z}; }
inline Pt3 operator-(const Pt3& p) { return {-p.x, -p.y, -p.z}; }
inline bool operator!=(const Pt3& p, const Pt3& q) { return p.x != q.x || p.y != q.y || p.z != q.z; }
inline double dot3(const Pt3& p, const Pt3& q) { return p.x * q.x + p.y * q.y + p.z * q.z; }

// Unit vector; false for a zero vector.
inline bool unit3(const Pt3& d, Pt3& out) {
    const double len2 = dot3(d, d);
    if (!(len2 > 0.0)) return false;
    const double len = std::sqrt(len2);
    out = {d.x / len, d.y / len, d.z / len};
    return true;
}

inline bool lexLess(const Pt3& p, const Pt3& q) {
    if (p.x != q.x) return p.x < q.x;
    if (p.y != q.y) return p.y < q.y;
    return p.z < q.z;
}

inline Pt3 restPoint(const float* rest, size_t v) {
    return {static_cast<double>(rest[v * 3]), static_cast<double>(rest[v * 3 + 1]), static_cast<double>(rest[v * 3 + 2])};
}

// Face centroid, summed in lexicographic order so the result does not depend on the corner order.
inline Pt3 restCentroid(Pt3 p0, Pt3 p1, Pt3 p2) {
    if (lexLess(p1, p0)) std::swap(p0, p1);
    if (lexLess(p2, p1)) std::swap(p1, p2);
    if (lexLess(p1, p0)) std::swap(p0, p1);
    return {(p0.x + p1.x + p2.x) / 3.0, (p0.y + p1.y + p2.y) / 3.0, (p0.z + p1.z + p2.z) / 3.0};
}

// Vertex valence from which buildEdgeAdj8 stops scanning every incident edge for every query.
constexpr size_t kWideDegree = 32;
} // namespace

void CollisionMesh::buildVertFace2() {
    vertFace2.assign(static_cast<size_t>(vertexCount) * 2, UINT32_MAX);
    if (faceCount == 0) return;
    // Faces stream past in ID order, which is the order each vertex compares its incident faces in.
    // The first pass keeps each vertex's running first choice in out[v * 2], the second pass (which
    // needs the first choice's direction) its running second choice in out[v * 2 + 1].
    const float* rest = restPositions.data();
    const uint32_t* face = faces.data();
    uint32_t* out = vertFace2.data();
    std::vector<Pt3> centroid(faceCount);
    std::vector<double> key(static_cast<size_t>(vertexCount) * 2);
    std::vector<Pt3> firstDirection(vertexCount);
    std::vector<char> hasFirstDirection(vertexCount);
    auto offer = [&](size_t v, size_t slot, uint32_t f, double k) {
        const size_t i = v * 2 + slot;
        const uint32_t current = out[i];
        if (current == UINT32_MAX || (k != key[i] ? k < key[i] : lexLess(centroid[f], centroid[current]))) {
            out[i] = f;
            key[i] = k;
        }
    };
    for (uint32_t f = 0; f < faceCount; ++f) {
        const uint32_t* fv = face + static_cast<size_t>(f) * 3;
        const uint32_t i0 = fv[0], i1 = fv[1], i2 = fv[2];
        const Pt3 p0 = restPoint(rest, i0), p1 = restPoint(rest, i1), p2 = restPoint(rest, i2);
        centroid[f] = restCentroid(p0, p1, p2);
        if (i0 != i1 && i1 != i2 && i2 != i0) {
            Pt3 u01{}, u12{}, u20{};
            const bool h01 = unit3(p1 - p0, u01), h12 = unit3(p2 - p1, u12), h20 = unit3(p0 - p2, u20);
            offer(i0, 0, f, h01 && h20 ? dot3(u01, -u20) : 2.0);
            offer(i1, 0, f, h01 && h12 ? dot3(-u01, u12) : 2.0);
            offer(i2, 0, f, h20 && h12 ? dot3(u20, -u12) : 2.0);
            continue;
        }
        // A repeated vertex: the corner spans the vertices other than v, and a face counts once per vertex.
        for (uint32_t k = 0; k < 3; ++k) {
            const uint32_t v = fv[k];
            if ((k >= 1 && v == i0) || (k == 2 && v == i1)) continue;
            uint32_t others[3];
            int otherCount = 0;
            for (uint32_t j = 0; j < 3; ++j) {
                if (fv[j] != v) others[otherCount++] = fv[j];
            }
            double c = 2.0;
            Pt3 u{}, w{};
            if (otherCount == 2) {
                const Pt3 pv = restPoint(rest, v);
                if (unit3(restPoint(rest, others[0]) - pv, u) && unit3(restPoint(rest, others[1]) - pv, w)) c = dot3(u, w);
            }
            offer(v, 0, f, c);
        }
    }
    for (uint32_t f = 0; f < faceCount; ++f) {
        const uint32_t* fv = face + static_cast<size_t>(f) * 3;
        for (uint32_t k = 0; k < 3; ++k) {
            const uint32_t v = fv[k];
            if ((k >= 1 && v == fv[0]) || (k == 2 && v == fv[1])) continue;
            const uint32_t first = out[static_cast<size_t>(v) * 2];
            if (first == f) continue;
            const Pt3 pv = restPoint(rest, v);
            if (out[static_cast<size_t>(v) * 2 + 1] == UINT32_MAX) {
                hasFirstDirection[v] = unit3(centroid[first] - pv, firstDirection[v]);
            }
            double opposition = 2.0;
            Pt3 d;
            if (hasFirstDirection[v] && unit3(centroid[f] - pv, d)) opposition = dot3(d, firstDirection[v]);
            offer(v, 1, f, opposition);
        }
    }
}

void CollisionMesh::buildEdgeAdj8(bool edgesMayRepeat) {
    edgeAdj8.assign(static_cast<size_t>(edgeCount) * 8, UINT32_MAX);
    if (edgeCount == 0) return;
    const float* rest = restPositions.data();
    const uint32_t* edge = edges.data();
    auto point = [rest](size_t v) { return restPoint(rest, v); };
    // Half-edges grouped by vertex (CSR), in edge-ID order: the far vertex, the edge, and the unit
    // direction towards the far vertex. A self-loop is listed once, with no direction.
    std::vector<size_t> start(static_cast<size_t>(vertexCount) + 1, 0);
    for (size_t e = 0; e < edgeCount; ++e) {
        const uint32_t a = edge[e * 2], b = edge[e * 2 + 1];
        ++start[a + 1];
        if (b != a) ++start[b + 1];
    }
    size_t maxDegree = 0;
    for (size_t v = 0; v < vertexCount; ++v) {
        maxDegree = std::max(maxDegree, start[v + 1]);
        start[v + 1] += start[v];
    }
    const size_t halfCount = start[vertexCount];
    std::vector<uint32_t> far(halfCount), edgeOf(halfCount);
    std::vector<double> dirX(halfCount), dirY(halfCount), dirZ(halfCount);
    std::vector<char> hasDir(halfCount);
    std::vector<size_t> halfAt(static_cast<size_t>(edgeCount) * 2);  // the half-edges at edges[e * 2 + k]
    std::vector<size_t> cursor(start.begin(), start.end() - 1);
    for (size_t e = 0; e < edgeCount; ++e) {
        const uint32_t a = edge[e * 2], b = edge[e * 2 + 1];
        Pt3 u{0.0, 0.0, 0.0};
        const bool valid = unit3(point(b) - point(a), u);
        size_t h = cursor[a]++;
        far[h] = b; edgeOf[h] = static_cast<uint32_t>(e);
        dirX[h] = u.x; dirY[h] = u.y; dirZ[h] = u.z; hasDir[h] = valid;
        halfAt[e * 2] = h;
        halfAt[e * 2 + 1] = h;
        if (b == a) continue;
        h = cursor[b]++;
        far[h] = a; edgeOf[h] = static_cast<uint32_t>(e);
        dirX[h] = -u.x; dirY[h] = -u.y; dirZ[h] = -u.z; hasDir[h] = valid;
        halfAt[e * 2 + 1] = h;
    }
    // Apex of the face in which x -> y appears in winding order, per edge and direction (0: lower ID
    // first). A directed edge in several faces keeps the apex whose rest position is lexicographically
    // smallest. faceEdges names the edge (the highest-ID copy of a repeated edge) joining each side.
    std::vector<uint32_t> apex(static_cast<size_t>(edgeCount) * 2, UINT32_MAX);
    for (size_t f = 0; f < faceCount; ++f) {
        const uint32_t* fv = faces.data() + f * 3;
        for (uint32_t k = 0; k < 3; ++k) {
            const uint32_t x = fv[k], y = fv[(k + 1) % 3], z = fv[(k + 2) % 3];
            const uint32_t side = faceEdges[f * 3 + k];
            if (x == y || y == z || z == x || side == UINT32_MAX) continue;
            const size_t i = static_cast<size_t>(side) * 2 + (x < y ? 0 : 1);
            if (apex[i] == UINT32_MAX || lexLess(point(z), point(apex[i]))) apex[i] = z;
        }
    }
    // High-valence vertices: valid half-edges sorted by one direction component (see rank below).
    const bool wide = maxDegree >= kWideDegree &&
        std::all_of(restPositions.begin(), restPositions.end(), [](float x) { return std::isfinite(x); });
    std::vector<size_t> sortedHalf, sortedEnd;
    std::vector<double> sortedKey;
    std::vector<int> sortAxis;
    auto direction = [&](int axis) -> const double* {
        return axis == 0 ? dirX.data() : (axis == 1 ? dirY.data() : dirZ.data());
    };
    if (wide) {
        sortedHalf.resize(halfCount);
        sortedKey.resize(halfCount);
        sortedEnd.resize(vertexCount);
        sortAxis.resize(vertexCount);
        for (size_t v = 0; v < vertexCount; ++v) {
            if (start[v + 1] - start[v] < kWideDegree) continue;
            size_t n = 0;
            const double inf = std::numeric_limits<double>::infinity();
            double low[3] = {inf, inf, inf}, high[3] = {-inf, -inf, -inf};
            for (size_t h = start[v]; h < start[v + 1]; ++h) {
                if (!hasDir[h]) continue;
                sortedHalf[start[v] + n++] = h;
                const double d[3] = {dirX[h], dirY[h], dirZ[h]};
                for (int c = 0; c < 3; ++c) { low[c] = std::min(low[c], d[c]); high[c] = std::max(high[c], d[c]); }
            }
            const double sx = high[0] - low[0], sy = high[1] - low[1], sz = high[2] - low[2];
            const int axis = sx >= sy && sx >= sz ? 0 : (sy >= sz ? 1 : 2);
            const double* key = direction(axis);
            std::sort(sortedHalf.begin() + start[v], sortedHalf.begin() + start[v] + n,
                      [key](size_t p, size_t q) { return key[p] < key[q]; });
            for (size_t i = start[v]; i < start[v] + n; ++i) sortedKey[i] = key[sortedHalf[i]];
            sortedEnd[v] = start[v] + n;
            sortAxis[v] = axis;
        }
    }

    // Candidate ranking key: class (2 = leading wing, 1 = trailing wing, 0 = other), straightness
    // (cosine to the edge direction, -2 when undefined), then the far vertex's rest position, then
    // list order (half-edge index; none for jumps).
    auto straighter = [&](double s1, int64_t h1, double s2, int64_t h2, bool byOrder) {
        if (s1 != s2) return s1 > s2;
        const Pt3 p = point(far[h1]), q = point(far[h2]);
        if (p != q) return lexLess(p, q);
        return byOrder && h1 < h2;
    };
    auto straightness = [&](size_t h, const Pt3& q, bool qValid) {
        return qValid && hasDir[h] ? dirX[h] * q.x + dirY[h] * q.y + dirZ[h] * q.z : -2.0;
    };
    // A unit half-edge direction whose component differs from the unit query's by `gap` has
    // straightness at most 1 - gap * gap / 2 (up to rounding, covered by the margin).
    auto bound = [](double gap) { return 1.0 - gap * gap / 2.0 + 1e-9; };
    // The half-edges of a high-valence vertex in order of their sort-axis component, nearest to the
    // query's first.
    struct OutwardScan {
        const double* key;
        const size_t* half;
        int64_t first, end, down, up;
        double target;
        bool next(size_t& h, double& gap) {
            const double gapDown = down >= first ? target - key[down] : std::numeric_limits<double>::infinity();
            const double gapUp = up < end ? key[up] - target : std::numeric_limits<double>::infinity();
            if (std::isinf(gapDown) && std::isinf(gapUp)) return false;
            if (gapDown <= gapUp) { h = half[down--]; gap = gapDown; } else { h = half[up++]; gap = gapUp; }
            return true;
        }
    };
    auto outwards = [&](size_t v, const Pt3& q) {
        const double target = sortAxis[v] == 0 ? q.x : (sortAxis[v] == 1 ? q.y : q.z);
        size_t low = start[v], high = sortedEnd[v];
        while (low < high) {
            const size_t mid = (low + high) / 2;
            if (sortedKey[mid] < target) low = mid + 1; else high = mid;
        }
        return OutwardScan{sortedKey.data(), sortedHalf.data(), static_cast<int64_t>(start[v]),
                           static_cast<int64_t>(sortedEnd[v]), static_cast<int64_t>(low) - 1, static_cast<int64_t>(low), target};
    };
    // Per endpoint: the top six (half-edge, class, straightness); the six best straightness values.
    int64_t top[12];
    int topClass[12];
    double topStraight[12];
    double bestValues[6];
    struct Ranking {
        int count = 0;
        int64_t straightest = -1;
        double straightestValue = 0.0;
    };
    // Offer half-edge h (straightness s, class cls) to the ranking in top[base...].
    auto consider = [&](Ranking& r, int base, int64_t h, double s, int cls) {
        int64_t* tops = top + base;
        int* topClasses = topClass + base;
        double* topStraights = topStraight + base;
        // Cheap rejection of a candidate that can change neither result.
        if (r.count == 6 && cls == 0 && !(s >= topStraights[5]) && !(s >= r.straightestValue)) return;
        if (r.straightest < 0 || straighter(s, h, r.straightestValue, r.straightest, true)) {
            r.straightest = h;
            r.straightestValue = s;
        }
        auto ranksBefore = [&](int i) {
            return cls != topClasses[i] ? cls > topClasses[i] : straighter(s, h, topStraights[i], tops[i], true);
        };
        if (r.count == 6 && !ranksBefore(5)) return;
        int i = r.count == 6 ? 5 : r.count;
        if (r.count < 6) ++r.count;
        while (i > 0 && ranksBefore(i - 1)) {
            tops[i] = tops[i - 1]; topClasses[i] = topClasses[i - 1]; topStraights[i] = topStraights[i - 1];
            --i;
        }
        tops[i] = h; topClasses[i] = cls; topStraights[i] = s;
    };
    // Keep the six largest straightness values offered so far in bestValues[0 .. n).
    auto countValue = [&](int& n, double s) {
        if (n == 6 && !(s > bestValues[5])) return;
        int i = n == 6 ? 5 : n;
        if (n < 6) ++n;
        while (i > 0 && s > bestValues[i - 1]) { bestValues[i] = bestValues[i - 1]; --i; }
        bestValues[i] = s;
    };
    // The edges at v other than those joining v to w (other than e when e is a self-loop): the six
    // best-ranked into top[base...], in rank order, and the straightest. q is the unit direction
    // from w to v.
    auto rank = [&](size_t v, size_t w, size_t e, int64_t lead, int64_t trail, const Pt3& q, bool qValid,
                    int base, int64_t& straightest) {
        Ranking r;
        if (!(wide && v != w && qValid && start[v + 1] - start[v] >= kWideDegree)) {
            for (size_t h = start[v]; h < start[v + 1]; ++h) {
                const int64_t o = far[h];
                if (v != w ? o == static_cast<int64_t>(w) : edgeOf[h] == e) continue;
                consider(r, base, static_cast<int64_t>(h), straightness(h, q, qValid), o == lead ? 2 : (o == trail ? 1 : 0));
            }
            straightest = r.straightest;
            return r.count;
        }
        // High valence: with finite positions the ranking is a strict total order, so the candidates
        // can be offered in any order. Offer the wings (found from the apex side), then the others
        // outwards from q, and stop once the bound drops below the sixth-best straightness offered:
        // six candidates then rank ahead of every half-edge not yet visited.
        int valueCount = 0;
        for (int wing = 0; wing < 2; ++wing) {
            const int64_t z = wing == 0 ? lead : trail;
            if (z < 0 || (wing == 1 && z == lead)) continue;
            const bool fromZ = start[z + 1] - start[z] <= start[v + 1] - start[v];
            const size_t x = fromZ ? static_cast<size_t>(z) : v, y = fromZ ? v : static_cast<size_t>(z);
            for (size_t h = start[x]; h < start[x + 1]; ++h) {
                if (far[h] != y) continue;
                const size_t e2 = edgeOf[h];
                const size_t hv = fromZ ? halfAt[e2 * 2 + (edge[e2 * 2] == v ? 0 : 1)] : h;
                const double s = straightness(hv, q, true);
                consider(r, base, static_cast<int64_t>(hv), s, 2 - wing);
                countValue(valueCount, s);
            }
        }
        OutwardScan scan = outwards(v, q);
        size_t h;
        double gap;
        while (scan.next(h, gap)) {
            if (valueCount == 6 && bound(gap) < bestValues[5]) break;
            const int64_t o = far[h];
            if (o == static_cast<int64_t>(w) || o == lead || o == trail) continue;
            const double s = straightness(h, q, true);
            consider(r, base, static_cast<int64_t>(h), s, 0);
            countValue(valueCount, s);
        }
        // Half-edges without a direction (straightness -2) were not sorted.
        if (valueCount < 6 || bestValues[5] <= -2.0) {
            for (size_t k = start[v]; k < start[v + 1]; ++k) {
                if (hasDir[k]) continue;
                const int64_t o = far[k];
                if (o == static_cast<int64_t>(w) || o == lead || o == trail) continue;
                consider(r, base, static_cast<int64_t>(k), -2.0, 0);
            }
        }
        straightest = r.straightest;
        return r.count;
    };
    // The jump from v through the half-edge `via` (to x): the straightest edge at x that touches
    // neither endpoint of the edge (a, b), first in list order on ties.
    auto jump = [&](size_t via, size_t a, size_t b) -> int64_t {
        const size_t x = far[via];
        const Pt3 q{dirX[via], dirY[via], dirZ[via]};
        const bool qValid = hasDir[via];
        int64_t best = -1;
        double bestValue = 0.0;
        if (!(wide && qValid && start[x + 1] - start[x] >= kWideDegree)) {
            for (size_t h = start[x]; h < start[x + 1]; ++h) {
                const size_t o = far[h];
                if (o == a || o == b) continue;
                const double s = straightness(h, q, qValid);
                if (best < 0 || straighter(s, static_cast<int64_t>(h), bestValue, best, false)) { best = static_cast<int64_t>(h); bestValue = s; }
            }
            return best;
        }
        OutwardScan scan = outwards(x, q);
        size_t h;
        double gap;
        while (scan.next(h, gap)) {
            if (best >= 0 && bound(gap) < bestValue) break;
            const size_t o = far[h];
            if (o == a || o == b) continue;
            const double s = straightness(h, q, true);
            if (best < 0 || straighter(s, static_cast<int64_t>(h), bestValue, best, true)) { best = static_cast<int64_t>(h); bestValue = s; }
        }
        if (best < 0) {
            for (size_t k = start[x]; k < start[x + 1]; ++k) {
                const size_t o = far[k];
                if (hasDir[k] || o == a || o == b) continue;
                if (best < 0 || straighter(-2.0, static_cast<int64_t>(k), bestValue, best, true)) { best = static_cast<int64_t>(k); bestValue = -2.0; }
            }
        }
        return best;
    };

    for (size_t e = 0; e < edgeCount; ++e) {
        const size_t a = edge[e * 2], b = edge[e * 2 + 1];
        const bool bFirst = lexLess(point(b), point(a));
        const size_t s = bFirst ? b : a, t = bFirst ? a : b;
        int64_t leadS = -1, leadT = -1;
        if (s != t) {
            size_t c = e;
            if (edgesMayRepeat) {
                // Repeated edges share the wings of the highest-ID copy (see faceEdges).
                const bool fromA = start[a + 1] - start[a] <= start[b + 1] - start[b];
                const size_t x = fromA ? a : b, y = fromA ? b : a;
                for (size_t h = start[x]; h < start[x + 1]; ++h) {
                    if (far[h] == y && edgeOf[h] > c) c = edgeOf[h];
                }
            }
            const uint32_t zs = apex[c * 2 + (s < t ? 0 : 1)], zt = apex[c * 2 + (t < s ? 0 : 1)];
            leadS = zs == UINT32_MAX ? -1 : static_cast<int64_t>(zs);
            leadT = zt == UINT32_MAX ? -1 : static_cast<int64_t>(zt);
        }
        // Unit direction from a to b; the direction from t to s is the one into s.
        const size_t ha = halfAt[e * 2];
        const Pt3 u{dirX[ha], dirY[ha], dirZ[ha]};
        const bool uValid = hasDir[ha];
        int64_t viaS = -1, viaT = -1;
        const int rs = rank(s, t, e, leadS, leadT, s == b ? u : -u, uValid, 0, viaS);
        const int rt = s == t ? 0 : rank(t, s, e, leadT, leadS, t == b ? u : -u, uValid, 6, viaT);
        uint32_t* row = edgeAdj8.data() + e * 8;
        int n = 0, i = 0, j = 0;
        while (n < 6 && (i < rs || j < rt)) {
            if (i < rs) row[n++] = edgeOf[top[i++]];
            if (n < 6 && j < rt) row[n++] = edgeOf[top[6 + j++]];
        }
        // Two-hop jumps: from each endpoint along its straightest edge, then straight on.
        int slot = 6;
        for (int side = 0; side < 2; ++side) {
            const int64_t via = side == 0 ? viaS : viaT;
            if (via < 0) continue;
            const size_t x = far[via];
            if (x == a || x == b) continue;
            const int64_t best = jump(static_cast<size_t>(via), a, b);
            if (best >= 0 && (slot == 6 || row[6] != edgeOf[best])) row[slot++] = edgeOf[best];
        }
    }
}

bool CollisionMesh::facesAreInRange(const uint32_t* facesPtr, uint32_t fCount, uint32_t vCount) {
    const size_t indexCount = static_cast<size_t>(fCount) * 3;
    for (size_t i = 0; i < indexCount; ++i) {
        if (facesPtr[i] >= vCount) return false;
    }
    return true;
}

CollisionMesh::CollisionMesh(
    const float* restPosPtr,
    uint32_t vCount,
    const uint32_t* facesPtr,
    uint32_t fCount,
    const uint32_t* explicitEdgesPtr,
    uint32_t explicitEdgeCount,
    bool useExplicitEdges
) {
    vertexCount = vCount;
    faceCount = fCount;
    if (restPosPtr && vCount > 0u) {
        restPositions.assign(restPosPtr, restPosPtr + static_cast<size_t>(vCount) * 3);
    }
    if (facesPtr && fCount > 0u) {
        faces.assign(facesPtr, facesPtr + static_cast<size_t>(fCount) * 3);
    }

    // 1) Build unique undirected edges (or use caller-provided edge list) + faceEdges in one pass
    const bool hasExplicitEdges = useExplicitEdges || (explicitEdgesPtr != nullptr);
    std::unordered_map<uint64_t, uint32_t> edgeKeyToId;
    if (hasExplicitEdges) {
        if (explicitEdgesPtr && explicitEdgeCount > 0u) {
            edges.assign(explicitEdgesPtr, explicitEdgesPtr + static_cast<size_t>(explicitEdgeCount) * 2);
            edgeKeyToId.reserve(static_cast<size_t>(explicitEdgeCount) * 2);
            for (uint32_t e = 0; e < explicitEdgeCount; ++e) {
                edgeKeyToId[makeEdgeKey(edges[e * 2], edges[e * 2 + 1])] = e;
            }
        }
    } else {
        edges.reserve(static_cast<size_t>(fCount) * 3);
        edgeKeyToId.reserve(static_cast<size_t>(fCount) * 3);
    }

    faceEdges.assign(static_cast<size_t>(fCount) * 3, UINT32_MAX);
    for (uint32_t f = 0; f < fCount; ++f) {
        const size_t base = static_cast<size_t>(f) * 3;
        for (uint32_t k = 0; k < 3; ++k) {
            const uint32_t a = faces[base + k];
            const uint32_t b = faces[base + ((k + 1) % 3)];
            const uint64_t key = makeEdgeKey(a, b);
            auto it = edgeKeyToId.find(key);
            if (it != edgeKeyToId.end()) {
                faceEdges[base + k] = it->second;
            } else if (!hasExplicitEdges) {
                const uint32_t id = static_cast<uint32_t>(edges.size() / 2);
                edges.push_back(a < b ? a : b);
                edges.push_back(a < b ? b : a);
                edgeKeyToId.emplace(key, id);
                faceEdges[base + k] = id;
            }
        }
    }
    edgeCount = static_cast<uint32_t>(edges.size() / 2);

    // Two incident faces per vertex for reverse-neighbor feedback, chosen from the rest geometry so
    // that the choice does not depend on how the caller numbered its faces.
    buildVertFace2();

    // 2) Compute average edge length + vertex 1-ring adjacency
    std::vector<std::vector<uint32_t>> vRing1(vCount);
    double lenSum = 0.0;
    for (uint32_t e = 0; e < edgeCount; ++e) {
        const uint32_t a = edges[e * 2];
        const uint32_t b = edges[e * 2 + 1];
        vRing1[a].push_back(b);
        vRing1[b].push_back(a);
        const float dx = restPositions[b * 3 + 0] - restPositions[a * 3 + 0];
        const float dy = restPositions[b * 3 + 1] - restPositions[a * 3 + 1];
        const float dz = restPositions[b * 3 + 2] - restPositions[a * 3 + 2];
        lenSum += static_cast<double>(std::sqrt(dx * dx + dy * dy + dz * dz));
    }
    avgEdgeLen = edgeCount > 0 ? static_cast<float>(lenSum / static_cast<double>(edgeCount)) : 0.01f;

    // 3) Connected components (BFS) so multi-layer garments split cleanly in BVH8
    compIds.assign(vCount, UINT32_MAX);
    uint32_t nextComp = 0;
    std::vector<uint32_t> queue;
    queue.reserve(vCount);
    for (uint32_t v = 0; v < vCount; ++v) {
        if (compIds[v] != UINT32_MAX) continue;
        compIds[v] = nextComp;
        queue.clear();
        queue.push_back(v);
        size_t head = 0;
        while (head < queue.size()) {
            const uint32_t cur = queue[head++];
            for (uint32_t nb : vRing1[cur]) {
                if (compIds[nb] == UINT32_MAX) {
                    compIds[nb] = nextComp;
                    queue.push_back(nb);
                }
            }
        }
        ++nextComp;
    }

    // 4) Pure 1-ring vertAdj8 (for BVH8 lazy leaf 1-ring exclusion) + Graph-JFA vertGraph8
    vertAdj8.assign(static_cast<size_t>(vCount) * 8, UINT32_MAX);
    vertGraph8.assign(static_cast<size_t>(vCount) * 8, UINT32_MAX);
    for (uint32_t v = 0; v < vCount; ++v) {
        const auto& r1 = vRing1[v];
        const size_t nAdj = std::min<size_t>(8, r1.size());
        for (size_t i = 0; i < nAdj; ++i) {
            vertAdj8[static_cast<size_t>(v) * 8 + i] = r1[i];
        }
        size_t out = 0;
        const size_t nG = std::min<size_t>(6, r1.size());
        for (size_t i = 0; i < nG; ++i) {
            vertGraph8[static_cast<size_t>(v) * 8 + out++] = r1[i];
        }
        // Add 2-hop and 4-hop jump links for fast Graph-JFA propagation
        if (!r1.empty() && out < 8) {
            uint32_t hop2 = UINT32_MAX;
            for (uint32_t n1 : r1) {
                for (uint32_t n2 : vRing1[n1]) {
                    if (n2 != v && !containsU32(r1, n2)) {
                        hop2 = n2;
                        break;
                    }
                }
                if (hop2 != UINT32_MAX) break;
            }
            if (hop2 != UINT32_MAX) {
                vertGraph8[static_cast<size_t>(v) * 8 + out++] = hop2;
                uint32_t cur = hop2;
                for (int step = 0; step < 2; ++step) {
                    const auto& cands = vRing1[cur];
                    if (!cands.empty()) {
                        const uint32_t next = cands[(static_cast<size_t>(v) + cur) % cands.size()];
                        if (next != v) cur = next;
                    }
                }
                if (cur != hop2 && cur != v && out < 8) {
                    vertGraph8[static_cast<size_t>(v) * 8 + out] = cur;
                }
            }
        }
    }

    // 5) Face adjacency (edge-sharing faces + 1 2-hop face)
    std::vector<std::vector<uint32_t>> edgeFaces(edgeCount);
    for (uint32_t f = 0; f < fCount; ++f) {
        for (uint32_t k = 0; k < 3; ++k) {
            const uint32_t edge = faceEdges[static_cast<size_t>(f) * 3 + k];
            if (edge != UINT32_MAX) {
                edgeFaces[edge].push_back(f);
            }
        }
    }
    std::vector<std::vector<uint32_t>> fAdj(fCount);
    for (const auto& fs : edgeFaces) {
        if (fs.size() < 2) continue;
        for (size_t i = 0; i < fs.size(); ++i) {
            for (size_t j = i + 1; j < fs.size(); ++j) {
                fAdj[fs[i]].push_back(fs[j]);
                fAdj[fs[j]].push_back(fs[i]);
            }
        }
    }
    faceAdj4.assign(static_cast<size_t>(fCount) * 4, UINT32_MAX);
    for (uint32_t f = 0; f < fCount; ++f) {
        const auto& adj = fAdj[f];
        size_t out = 0;
        const size_t nDirect = std::min<size_t>(3, adj.size());
        for (size_t i = 0; i < nDirect; ++i) {
            faceAdj4[static_cast<size_t>(f) * 4 + out++] = adj[i];
        }
        bool found2Hop = false;
        for (uint32_t nf : adj) {
            for (uint32_t nnf : fAdj[nf]) {
                if (nnf != f && !containsU32(adj, nnf) && out < 4) {
                    faceAdj4[static_cast<size_t>(f) * 4 + out++] = nnf;
                    found2Hop = true;
                    break;
                }
            }
            if (found2Hop) break;
        }
    }

    // 6) Edge adjacency (up to 6 vertex-sharing edges + 2 2-hop edges), ordered by rest geometry
    buildEdgeAdj8(explicitEdgesPtr != nullptr);
}

std::vector<uint32_t> CollisionMesh::buildBvh8Order(
    const std::vector<Vec3f>& centroids,
    const std::vector<uint32_t>& compIds,
    int numLevels
) {
    const size_t n = centroids.size();
    std::vector<uint32_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = static_cast<uint32_t>(i);
    if (n <= 8) return order;

    auto keyLess = [&](uint32_t a, uint32_t b, int axis, bool byComp) -> bool {
        if (byComp) {
            const uint32_t ca = compIds[a], cb = compIds[b];
            if (ca != cb) return ca < cb;
        }
        const Vec3f& pa = centroids[a];
        const Vec3f& pb = centroids[b];
        if (axis == 0) return pa.x < pb.x;
        if (axis == 1) return pa.y < pb.y;
        return pa.z < pb.z;
    };

    auto quickSelect = [&](size_t loInit, size_t hiInit, size_t k, int axis, bool byComp) {
        bool hasLowerBound = false;
        float lowerCoordinate = 0;
        uint32_t lowerComponent = 0;
        size_t lo = loInit;
        size_t hi = hiInit - 1;
        while (lo < hi) {
            const size_t mid = (lo + hi) >> 1;
            if (keyLess(order[mid], order[lo], axis, byComp)) std::swap(order[lo], order[mid]);
            if (keyLess(order[hi], order[lo], axis, byComp)) std::swap(order[lo], order[hi]);
            if (keyLess(order[hi], order[mid], axis, byComp)) std::swap(order[mid], order[hi]);
            const uint32_t pivot = order[mid];
            std::swap(order[mid], order[hi]);
            const Vec3f& point = centroids[pivot];
            const float coordinate = axis == 0 ? point.x : (axis == 1 ? point.y : point.z);
            const uint32_t component = byComp ? compIds[pivot] : 0;
            size_t store = lo;
            // A previous right split removed every key below its pivot.
            if (!hasLowerBound || component != lowerComponent || coordinate != lowerCoordinate) {
                for (size_t i = lo; i < hi; ++i) {
                    if (keyLess(order[i], pivot, axis, byComp)) {
                        std::swap(order[i], order[store]);
                        ++store;
                    }
                }
            }
            std::swap(order[store], order[hi]);
            if (store == k) return;
            if (store < k) {
                hasLowerBound = true;
                lowerCoordinate = coordinate;
                lowerComponent = component;
                lo = store + 1;
            } else {
                hi = store - 1;
            }
        }
    };

    auto splitRange = [&](size_t start, size_t end, size_t mid) {
        const float big = std::numeric_limits<float>::max();
        Vec3f bLo{big, big, big};
        Vec3f bHi{-big, -big, -big};
        uint32_t minC = UINT32_MAX, maxC = 0;
        for (size_t i = start; i < end; ++i) {
            const uint32_t id = order[i];
            const Vec3f& p = centroids[id];
            bLo.x = std::min(bLo.x, p.x); bLo.y = std::min(bLo.y, p.y); bLo.z = std::min(bLo.z, p.z);
            bHi.x = std::max(bHi.x, p.x); bHi.y = std::max(bHi.y, p.y); bHi.z = std::max(bHi.z, p.z);
            const uint32_t c = compIds[id];
            if (c < minC) minC = c;
            if (c > maxC) maxC = c;
        }
        const float ex = bHi.x - bLo.x;
        const float ey = bHi.y - bLo.y;
        const float ez = bHi.z - bLo.z;
        const int axis = (ex >= ey && ex >= ez) ? 0 : (ey >= ez ? 1 : 2);
        quickSelect(start, end, mid, axis, minC != maxC);
    };

    auto partitionPow2 = [&](auto&& self, size_t start, size_t end, size_t halfSpan) -> void {
        if (end - start <= 8 || halfSpan < 8) return;
        const size_t mid = start + halfSpan;
        if (mid < end) splitRange(start, end, mid);
        const size_t nextHalf = halfSpan >> 1;
        if (nextHalf >= 8) {
            self(self, start, std::min(mid, end), nextHalf);
            if (mid < end) self(self, mid, end, nextHalf);
        }
    };

    const int maxShift = static_cast<int>(sizeof(size_t) * 8) - 4;
    int shift = 0;
    if (numLevels > 1) {
        const int clampedLevels = std::min(numLevels - 1, maxShift / 3);
        shift = 3 * clampedLevels;
    }
    const size_t rootSpan = size_t(1) << shift;
    partitionPow2(partitionPow2, 0, n, rootSpan * 4);
    return order;
}

} // namespace fcd
