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

    // Incident faces per vertex (first & last distinct incident face for reverse-neighbor feedback)
    vertFace2.assign(static_cast<size_t>(vCount) * 2, UINT32_MAX);
    for (uint32_t f = 0; f < fCount; ++f) {
        const size_t base = static_cast<size_t>(f) * 3;
        for (uint32_t k = 0; k < 3; ++k) {
            const size_t dst = static_cast<size_t>(faces[base + k]) * 2;
            if (vertFace2[dst] == UINT32_MAX) {
                vertFace2[dst] = f;
            } else if (vertFace2[dst] != f) {
                vertFace2[dst + 1] = f;
            }
        }
    }

    // 2) Compute average edge length + vertex 1-ring adjacency + incident edge lists
    std::vector<std::vector<uint32_t>> vRing1(vCount);
    std::vector<std::vector<uint32_t>> vEdges(vCount);
    double lenSum = 0.0;
    for (uint32_t e = 0; e < edgeCount; ++e) {
        const uint32_t a = edges[e * 2];
        const uint32_t b = edges[e * 2 + 1];
        vRing1[a].push_back(b);
        vRing1[b].push_back(a);
        vEdges[a].push_back(e);
        vEdges[b].push_back(e);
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

    // 6) Edge adjacency (up to 6 vertex-sharing edges + 2 2-hop edges)
    edgeAdj8.assign(static_cast<size_t>(edgeCount) * 8, UINT32_MAX);
    auto incident = [&](uint32_t edge, uint32_t vertex) {
        return edges[edge * 2] == vertex || edges[edge * 2 + 1] == vertex;
    };
    for (uint32_t e = 0; e < edgeCount; ++e) {
        const uint32_t a = edges[e * 2], b = edges[e * 2 + 1];
        uint32_t* row = edgeAdj8.data() + static_cast<size_t>(e) * 8;
        size_t count = 0;
        for (uint32_t ne : vEdges[a]) {
            if (ne == e) continue;
            row[count++] = ne;
            if (count == 6) break;
        }
        if (count < 6 && a != b) {
            for (uint32_t ne : vEdges[b]) {
                if (incident(ne, a)) continue;
                // A self-loop occurs twice consecutively in its incident list.
                if (count > 0 && row[count - 1] == ne) continue;
                row[count++] = ne;
                if (count == 6) break;
            }
        }
        if (count == 0) continue;

        // Jump via the first and last direct neighbors, including the last
        // neighbor beyond the six stored above on a high-valence vertex.
        uint32_t last = row[count - 1];
        if (count == 6) {
            auto fromB = a == b ? vEdges[b].rend() :
                std::find_if(vEdges[b].rbegin(), vEdges[b].rend(), [&](uint32_t ne) { return !incident(ne, a); });
            if (fromB != vEdges[b].rend()) {
                last = *fromB;
            } else {
                auto fromA = std::find_if(vEdges[a].rbegin(), vEdges[a].rend(), [&](uint32_t ne) { return ne != e; });
                if (fromA != vEdges[a].rend()) last = *fromA;
            }
        }
        size_t out = count;
        for (size_t i = 0; i < std::min<size_t>(2, count); ++i) {
            const uint32_t via = i == 0 ? row[0] : last;
            for (int endpoint = 0; endpoint < 2; ++endpoint) {
                const uint32_t vertex = edges[via * 2 + endpoint];
                if (vertex == a || vertex == b) continue;
                for (uint32_t ne : vEdges[vertex]) {
                    if (!incident(ne, a) && !incident(ne, b)) {
                        row[out++] = ne;
                        break;
                    }
                }
                break;
            }
        }
    }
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
