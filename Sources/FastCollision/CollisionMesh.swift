import Foundation
import simd

/// Pure triangle-mesh topology & spatial ordering required by both `st-knn` and `bvh8`.
public struct CollisionMesh {
    public let vertexCount: Int
    public let faceCount: Int
    public let edgeCount: Int
    public let restPositions: [Float]   // [V * 3]
    public let faces: [UInt32]          // [F * 3]
    public let edges: [UInt32]          // [E * 2]
    public let avgEdgeLen: Float

    // Graph-JFA + 1-ring exclusion tables
    public let vertGraph8: [UInt32]     // [V * 8]: up to 6 1-ring + 2 multi-hop jump neighbors
    public let vertAdj8: [UInt32]       // [V * 8]: pure 1-ring neighbors (used by BVH8 lazy leaf exclusion)
    public let faceAdj4: [UInt32]       // [F * 4]: 3 edge-adjacent + 1 2-hop face
    public let vertFace2: [UInt32]      // [V * 2]: up to 2 incident face IDs per vertex (for reverse-neighbor feedback)
    public let faceEdges: [UInt32]      // [F * 3]: 3 edge IDs per face (for VT-derived EE)
    public let edgeAdj8: [UInt32]       // [E * 8]: up to 6 vertex-adjacent + 2 2-hop edges
    public let compIds: [UInt32]        // [V]: connected component ID per vertex

    /// Whether every index in `faces` names one of `vertexCount` vertices, as `init` requires.
    public static func facesAreInRange(_ faces: [UInt32], vertexCount: Int) -> Bool {
        faces.allSatisfy { Int($0) < vertexCount }
    }

    /// Build all topology tables automatically from raw triangle mesh `(restPositions, faces)`.
    /// Every face index must be below `restPositions.count / 3` (an out-of-range index traps);
    /// check untrusted topology with `facesAreInRange(_:vertexCount:)` first.
    public init(restPositions: [Float], faces: [UInt32], edges explicitEdges: [UInt32]? = nil) {
        let vCount = restPositions.count / 3
        let fCount = faces.count / 3
        self.vertexCount = vCount
        self.faceCount = fCount
        self.restPositions = restPositions
        self.faces = faces

        // 1) Build unique undirected edges (or use caller-provided edge list)
        var edgeList = explicitEdges ?? []
        var edgeKeyToId = [UInt64: UInt32]()
        func edgeKey(_ a: UInt32, _ b: UInt32) -> UInt64 {
            (UInt64(min(a, b)) << 32) | UInt64(max(a, b))
        }
        if explicitEdges != nil {
            edgeKeyToId.reserveCapacity(edgeList.count / 2)
            for e in 0..<(edgeList.count / 2) {
                edgeKeyToId[edgeKey(edgeList[e * 2], edgeList[e * 2 + 1])] = UInt32(e)
            }
        } else {
            edgeList.reserveCapacity(fCount * 3)
            edgeKeyToId.reserveCapacity(fCount * 3)
        }

        var fEdges = [UInt32](repeating: UInt32.max, count: fCount * 3)
        for f in 0..<fCount {
            let base = f * 3
            for k in 0..<3 {
                let a = faces[base + k], b = faces[base + (k + 1) % 3]
                let key = edgeKey(a, b)
                if let id = edgeKeyToId[key] {
                    fEdges[base + k] = id
                } else if explicitEdges == nil {
                    let id = UInt32(edgeList.count / 2)
                    edgeList.append(min(a, b))
                    edgeList.append(max(a, b))
                    edgeKeyToId[key] = id
                    fEdges[base + k] = id
                }
            }
        }
        let eCount = edgeList.count / 2
        self.edgeCount = eCount
        self.edges = edgeList
        self.faceEdges = fEdges

        // Incident faces per vertex (first & last distinct incident face for reverse-neighbor feedback)
        var vFace2 = [UInt32](repeating: UInt32.max, count: vCount * 2)
        for f in 0..<fCount {
            let fId = UInt32(f)
            let base = f * 3
            for k in 0..<3 {
                let dst = Int(faces[base + k]) * 2
                if vFace2[dst] == UInt32.max {
                    vFace2[dst] = fId
                } else if vFace2[dst] != fId {
                    vFace2[dst + 1] = fId
                }
            }
        }
        self.vertFace2 = vFace2

        // 2) Compute average edge length + vertex 1-ring adjacency + incident edge lists
        var vRing1 = [[UInt32]](repeating: [], count: vCount)
        var vEdges = [[UInt32]](repeating: [], count: vCount)
        var lenSum: Double = 0
        for e in 0..<eCount {
            let a = Int(edgeList[e * 2]), b = Int(edgeList[e * 2 + 1])
            vRing1[a].append(UInt32(b))
            vRing1[b].append(UInt32(a))
            vEdges[a].append(UInt32(e))
            vEdges[b].append(UInt32(e))
            let dx = restPositions[b * 3] - restPositions[a * 3]
            let dy = restPositions[b * 3 + 1] - restPositions[a * 3 + 1]
            let dz = restPositions[b * 3 + 2] - restPositions[a * 3 + 2]
            lenSum += Double(sqrt(dx * dx + dy * dy + dz * dz))
        }
        self.avgEdgeLen = eCount > 0 ? Float(lenSum / Double(eCount)) : 0.01

        // 3) Connected components (BFS) so multi-layer garments split cleanly in BVH8
        var comps = [UInt32](repeating: UInt32.max, count: vCount)
        var nextComp: UInt32 = 0
        var queue = [Int]()
        queue.reserveCapacity(vCount)
        for v in 0..<vCount {
            if comps[v] != UInt32.max { continue }
            comps[v] = nextComp
            queue.removeAll(keepingCapacity: true)
            queue.append(v)
            var head = 0
            while head < queue.count {
                let cur = queue[head]; head += 1
                for nb in vRing1[cur] {
                    let ni = Int(nb)
                    if comps[ni] == UInt32.max {
                        comps[ni] = nextComp
                        queue.append(ni)
                    }
                }
            }
            nextComp += 1
        }
        self.compIds = comps

        // 4) Pure 1-ring vertAdj8 (for BVH8 lazy leaf 1-ring exclusion) + Graph-JFA vertGraph8
        var adj8 = [UInt32](repeating: UInt32.max, count: vCount * 8)
        var graph8 = [UInt32](repeating: UInt32.max, count: vCount * 8)
        for v in 0..<vCount {
            let r1 = vRing1[v]
            for i in 0..<min(8, r1.count) {
                adj8[v * 8 + i] = r1[i]
            }
            var out = 0
            for i in 0..<min(6, r1.count) {
                graph8[v * 8 + out] = r1[i]
                out += 1
            }
            // Add 2-hop and 4-hop jump links for fast Graph-JFA propagation
            if !r1.isEmpty && out < 8 {
                var hop2 = UInt32.max
                outer2: for n1 in r1 {
                    for n2 in vRing1[Int(n1)] {
                        if Int(n2) != v && !r1.contains(n2) {
                            hop2 = n2
                            break outer2
                        }
                    }
                }
                if hop2 != UInt32.max {
                    graph8[v * 8 + out] = hop2
                    out += 1
                    var cur = hop2
                    for _ in 0..<2 {
                        let cands = vRing1[Int(cur)]
                        if !cands.isEmpty {
                            let next = cands[(v + Int(cur)) % cands.count]
                            if Int(next) != v { cur = next }
                        }
                    }
                    if cur != hop2 && Int(cur) != v && out < 8 {
                        graph8[v * 8 + out] = cur
                    }
                }
            }
        }
        self.vertAdj8 = adj8
        self.vertGraph8 = graph8

        // 5) Face adjacency (edge-sharing faces + 1 2-hop face)
        var edgeFaces = [[UInt32]](repeating: [], count: eCount)
        for f in 0..<fCount {
            for k in 0..<3 {
                let edge = fEdges[f * 3 + k]
                if edge != UInt32.max {
                    edgeFaces[Int(edge)].append(UInt32(f))
                }
            }
        }
        var fAdj = [[UInt32]](repeating: [], count: fCount)
        for fs in edgeFaces where fs.count >= 2 {
            for i in 0..<fs.count {
                for j in (i + 1)..<fs.count {
                    fAdj[Int(fs[i])].append(fs[j])
                    fAdj[Int(fs[j])].append(fs[i])
                }
            }
        }
        var fAdj4 = [UInt32](repeating: UInt32.max, count: fCount * 4)
        for f in 0..<fCount {
            let adj = fAdj[f]
            var out = 0
            for i in 0..<min(3, adj.count) {
                fAdj4[f * 4 + out] = adj[i]
                out += 1
            }
            outerF: for nf in adj {
                for nnf in fAdj[Int(nf)] {
                    if Int(nnf) != f && !adj.contains(nnf) && out < 4 {
                        fAdj4[f * 4 + out] = nnf
                        out += 1
                        break outerF
                    }
                }
            }
        }
        self.faceAdj4 = fAdj4

        // 6) Edge adjacency (up to 6 vertex-sharing edges + 2 2-hop edges)
        var eAdj8 = [UInt32](repeating: UInt32.max, count: eCount * 8)
        func incident(_ edge: UInt32, to vertex: Int) -> Bool {
            let eo = Int(edge) * 2
            return edgeList[eo] == UInt32(vertex) || edgeList[eo + 1] == UInt32(vertex)
        }
        for e in 0..<eCount {
            let a = Int(edgeList[e * 2]), b = Int(edgeList[e * 2 + 1])
            let base = e * 8
            var count = 0
            for ne in vEdges[a] where Int(ne) != e {
                eAdj8[base + count] = ne
                count += 1
                if count == 6 { break }
            }
            if count < 6 && a != b {
                for ne in vEdges[b] where !incident(ne, to: a) {
                    // A self-loop occurs twice consecutively in its incident list.
                    if count > 0 && eAdj8[base + count - 1] == ne { continue }
                    eAdj8[base + count] = ne
                    count += 1
                    if count == 6 { break }
                }
            }
            if count == 0 { continue }

            // Jump via the first and last direct neighbors, including the last
            // neighbor beyond the six stored above on a high-valence vertex.
            var last = eAdj8[base + count - 1]
            if count == 6 {
                if a != b, let ne = vEdges[b].last(where: { !incident($0, to: a) }) {
                    last = ne
                } else if let ne = vEdges[a].last(where: { Int($0) != e }) {
                    last = ne
                }
            }
            var out = count
            for i in 0..<min(2, count) {
                let via = Int(i == 0 ? eAdj8[base] : last)
                for endpoint in 0..<2 {
                    let vertex = Int(edgeList[via * 2 + endpoint])
                    if vertex == a || vertex == b { continue }
                    if let ne = vEdges[vertex].first(where: { !incident($0, to: a) && !incident($0, to: b) }) {
                        eAdj8[base + out] = ne
                        out += 1
                    }
                    break
                }
            }
        }
        self.edgeAdj8 = eAdj8
    }

    /// Build component-aware spatial-median 8-way BVH8 primitive ordering.
    public static func buildBvh8Order(centroids: [SIMD3<Float>], compIds: [UInt32], numLevels: Int) -> [UInt32] {
        let n = centroids.count
        var order = (0..<n).map { UInt32($0) }
        if n <= 8 { return order }

        func keyLess(_ a: UInt32, _ b: UInt32, axis: Int, byComp: Bool) -> Bool {
            if byComp {
                let ca = compIds[Int(a)], cb = compIds[Int(b)]
                if ca != cb { return ca < cb }
            }
            let pa = centroids[Int(a)], pb = centroids[Int(b)]
            if axis == 0 { return pa.x < pb.x }
            if axis == 1 { return pa.y < pb.y }
            return pa.z < pb.z
        }

        func quickSelect(_ loInit: Int, _ hiInit: Int, _ k: Int, axis: Int, byComp: Bool) {
            var hasLowerBound = false
            var lowerCoordinate: Float = 0
            var lowerComponent: UInt32 = 0
            var lo = loInit
            var hi = hiInit - 1
            while lo < hi {
                let mid = (lo + hi) >> 1
                if keyLess(order[mid], order[lo], axis: axis, byComp: byComp) { order.swapAt(lo, mid) }
                if keyLess(order[hi], order[lo], axis: axis, byComp: byComp) { order.swapAt(lo, hi) }
                if keyLess(order[hi], order[mid], axis: axis, byComp: byComp) { order.swapAt(mid, hi) }
                let pivot = order[mid]
                order.swapAt(mid, hi)
                let coordinate = centroids[Int(pivot)][axis]
                let component = byComp ? compIds[Int(pivot)] : 0
                var store = lo
                // After a right split, the remaining range has no key below that pivot.
                // An equal pivot can keep the original swaps and skip the partition scan.
                if !hasLowerBound || coordinate != lowerCoordinate || component != lowerComponent {
                    for i in lo..<hi {
                        if keyLess(order[i], pivot, axis: axis, byComp: byComp) {
                            order.swapAt(i, store)
                            store += 1
                        }
                    }
                }
                order.swapAt(store, hi)
                if store == k { return }
                if store < k {
                    hasLowerBound = true
                    lowerCoordinate = coordinate
                    lowerComponent = component
                    lo = store + 1
                } else {
                    hi = store - 1
                }
            }
        }

        func splitRange(_ start: Int, _ end: Int, _ mid: Int) {
            var bLo = SIMD3<Float>(repeating: Float.greatestFiniteMagnitude)
            var bHi = SIMD3<Float>(repeating: -Float.greatestFiniteMagnitude)
            var minC = UInt32.max, maxC: UInt32 = 0
            for i in start..<end {
                let id = Int(order[i])
                let p = centroids[id]
                bLo = simd_min(bLo, p)
                bHi = simd_max(bHi, p)
                let c = compIds[id]
                if c < minC { minC = c }
                if c > maxC { maxC = c }
            }
            let ext = bHi - bLo
            let axis = (ext.x >= ext.y && ext.x >= ext.z) ? 0 : (ext.y >= ext.z ? 1 : 2)
            quickSelect(start, end, mid, axis: axis, byComp: minC != maxC)
        }

        func partitionPow2(_ start: Int, _ end: Int, _ halfSpan: Int) {
            if end - start <= 8 || halfSpan < 8 { return }
            let mid = start + halfSpan
            if mid < end { splitRange(start, end, mid) }
            let nextHalf = halfSpan >> 1
            if nextHalf >= 8 {
                partitionPow2(start, min(mid, end), nextHalf)
                if mid < end { partitionPow2(mid, end, nextHalf) }
            }
        }

        let rootSpan = 1 << (3 * max(0, numLevels - 1))
        partitionPow2(0, n, rootSpan * 4)
        return order
    }
}
