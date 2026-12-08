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
    public let faceEdges: [UInt32]      // [F * 3]: 3 edge IDs per face (for VT-derived EE)
    public let edgeAdj8: [UInt32]       // [E * 8]: up to 6 vertex-adjacent + 2 2-hop edges
    public let compIds: [UInt32]        // [V]: connected component ID per vertex

    /// Build all topology tables automatically from raw triangle mesh `(restPositions, faces)`.
    public init(restPositions: [Float], faces: [UInt32], edges explicitEdges: [UInt32]? = nil) {
        let vCount = restPositions.count / 3
        let fCount = faces.count / 3
        self.vertexCount = vCount
        self.faceCount = fCount
        self.restPositions = restPositions
        self.faces = faces

        // 1) Build unique undirected edges (or use caller-provided edge list)
        var edgeList: [UInt32]
        var edgeKeyToId = [UInt64: UInt32]()
        if let provided = explicitEdges {
            edgeList = provided
            let eCnt = provided.count / 2
            edgeKeyToId.reserveCapacity(eCnt * 2)
            for e in 0..<eCnt {
                let a = provided[e * 2], b = provided[e * 2 + 1]
                let key = (UInt64(min(a, b)) << 32) | UInt64(max(a, b))
                edgeKeyToId[key] = UInt32(e)
            }
        } else {
            edgeList = []
            edgeList.reserveCapacity(fCount * 3)
            edgeKeyToId.reserveCapacity(fCount * 3)
            for f in 0..<fCount {
                let v0 = faces[f * 3], v1 = faces[f * 3 + 1], v2 = faces[f * 3 + 2]
                let triEdges: [(UInt32, UInt32)] = [(v0, v1), (v1, v2), (v2, v0)]
                for (a, b) in triEdges {
                    let lo = min(a, b), hi = max(a, b)
                    let key = (UInt64(lo) << 32) | UInt64(hi)
                    if edgeKeyToId[key] == nil {
                        let eid = UInt32(edgeList.count / 2)
                        edgeKeyToId[key] = eid
                        edgeList.append(lo)
                        edgeList.append(hi)
                    }
                }
            }
        }
        let eCount = edgeList.count / 2
        self.edgeCount = eCount
        self.edges = edgeList

        var fEdges = [UInt32](repeating: UInt32.max, count: fCount * 3)
        for f in 0..<fCount {
            let v0 = faces[f * 3], v1 = faces[f * 3 + 1], v2 = faces[f * 3 + 2]
            let pairs: [(UInt32, UInt32)] = [(v0, v1), (v1, v2), (v2, v0)]
            for k in 0..<3 {
                let a = pairs[k].0, b = pairs[k].1
                let key = (UInt64(min(a, b)) << 32) | UInt64(max(a, b))
                fEdges[f * 3 + k] = edgeKeyToId[key] ?? UInt32.max
            }
        }
        self.faceEdges = fEdges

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
            let v0 = faces[f * 3], v1 = faces[f * 3 + 1], v2 = faces[f * 3 + 2]
            for (a, b) in [(v0, v1), (v1, v2), (v2, v0)] {
                let key = (UInt64(min(a, b)) << 32) | UInt64(max(a, b))
                if let eid = edgeKeyToId[key] {
                    edgeFaces[Int(eid)].append(UInt32(f))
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
        for e in 0..<eCount {
            let a = Int(edgeList[e * 2]), b = Int(edgeList[e * 2 + 1])
            var adj = [UInt32]()
            for ne in vEdges[a] where Int(ne) != e { adj.append(ne) }
            for ne in vEdges[b] where Int(ne) != e && !adj.contains(ne) { adj.append(ne) }
            var out = 0
            for i in 0..<min(6, adj.count) {
                eAdj8[e * 8 + out] = adj[i]
                out += 1
            }
            if !adj.isEmpty && out < 8 {
                let first = Int(adj[0])
                let fa = Int(edgeList[first * 2]), fb = Int(edgeList[first * 2 + 1])
                for nne in vEdges[fa] + vEdges[fb] {
                    if Int(nne) != e && !adj.contains(nne) && out < 8 {
                        eAdj8[e * 8 + out] = nne
                        out += 1
                        break
                    }
                }
            }
            if adj.count > 1 && out < 8 {
                let second = Int(adj[adj.count - 1])
                let sa = Int(edgeList[second * 2]), sb = Int(edgeList[second * 2 + 1])
                for nne in vEdges[sa] + vEdges[sb] {
                    if Int(nne) != e && !adj.contains(nne) && out < 8 {
                        eAdj8[e * 8 + out] = nne
                        out += 1
                        break
                    }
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
            var lo = loInit
            var hi = hiInit - 1
            while lo < hi {
                let mid = (lo + hi) >> 1
                if keyLess(order[mid], order[lo], axis: axis, byComp: byComp) { order.swapAt(lo, mid) }
                if keyLess(order[hi], order[lo], axis: axis, byComp: byComp) { order.swapAt(lo, hi) }
                if keyLess(order[hi], order[mid], axis: axis, byComp: byComp) { order.swapAt(mid, hi) }
                let pivot = order[mid]
                order.swapAt(mid, hi)
                var store = lo
                for i in lo..<hi {
                    if keyLess(order[i], pivot, axis: axis, byComp: byComp) {
                        order.swapAt(i, store)
                        store += 1
                    }
                }
                order.swapAt(store, hi)
                if store == k { return }
                if store < k { lo = store + 1 } else { hi = store - 1 }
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
