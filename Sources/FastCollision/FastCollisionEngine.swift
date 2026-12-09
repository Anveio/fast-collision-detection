import Foundation
import Metal
import simd

public enum CollisionBackend: Int32 {
    /// Spatio-Temporal k-NN: Graph-JFA Top-K temporal propagation + lossy rotating hash sampler.
    case stKnn = 0
    /// 8-wide conservative FP16 Newton-style GPU BVH8 (3-dispatch fused refit + query).
    case bvh8 = 1
    /// Counting-sort uniform-grid spatial hash (exact baseline).
    case gridHash = 2
    /// meshlet-knn: exact meshlet-coherent Top-K discovery every few steps (and on fast motion),
    /// cheap Top-K re-verification in between; EE derived from VT, with samples on long edges.
    case meshletKnn = 3
}

public struct CollisionConfig {
    public var backend: CollisionBackend
    public var queryRadius: Float
    public var maxVtPairs: Int
    public var maxEePairs: Int
    /// ST-kNN: rebuild lossy hash table every N steps (2 = alternating hash-free, 1 = every step, 0 = hash-free).
    public var hashStride: Int
    /// BVH8: refit + query every N steps (1 = exact every step, 2 = 2-step amortized).
    public var bvhStride: Int
    /// BVH8: nearest candidates kept per query (0 = auto: 4 * bvhStride, capped at 16).
    /// Amortized steps reuse the last pair list, so it has to hold the contacts that
    /// become nearest before the next detection, not just the current nearest 4.
    /// Resolved when the engine is created: later changes to either field keep that Top-K.
    public var bvhTopK: Int

    /// Resolved BVH8 top-K (4...16).
    public var resolvedBvhTopK: Int {
        let k = bvhTopK > 0 ? bvhTopK : 4 * max(1, bvhStride)
        return min(16, max(4, k))
    }

    public init(
        backend: CollisionBackend = .stKnn,
        queryRadius: Float = 0.0075,
        maxVtPairs: Int = 0,
        maxEePairs: Int = 0,
        hashStride: Int = 2,
        bvhStride: Int = 1,
        bvhTopK: Int = 0
    ) {
        self.backend = backend
        self.queryRadius = queryRadius
        self.maxVtPairs = maxVtPairs
        self.maxEePairs = maxEePairs
        self.hashStride = hashStride
        self.bvhStride = bvhStride
        self.bvhTopK = bvhTopK
    }
}

public struct CollisionResult {
    public let vtV: [UInt32]
    public let vtF: [UInt32]
    public let ee0: [UInt32]
    public let ee1: [UInt32]
    public let gpuMs: Double
}

private struct StKnnParams {
    var vertexCount: UInt32 = 0
    var faceCount: UInt32 = 0
    var edgeCount: UInt32 = 0
    var maxVtPairs: UInt32 = 0
    var maxEePairs: UInt32 = 0
    var hashBuckets: UInt32 = 0
    var hashMask: UInt32 = 0
    var detectCount: UInt32 = 0
    var queryRadius: Float = 0.0075
    var localRestRadius: Float = 0.015
    var invCellSize: Float = 1.0 / 0.015
    var edgeParallelEps: Float = 1e-10
    var facePatchCount: UInt32 = 0
    var enablePatchCull: UInt32 = 0
    var invCellSizeE: Float = 1.0 / 0.02
    var doHash: UInt32 = 1
    var edgeProbePhase: UInt32 = 0
}

private struct Bvh8Params {
    var vertexCount: UInt32 = 0
    var primCount: UInt32 = 0
    var numLevels: UInt32 = 0
    var maxPairs: UInt32 = 0
    var queryRadius: Float = 0.0075
    var queryRadiusSq: Float = 0.0075 * 0.0075
    var predictScale: Float = 0.0
    var levelOffset: (UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32) = (0, 0, 0, 0, 0, 0, 0, 0)
    var levelCount:  (UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32) = (0, 0, 0, 0, 0, 0, 0, 0)
}

private struct Bvh8UpperParams {
    var startLevel: UInt32 = 3
    var faceInCount: UInt32 = 0
    var edgeInCount: UInt32 = 0
    var faceTgCount: UInt32 = 0
}

private struct GridHashParams {
    var vertexCount: UInt32 = 0
    var faceCount: UInt32 = 0
    var edgeCount: UInt32 = 0
    var maxVtPairs: UInt32 = 0
    var maxEePairs: UInt32 = 0
    var hashBuckets: UInt32 = 0
    var hashMask: UInt32 = 0
    var numBlocks: UInt32 = 0
    var invCellF: Float = 1.0
    var invCellE: Float = 1.0
    var queryRadiusSq: Float = 0.0075 * 0.0075
    var pad0: UInt32 = 0
}

private struct Bvh8CflIndirectParams {
    var bottomTg: UInt32 = 0
    var upper0Tg: UInt32 = 0
    var upper1Tg: UInt32 = 0
    var queryTg: UInt32 = 0
}

private struct StCflIndirectParams {
    var clearTg: UInt32 = 0
    var forgetBuild: UInt32 = 0
    var pad1: UInt32 = 0
    var pad2: UInt32 = 0
}

/// Pluggable GPU self-collision detection engine supporting `st-knn`, `bvh8`, `grid-hash`, and `meshlet-knn`.
/// Supports zero-copy encoding directly into a caller's `MTLComputeCommandEncoder` (zero overhead)
/// as well as a standalone `detect(positions:)` API for C/Python/tests.
public final class FastCollisionEngine {
    public let device: MTLDevice
    public let queue: MTLCommandQueue
    public let mesh: CollisionMesh
    public var config: CollisionConfig
    /// Output limits for raw pointer copies. Swept GPU calls can use the space in their buffers.
    /// Explicit configuration limits also apply to Swift-owned CollisionResult arrays.
    public let maxVtPairs: Int
    public let maxEePairs: Int
    /// Maximum standalone result sizes, including both poses on a swept frame.
    public let resultVtCapacity: Int
    public let resultEeCapacity: Int

    private let pipelines: CollisionPipelines
    /// BVH8 kernels for a `bvhStride` moved across 1 after init: only the swept refit writes the
    /// extrapolated positions that amortized queries read. Top-K stays the one the buffers hold.
    private lazy var otherSweepPipelines = try! CollisionPipelines.load(
        device: device, topK: pipelines.topK, swept: !pipelines.swept)

    // Static topology buffers
    private let bufFaces: MTLBuffer
    private let bufEdges: MTLBuffer
    private let bufVertGraph8: MTLBuffer
    private let bufVertAdj8: MTLBuffer
    private let bufFaceAdj4: MTLBuffer
    private let bufFaceEdges: MTLBuffer
    private let bufEdgeAdj8: MTLBuffer
    private let bufVertFace2: MTLBuffer

    // ST-kNN state buffers
    private let hashBuckets: UInt32
    private let bufFaceHashCount: MTLBuffer
    private let bufFaceHashSlots: MTLBuffer
    /// Per-step packed geometry: 48 bytes per face, 32 per edge (StFaceGeo / StEdgeGeo in StKnn.metal).
    /// Only the GPU touches it and every ST-kNN step rewrites all of it, so the storage is private,
    /// left uninitialised, and allocated when ST-kNN first runs.
    private lazy var stGeoBuffers: (face: MTLBuffer, edge: MTLBuffer) = (
        device.makeBuffer(length: max(1, mesh.faceCount) * 48, options: .storageModePrivate)!,
        device.makeBuffer(length: max(1, mesh.edgeCount) * 32, options: .storageModePrivate)!
    )
    /// `bufStDoHashFlag` may still hold a CFL-triggered refresh, or the record of a hash build,
    /// from an earlier step.
    private var stHashStateMayBeSet = false
    private let bufVtCandA: MTLBuffer
    private let bufVtCandB: MTLBuffer
    private let bufEeCandA: MTLBuffer
    private let bufEeCandB: MTLBuffer
    private let bufVtRevA: MTLBuffer
    private let bufVtRevB: MTLBuffer
    private let bufEeRevA: MTLBuffer
    private let bufEeRevB: MTLBuffer
    private let bufStPrevPos4: MTLBuffer
    private let bufStCflFlag: MTLBuffer
    private let bufStDoHashFlag: MTLBuffer
    private let bufStIndirectArgs: MTLBuffer
    private var stU = StKnnParams()

    // BVH8 state buffers
    private var bvh8FaceU = Bvh8Params()
    private var bvh8EdgeU = Bvh8Params()
    private let bvh8FaceLevelCounts: [UInt32]
    private let bvh8EdgeLevelCounts: [UInt32]
    private let bufBvh8FastFlag: MTLBuffer
    // One midpoint output range per query, allocated on the first eligible swept step.
    private lazy var bvh8SweptRanges = Self.makeZeroBuf(device, max(1, mesh.vertexCount + mesh.edgeCount) * 8)
    private lazy var bvh8Buffers = Bvh8Buffers(
        device: device, mesh: mesh,
        faceLevels: Int(bvh8FaceU.numLevels), edgeLevels: Int(bvh8EdgeU.numLevels),
        faceCounts: bvh8FaceLevelCounts, edgeCounts: bvh8EdgeLevelCounts, topK: pipelines.topK
    )

    // GridHash state buffers
    private let gridBuckets: UInt32
    private let bufGridFaceHash: MTLBuffer
    private let bufGridEdgeHash: MTLBuffer
    private let bufGridFaceCount: MTLBuffer
    private let bufGridEdgeCount: MTLBuffer
    private let bufGridFaceOffset: MTLBuffer
    private let bufGridEdgeOffset: MTLBuffer
    private let bufGridFaceCursor: MTLBuffer
    private let bufGridEdgeCursor: MTLBuffer
    private let bufGridFaceBlockSums: MTLBuffer
    private let bufGridEdgeBlockSums: MTLBuffer
    private let bufGridFaceSorted: MTLBuffer
    private let bufGridEdgeSorted: MTLBuffer
    private var gridU = GridHashParams()

    // meshlet-knn state (built lazily on first use)
    private var meshletKnn: MeshletKnn?

    // Standalone (CPU/Python/C) scratch buffers
    private let bufStandalonePos: MTLBuffer
    private let bufStandaloneVtV: MTLBuffer
    private let bufStandaloneVtF: MTLBuffer
    private let bufStandaloneEe0: MTLBuffer
    private let bufStandaloneEe1: MTLBuffer
    private let bufStandaloneCounters: MTLBuffer

    public private(set) var stepCounter: UInt32 = 0
    private var bvhDetectCount: UInt32 = 0
    private var lastBvhDetectStep: UInt32 = 0

    private struct Bvh8Buffers {
        let faceVerts: MTLBuffer
        let edgeVerts: MTLBuffer
        let edgeChildMaxIDs: MTLBuffer
        let vertOrder: MTLBuffer
        let faceNodes: MTLBuffer
        let edgeNodes: MTLBuffer
        let pos4A: MTLBuffer
        let pos4B: MTLBuffer
        let predPos4: MTLBuffer
        let indirectArgs: MTLBuffer
        let faceScratchA: MTLBuffer
        let faceScratchB: MTLBuffer
        let edgeScratchA: MTLBuffer
        let edgeScratchB: MTLBuffer
        // Previous detection's Top-K ordered slots per VT / EE query (warm start), 0xFFFFFFFF = none.
        let prevVt: MTLBuffer
        let prevEe: MTLBuffer

        func resetWarmStart() {
            memset(prevVt.contents(), 0xFF, prevVt.length)
            memset(prevEe.contents(), 0xFF, prevEe.length)
        }

        init(device: MTLDevice, mesh: CollisionMesh, faceLevels: Int, edgeLevels: Int,
             faceCounts: [UInt32], edgeCounts: [UInt32], topK: Int) {
            let v = mesh.vertexCount, f = mesh.faceCount, e = mesh.edgeCount
            prevVt = FastCollisionEngine.makeZeroBuf(device, max(1, v * topK) * 4)
            prevEe = FastCollisionEngine.makeZeroBuf(device, max(1, e * topK) * 4)
            memset(prevVt.contents(), 0xFF, prevVt.length)
            memset(prevEe.contents(), 0xFF, prevEe.length)
            var vertCentroids = [SIMD3<Float>](repeating: .zero, count: v)
            for i in 0..<v {
                vertCentroids[i] = SIMD3<Float>(mesh.restPositions[i*3], mesh.restPositions[i*3+1], mesh.restPositions[i*3+2])
            }
            var faceCentroids = [SIMD3<Float>](repeating: .zero, count: f)
            var faceComps = [UInt32](repeating: 0, count: f)
            for i in 0..<f {
                let a = Int(mesh.faces[i*3]), b = Int(mesh.faces[i*3+1]), c = Int(mesh.faces[i*3+2])
                faceCentroids[i] = (vertCentroids[a] + vertCentroids[b] + vertCentroids[c]) * (1.0 / 3.0)
                faceComps[i] = mesh.compIds[a]
            }
            var edgeCentroids = [SIMD3<Float>](repeating: .zero, count: e)
            var edgeComps = [UInt32](repeating: 0, count: e)
            for i in 0..<e {
                let a = Int(mesh.edges[i*2]), b = Int(mesh.edges[i*2+1])
                edgeCentroids[i] = (vertCentroids[a] + vertCentroids[b]) * 0.5
                edgeComps[i] = mesh.compIds[a]
            }

            let faceOrder = CollisionMesh.buildBvh8Order(centroids: faceCentroids, compIds: faceComps, numLevels: faceLevels)
            var faceVerts = [SIMD4<UInt32>](repeating: .zero, count: f)
            for k in 0..<f {
                let fid = Int(faceOrder[k])
                faceVerts[k] = SIMD4<UInt32>(mesh.faces[fid*3], mesh.faces[fid*3+1], mesh.faces[fid*3+2], UInt32(fid))
            }
            let edgeOrder = CollisionMesh.buildBvh8Order(centroids: edgeCentroids, compIds: edgeComps, numLevels: edgeLevels)
            // The edge records are followed by two uint4s per leaf, containing its
            // eight original IDs. Zero padding can never own a pair.
            let idVectors = 2 * Int(edgeCounts[0])
            var edgeVerts = [SIMD4<UInt32>](repeating: .zero, count: e + idVectors)
            var slotForEdge = [Int](repeating: 0, count: e)
            for k in 0..<e {
                let eid = Int(edgeOrder[k])
                slotForEdge[eid] = k
                edgeVerts[e + k / 4][k % 4] = UInt32(eid)
                edgeVerts[k] = SIMD4<UInt32>(mesh.edges[eid*2], mesh.edges[eid*2+1], UInt32(eid), 0)
            }
            // The fourth lane stores the earliest BVH slot with a higher mesh edge ID.
            // Every slot before it can be skipped during this edge's canonical Top-K query.
            var firstCandidate = UInt32(e)
            for slot in slotForEdge.reversed() {
                edgeVerts[slot].w = firstCandidate
                firstCandidate = min(firstCandidate, UInt32(slot))
            }
            let vOrderLevels = max(1, Int(ceil(log(Double(max(1, (v + 7) / 8))) / log(8.0))) + 1)
            let vertOrder = CollisionMesh.buildBvh8Order(centroids: vertCentroids, compIds: mesh.compIds, numLevels: vOrderLevels)

            self.faceVerts    = FastCollisionEngine.makeBuf(device, faceVerts)
            self.edgeVerts    = FastCollisionEngine.makeBuf(device, edgeVerts)
            // Each internal node has eight children. A child's maximum original
            // edge ID tells the query whether it can own a pair in that subtree.
            var children = edgeOrder
            var childMaxIDs = [UInt32]()
            childMaxIDs.reserveCapacity(8 * Int(edgeCounts.dropFirst().reduce(0, +)))
            for level in 1..<edgeLevels {
                var maxima = [UInt32](repeating: 0, count: Int(edgeCounts[level - 1]))
                for (slot, edgeID) in children.enumerated() {
                    maxima[slot / 8] = max(maxima[slot / 8], edgeID)
                }
                childMaxIDs.append(contentsOf: maxima)
                childMaxIDs.append(contentsOf: repeatElement(0, count: 8 * Int(edgeCounts[level]) - maxima.count))
                children = maxima
            }
            edgeChildMaxIDs = FastCollisionEngine.makeBuf(device, childMaxIDs)
            self.vertOrder    = FastCollisionEngine.makeBuf(device, vertOrder)
            // Each node stores 96 bytes of FP16 child bounds. Internal nodes also have
            // 192 bytes of FP32 child bounds in a contiguous array after the compact tree.
            func nodeBuffer(_ total: Int, leafCount: UInt32, storeRelativeBounds: Bool = false) -> MTLBuffer {
                let compactBytes = total * 96
                let wideBytes = (total - Int(leafCount)) * 192
                // Edge queries can select the relative compact tree after the 16-byte frame origin.
                let relativeBytes = storeRelativeBounds ? 16 + compactBytes : 0
                return FastCollisionEngine.makeZeroBuf(device, compactBytes + wideBytes + relativeBytes)
            }
            faceNodes    = nodeBuffer(Int(faceCounts.reduce(0, +)), leafCount: faceCounts[0])
            edgeNodes    = nodeBuffer(Int(edgeCounts.reduce(0, +)), leafCount: edgeCounts[0], storeRelativeBounds: true)
            pos4A        = FastCollisionEngine.makeZeroBuf(device, max(1, v) * 16)
            pos4B        = FastCollisionEngine.makeZeroBuf(device, max(1, v) * 16)
            predPos4     = FastCollisionEngine.makeZeroBuf(device, max(1, v) * 16)
            indirectArgs = FastCollisionEngine.makeZeroBuf(device, 64)
            faceScratchA = FastCollisionEngine.makeZeroBuf(device, max(1, (f + 511) / 512) * 32)
            faceScratchB = FastCollisionEngine.makeZeroBuf(device, max(1, ((f + 511) / 512 + 255) / 256) * 32)
            edgeScratchA = FastCollisionEngine.makeZeroBuf(device, max(1, (e + 511) / 512) * 32)
            edgeScratchB = FastCollisionEngine.makeZeroBuf(device, max(1, ((e + 511) / 512 + 255) / 256) * 32)
        }
    }

    private static func makeBuf<T>(_ device: MTLDevice, _ arr: [T]) -> MTLBuffer {
        let len = max(16, arr.count * MemoryLayout<T>.stride)
        let buf = device.makeBuffer(length: len, options: .storageModeShared)!
        if !arr.isEmpty {
            arr.withUnsafeBytes { raw in
                buf.contents().copyMemory(from: raw.baseAddress!, byteCount: raw.count)
            }
        }
        return buf
    }

    private static func makeZeroBuf(_ device: MTLDevice, _ bytes: Int) -> MTLBuffer {
        let len = max(16, bytes)
        let buf = device.makeBuffer(length: len, options: .storageModeShared)!
        memset(buf.contents(), 0, len)
        return buf
    }

    public init(device: MTLDevice, queue: MTLCommandQueue? = nil, mesh: CollisionMesh, config: CollisionConfig = CollisionConfig()) throws {
        self.device = device
        self.queue = queue ?? device.makeCommandQueue()!
        self.mesh = mesh
        self.config = config

        let v = mesh.vertexCount
        let f = mesh.faceCount
        let e = mesh.edgeCount
        // Each VT/EE query emits up to K pairs (st-knn: 4, bvh8: resolvedBvhTopK >= 4; grid-hash is exact and stops at the cap).
        // Size for the larger regardless of the starting backend so a later backend
        // switch can't overflow; callers read the result via maxVtPairs / maxEePairs.
        let pairsPerQuery = config.resolvedBvhTopK
        self.maxVtPairs = config.maxVtPairs > 0 ? config.maxVtPairs : max(64, v * pairsPerQuery)
        self.maxEePairs = config.maxEePairs > 0 ? config.maxEePairs : max(64, e * pairsPerQuery)
        // A fast swept frame can return two disjoint Top-K lists. The engine owns
        // these buffers; raw callers continue to copy at most their published limits.
        let sweptK = config.bvhStride > 1 ? 2 * config.resolvedBvhTopK : 0
        resultVtCapacity = config.maxVtPairs > 0 ? maxVtPairs : max(maxVtPairs, v * sweptK)
        resultEeCapacity = config.maxEePairs > 0 ? maxEePairs : max(maxEePairs, e * sweptK)

        pipelines = try CollisionPipelines.load(device: device, topK: config.resolvedBvhTopK, swept: config.bvhStride > 1)

        // Static mesh buffers
        bufFaces      = Self.makeBuf(device, mesh.faces)
        bufEdges      = Self.makeBuf(device, mesh.edges)
        bufVertGraph8 = Self.makeBuf(device, mesh.vertGraph8)
        bufVertAdj8   = Self.makeBuf(device, mesh.vertAdj8)
        bufFaceAdj4   = Self.makeBuf(device, mesh.faceAdj4)
        bufFaceEdges  = Self.makeBuf(device, mesh.faceEdges)
        bufEdgeAdj8   = Self.makeBuf(device, mesh.edgeAdj8)
        bufVertFace2  = Self.makeBuf(device, mesh.vertFace2)

        // ST-kNN buffers
        var hb: UInt32 = 16384
        while Int(hb) < max(f, e) && hb < 131072 { hb <<= 1 }
        self.hashBuckets = hb

        bufFaceHashCount = Self.makeZeroBuf(device, Int(hb) * 4)
        bufFaceHashSlots = Self.makeZeroBuf(device, Int(hb) * 8 * 4)
        bufVtCandA       = Self.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, v * 4)))
        bufVtCandB       = Self.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, v * 4)))
        bufEeCandA        = Self.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, e * 4)))
        bufEeCandB        = Self.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, e * 4)))
        bufVtRevA         = Self.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, v * 4)))
        bufVtRevB         = Self.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, v * 4)))
        bufEeRevA         = Self.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, e * 4)))
        bufEeRevB         = Self.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, e * 4)))
        bufStPrevPos4     = Self.makeZeroBuf(device, max(1, v) * 16)
        bufStCflFlag      = Self.makeZeroBuf(device, 16)
        // [0] CFL refresh flag, [1] step of the last hash build, [2] that build's 1/cell (bits).
        bufStDoHashFlag   = Self.makeZeroBuf(device, 16)
        bufStIndirectArgs = Self.makeZeroBuf(device, 32)

        stU.vertexCount = UInt32(v)
        stU.faceCount = UInt32(f)
        stU.edgeCount = UInt32(e)
        stU.maxVtPairs = UInt32(maxVtPairs)
        stU.maxEePairs = UInt32(maxEePairs)
        stU.hashBuckets = hb
        stU.hashMask = hb - 1
        stU.queryRadius = config.queryRadius
        stU.localRestRadius = max(mesh.avgEdgeLen * 1.4, config.queryRadius * 1.5)
        stU.invCellSize = 1.0 / max(config.queryRadius * 0.75 + mesh.avgEdgeLen * 0.65, mesh.avgEdgeLen)
        stU.invCellSizeE = 1.0 / max(config.queryRadius * 2.0, mesh.avgEdgeLen * 2.0)

        // BVH8 layout + component-aware spatial-median ordering
        func buildBvh8Layout(_ count: Int, vertexCount: Int, maxPairs: Int) -> (Bvh8Params, [UInt32]) {
            var offsets = [UInt32](repeating: 0, count: 8)
            var counts  = [UInt32](repeating: 0, count: 8)
            var total: UInt32 = 0
            var cur = max(1, (count + 7) / 8)
            var lvl = 0
            while true {
                offsets[lvl] = total
                counts[lvl] = UInt32(cur)
                total += UInt32(cur)
                lvl += 1
                if cur == 1 || lvl >= 8 { break }
                cur = (cur + 7) / 8
            }
            var p = Bvh8Params()
            p.vertexCount = UInt32(vertexCount)
            p.primCount = UInt32(count)
            p.numLevels = UInt32(lvl)
            p.maxPairs = UInt32(maxPairs)
            p.queryRadius = config.queryRadius
            p.queryRadiusSq = config.queryRadius * config.queryRadius
            p.levelOffset = (offsets[0], offsets[1], offsets[2], offsets[3], offsets[4], offsets[5], offsets[6], offsets[7])
            p.levelCount  = (counts[0], counts[1], counts[2], counts[3], counts[4], counts[5], counts[6], counts[7])
            return (p, counts)
        }

        let (fBvh8, fCounts) = buildBvh8Layout(f, vertexCount: v, maxPairs: maxVtPairs)
        let (eBvh8, eCounts) = buildBvh8Layout(e, vertexCount: v, maxPairs: maxEePairs)
        self.bvh8FaceU = fBvh8
        self.bvh8EdgeU = eBvh8
        self.bvh8FaceLevelCounts = fCounts
        self.bvh8EdgeLevelCounts = eCounts

        bufBvh8FastFlag = Self.makeZeroBuf(device, 16)

        // GridHash buffers (exact counting-sort spatial hash)
        let gridHB: UInt32 = (max(f, e) <= 16384) ? 16384 : 65536
        self.gridBuckets = gridHB
        let gridBlocks = Int(gridHB) / 256
        bufGridFaceHash      = Self.makeZeroBuf(device, max(1, f) * 4)
        bufGridEdgeHash      = Self.makeZeroBuf(device, max(1, e) * 4)
        bufGridFaceCount     = Self.makeZeroBuf(device, Int(gridHB) * 4)
        bufGridEdgeCount     = Self.makeZeroBuf(device, Int(gridHB) * 4)
        bufGridFaceOffset    = Self.makeZeroBuf(device, Int(gridHB) * 4)
        bufGridEdgeOffset    = Self.makeZeroBuf(device, Int(gridHB) * 4)
        bufGridFaceCursor    = Self.makeZeroBuf(device, Int(gridHB) * 4)
        bufGridEdgeCursor    = Self.makeZeroBuf(device, Int(gridHB) * 4)
        bufGridFaceBlockSums = Self.makeZeroBuf(device, max(1, gridBlocks) * 4)
        bufGridEdgeBlockSums = Self.makeZeroBuf(device, max(1, gridBlocks) * 4)
        bufGridFaceSorted    = Self.makeZeroBuf(device, max(1, f) * 4)
        bufGridEdgeSorted    = Self.makeZeroBuf(device, max(1, e) * 4)

        gridU.vertexCount = UInt32(v)
        gridU.faceCount = UInt32(f)
        gridU.edgeCount = UInt32(e)
        gridU.maxVtPairs = UInt32(maxVtPairs)
        gridU.maxEePairs = UInt32(maxEePairs)
        gridU.hashBuckets = gridHB
        gridU.hashMask = gridHB - 1
        gridU.numBlocks = UInt32(gridBlocks)
        gridU.invCellF = 1.0 / max(2.0 * config.queryRadius + 1.6 * mesh.avgEdgeLen, config.queryRadius * 2.1)
        gridU.invCellE = 1.0 / max(2.0 * config.queryRadius + 2.0 * mesh.avgEdgeLen, config.queryRadius * 2.1)
        gridU.queryRadiusSq = config.queryRadius * config.queryRadius

        // Standalone buffers
        bufStandalonePos      = Self.makeBuf(device, mesh.restPositions)
        bufStandaloneVtV      = Self.makeZeroBuf(device, resultVtCapacity * 4)
        bufStandaloneVtF      = Self.makeZeroBuf(device, resultVtCapacity * 4)
        bufStandaloneEe0      = Self.makeZeroBuf(device, resultEeCapacity * 4)
        bufStandaloneEe1      = Self.makeZeroBuf(device, resultEeCapacity * 4)
        bufStandaloneCounters = Self.makeZeroBuf(device, 64)
        // Keep BVH construction in setup for BVH callers. Other backends can switch later.
        if config.backend == .bvh8 { _ = bvh8Buffers }
        if config.backend == .stKnn { _ = stGeoBuffers }
        if config.backend == .meshletKnn { _ = try ensureMeshletKnn(queryRadius: config.queryRadius) }
    }

    /// Edge samples and cluster extents are sized for the build radius, so a smaller radius rebuilds;
    /// a larger one restarts temporal reuse with a full discovery step.
    private func ensureMeshletKnn(queryRadius: Float) throws -> MeshletKnn {
        if let existing = meshletKnn, queryRadius >= existing.builtRadius {
            if queryRadius != existing.lastRadius { existing.reset() }
            return existing
        }
        let built = try MeshletKnn(device: device, mesh: mesh, queryRadius: queryRadius)
        meshletKnn = built
        return built
    }

    /// Reset temporal candidate caches (call on simulation reset / teleport).
    public func reset() {
        let v = mesh.vertexCount
        let e = mesh.edgeCount
        memset(bufVtCandA.contents(), 0xFF, v * 4 * 4)
        memset(bufVtCandB.contents(), 0xFF, v * 4 * 4)
        memset(bufEeCandA.contents(), 0xFF, e * 4 * 4)
        memset(bufEeCandB.contents(), 0xFF, e * 4 * 4)
        memset(bufVtRevA.contents(), 0xFF, v * 4 * 4)
        memset(bufVtRevB.contents(), 0xFF, v * 4 * 4)
        memset(bufEeRevA.contents(), 0xFF, e * 4 * 4)
        memset(bufEeRevB.contents(), 0xFF, e * 4 * 4)
        memset(bufBvh8FastFlag.contents(), 0, 16)
        if config.backend == .bvh8 { bvh8Buffers.resetWarmStart() }
        memset(bufStCflFlag.contents(), 0, 16)
        memset(bufStDoHashFlag.contents(), 0, 16)
        stHashStateMayBeSet = false
        meshletKnn?.reset()
        stepCounter = 0
        bvhDetectCount = 0
    }

    /// Zero-copy GPU encoding directly into the caller's `MTLComputeCommandEncoder`.
    /// `counters` must hold `atomic_uint[0] = vtCount`, `atomic_uint[1] = eeCount`.
    /// Returns `false` when nothing was encoded (a skipped `bvhStride` step): the pair
    /// buffers and `counters` still hold the previous detection's results.
    @discardableResult
    public func encodeDetect(
        encoder enc: MTLComputeCommandEncoder,
        positions bufPos: MTLBuffer,
        queryRadius: Float? = nil,
        vtPairV: MTLBuffer,
        vtPairF: MTLBuffer,
        eePair0: MTLBuffer,
        eePair1: MTLBuffer,
        counters: MTLBuffer,
        maxVtPairs overrideMaxVt: Int? = nil,
        maxEePairs overrideMaxEe: Int? = nil
    ) -> Bool {
        let v = mesh.vertexCount
        let f = mesh.faceCount
        let e = mesh.edgeCount
        let qR = (queryRadius ?? 0) > 0 ? queryRadius! : config.queryRadius
        let swept = config.backend == .bvh8 && config.bvhStride > 1
        // A Metal buffer describes its own capacity. Use spare room for the second
        // pose without increasing writes into a caller's original allocation.
        let vtCapacity = swept ? min(resultVtCapacity, min(vtPairV.length, vtPairF.length) / 4) : maxVtPairs
        let eeCapacity = swept ? min(resultEeCapacity, min(eePair0.length, eePair1.length) / 4) : maxEePairs
        let maxVt = UInt32(overrideMaxVt ?? vtCapacity)
        let maxEe = UInt32(overrideMaxEe ?? eeCapacity)

        if config.backend == .meshletKnn {
            stepCounter &+= 1
            try! ensureMeshletKnn(queryRadius: qR).encodeDetect(
                encoder: enc, positions: bufPos, queryRadius: qR,
                vtPairV: vtPairV, vtPairF: vtPairF, eePair0: eePair0, eePair1: eePair1,
                counters: counters, maxVtPairs: maxVt, maxEePairs: maxEe
            )
            return true
        }

        if config.backend == .bvh8 {
            let stride = max(1, config.bvhStride)
            let step = stepCounter
            let doBvh = (Int(step) % stride) == 0
            stepCounter &+= 1
            if !doBvh { return false }

            // Extrapolate from the previous BVH8 detection only when it ran exactly one stride ago.
            // After a detour through another backend its saved positions are many steps old,
            // so this detection starts cold like the first one.
            if bvhDetectCount > 0 && step &- lastBvhDetectStep != UInt32(stride) {
                bvhDetectCount = 0
            }
            lastBvhDetectStep = step

            let bvh = bvh8Buffers
            let curDetect = bvhDetectCount
            bvhDetectCount &+= 1
            let ping = (curDetect & 1) == 0
            let curPos4 = ping ? bvh.pos4A : bvh.pos4B
            let prevPos4 = ping ? bvh.pos4B : bvh.pos4A
            let predictScale: Float = (stride > 1 && curDetect > 0) ? (0.5 * Float(stride - 1) / Float(stride)) : 0.0
            // The live stride picks the refit variant; it may have changed since init.
            let pipelines = (stride > 1) == self.pipelines.swept ? self.pipelines : otherSweepPipelines

            bvh8FaceU.queryRadius = qR; bvh8FaceU.queryRadiusSq = qR * qR; bvh8FaceU.predictScale = predictScale; bvh8FaceU.maxPairs = maxVt
            bvh8EdgeU.queryRadius = qR; bvh8EdgeU.queryRadiusSq = qR * qR; bvh8EdgeU.predictScale = predictScale; bvh8EdgeU.maxPairs = maxEe

            let fTg = (f + 511) / 512
            let eTg = (e + 511) / 512
            let vTg = (v + 511) / 512
            enc.setComputePipelineState(pipelines.psoBvh8RefitBothBottom)
            enc.setBytes(&bvh8FaceU, length: MemoryLayout<Bvh8Params>.stride, index: 0)
            enc.setBytes(&bvh8EdgeU, length: MemoryLayout<Bvh8Params>.stride, index: 1)
            enc.setBuffer(bufPos, offset: 0, index: 2)
            enc.setBuffer(bvh.faceVerts, offset: 0, index: 3)
            enc.setBuffer(bvh.edgeVerts, offset: 0, index: 4)
            enc.setBuffer(bvh.faceNodes, offset: 0, index: 5)
            enc.setBuffer(bvh.edgeNodes, offset: 0, index: 6)
            enc.setBuffer(bvh.faceScratchA, offset: 0, index: 7)
            enc.setBuffer(bvh.edgeScratchA, offset: 0, index: 8)
            enc.setBuffer(curPos4, offset: 0, index: 9)
            enc.setBuffer(counters, offset: 0, index: 10)
            enc.setBuffer(prevPos4, offset: 0, index: 11)
            enc.setBuffer(bvh.predPos4, offset: 0, index: 12)
            enc.setBuffer(bufBvh8FastFlag, offset: 0, index: 13)
            enc.dispatchThreadgroups(MTLSize(width: fTg + eTg + vTg, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            var upperPasses = [(useAAsInput: Bool, params: Bvh8UpperParams, tgCount: Int)]()
            var startLvl: UInt32 = 3
            var useAAsInput = true
            while startLvl < bvh8FaceU.numLevels || startLvl < bvh8EdgeU.numLevels {
                let fIn = (startLvl < bvh8FaceU.numLevels) ? bvh8FaceLevelCounts[Int(startLvl - 1)] : 0
                let eIn = (startLvl < bvh8EdgeU.numLevels) ? bvh8EdgeLevelCounts[Int(startLvl - 1)] : 0
                let fUpTg = (fIn > 0) ? ((Int(fIn) + 511) / 512) : 0
                let eUpTg = (eIn > 0) ? ((Int(eIn) + 511) / 512) : 0
                var up = Bvh8UpperParams(startLevel: startLvl, faceInCount: fIn, edgeInCount: eIn, faceTgCount: UInt32(fUpTg))
                upperPasses.append((useAAsInput: useAAsInput, params: up, tgCount: fUpTg + eUpTg))
                enc.setComputePipelineState(pipelines.psoBvh8RefitBothUpper)
                enc.setBytes(&bvh8FaceU, length: MemoryLayout<Bvh8Params>.stride, index: 0)
                enc.setBytes(&bvh8EdgeU, length: MemoryLayout<Bvh8Params>.stride, index: 1)
                enc.setBytes(&up, length: MemoryLayout<Bvh8UpperParams>.stride, index: 2)
                enc.setBuffer(useAAsInput ? bvh.faceScratchA : bvh.faceScratchB, offset: 0, index: 3)
                enc.setBuffer(useAAsInput ? bvh.edgeScratchA : bvh.edgeScratchB, offset: 0, index: 4)
                enc.setBuffer(bvh.faceNodes, offset: 0, index: 5)
                enc.setBuffer(bvh.edgeNodes, offset: 0, index: 6)
                enc.setBuffer(useAAsInput ? bvh.faceScratchB : bvh.faceScratchA, offset: 0, index: 7)
                enc.setBuffer(useAAsInput ? bvh.edgeScratchB : bvh.edgeScratchA, offset: 0, index: 8)
                enc.dispatchThreadgroups(MTLSize(width: fUpTg + eUpTg, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)
                startLvl += 3
                useAAsInput.toggle()
            }

            let sweptRanges = predictScale > 0 ? bvh8SweptRanges : bufBvh8FastFlag
            let qTgSize = 128
            var vtTgCount = UInt32((v + qTgSize - 1) / qTgSize)
            let eeTgCount = (e + qTgSize - 1) / qTgSize
            enc.setComputePipelineState(pipelines.psoBvh8QueryBoth)
            enc.setBytes(&bvh8FaceU, length: MemoryLayout<Bvh8Params>.stride, index: 0)
            enc.setBytes(&bvh8EdgeU, length: MemoryLayout<Bvh8Params>.stride, index: 1)
            enc.setBytes(&vtTgCount, length: 4, index: 2)
            enc.setBuffer(stride > 1 ? bvh.predPos4 : curPos4, offset: 0, index: 3)
            enc.setBuffer(bvh.vertOrder, offset: 0, index: 4)
            enc.setBuffer(bvh.faceVerts, offset: 0, index: 5)
            enc.setBuffer(bvh.edgeVerts, offset: 0, index: 6)
            enc.setBuffer(bvh.faceNodes, offset: 0, index: 7)
            enc.setBuffer(bvh.edgeNodes, offset: 0, index: 8)
            enc.setBuffer(counters, offset: 0, index: 9)
            enc.setBuffer(vtPairV, offset: 0, index: 10)
            enc.setBuffer(vtPairF, offset: 0, index: 11)
            enc.setBuffer(eePair0, offset: 0, index: 12)
            enc.setBuffer(eePair1, offset: 0, index: 13)
            enc.setBuffer(bufVertAdj8, offset: 0, index: 14)
            enc.setBuffer(bvh.edgeChildMaxIDs, offset: 0, index: 15)
            enc.setBuffer(bvh.prevVt, offset: 0, index: 16)
            enc.setBuffer(bvh.prevEe, offset: 0, index: 17)
            var warmStart: UInt32 = 1
            enc.setBytes(&warmStart, length: 4, index: 18)
            enc.setBuffer(sweptRanges, offset: 0, index: 19)
            enc.setBuffer(bufBvh8FastFlag, offset: 0, index: 20)
            enc.dispatchThreadgroups(MTLSize(width: Int(vtTgCount) + eeTgCount, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: qTgSize, height: 1, depth: 1))

            if stride > 1 && curDetect > 0 {
                enc.memoryBarrier(scope: .buffers)
                var cflU = Bvh8CflIndirectParams(
                    bottomTg: UInt32(fTg + eTg + vTg),
                    upper0Tg: upperPasses.count > 0 ? UInt32(upperPasses[0].tgCount) : 0,
                    upper1Tg: upperPasses.count > 1 ? UInt32(upperPasses[1].tgCount) : 0,
                    queryTg: vtTgCount + UInt32(eeTgCount)
                )
                enc.setComputePipelineState(pipelines.psoBvh8PrepareCflIndirect)
                enc.setBytes(&cflU, length: MemoryLayout<Bvh8CflIndirectParams>.stride, index: 0)
                enc.setBuffer(bufBvh8FastFlag, offset: 0, index: 1)
                enc.setBuffer(bvh.indirectArgs, offset: 0, index: 2)
                enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)

                let fullScale = Float(stride - 1) / Float(stride)
                bvh8FaceU.predictScale = -fullScale
                bvh8EdgeU.predictScale = -fullScale
                enc.setComputePipelineState(pipelines.psoBvh8RefitBothBottom)
                enc.setBytes(&bvh8FaceU, length: MemoryLayout<Bvh8Params>.stride, index: 0)
                enc.setBytes(&bvh8EdgeU, length: MemoryLayout<Bvh8Params>.stride, index: 1)
                enc.setBuffer(bufPos, offset: 0, index: 2)
                enc.setBuffer(bvh.faceVerts, offset: 0, index: 3)
                enc.setBuffer(bvh.edgeVerts, offset: 0, index: 4)
                enc.setBuffer(bvh.faceNodes, offset: 0, index: 5)
                enc.setBuffer(bvh.edgeNodes, offset: 0, index: 6)
                enc.setBuffer(bvh.faceScratchA, offset: 0, index: 7)
                enc.setBuffer(bvh.edgeScratchA, offset: 0, index: 8)
                enc.setBuffer(curPos4, offset: 0, index: 9)
                enc.setBuffer(counters, offset: 0, index: 10)
                enc.setBuffer(prevPos4, offset: 0, index: 11)
                enc.setBuffer(bvh.predPos4, offset: 0, index: 12)
                enc.setBuffer(bufBvh8FastFlag, offset: 0, index: 13)
                enc.dispatchThreadgroups(indirectBuffer: bvh.indirectArgs, indirectBufferOffset: 0,
                                         threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)

                for (pIdx, passInfo) in upperPasses.prefix(2).enumerated() {
                    var up = passInfo.params
                    let inA = passInfo.useAAsInput
                    enc.setComputePipelineState(pipelines.psoBvh8RefitBothUpper)
                    enc.setBytes(&bvh8FaceU, length: MemoryLayout<Bvh8Params>.stride, index: 0)
                    enc.setBytes(&bvh8EdgeU, length: MemoryLayout<Bvh8Params>.stride, index: 1)
                    enc.setBytes(&up, length: MemoryLayout<Bvh8UpperParams>.stride, index: 2)
                    enc.setBuffer(inA ? bvh.faceScratchA : bvh.faceScratchB, offset: 0, index: 3)
                    enc.setBuffer(inA ? bvh.edgeScratchA : bvh.edgeScratchB, offset: 0, index: 4)
                    enc.setBuffer(bvh.faceNodes, offset: 0, index: 5)
                    enc.setBuffer(bvh.edgeNodes, offset: 0, index: 6)
                    enc.setBuffer(inA ? bvh.faceScratchB : bvh.faceScratchA, offset: 0, index: 7)
                    enc.setBuffer(inA ? bvh.edgeScratchB : bvh.edgeScratchA, offset: 0, index: 8)
                    enc.dispatchThreadgroups(indirectBuffer: bvh.indirectArgs, indirectBufferOffset: (pIdx + 1) * 16,
                                             threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
                    enc.memoryBarrier(scope: .buffers)
                }

                enc.setComputePipelineState(pipelines.psoBvh8QueryBoth)
                enc.setBytes(&bvh8FaceU, length: MemoryLayout<Bvh8Params>.stride, index: 0)
                enc.setBytes(&bvh8EdgeU, length: MemoryLayout<Bvh8Params>.stride, index: 1)
                enc.setBytes(&vtTgCount, length: 4, index: 2)
                enc.setBuffer(bvh.predPos4, offset: 0, index: 3)
                enc.setBuffer(bvh.vertOrder, offset: 0, index: 4)
                enc.setBuffer(bvh.faceVerts, offset: 0, index: 5)
                enc.setBuffer(bvh.edgeVerts, offset: 0, index: 6)
                enc.setBuffer(bvh.faceNodes, offset: 0, index: 7)
                enc.setBuffer(bvh.edgeNodes, offset: 0, index: 8)
                enc.setBuffer(counters, offset: 0, index: 9)
                enc.setBuffer(vtPairV, offset: 0, index: 10)
                enc.setBuffer(vtPairF, offset: 0, index: 11)
                enc.setBuffer(eePair0, offset: 0, index: 12)
                enc.setBuffer(eePair1, offset: 0, index: 13)
                enc.setBuffer(bufVertAdj8, offset: 0, index: 14)
                enc.setBuffer(bvh.edgeChildMaxIDs, offset: 0, index: 15)
                // The corrective CFL pass searches at the full radius, as in cuda/src/bvh8.cu.
                enc.setBuffer(bvh.prevVt, offset: 0, index: 16)
                enc.setBuffer(bvh.prevEe, offset: 0, index: 17)
                var noWarmStart: UInt32 = 0
                enc.setBytes(&noWarmStart, length: 4, index: 18)
                enc.setBuffer(sweptRanges, offset: 0, index: 19)
                enc.setBuffer(bufBvh8FastFlag, offset: 0, index: 20)
                enc.dispatchThreadgroups(indirectBuffer: bvh.indirectArgs, indirectBufferOffset: 48,
                                         threadsPerThreadgroup: MTLSize(width: qTgSize, height: 1, depth: 1))
            }
            return true
        }

        if config.backend == .gridHash {
            stepCounter &+= 1
            let gridHB = Int(gridBuckets)
            let gridBlocks = Int(gridU.numBlocks)
            gridU.maxVtPairs = maxVt
            gridU.maxEePairs = maxEe
            gridU.invCellF = 1.0 / max(2.0 * qR + 1.6 * mesh.avgEdgeLen, qR * 2.1)
            gridU.invCellE = 1.0 / max(2.0 * qR + 2.0 * mesh.avgEdgeLen, qR * 2.1)
            gridU.queryRadiusSq = qR * qR

            // 1. Clear counts & output counters
            enc.setComputePipelineState(pipelines.psoGridClear)
            enc.setBytes(&gridU, length: MemoryLayout<GridHashParams>.stride, index: 0)
            enc.setBuffer(bufGridFaceCount, offset: 0, index: 1)
            enc.setBuffer(bufGridEdgeCount, offset: 0, index: 2)
            enc.setBuffer(counters, offset: 0, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: (gridHB + 255) / 256, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            // 2. Hash & count faces + edges
            enc.setComputePipelineState(pipelines.psoGridCountPrims)
            enc.setBytes(&gridU, length: MemoryLayout<GridHashParams>.stride, index: 0)
            enc.setBuffer(bufPos, offset: 0, index: 1)
            enc.setBuffer(bufFaces, offset: 0, index: 2)
            enc.setBuffer(bufEdges, offset: 0, index: 3)
            enc.setBuffer(bufGridFaceHash, offset: 0, index: 4)
            enc.setBuffer(bufGridEdgeHash, offset: 0, index: 5)
            enc.setBuffer(bufGridFaceCount, offset: 0, index: 6)
            enc.setBuffer(bufGridEdgeCount, offset: 0, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: max(1, (f + e + 255) / 256), height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            // 3. Per-block 256-wide prefix scan (faces + edges)
            enc.setComputePipelineState(pipelines.psoGridScanBlocks)
            enc.setBytes(&gridU, length: MemoryLayout<GridHashParams>.stride, index: 0)
            enc.setBuffer(bufGridFaceCount, offset: 0, index: 1)
            enc.setBuffer(bufGridEdgeCount, offset: 0, index: 2)
            enc.setBuffer(bufGridFaceOffset, offset: 0, index: 3)
            enc.setBuffer(bufGridEdgeOffset, offset: 0, index: 4)
            enc.setBuffer(bufGridFaceBlockSums, offset: 0, index: 5)
            enc.setBuffer(bufGridEdgeBlockSums, offset: 0, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: gridBlocks * 2, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            // 4. Scan block sums (1 TG per array)
            enc.setComputePipelineState(pipelines.psoGridScanBlockSums)
            enc.setBytes(&gridU, length: MemoryLayout<GridHashParams>.stride, index: 0)
            enc.setBuffer(bufGridFaceBlockSums, offset: 0, index: 1)
            enc.setBuffer(bufGridEdgeBlockSums, offset: 0, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: 2, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            // 5. Add block sums to offsets & initialize cursors
            enc.setComputePipelineState(pipelines.psoGridAddInitCursor)
            enc.setBytes(&gridU, length: MemoryLayout<GridHashParams>.stride, index: 0)
            enc.setBuffer(bufGridFaceOffset, offset: 0, index: 1)
            enc.setBuffer(bufGridEdgeOffset, offset: 0, index: 2)
            enc.setBuffer(bufGridFaceBlockSums, offset: 0, index: 3)
            enc.setBuffer(bufGridEdgeBlockSums, offset: 0, index: 4)
            enc.setBuffer(bufGridFaceCursor, offset: 0, index: 5)
            enc.setBuffer(bufGridEdgeCursor, offset: 0, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: gridBlocks, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            // 6. Scatter faces & edges into sorted arrays
            enc.setComputePipelineState(pipelines.psoGridScatterPrims)
            enc.setBytes(&gridU, length: MemoryLayout<GridHashParams>.stride, index: 0)
            enc.setBuffer(bufGridFaceHash, offset: 0, index: 1)
            enc.setBuffer(bufGridEdgeHash, offset: 0, index: 2)
            enc.setBuffer(bufGridFaceCursor, offset: 0, index: 3)
            enc.setBuffer(bufGridEdgeCursor, offset: 0, index: 4)
            enc.setBuffer(bufGridFaceSorted, offset: 0, index: 5)
            enc.setBuffer(bufGridEdgeSorted, offset: 0, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: max(1, (f + e + 255) / 256), height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            // 7. Fused VT + EE 2x2x2 query & Top-4 SIMD-coalesced emit
            let qTgSize = 128
            let vtTgCount = (v + qTgSize - 1) / qTgSize
            let eeTgCount = (e + qTgSize - 1) / qTgSize
            enc.setComputePipelineState(pipelines.psoGridQueryBoth)
            enc.setBytes(&gridU, length: MemoryLayout<GridHashParams>.stride, index: 0)
            enc.setBuffer(bufPos, offset: 0, index: 1)
            enc.setBuffer(bufFaces, offset: 0, index: 2)
            enc.setBuffer(bufEdges, offset: 0, index: 3)
            enc.setBuffer(bufVertAdj8, offset: 0, index: 4)
            enc.setBuffer(bufGridFaceCount, offset: 0, index: 5)
            enc.setBuffer(bufGridFaceOffset, offset: 0, index: 6)
            enc.setBuffer(bufGridFaceSorted, offset: 0, index: 7)
            enc.setBuffer(bufGridEdgeCount, offset: 0, index: 8)
            enc.setBuffer(bufGridEdgeOffset, offset: 0, index: 9)
            enc.setBuffer(bufGridEdgeSorted, offset: 0, index: 10)
            enc.setBuffer(counters, offset: 0, index: 11)
            enc.setBuffer(vtPairV, offset: 0, index: 12)
            enc.setBuffer(vtPairF, offset: 0, index: 13)
            enc.setBuffer(eePair0, offset: 0, index: 14)
            enc.setBuffer(eePair1, offset: 0, index: 15)
            enc.dispatchThreadgroups(MTLSize(width: vtTgCount + eeTgCount, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: qTgSize, height: 1, depth: 1))
            return true
        }

        // --- ST-kNN (Spatio-Temporal k-NN Graph-JFA + Rotating Lossy Hash Sampler) ---
        let curDetect = stepCounter
        let doHash: UInt32
        if config.hashStride <= 0 || (Int(curDetect) % config.hashStride) != 0 {
            doHash = 0
        } else {
            doHash = config.hashStride > 1 ? 2 : 1
        }
        stU.detectCount = curDetect
        stU.edgeProbePhase = curDetect
        stU.queryRadius = qR
        stU.maxVtPairs = maxVt
        stU.maxEePairs = maxEe
        stU.invCellSize = 1.0 / max(qR * 0.75 + mesh.avgEdgeLen * 0.65, mesh.avgEdgeLen)
        stU.invCellSizeE = 1.0 / max(qR * 2.0, mesh.avgEdgeLen * 2.0)
        stU.doHash = doHash
        stepCounter &+= 1

        let ping = (curDetect & 1) == 0
        let vtIn     = ping ? bufVtCandA : bufVtCandB
        let vtOut    = ping ? bufVtCandB : bufVtCandA
        let eeIn     = ping ? bufEeCandA : bufEeCandB
        let eeOut    = ping ? bufEeCandB : bufEeCandA
        let vtRevIn  = ping ? bufVtRevA : bufVtRevB
        let vtRevOut = ping ? bufVtRevB : bufVtRevA
        let eeRevIn  = ping ? bufEeRevA : bufEeRevB
        let eeRevOut = ping ? bufEeRevB : bufEeRevA

        let clearThreads = (Int(hashBuckets) + 3) / 4
        let clearTg = (clearThreads + 255) / 256

        if doHash != 0 {
            enc.setComputePipelineState(pipelines.psoStClear)
            enc.setBytes(&stU, length: MemoryLayout<StKnnParams>.stride, index: 0)
            enc.setBuffer(bufFaceHashCount, offset: 0, index: 1)
            enc.setBuffer(counters, offset: 0, index: 2)
            enc.setBuffer(bufStDoHashFlag, offset: 0, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: clearTg, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
            stHashStateMayBeSet = true
        } else if config.hashStride > 1 && curDetect > 0 {
            enc.setComputePipelineState(pipelines.psoStCflCheck)
            enc.setBytes(&stU, length: MemoryLayout<StKnnParams>.stride, index: 0)
            enc.setBuffer(bufPos, offset: 0, index: 1)
            enc.setBuffer(bufStPrevPos4, offset: 0, index: 2)
            enc.setBuffer(bufStCflFlag, offset: 0, index: 3)
            enc.setBuffer(counters, offset: 0, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (v + 255) / 256, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            var cflU = StCflIndirectParams(clearTg: UInt32(clearTg))
            enc.setComputePipelineState(pipelines.psoStCflPrepare)
            enc.setBytes(&cflU, length: MemoryLayout<StCflIndirectParams>.stride, index: 0)
            enc.setBuffer(bufStCflFlag, offset: 0, index: 1)
            enc.setBuffer(bufStDoHashFlag, offset: 0, index: 2)
            enc.setBuffer(bufStIndirectArgs, offset: 0, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
            stHashStateMayBeSet = true

            enc.setComputePipelineState(pipelines.psoStClear)
            enc.setBytes(&stU, length: MemoryLayout<StKnnParams>.stride, index: 0)
            enc.setBuffer(bufFaceHashCount, offset: 0, index: 1)
            enc.setBuffer(counters, offset: 0, index: 2)
            enc.setBuffer(bufStDoHashFlag, offset: 0, index: 3)
            enc.dispatchThreadgroups(indirectBuffer: bufStIndirectArgs, indirectBufferOffset: 0,
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
        } else {
            if stHashStateMayBeSet {
                // hashStride was lowered to 0 after the hash had been in use. Clear the CFL refresh
                // flag (no CFL check ran on this step, so st_cfl_prepare writes 0) and the record of
                // the last build, or the kernels would go on probing the old table.
                var cflU = StCflIndirectParams(clearTg: 0, forgetBuild: 1)
                enc.setComputePipelineState(pipelines.psoStCflPrepare)
                enc.setBytes(&cflU, length: MemoryLayout<StCflIndirectParams>.stride, index: 0)
                enc.setBuffer(bufStCflFlag, offset: 0, index: 1)
                enc.setBuffer(bufStDoHashFlag, offset: 0, index: 2)
                enc.setBuffer(bufStIndirectArgs, offset: 0, index: 3)
                enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)
                stHashStateMayBeSet = false
            }
            enc.setComputePipelineState(pipelines.psoStClear)
            enc.setBytes(&stU, length: MemoryLayout<StKnnParams>.stride, index: 0)
            enc.setBuffer(bufFaceHashCount, offset: 0, index: 1)
            enc.setBuffer(counters, offset: 0, index: 2)
            enc.setBuffer(bufStDoHashFlag, offset: 0, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
        }

        // Rewrite the per-step geometry records on every step. The same pass files the faces in the
        // hash when this step refreshes it (doHash, or the CFL trigger in bufStDoHashFlag).
        let geo = stGeoBuffers
        enc.setComputePipelineState(pipelines.psoStPackInsert)
        enc.setBytes(&stU, length: MemoryLayout<StKnnParams>.stride, index: 0)
        enc.setBuffer(bufPos, offset: 0, index: 1)
        enc.setBuffer(bufFaces, offset: 0, index: 2)
        enc.setBuffer(bufFaceHashCount, offset: 0, index: 3)
        enc.setBuffer(bufFaceHashSlots, offset: 0, index: 4)
        enc.setBuffer(bufEdges, offset: 0, index: 5)
        enc.setBuffer(geo.face, offset: 0, index: 6)
        enc.setBuffer(geo.edge, offset: 0, index: 7)
        enc.setBuffer(bufStDoHashFlag, offset: 0, index: 8)
        enc.dispatchThreadgroups(MTLSize(width: max(1, (max(f, e) + 255) / 256), height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        enc.setComputePipelineState(pipelines.psoStVt)
        enc.setBytes(&stU, length: MemoryLayout<StKnnParams>.stride, index: 0)
        enc.setBuffer(bufPos, offset: 0, index: 1)
        enc.setBuffer(geo.face, offset: 0, index: 2)
        enc.setBuffer(bufVertGraph8, offset: 0, index: 3)
        enc.setBuffer(bufFaceAdj4, offset: 0, index: 4)
        enc.setBuffer(bufFaceHashCount, offset: 0, index: 5)
        enc.setBuffer(bufFaceHashSlots, offset: 0, index: 6)
        enc.setBuffer(vtIn, offset: 0, index: 7)
        enc.setBuffer(vtOut, offset: 0, index: 8)
        enc.setBuffer(counters, offset: 0, index: 9)
        enc.setBuffer(vtPairV, offset: 0, index: 10)
        enc.setBuffer(vtPairF, offset: 0, index: 11)
        enc.setBuffer(bufStPrevPos4, offset: 0, index: 12)
        enc.setBuffer(bufStDoHashFlag, offset: 0, index: 13)
        enc.setBuffer(bufVertFace2, offset: 0, index: 14)
        enc.setBuffer(vtRevIn, offset: 0, index: 15)
        enc.setBuffer(vtRevOut, offset: 0, index: 16)
        enc.setBuffer(bufVertAdj8, offset: 0, index: 17)
        enc.dispatchThreadgroups(MTLSize(width: (v + 127) / 128, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        enc.setComputePipelineState(pipelines.psoStEe)
        enc.setBytes(&stU, length: MemoryLayout<StKnnParams>.stride, index: 0)
        enc.setBuffer(geo.edge, offset: 0, index: 1)
        enc.setBuffer(bufEdgeAdj8, offset: 0, index: 3)
        enc.setBuffer(vtOut, offset: 0, index: 4)
        enc.setBuffer(bufFaceEdges, offset: 0, index: 5)
        enc.setBuffer(eeIn, offset: 0, index: 6)
        enc.setBuffer(eeOut, offset: 0, index: 7)
        enc.setBuffer(counters, offset: 0, index: 8)
        enc.setBuffer(eePair0, offset: 0, index: 9)
        enc.setBuffer(eePair1, offset: 0, index: 10)
        enc.setBuffer(bufVertAdj8, offset: 0, index: 11)
        enc.setBuffer(bufFaceHashCount, offset: 0, index: 12)
        enc.setBuffer(bufFaceHashSlots, offset: 0, index: 13)
        enc.setBuffer(bufStDoHashFlag, offset: 0, index: 14)
        enc.setBuffer(eeRevIn, offset: 0, index: 15)
        enc.setBuffer(eeRevOut, offset: 0, index: 16)
        enc.dispatchThreadgroups(MTLSize(width: (e + 127) / 128, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        return true
    }

    private func detectStandalone(positions: UnsafePointer<Float>, queryRadius: Float)
        -> (vtCount: Int, eeCount: Int, gpuMs: Double) {
        let v = mesh.vertexCount
        bufStandalonePos.contents().copyMemory(from: positions, byteCount: v * 12)

        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder(dispatchType: .concurrent)!
        let encoded = encodeDetect(
            encoder: enc,
            positions: bufStandalonePos,
            queryRadius: queryRadius,
            vtPairV: bufStandaloneVtV,
            vtPairF: bufStandaloneVtF,
            eePair0: bufStandaloneEe0,
            eePair1: bufStandaloneEe1,
            counters: bufStandaloneCounters
        )
        enc.endEncoding()

        // A skipped step encodes no work. Don't commit it: an empty command buffer's
        // gpuStartTime is stale (it repeats the previous buffer's), so gpuEnd - gpuStart
        // would bill this step for the previous step's GPU work plus the idle gap.
        var gpuMs = 0.0
        if encoded {
            cmd.commit()
            cmd.waitUntilCompleted()
            gpuMs = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0
        }
        let counts = bufStandaloneCounters.contents().assumingMemoryBound(to: UInt32.self)
        let swept = config.backend == .bvh8 && config.bvhStride > 1
        return (min(Int(counts[0]), swept ? resultVtCapacity : maxVtPairs),
                min(Int(counts[1]), swept ? resultEeCapacity : maxEePairs), gpuMs)
    }

    /// Standalone synchronous detect from CPU float pointer (used by C ABI, Python, and benchmarks).
    public func detectRaw(
        positionsPtr: UnsafePointer<Float>,
        queryRadius: Float,
        outVtV: UnsafeMutablePointer<UInt32>?,
        outVtF: UnsafeMutablePointer<UInt32>?,
        outEe0: UnsafeMutablePointer<UInt32>?,
        outEe1: UnsafeMutablePointer<UInt32>?,
        vtOutputCapacity: Int? = nil,
        eeOutputCapacity: Int? = nil
    ) -> (vtCount: Int, eeCount: Int, gpuMs: Double) {
        let result = detectStandalone(positions: positionsPtr, queryRadius: queryRadius)
        let vtCnt = min(result.vtCount, max(0, vtOutputCapacity ?? maxVtPairs))
        let eeCnt = min(result.eeCount, max(0, eeOutputCapacity ?? maxEePairs))
        if let dstV = outVtV, let dstF = outVtF, vtCnt > 0 {
            dstV.update(from: bufStandaloneVtV.contents().bindMemory(to: UInt32.self, capacity: vtCnt), count: vtCnt)
            dstF.update(from: bufStandaloneVtF.contents().bindMemory(to: UInt32.self, capacity: vtCnt), count: vtCnt)
        }
        if let dst0 = outEe0, let dst1 = outEe1, eeCnt > 0 {
            dst0.update(from: bufStandaloneEe0.contents().bindMemory(to: UInt32.self, capacity: eeCnt), count: eeCnt)
            dst1.update(from: bufStandaloneEe1.contents().bindMemory(to: UInt32.self, capacity: eeCnt), count: eeCnt)
        }
        return (vtCnt, eeCnt, result.gpuMs)
    }

    /// Returns the union of both predicted poses on fast swept frames. Explicit
    /// maxVtPairs and maxEePairs still bound their respective result arrays.
    public func detect(positions: [Float], queryRadius: Float? = nil) -> CollisionResult {
        let qR = queryRadius ?? config.queryRadius
        let res = positions.withUnsafeBufferPointer {
            detectStandalone(positions: $0.baseAddress!, queryRadius: qR)
        }
        func copyIDs(_ buffer: MTLBuffer, count: Int) -> [UInt32] {
            let ids = buffer.contents().assumingMemoryBound(to: UInt32.self)
            return Array(UnsafeBufferPointer(start: ids, count: count))
        }
        return CollisionResult(
            vtV: copyIDs(bufStandaloneVtV, count: res.vtCount),
            vtF: copyIDs(bufStandaloneVtF, count: res.vtCount),
            ee0: copyIDs(bufStandaloneEe0, count: res.eeCount),
            ee1: copyIDs(bufStandaloneEe1, count: res.eeCount),
            gpuMs: res.gpuMs
        )
    }
}
