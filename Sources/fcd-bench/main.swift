import Foundation
import Metal
import FastCollision

/// Synthetic two-layer shearing & rippling cloth mesh generator (no external assets required).
func makeTwoLayerCloth(gridN: Int, size: Float = 0.6, gap: Float = 0.005) -> ([Float], [UInt32]) {
    var pos = [Float]()
    var faces = [UInt32]()
    let vertsPerLayer = gridN * gridN
    pos.reserveCapacity(vertsPerLayer * 2 * 3)
    faces.reserveCapacity((gridN - 1) * (gridN - 1) * 4 * 3)

    for layer in 0..<2 {
        let yBase = Float(layer) * gap
        for j in 0..<gridN {
            for i in 0..<gridN {
                let u = Float(i) / Float(gridN - 1) - 0.5
                let v = Float(j) / Float(gridN - 1) - 0.5
                pos.append(u * size)
                pos.append(yBase)
                pos.append(v * size)
            }
        }
        let vOff = UInt32(layer * vertsPerLayer)
        for j in 0..<(gridN - 1) {
            for i in 0..<(gridN - 1) {
                let a = vOff + UInt32(j * gridN + i)
                let b = a + 1
                let c = a + UInt32(gridN)
                let d = c + 1
                faces.append(contentsOf: [a, c, b, b, c, d])
            }
        }
    }
    return (pos, faces)
}

func animateTwoLayerCloth(basePos: [Float], gridN: Int, step: Int, dt: Float = 1.0 / 300.0) -> [Float] {
    var out = basePos
    let t = Float(step) * dt
    let vertsPerLayer = gridN * gridN
    for layer in 0..<2 {
        let sign: Float = (layer == 0) ? 1.0 : -1.0
        for idx in 0..<vertsPerLayer {
            let v = layer * vertsPerLayer + idx
            let x = basePos[v * 3]
            let z = basePos[v * 3 + 2]
            // Smooth relative shear + traveling wave ripple (mimics real cloth substep motion!)
            out[v * 3 + 0] = x + sign * 0.15 * t
            out[v * 3 + 1] = basePos[v * 3 + 1] + 0.004 * sin(12.0 * x + 18.0 * t * sign) * cos(10.0 * z)
            out[v * 3 + 2] = z + sign * 0.08 * sin(6.0 * t)
        }
    }
    return out
}

guard let device = MTLCreateSystemDefaultDevice() else {
    fatalError("No Metal device available")
}

print("=== FastCollision Native Temporal Benchmark (Apple \(device.name)) ===")
for (name, gridN) in [("8K Two-Layer", 64), ("32K Two-Layer", 128)] {
    let (restPos, faces) = makeTwoLayerCloth(gridN: gridN, size: 0.6, gap: 0.0045)
    let mesh = CollisionMesh(restPositions: restPos, faces: faces)
    let qR: Float = 0.0075
    let steps = 30

    print("\n[\(name)] \(mesh.vertexCount)V, \(mesh.faceCount)F, \(mesh.edgeCount)E | qR=\(qR) | \(steps) temporal substeps")

    // 1) Run exact BVH8 (stride=1) as reference oracle per step
    let bvhExact = try! FastCollisionEngine(device: device, mesh: mesh, config: CollisionConfig(backend: .bvh8, queryRadius: qR, bvhStride: 1))
    var oracleVtCounts = [Int]()
    var oracleVtSets = [Set<UInt64>]()
    var bvhExactMs = 0.0

    for s in 0..<steps {
        let p = animateTwoLayerCloth(basePos: restPos, gridN: gridN, step: s)
        let r = bvhExact.detect(positions: p, queryRadius: qR)
        if s >= 5 { bvhExactMs += r.gpuMs }
        oracleVtCounts.append(r.vtV.count)
        var set = Set<UInt64>()
        set.reserveCapacity(r.vtV.count)
        for k in 0..<r.vtV.count {
            set.insert((UInt64(r.vtV[k]) << 32) | UInt64(r.vtF[k]))
        }
        oracleVtSets.append(set)
    }

    // 2) Run ST-kNN (hashStride=2) and BVH8 (bvhStride=2) over the exact same temporal trajectory
    for (label, cfg) in [
        ("BVH8 (exact, stride=1) ", CollisionConfig(backend: .bvh8, queryRadius: qR, bvhStride: 1)),
        ("BVH8 (amort, stride=2) ", CollisionConfig(backend: .bvh8, queryRadius: qR, bvhStride: 2)),
        ("ST-kNN (hashStride=2)  ", CollisionConfig(backend: .stKnn, queryRadius: qR, hashStride: 2)),
        ("ST-kNN (hashStride=1)  ", CollisionConfig(backend: .stKnn, queryRadius: qR, hashStride: 1)),
    ] {
        let eng = try! FastCollisionEngine(device: device, mesh: mesh, config: cfg)
        var msSum = 0.0
        var stepRecallSum = 0.0
        var windowRecallSum = 0.0
        var recent = [Set<UInt64>]()

        for s in 0..<steps {
            let p = animateTwoLayerCloth(basePos: restPos, gridN: gridN, step: s)
            let r = eng.detect(positions: p, queryRadius: qR)
            var curSet = Set<UInt64>()
            curSet.reserveCapacity(r.vtV.count)
            for k in 0..<r.vtV.count {
                curSet.insert((UInt64(r.vtV[k]) << 32) | UInt64(r.vtF[k]))
            }
            recent.append(curSet)
            if recent.count > 3 { recent.removeFirst() }

            if s >= 5 {
                msSum += r.gpuMs
                let ref = oracleVtSets[s]
                if !ref.isEmpty {
                    var hitStep = 0
                    var hitWin = 0
                    for key in ref {
                        if curSet.contains(key) { hitStep += 1 }
                        if recent.contains(where: { $0.contains(key) }) { hitWin += 1 }
                    }
                    stepRecallSum += Double(hitStep) / Double(ref.count)
                    windowRecallSum += Double(hitWin) / Double(ref.count)
                }
            }
        }
        let nEval = Double(steps - 5)
        print(String(format: "  %s | avg=%.3f ms/step | VT_1step_recall=%5.1f%% | VT_3step_temporal_recall=%5.1f%%",
                     (label as NSString).utf8String!,
                     msSum / nEval,
                     100.0 * stepRecallSum / nEval,
                     100.0 * windowRecallSum / nEval))
    }
}
