import FastCollision
import Metal
import XCTest

final class BackendSwitchTests: XCTestCase {
    func testSwitchingToBVHBuildsTheTreeAndUsesTheRequestedTopK() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        // Each triangle contributes one edge crossing the probe at a different height.
        var positions: [Float] = []
        var faces: [UInt32] = []
        for height in 1...6 {
            let v = UInt32(positions.count / 3)
            let z = Float(height) * 0.001
            positions += [0, -2, z, 0, 2, z, 10, 2, z]
            faces += [v, v + 1, v + 2]
        }
        let probe = UInt32(positions.count / 3)
        positions += [-1, 0, 0, 1, 0, 0, 1, -5, 0]
        faces.insert(contentsOf: [probe, probe + 1, probe + 2], at: 0)
        let mesh = CollisionMesh(restPositions: positions, faces: faces)

        for k in [4, 8, 4] {
            let config = CollisionConfig(backend: .stKnn, queryRadius: 0.01, maxVtPairs: 256, maxEePairs: 256, bvhTopK: k)
            let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
            for initialBackend: CollisionBackend in [.stKnn, .gridHash] {
                engine.config.backend = initialBackend
                _ = engine.detect(positions: positions)
                engine.reset()
                engine.config.backend = .bvh8
                let result = engine.detect(positions: positions)
                // The probe is edge zero. Its expected partners are the vertical edges.
                let partners = zip(result.ee0, result.ee1).compactMap { a, b in a == 0 ? b : nil }
                let expected = (0..<min(k, 6)).map { UInt32(3 + 3 * $0) }
                XCTAssertEqual(partners.sorted(), expected)
            }
        }
    }

    /// Amortized BVH8 extrapolates from the motion since its previous detection. After a detour
    /// through another backend that detection is many steps old, so the first BVH8 detection back
    /// must start cold and report what a fresh detector reports.
    func testAmortizedBVHAfterADetourMatchesAFreshDetector() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        // Two 10x10 sheets 1 cm apart in a grid; the upper one is offset in-plane so that VT and
        // EE contacts are not degenerate. `gap` is the upper sheet's height.
        let n = 10
        func frame(gap: Float) -> [Float] {
            var positions: [Float] = []
            for layer in 0..<2 {
                for j in 0...n {
                    for i in 0...n {
                        positions += [0.01 * Float(i) + (layer == 1 ? 0.003 : 0),
                                      0.01 * Float(j) + (layer == 1 ? 0.004 : 0),
                                      layer == 1 ? gap : 0]
                    }
                }
            }
            return positions
        }
        var faces: [UInt32] = []
        for layer in 0..<2 {
            let base = UInt32(layer * (n + 1) * (n + 1))
            for j in 0..<n {
                for i in 0..<n {
                    let a = base + UInt32(j * (n + 1) + i), b = a + 1, c = a + UInt32(n + 1), d = c + 1
                    faces += [a, b, d, a, d, c]
                }
            }
        }
        let mesh = CollisionMesh(restPositions: frame(gap: 0.05), faces: faces)

        for detour: CollisionBackend in [.stKnn, .gridHash] {
            for stride in [2, 3] {
                let config = CollisionConfig(backend: .bvh8, queryRadius: 0.0075, bvhStride: stride)
                let fresh = try FastCollisionEngine(device: device, mesh: mesh, config: config)
                let expected = fresh.detect(positions: frame(gap: 0.002))
                XCTAssertFalse(expected.vtV.isEmpty)

                // The same frames twice: once with a detour through another backend while the
                // sheet settles, and once on BVH8 throughout. The motion alone loses nothing.
                for switches in [true, false] {
                    let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
                    // One BVH8 stride with the upper sheet 5 cm away.
                    for _ in 0..<stride { _ = engine.detect(positions: frame(gap: 0.05)) }
                    // The sheet settles to 2 mm and rests there.
                    if switches { engine.config.backend = detour }
                    for gap: Float in [0.04, 0.03, 0.02, 0.01, 0.002, 0.002, 0.002, 0.002] {
                        _ = engine.detect(positions: frame(gap: gap))
                    }
                    // On BVH8, still at rest. Run up to the first real BVH8 detection: a skipped
                    // step only re-serves the previous step's pairs.
                    engine.config.backend = .bvh8
                    var result = engine.detect(positions: frame(gap: 0.002))
                    while engine.stepCounter % UInt32(stride) != 1 {
                        result = engine.detect(positions: frame(gap: 0.002))
                    }
                    let label = "detour \(switches ? "\(detour)" : "none"), stride \(stride)"
                    XCTAssertEqual(result.vtV.count, expected.vtV.count, label)
                    XCTAssertEqual(result.ee0.count, expected.ee0.count, label)
                }
            }
        }
    }
}
