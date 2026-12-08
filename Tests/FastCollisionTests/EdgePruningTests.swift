import FastCollision
import Metal
import XCTest

final class EdgePruningTests: XCTestCase {
    func testPruningEmptyChildrenPreservesTheFourthTiedEdge() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        let n = 17
        var positions = [Float]()
        var faces = [UInt32]()
        for sheet in 0..<2 {
            for z in 0..<n {
                for x in 0..<n {
                    positions += [(Float(x) / 16 - 0.5) * 0.07, Float(sheet) * 0.0045,
                                  (Float(z) / 16 - 0.5) * 0.07]
                }
            }
            for z in 0..<(n - 1) {
                for x in 0..<(n - 1) {
                    let a = UInt32(sheet * n * n + z * n + x)
                    let c = a + UInt32(n)
                    faces += [a, c, a + 1, a + 1, c, c + 1]
                }
            }
        }
        let mesh = CollisionMesh(restPositions: positions, faces: faces)
        let config = CollisionConfig(backend: .bvh8, queryRadius: 0.0075, bvhStride: 1)
        let result = try FastCollisionEngine(device: device, mesh: mesh, config: config).detect(positions: positions)

        // The probe (350,366) can reach several tied edges on the upper sheet.
        // Dropping the first child and promoting the next-lowest child swaps
        // the last slot from edge (368,369) to (368,385).
        func endpoints(_ edge: UInt32) -> [UInt32] {
            let index = 2 * Int(edge)
            return [mesh.edges[index], mesh.edges[index + 1]].sorted()
        }
        let partners = zip(result.ee0, result.ee1).compactMap { a, b in
            endpoints(a) == [350, 366] ? endpoints(b) : nil
        }
        XCTAssertEqual(partners.count, 4)
        XCTAssertTrue(partners.contains([368, 369]))
        XCTAssertFalse(partners.contains([368, 385]))
    }
}
