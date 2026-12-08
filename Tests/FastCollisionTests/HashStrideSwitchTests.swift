import FastCollision
import Metal
import XCTest

final class HashStrideSwitchTests: XCTestCase {
    /// A CFL-triggered refresh leaves a flag behind on the GPU. Lowering `hashStride` to 0 afterwards
    /// must still give a hash-free detector: a contact that only the hash could seed stays unseen.
    func testDisablingTheHashAfterACflRefreshKeepsItDisabled() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        // One triangle and one free vertex above its centre.
        func frame(shift: Float, height: Float) -> [Float] {
            [shift - 0.008, -0.008, 0, shift + 0.008, -0.008, 0, shift, 0.008, 0, shift, 0, height]
        }
        let mesh = CollisionMesh(restPositions: frame(shift: 0, height: 0.02), faces: [0, 1, 2])
        let config = CollisionConfig(backend: .stKnn, queryRadius: 0.0075, hashStride: 2)
        let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)

        XCTAssertTrue(engine.detect(positions: frame(shift: 0, height: 0.02)).vtV.isEmpty)
        // Step 1 skips the hash, but the 8 cm jump trips the CFL check and refreshes it.
        XCTAssertTrue(engine.detect(positions: frame(shift: 0.08, height: 0.02)).vtV.isEmpty)

        engine.config.hashStride = 0
        // The vertex is now 4 mm above the face, in a cell nothing has been hashed into.
        let result = engine.detect(positions: frame(shift: 0.70, height: 0.004))
        XCTAssertTrue(result.vtV.isEmpty, "hash-free mode reported a contact that only the hash could seed")

        // With the hash back on, the same contact is found.
        engine.config.hashStride = 1
        XCTAssertEqual(engine.detect(positions: frame(shift: 0.70, height: 0.004)).vtV, [3])
    }
}
