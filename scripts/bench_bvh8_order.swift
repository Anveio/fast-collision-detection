// swiftc -O Sources/FastCollision/CollisionMesh.swift scripts/bench_bvh8_order.swift -o /tmp/bvh8-order
import Foundation

@main
struct Bvh8OrderBenchmark {
    static func measure(_ name: String, _ points: [SIMD3<Float>], _ components: [UInt32]) {
        var levels = 1
        var capacity = 8
        while capacity < points.count {
            capacity *= 8
            levels += 1
        }

        var samples = [Double]()
        var order = [UInt32]()
        for run in 0..<13 {
            let start = DispatchTime.now().uptimeNanoseconds
            let built = CollisionMesh.buildBvh8Order(centroids: points, compIds: components, numLevels: levels)
            let elapsed = DispatchTime.now().uptimeNanoseconds - start
            if run > 1 { samples.append(Double(elapsed) / 1_000_000) }
            order = built
        }
        let median = samples.sorted()[samples.count / 2]
        let hash = order.reduce(UInt64(0xcbf29ce484222325)) { ($0 ^ UInt64($1)) &* 0x100000001b3 }
        print("\(name), \(points.count) primitives: \(String(format: "%.3f", median)) ms, order \(String(hash, radix: 16))")
    }

    static func main() {
        let n = 97_031
        let grid = (0..<n).map { SIMD3<Float>(Float($0 % 181), 0, Float($0 / 181)) }
        let single = [UInt32](repeating: 0, count: n)
        measure("planar grid", grid, single)
        measure("two components", grid, (0..<n).map { UInt32($0 % 2) })

        var state: UInt64 = 113459
        func coordinate() -> Float {
            state = state &* 6364136223846793005 &+ 1
            return Float(state >> 40) / 16777216
        }
        let irregular = (0..<n).map { _ in SIMD3<Float>(coordinate(), coordinate(), coordinate()) }
        measure("irregular", irregular, single)
        measure("coincident", Array(repeating: .zero, count: 8192), Array(repeating: 0, count: 8192))
    }
}
