// Run from the repository root:
//   swiftc -O Sources/FastCollision/CollisionMesh.swift scripts/bench_mesh_setup.swift -o /tmp/bench-mesh
//   /tmp/bench-mesh
//   /tmp/bench-mesh --fan   # high-valence center vertex
import Foundation

@main
struct MeshSetupBenchmark {
    static func twoLayerCloth(side: Int) -> (positions: [Float], faces: [UInt32]) {
        var positions = [Float]()
        var faces = [UInt32]()
        let spacing = Float(0.6) / Float(side - 1)
        for layer in 0..<2 {
            for row in 0..<side {
                for column in 0..<side {
                    positions.append(contentsOf: [Float(column) * spacing, Float(layer) * 0.0045, Float(row) * spacing])
                    if row + 1 < side && column + 1 < side {
                        let a = UInt32(layer * side * side + row * side + column)
                        let b = a + 1, c = a + UInt32(side), d = c + 1
                        faces.append(contentsOf: [a, c, b, b, c, d])
                    }
                }
            }
        }
        return (positions, faces)
    }

    static func triangleFan(count: Int) -> (positions: [Float], faces: [UInt32]) {
        var positions: [Float] = [0, 0, 0]
        var faces = [UInt32]()
        for i in 0..<count {
            let angle = 2 * Float.pi * Float(i) / Float(count)
            positions.append(contentsOf: [cos(angle), sin(angle), 0])
            faces.append(contentsOf: [0, UInt32(i + 1), UInt32((i + 1) % count + 1)])
        }
        return (positions, faces)
    }

    static func main() {
        let fan = CommandLine.arguments.contains("--fan")
        for size in (fan ? [256, 1024] : [64, 128]) {
            let (positions, faces) = fan ? triangleFan(count: size) : twoLayerCloth(side: size)
            var samples = [Double]()
            var edgeCount = 0
            for run in 0..<36 {
                let start = DispatchTime.now().uptimeNanoseconds
                let mesh = CollisionMesh(restPositions: positions, faces: faces)
                let elapsed = DispatchTime.now().uptimeNanoseconds - start
                edgeCount = mesh.edgeCount
                if run >= 5 { samples.append(Double(elapsed) / 1_000_000) }
            }
            let median = samples.sorted()[samples.count / 2]
            print(String(format: "%d vertices, %d edges: %.3f ms median mesh setup",
                         positions.count / 3, edgeCount, median))
        }
    }
}
