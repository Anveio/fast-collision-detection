"""Run after building the Metal or CUDA library: python3 python/test_stknn_ring_exclusion.py."""

import unittest

import numpy as np

from fast_collision import CollisionDetector


class StKnnRingExclusionTest(unittest.TestCase):
    def test_only_direct_neighbors_use_the_crease_radius(self):
        # Vertex 0 projects inside face 2. The bridge controls whether corner 3
        # is a direct neighbor of vertex 0 or a two-hop propagation link.
        for direct, height, expected in [
            (False, 0.0035, True),
            (True, 0.0035, False),
            (True, 0.0015, True),
        ]:
            with self.subTest(direct=direct, height=height):
                positions = np.array([
                    (0, 0, 0), (0.010, 0, 0), (0, 0.010, 0),
                    (-0.001, -0.001, height), (0.020, 0.010, 0),
                    (0.001, -0.001, height), (0, 0.001, height),
                ], dtype=np.float32)
                bridge = (0, 3, 4) if direct else (1, 3, 4)
                faces = np.array([(0, 1, 2), bridge, (3, 5, 6)], dtype=np.uint32)
                detector = CollisionDetector(
                    positions, faces, backend="st-knn", query_radius=0.0075, hash_stride=1
                )
                try:
                    for frame in range(4):
                        vt, _, _ = detector.detect(positions)
                        found = bool(np.any((vt[:, 0] == 0) & (vt[:, 1] == 2)))
                        self.assertEqual(found, expected, f"frame {frame}, vertex 0 vs face 2")
                finally:
                    detector.close()

    def test_flat_sheet_excludes_seventh_and_eighth_neighbors(self):
        # Alternating diagonals give interior vertices four or eight neighbors.
        # Nonincident one-ring pairs are at least 5/sqrt(2) mm apart. Many
        # fall inside the 7.5 mm query, but none meet the 2.4 mm crease guard.
        n = 24
        positions = np.array([(i * 0.005, 0, j * 0.005)
                              for j in range(n) for i in range(n)], dtype=np.float32)
        faces = []
        for j in range(n - 1):
            for i in range(n - 1):
                a = j * n + i
                b, c, d = a + 1, a + n, a + n + 1
                if (i + j) % 2 == 0:
                    faces.extend([(a, c, b), (b, c, d)])
                else:
                    faces.extend([(a, c, d), (a, d, b)])
        faces = np.asarray(faces, dtype=np.uint32)
        neighbors = [set() for _ in positions]
        for a, b, c in faces.tolist():
            neighbors[a].update((b, c))
            neighbors[b].update((a, c))
            neighbors[c].update((a, b))
        interior = (j * n + i for j in range(1, n - 1) for i in range(1, n - 1))
        self.assertEqual({len(neighbors[v]) for v in interior}, {4, 8})

        detector = CollisionDetector(
            positions, faces, backend="st-knn", query_radius=0.0075, hash_stride=1
        )
        try:
            edges = detector.edges.tolist()
            for frame in range(4):
                vt, ee, _ = detector.detect(positions)
                self.assertGreater(len(vt), 0)
                self.assertGreater(len(ee), 0)
                bad_vt = sum(not neighbors[v].isdisjoint(faces[f]) for v, f in vt.tolist())
                bad_ee = sum(
                    not neighbors[edges[a][0]].isdisjoint(edges[b])
                    or not neighbors[edges[a][1]].isdisjoint(edges[b])
                    for a, b in ee.tolist()
                )
                self.assertEqual((bad_vt, bad_ee), (0, 0), f"frame {frame}")
        finally:
            detector.close()


if __name__ == "__main__":
    unittest.main()
