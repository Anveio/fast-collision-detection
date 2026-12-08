"""Run after building the Metal or CUDA library: python3 python/test_bvh8_edge_topk.py."""

import unittest

import numpy as np

from fast_collision import CollisionDetector


class Bvh8EdgeTopKTest(unittest.TestCase):
    def test_pair_owner_uses_mesh_edge_ids(self):
        # Each triangle contributes one edge crossing the probe in XY. Distinct
        # heights give six unambiguous distances. The other sides miss the probe.
        positions = []
        faces = []
        for height in range(1, 7):
            z = height * 0.001
            base = len(positions)
            positions.extend([(0, -2, z), (0, 2, z), (10, 2, z)])
            faces.append((base, base + 1, base + 2))

        # Give the probe the first face (lowest edge IDs) but the last component
        # in vertex order, so BVH spatial sorting can move it behind its partners.
        base = len(positions)
        positions.extend([(-1, 0, 0), (1, 0, 0), (1, -5, 0)])
        faces.insert(0, (base, base + 1, base + 2))
        positions = np.asarray(positions, dtype=np.float32)
        faces = np.asarray(faces, dtype=np.uint32)

        for stride, count in [(1, 4), (2, 6)]:
            with self.subTest(stride=stride):
                detector = CollisionDetector(
                    positions, faces, backend="bvh8", query_radius=0.01, bvh_stride=stride
                )
                try:
                    edge_ids = {tuple(sorted(edge)): i for i, edge in enumerate(detector.edges)}
                    probe = edge_ids[(base, base + 1)]
                    expected = sorted(edge_ids[(3 * i, 3 * i + 1)] for i in range(count))
                    _, pairs, _ = detector.detect(positions)
                    # The probe has the lowest mesh edge ID, so every incident
                    # pair belongs to it regardless of traversal or output order.
                    actual = sorted(int(b if a == probe else a) for a, b in pairs if probe in (a, b))
                    self.assertEqual(actual, expected)
                    self.assertTrue(np.all(pairs[:, 0] < pairs[:, 1]))
                finally:
                    detector.close()


if __name__ == "__main__":
    unittest.main()
