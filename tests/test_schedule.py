import unittest

from miniccl.schedule import load_plan, table


class TestSchedule(unittest.TestCase):
    def test_invalid(self):
        self.assertEqual(load_plan()(5, 2, None), -1)
        self.assertEqual(load_plan()(3, 0, None), -1)
        self.assertEqual(load_plan()(3, 1, None), 0)
        for n, p in [(-1, 2), (2, 257), (3, 0), (2**63, 3)]:
            with self.assertRaises(ValueError):
                table(n, p)

    def test_layout(self):
        for p in range(1, 10):
            for n in (0, 1, p - 1, p, 2*p + 3, 2**32 + 17):
                schedule = table(n, p)
                for r in range(2 * (p - 1)):
                    volume = 0
                    for rank in range(p):
                        a = 4 * (r * p + rank)
                        b = 4 * (r * p + (rank + 1) % p)
                        self.assertEqual(schedule[a:a+2], schedule[b+2:b+4])
                        self.assertLessEqual(sum(schedule[a:a+2]), n)
                        volume += schedule[a+1]
                    self.assertEqual(volume, n)


if __name__ == "__main__":
    unittest.main()
