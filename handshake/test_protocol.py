import json
import unittest

from .protocol import decode


class ProtocolTest(unittest.TestCase):
    def packet(self, **overrides):
        p = dict(seq=1, active=True, q=[-.55, -.08, .10, .72, 0., 0., 0.])
        p.update(overrides)
        return json.dumps(p).encode()

    def test_valid(self):
        p = decode(self.packet())
        self.assertEqual(len(p.q), 7)
        self.assertTrue(p.active)

    def test_invalid(self):
        for bad in (self.packet(seq=True), self.packet(active=1),
                    self.packet(q=[0.] * 7), self.packet(q=[float("nan")] * 7),
                    self.packet(q=[100.] * 7), self.packet(extra=1), b"[]", b"no"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                decode(bad)


if __name__ == "__main__":
    unittest.main()
