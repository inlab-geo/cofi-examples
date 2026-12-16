"""Visual review panels retain the comparator's small-size and alpha behavior."""

import sys
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cofi_nbtest.image_review import _review_panel


class ImageReviewTests(unittest.TestCase):
    def test_small_render_drift_aligns_before_difference(self):
        before = Image.new("RGBA", (342, 400), "white")
        after = Image.new("RGBA", (344, 400), "white")
        panel = _review_panel(before, after, ([437, 511], [438, 510]))
        difference_x = 12 + 2 * (342 + 12)
        self.assertEqual(panel.getpixel((difference_x + 20, 42 + 20)), (0, 0, 0))

    def test_alpha_only_change_is_visible_in_difference(self):
        before = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
        after = Image.new("RGBA", (10, 10), "white")
        panel = _review_panel(before, after, ([10, 10], [10, 10]))
        difference_x = 12 + 2 * (10 + 12)
        self.assertEqual(panel.getpixel((difference_x + 5, 42 + 5)), (255, 0, 0))


if __name__ == "__main__":
    unittest.main()
