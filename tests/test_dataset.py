import unittest
from nlu_lab.dataset import generate

class TestSyntheticDataset(unittest.TestCase):
    def test_split_integrity(self):
        rows=generate()
        self.assertEqual(rows,generate())
        self.assertEqual(len({r["text"] for r in rows}),len(rows))
        by_split={s:{r["group"] for r in rows if r["split"]==s} for s in ["train","validation","test"]}
        self.assertFalse(by_split["train"] & by_split["test"])
        self.assertFalse(by_split["train"] & by_split["validation"])
        self.assertFalse(by_split["validation"] & by_split["test"])
        for split in by_split:
            self.assertEqual(len({r["intent"] for r in rows if r["split"]==split}),8)
