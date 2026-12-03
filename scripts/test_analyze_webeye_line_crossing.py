import unittest

from analyze_webeye_line_crossing import LinePosition, analyze_rows
from webeye_gpu_20261203 import Capture


class LineCrossingAnalysis(unittest.TestCase):
    start = (1, "start")
    middle = (2, "middle")
    end = (3, "end")
    next_start = (4, "next start")
    far_start = (5, "far start")
    geometry = {"layout": {
        start: LinePosition(0, 110, 100, 200),
        middle: LinePosition(0, 150, 100, 200),
        end: LinePosition(0, 190, 100, 200),
        next_start: LinePosition(1, 110, 100, 200),
        far_start: LinePosition(2, 120, 100, 200),
    }}

    @staticmethod
    def row(label, ms, x=110, trial="trial", reset=False, valid=True):
        return Capture(trial, "synthetic", "layout", ms, label,
                       (x / 1920, 0, 1, 0, int(valid)), valid, reset)

    def test_signed_deltas_use_predicted_minus_reference(self):
        rows = [self.row(self.next_start, 0, 100, reset=True),
                self.row(self.start, 25, 220)]
        report = analyze_rows(rows, [self.start, self.far_start], self.geometry, 100)
        self.assertEqual(report["signed_cross_line_counts"], {"-1": 1, "2": 1})
        offsets = report["horizontal_offsets"]["cross_line"]
        self.assertAlmostEqual(offsets["webcam_x_minus_reference_center_px"]["median"], 50)
        self.assertAlmostEqual(offsets["webcam_x_as_fraction_of_reference_line"]["median"], .6)

    def test_edge_denominators_include_abstentions_and_only_eligible_references(self):
        rows = [self.row(self.start, 0, reset=True), self.row(self.start, 25),
                self.row(self.start, 50), self.row(None, 75), self.row((6, "unknown"), 100),
                self.row(self.middle, 125), self.row(self.end, 150)]
        predictions = [None, self.next_start, self.start, self.end, self.start, self.end, self.end]
        report = analyze_rows(rows, predictions, self.geometry, 100)
        edge = report["reference_line_position"]["start_quartile"]
        self.assertEqual((edge["eligible"], edge["word_failures"], edge["cross_line"]), (3, 2, 1))
        self.assertAlmostEqual(edge["cross_line_rate_among_eligible"], 1 / 3)
        self.assertEqual(edge["share_of_all_cross_line_errors"], 1)
        unresolved = report["reference_line_position"]["unresolved"]
        self.assertEqual(unresolved["eligible"], 1)
        self.assertIsNone(unresolved["cross_line_rate_among_eligible"])

    def test_proxy_requires_adjacency_in_same_trial_with_valid_clock_and_webcam(self):
        r = self.row
        rows = [r(self.end, 0, 190, reset=True), r(self.next_start, 25, 110),
                r(self.end, 50, 190), r(self.next_start, 75, 110, trial="b", reset=True),
                r(self.end, 100, 190, trial="b"), r(self.next_start, 225, 110, trial="b", reset=True),
                r(self.end, 250, 190, trial="b", valid=False), r(self.next_start, 275, 110, trial="b"),
                r(self.end, 300, 110, trial="b"), r(self.next_start, 325, 130, trial="b")]
        report = analyze_rows(rows, [self.start] * len(rows), self.geometry, 100)["return_sweep_proxy"]
        self.assertEqual(report["all_comparable_pairs"]["proxy_yes"]["eligible"], 1)
        self.assertEqual(report["forward_one_reference_line_pairs"]["proxy_no"]["eligible"], 1)
        self.assertEqual(report["not_evaluable"]["trial_boundary"]["eligible"], 2)
        self.assertEqual(report["not_evaluable"]["invalid_clock_or_gap"]["eligible"], 1)
        self.assertEqual(report["not_evaluable"]["invalid_webcam"]["eligible"], 2)


if __name__ == "__main__":
    unittest.main()
