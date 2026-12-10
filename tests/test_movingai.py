"""MovingAI loader tests using small, self-contained files."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.core.movingai import Scenario, load_map, load_scen, validate_scenario


class TestMovingAI(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write(self, name, contents):
        path = self.root / name
        path.write_bytes(contents.encode("utf-8"))
        return path

    def test_rectangular_map(self):
        path = self.write("tiny.map", "\ufefftype octile\r\nheight 2\r\nwidth 3\r\nmap\r\n.@G\r\nOT.")
        grid = load_map(str(path))
        self.assertEqual((grid.width, grid.height), (3, 2))
        self.assertEqual([[grid.is_free((x, y)) for x in range(3)] for y in range(2)],
                         [[True, False, True], [False, False, True]])

    def test_invalid_map(self):
        valid = "type octile\nheight 2\nwidth 2\nmap\n..\n..\n"
        for old, new in [("octile", "wrong"), ("width 2", "height 2"), ("height 2", "height 0"),
                         ("width 2", "width x"), ("map", "data"), ("height 2", "height 3"),
                         ("..", "."), ("..", ".W")]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                load_map(self.write("bad.map", valid.replace(old, new)))

    def test_scenarios_in_file_order(self):
        path = self.write("tiny.map.scen", "version 1\n2\ttiny.map\t4\t3\t3\t1\t2\t2\t1.41421356\n"
                          "\n0 tiny.map 4 3 1 2 1 2 0")
        self.assertEqual(load_scen(str(path)), [
            Scenario(2, "tiny.map", 4, 3, (3, 1), (2, 2), 1.41421356, case_id=0),
            Scenario(0, "tiny.map", 4, 3, (1, 2), (1, 2), 0.0, case_id=1),
        ])

    def test_across_the_cape(self):
        path = Path(__file__).resolve().parents[1] / "data/maps/examples/AcrosstheCape.map"
        if not path.is_file() or not path.with_suffix(".map.scen").is_file():
            self.skipTest("Local Across the Cape pair is not installed")
        grid = load_map(path)
        scenarios = load_scen(path.with_suffix(".map.scen"))
        self.assertEqual((grid.width, grid.height, len(scenarios)), (768, 768, 3150))
        self.assertEqual(scenarios[0], Scenario(
            0, path.name, 768, 768, (381, 398), (379, 398), 2.0, case_id=0,
        ))
        for scenario in scenarios:
            validate_scenario(path, grid, scenario)
        self.assertEqual(dict(grid.neighbours((381, 398)))[(380, 398)], 1.0)
        self.assertEqual(dict(grid.neighbours((380, 398)))[(379, 398)], 1.0)

    def test_empty_scenarios_and_unknown_version(self):
        self.assertEqual(load_scen(self.write("empty.scen", "version 1\n")), [])
        with self.assertRaises(ValueError):
            load_scen(self.write("bad.scen", "version 2\n"))

    def test_invalid_scenario_reports_source_line(self):
        row = "0 tiny.map 4 3 3 1 2 2 1.4".split()
        for index, replacement in [(0, "-1"), (2, "0"), (3, "x"), (4, "4"), (7, "3"),
                                   (8, "nan"), (8, "inf"), (8, "-1"), (8, "")]:
            fields = row.copy()
            fields[index] = replacement
            path = self.write("bad.scen", "version 1\n\n" + " ".join(fields))
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, "bad.scen:3"):
                load_scen(path)
