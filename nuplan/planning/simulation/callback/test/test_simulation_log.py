import unittest
from pathlib import Path

from nuplan.planning.simulation.simulation_log import SimulationLog


class TestSimulationLog(unittest.TestCase):
    """Tests metrics callback."""

    def test_simulation_log_type(self) -> None:
        """Checks for the expected behavior of the simulation_log_type function."""
        # Nominal cases: msgpack
        for path in (
            Path("<REDACTED>
            Path("<REDACTED>
            Path("<REDACTED>  # will be treated as msgpack
            Path(
                # real-world test case:
                "<REDACTED>
            ),
        ):
            self.assertEqual(SimulationLog.simulation_log_type(path), "msgpack")

        # Nominal cases: msgpack
        for path in (
            Path("<REDACTED>
            Path("<REDACTED>
            Path("<REDACTED>  # will be treated as msgpack
            Path(
                # real-world test case:
                "<REDACTED>
            ),
        ):
            self.assertEqual(SimulationLog.simulation_log_type(path), "pickle")

        # Failing cases
        for path in (
            Path("<REDACTED>
            Path("<REDACTED>
            Path("<REDACTED>
            Path("<REDACTED>
            Path("<REDACTED>
            Path("<REDACTED>
            Path("<REDACTED>
            Path("<REDACTED>
        ):
            with self.assertRaises(ValueError):
                SimulationLog.simulation_log_type(path)


if __name__ == '__main__':
    unittest.main()
