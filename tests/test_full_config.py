from config import BASE_BATCHES, StudyConfig
from prepare_full import batch_for
from submit_ibm_batch import quota_gate
import pytest


def test_batch_partition():
    cfg = StudyConfig()
    assert batch_for(cfg.sections[0], 0, 1640, cfg) == "base_01"
    assert batch_for(cfg.sections[1], 0, 2556, cfg) == "base_03"
    assert batch_for(cfg.sections[2], 2081, 4164, cfg) == "base_04a"
    assert batch_for(cfg.sections[2], 2082, 4164, cfg) == "base_04b"
    assert BASE_BATCHES == ("base_01", "base_03", "base_04a", "base_04b")


def test_usage_estimate_matches_pilot():
    cfg = StudyConfig()
    assert abs(cfg.measured_seconds_per_circuit_at_64 * 150 * 4 - 13.0) < 1e-12


class FakeService:
    def __init__(self, remaining):
        self.remaining = remaining

    def usage(self):
        return {"usage_remaining_seconds": self.remaining}


def test_quota_gate_stops_before_submission():
    with pytest.raises(RuntimeError, match="Quota gate stopped"):
        quota_gate(FakeService(100), estimated=50, reserve=30, safety=1.5)
    assert quota_gate(FakeService(110), estimated=50, reserve=30, safety=1.5)["usage_remaining_seconds"] == 110

