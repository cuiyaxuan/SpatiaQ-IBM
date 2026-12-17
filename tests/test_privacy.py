from config import PROJECT_DIR
from ibm_results import public_usage
from io_utils import portable_path


def test_usage_record_drops_account_identifiers():
    usage = {"instance_id": "private", "plan_id": "private", "usage_remaining_seconds": 157}
    assert public_usage(usage) == {"usage_remaining_seconds": 157}


def test_project_paths_are_stored_relative():
    assert portable_path(PROJECT_DIR / "prepared" / "blocks" / "a.npz") == "prepared/blocks/a.npz"
