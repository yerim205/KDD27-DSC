import pytest

from experiments.resume import validate_resume_config


def test_resume_accepts_only_ignored_difference():
    validate_resume_config({"model": "m", "ratio": 0.9, "out": "old.json"},
                           {"model": "m", "ratio": 0.9, "out": "new.json"})


def test_resume_rejects_changed_or_missing_provenance():
    with pytest.raises(ValueError, match="ratio"):
        validate_resume_config({"model": "m", "ratio": 0.7},
                               {"model": "m", "ratio": 0.9})
    with pytest.raises(ValueError, match="resolved_band"):
        validate_resume_config({"model": "m"},
                               {"model": "m", "resolved_band": [25, 26]})
