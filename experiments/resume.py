"""Strict provenance checks for resumable experiment result files."""


def validate_resume_config(saved, current, *, ignored=("out",)):
    """Reject an output file produced by a different experiment configuration.

    Resuming into a mismatched JSON silently mixes measurements and then overwrites
    their provenance.  Only presentation/storage fields in ``ignored`` may differ.
    """
    if not isinstance(saved, dict):
        raise ValueError("existing result has no valid config; choose a new --out file")
    ignored = set(ignored)
    keys = (set(saved) | set(current)) - ignored
    mismatches = {
        key: (saved.get(key, "<missing>"), current.get(key, "<missing>"))
        for key in sorted(keys)
        if saved.get(key, "<missing>") != current.get(key, "<missing>")
    }
    if mismatches:
        details = ", ".join(
            f"{key}: saved={old!r}, current={new!r}"
            for key, (old, new) in mismatches.items()
        )
        raise ValueError(
            "refusing to resume with a different experiment config (" + details + "). "
            "Use the original arguments or choose a new --out file."
        )
