"""Load Stage-1 sensitivity profiles and derive semantic bands."""
import json
from importlib import resources
from pathlib import Path


PROFILE_FILES = {
    "qwen3-4b": "recon_divergence_e_qwen3_4b.json",
    "qwen3-8b": "recon_divergence_e.json",
    "qwen3-14b": "recon_divergence_e_qwen3_14b.json",
}


def select_band(sensitivity, band_size=6):
    """Return the contiguous window with the highest mean sensitivity."""
    if band_size < 1:
        raise ValueError("band_size must be positive")
    if len(sensitivity) < band_size:
        raise ValueError(
            f"profile has {len(sensitivity)} layers, fewer than band_size={band_size}"
        )
    lo = max(
        range(len(sensitivity) - band_size + 1),
        key=lambda i: sum(sensitivity[i:i + band_size]) / band_size,
    )
    return lo, lo + band_size - 1


def load_profile(profile_path):
    """Read a profile from a filesystem path or importlib resource."""
    if isinstance(profile_path, (str, Path)):
        profile_path = Path(profile_path)
    return json.loads(profile_path.read_text())


def bundled_profile_path(model_name):
    """Resolve the bundled profile artifact matching a model identity."""
    normalized = (model_name or "").lower().replace("_", "-")
    for key, filename in PROFILE_FILES.items():
        if key in normalized:
            return resources.files("experiments").joinpath("profiles", filename)
    raise ValueError(
        f"No bundled Stage-1 profile for {model_name!r}. Run "
        "`python experiments/stage1_profiling.py --model <name>` and pass "
        "the resulting profile explicitly."
    )


def resolve_profiled_band(model_name, profile_path=None, band_size=6):
    """Derive a semantic band from an explicit or bundled Stage-1 profile."""
    source = profile_path or bundled_profile_path(model_name)
    profile = load_profile(source)
    sensitivity = profile.get("sens", {}).get("Ein_kl")
    if not sensitivity:
        raise ValueError(f"Profile {source} does not contain sens.Ein_kl")

    profile_model = (profile.get("model") or "").lower().replace("_", "-")
    requested_model = (model_name or "").lower().replace("_", "-")
    if profile_model and requested_model:
        profile_leaf = profile_model.rsplit("/", 1)[-1]
        if profile_leaf not in requested_model:
            raise ValueError(
                f"Profile model {profile.get('model')!r} does not match {model_name!r}"
            )
    return select_band(sensitivity, band_size), source


def bundled_bands(band_size=6):
    """Derive all bundled model bands without duplicating layer constants."""
    return {
        key: resolve_profiled_band(key, band_size=band_size)[0]
        for key in PROFILE_FILES
    }
