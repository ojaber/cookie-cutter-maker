"""Cookie cutter pipeline. Importing the package itself stays cheap; the heavy
libraries only load with the modules that use them."""
import os


def rembg_enabled() -> bool:
    """Whether photo background removal is switched on (REMBG_ENABLED)."""
    return os.environ.get("REMBG_ENABLED", "true").strip().lower() not in ("false", "0", "no")
