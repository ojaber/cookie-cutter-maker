"""Cookie cutter pipeline. Importing the package itself stays cheap; the heavy
libraries only load with the modules that use them."""
import os

# How far a simplified outline may stray from the traced one, as a share of the
# picture. On a 95 mm cutter this is 0.02 mm.
SIMPLIFY = 0.0002


def rembg_enabled() -> bool:
    """Whether photo background removal is switched on (REMBG_ENABLED)."""
    return os.environ.get("REMBG_ENABLED", "true").strip().lower() not in ("false", "0", "no")
