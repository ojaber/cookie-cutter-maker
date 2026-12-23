import asyncio
import base64
import contextlib
import hashlib
import hmac
import os
import re
import io
import secrets
import sys
import json
import tempfile
import logging
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import Any
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
    stream=sys.stdout,
)

from fastapi import Depends, FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
import anyio

import zipfile

from cutter_pipeline import SIMPLIFY, rembg_enabled
from app.worker import JobRejected, WorkerUnavailable, shared_pool

_log = logging.getLogger(__name__)


def _openai_error_cls() -> type[BaseException]:
    """The OpenAIError class, or a sentinel that never matches when the
    package is unavailable, so `except _openai_error_cls()` stays valid."""
    try:
        from openai import OpenAIError
        return OpenAIError
    except Exception:
        class _NeverRaised(Exception):
            pass
        return _NeverRaised


def _generate_outline_png(prompt: str, out_path: str) -> None:
    """Prompt -> outline PNG. Requires the optional OpenAI dependency."""
    try:
        from cutter_pipeline.outline_openai import generate_outline_png as _f
    except Exception:
        raise HTTPException(status_code=500, detail="OpenAI image step unavailable.")
    _f(prompt, out_path)


def _warm_worker() -> None:
    """Load the geometry stack before the first request needs it. Runs in a
    thread once the server is already accepting connections, so a host that
    sleeps when idle can answer straight away."""
    started = time.perf_counter()
    try:
        _pool.warm()
    except Exception:
        # Not fatal: the first job tries again and reports its own failure.
        _log.exception("Pipeline warmup failed; a worker will start on first use.")
        return
    _log.info("Pipeline warmup finished in %.2fs.", time.perf_counter() - started)


def _env_number(name: str, default: float, cast=int):
    """Parse a numeric env var, tolerating unset/empty/garbage values."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return cast(default)
    try:
        return cast(raw)
    except ValueError:
        _log.warning("Ignoring invalid %s=%r — using default %s.", name, raw, default)
        return cast(default)

# ── Access control ─────────────────────────────────────────────────────────────
# Auth is enabled only when ACCESS_PASSWORD is set. If not set, the app is open.

ACCESS_PASSWORD: str = os.environ.get("ACCESS_PASSWORD", "").strip()

# Session signing secret — independent of the password.
# Prefer SESSION_SECRET env var (required for stable sessions across replicas/restarts).
# Falls back to a random value: sessions will be invalidated on every restart.
_SESSION_SECRET: str = ""
if ACCESS_PASSWORD:
    _SESSION_SECRET = os.environ.get("SESSION_SECRET", "").strip()
    if not _SESSION_SECRET:
        _SESSION_SECRET = secrets.token_hex(32)
        _log.warning(
            "SESSION_SECRET env var not set — using a randomly generated secret. "
            "Sessions will be invalidated on restart and will not work across "
            "multiple replicas. Set SESSION_SECRET for stable sessions."
        )

_AUTH_EXEMPT = {"/login", "/logout", "/healthz", "/favicon.ico", "/robots.txt"}

def _make_session_token() -> str:
    nonce = secrets.token_hex(16)
    sig = hmac.new(_SESSION_SECRET.encode(), nonce.encode(), hashlib.sha256).hexdigest()
    return f"{nonce}.{sig}"

def _verify_session_token(token: str) -> bool:
    try:
        nonce, sig = token.rsplit(".", 1)
        expected = hmac.new(_SESSION_SECRET.encode(), nonce.encode(), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, expected)
    except Exception:
        return False

def _login_page(error: str = "") -> str:
    error_html = f'<p class="error">{error}</p>' if error else ""
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>Cookie Cutter Maker — Login</title>
  <meta name="color-scheme" content="light dark"/>
  <link rel="icon" type="image/png" href="/favicon.ico"/>
  <style>
    *{{box-sizing:border-box;margin:0;padding:0}}
    :root{{--bg:#f7f4ee;--surface:#fff;--border:#e6e0d2;--text:#241f17;--muted:#5d5647;--accent:#b45309;--accent-hover:#94430a;--err:#b03030}}
    @media (prefers-color-scheme: dark){{
      :root{{--bg:#17130f;--surface:#211c16;--border:#373025;--text:#f1eadd;--muted:#b6ac9a;--accent:#e79552;--accent-hover:#f0a765;--err:#f28b82}}
    }}
    body{{font-family:ui-sans-serif,system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--text);min-height:100vh;display:flex;align-items:center;justify-content:center;padding:16px}}
    .card{{background:var(--surface);border:1px solid var(--border);border-radius:16px;padding:2rem;width:100%;max-width:380px;box-shadow:0 10px 30px rgba(46,35,15,.08)}}
    h1{{font-size:1.25rem;margin-bottom:.25rem}}
    .sub{{font-size:.85rem;color:var(--muted);margin-bottom:1.5rem}}
    label{{display:block;font-size:.85rem;font-weight:600;color:var(--muted);margin-bottom:.4rem}}
    input[type=password]{{width:100%;padding:.65rem .75rem;background:var(--bg);border:1px solid var(--border);border-radius:10px;color:var(--text);font-size:1rem;margin-bottom:1rem}}
    input[type=password]:focus{{outline:none;border-color:var(--accent)}}
    button{{width:100%;padding:.7rem;background:var(--accent);color:#fff;border:none;border-radius:10px;font-size:1rem;font-weight:700;cursor:pointer}}
    @media (prefers-color-scheme: dark){{button{{color:#271303}}}}
    button:hover{{background:var(--accent-hover)}}
    .error{{color:var(--err);font-size:.85rem;margin-bottom:1rem}}
  </style>
</head>
<body>
  <div class="card">
    <h1>🍪 Cookie Cutter Maker</h1>
    <p class="sub">Enter the passphrase to continue.</p>
    {error_html}
    <form method="POST" action="/login">
      <label for="pw">Passphrase</label>
      <input type="password" id="pw" name="password" autofocus autocomplete="current-password"/>
      <button type="submit">Sign in</button>
    </form>
  </div>
</body>
</html>"""

_log.info(
    "Starting Cookie Cutter Maker — REMBG_ENABLED=%s OPENAI=%s AUTH=%s",
    os.environ.get("REMBG_ENABLED", "unset (default true)"),
    "yes" if os.environ.get("OPENAI_API_KEY") else "no",
    "enabled" if ACCESS_PASSWORD else "disabled (ACCESS_PASSWORD not set)",
)

@asynccontextmanager
async def _lifespan(app: FastAPI):
    # Fire-and-forget: the port is already bound by the time this runs.
    warmup = asyncio.create_task(anyio.to_thread.run_sync(_warm_worker))
    yield
    warmup.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await warmup


app = FastAPI(title="Cookie Cutter Maker", version="0.2.0", lifespan=_lifespan)


# Reject uploads larger than this to avoid disk/memory exhaustion.
MAX_UPLOAD_BYTES = _env_number("MAX_UPLOAD_BYTES", 20 * 1024 * 1024)

# ── Public-instance guards ─────────────────────────────────────────────────────
# Tracing and meshing are CPU/memory heavy; on a small public instance a burst
# of requests (or a bot) can OOM the box. Two in-memory, per-process guards:
#   * HEAVY_CONCURRENCY   — max pipeline jobs running at once (0 disables).
#   * RATE_LIMIT_PER_MINUTE — max heavy POSTs per client IP per minute
#     (0 disables).
# Suitable for the default single-instance deployment; front with a real rate
# limiter if you ever scale out.
HEAVY_CONCURRENCY = _env_number("HEAVY_CONCURRENCY", 2)
HEAVY_QUEUE_TIMEOUT_SECONDS = _env_number("HEAVY_QUEUE_TIMEOUT_SECONDS", 30, cast=float)
RATE_LIMIT_PER_MINUTE = _env_number("RATE_LIMIT_PER_MINUTE", 20)

_HEAVY_PATHS = {
    "/trace/from-png",
    "/trace/from-stl",
    "/trace/from-grid",
    "/stl/generate",
    "/stl/stamp",
    "/pipeline/from-png",
    "/pipeline/from-stl",
    "/pipeline/from-grid",
    "/pipeline/from-prompt",
    "/outline/from-prompt",
}

_heavy_semaphore = asyncio.Semaphore(max(HEAVY_CONCURRENCY, 1))

# ── Job limits ────────────────────────────────────────────────────────────────
# Tracing and meshing run in worker processes, so an input that needs too much
# memory or time fails on its own instead of taking the site down with it.
#   * JOB_MEMORY_MB       — what one job may allocate (0 = no limit). The
#     default suits a 512 MB host running one job at a time: the server and an
#     idle worker take about 110 MB between them. Off by default with rembg on,
#     whose model alone needs several times as much.
#   * JOB_TIMEOUT_SECONDS — how long one job may run. Keep the queue wait plus
#     this under the browser's own 180 s timeout, or it gives up first.
REMBG_ENABLED = rembg_enabled()
JOB_MEMORY_MB = _env_number("JOB_MEMORY_MB", 0 if REMBG_ENABLED else 360)
JOB_TIMEOUT_SECONDS = _env_number("JOB_TIMEOUT_SECONDS", 120, cast=float)

_pool = shared_pool(
    HEAVY_CONCURRENCY if HEAVY_CONCURRENCY > 0 else (os.cpu_count() or 1),
    JOB_MEMORY_MB,
    JOB_TIMEOUT_SECONDS,
)


async def _job(name: str, *args) -> Any:
    """Run one of ``cutter_pipeline.jobs`` in a worker process."""
    return await anyio.to_thread.run_sync(_pool.run, name, *args)
_RATE_WINDOW_SECONDS = 60.0
_rate_buckets: dict[str, deque] = {}


def _client_ip(request: Request) -> str:
    # App Platform / most reverse proxies put the real client first in
    # X-Forwarded-For. Fall back to the socket peer for direct connections.
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


_RATE_BUCKET_LIMIT = 5000


def _rate_limited(ip: str) -> bool:
    """Sliding-window rate check. Returns True when the request should be rejected."""
    now = time.monotonic()
    bucket = _rate_buckets.setdefault(ip, deque())
    while bucket and now - bucket[0] > _RATE_WINDOW_SECONDS:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT_PER_MINUTE:
        return True
    bucket.append(now)
    if len(_rate_buckets) > _RATE_BUCKET_LIMIT:
        # Drop buckets whose newest hit has aged out of the window. Pruning on
        # emptiness alone would leak: a bucket is only emptied when that same
        # IP comes back, so one-off callers would linger forever.
        stale = [
            key for key, b in _rate_buckets.items()
            if not b or now - b[-1] > _RATE_WINDOW_SECONDS
        ]
        for key in stale:
            del _rate_buckets[key]
    return False

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
def _safe_name(name: str) -> str:
    """Validate a user-supplied base filename used to build output paths."""
    name = (name or "").strip()
    if not _SAFE_NAME_RE.match(name) or ".." in name:
        raise HTTPException(
            status_code=400,
            detail="Invalid name: use letters, digits, '.', '_' or '-' only (max 64 chars).",
        )
    return name


async def _save_upload(file: UploadFile, dest: Path) -> None:
    """Write an upload to ``dest`` while enforcing MAX_UPLOAD_BYTES."""
    total = 0
    with dest.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"Upload too large (max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).",
                )
            out.write(chunk)


STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Prometheus metrics
REQUEST_COUNT = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "path", "status"],
)
REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency",
    ["method", "path", "status"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16),
)
OPENAI_INFLIGHT = Gauge(
    "openai_generate_inflight",
    "Number of in-flight OpenAI image generation calls",
)


_HTTP_METHODS = {"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"}


def _metric_labels(request: Request) -> tuple[str, str]:
    """Method and path labels drawn from a fixed set.

    Prometheus keeps every label combination it has ever seen, so labelling by
    raw path lets scanners probing random URLs grow the process without end
    (about 40 MB per 10,000 of them).
    """
    path = request.url.path
    if path.startswith("/static/"):
        path = "/static"
    elif path not in _ROUTE_PATHS:
        path = "other"
    return (request.method if request.method in _HTTP_METHODS else "other"), path


@app.middleware("http")
async def _metrics_middleware(request: Request, call_next):
    # Skip metrics endpoint itself to avoid recursion.
    if request.url.path == "/metrics":
        return await call_next(request)
    start = time.perf_counter()
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    except Exception:
        status_code = 500
        raise
    finally:
        elapsed = time.perf_counter() - start
        method, path = _metric_labels(request)
        REQUEST_COUNT.labels(method=method, path=path, status=status_code).inc()
        REQUEST_LATENCY.labels(method=method, path=path, status=status_code).observe(elapsed)


@app.get("/metrics")
def metrics():
    """Prometheus metrics endpoint."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.middleware("http")
async def _public_guard_middleware(request: Request, call_next):
    """Rate-limit and concurrency-cap the heavy pipeline endpoints."""
    if request.method != "POST" or request.url.path not in _HEAVY_PATHS:
        return await call_next(request)
    if RATE_LIMIT_PER_MINUTE > 0 and _rate_limited(_client_ip(request)):
        return JSONResponse(
            status_code=429,
            content={"detail": "Too many tries. Please wait a minute."},
            headers={"Retry-After": "60"},
        )
    if HEAVY_CONCURRENCY <= 0:
        return await call_next(request)
    try:
        await asyncio.wait_for(_heavy_semaphore.acquire(), timeout=HEAVY_QUEUE_TIMEOUT_SECONDS)
    except (asyncio.TimeoutError, TimeoutError):
        return JSONResponse(
            status_code=503,
            content={"detail": "The server is busy. Please try again in a moment."},
            headers={"Retry-After": "15"},
        )
    try:
        return await call_next(request)
    finally:
        _heavy_semaphore.release()


@app.middleware("http")
async def _auth_middleware(request: Request, call_next):
    if not ACCESS_PASSWORD:
        return await call_next(request)
    if request.url.path in _AUTH_EXEMPT:
        return await call_next(request)
    token = request.cookies.get("session")
    if not token or not _verify_session_token(token):
        if request.method == "GET":
            return RedirectResponse(url="/login", status_code=303)
        return JSONResponse(status_code=401, content={"detail": "Unauthorized"})
    return await call_next(request)


# Who may embed the app in an iframe (CSP frame-ancestors). Locked to the same
# origin by default; set FRAME_ANCESTORS to allow another site, for example
# "'self' https://example.com".
FRAME_ANCESTORS = os.environ.get("FRAME_ANCESTORS", "").strip() or "'self'"

# The UI is a single inline-scripted page, so 'unsafe-inline' is required;
# unpkg.com is the CDN fallback for the three.js viewer. Swagger UI (/docs,
# /redoc) loads its bundle from jsdelivr, so those paths skip the CSP only.
_CSP = (
    "default-src 'self'; "
    # wasm: the engine that makes the shapes in the browser is WebAssembly.
    "script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval' https://unpkg.com; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    # blob: lets the 3D viewer read the STL the browser is holding.
    "connect-src 'self' blob:; "
    "font-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    f"frame-ancestors {FRAME_ANCESTORS}"
)
_CSP_EXEMPT_PATHS = {"/docs", "/redoc", "/openapi.json"}


@app.middleware("http")
async def _security_headers_middleware(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    if FRAME_ANCESTORS == "'self'":
        # X-Frame-Options cannot express an allow-list; when embedding is
        # opened up, the CSP frame-ancestors directive alone governs it.
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    if request.url.path not in _CSP_EXEMPT_PATHS:
        response.headers.setdefault("Content-Security-Policy", _CSP)
    return response


@app.exception_handler(ValueError)
async def _value_error_handler(request: Request, exc: ValueError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})

@app.exception_handler(JobRejected)
async def _job_rejected_handler(request: Request, exc: JobRejected):
    # A 4xx on purpose: the browser retries 5xx on its own, and sending the
    # same file again would only hit the same limit.
    return JSONResponse(status_code=422, content={"detail": str(exc)})

@app.exception_handler(WorkerUnavailable)
async def _worker_unavailable_handler(request: Request, exc: WorkerUnavailable):
    _log.error("%s", exc)
    return JSONResponse(
        status_code=503,
        content={"detail": "The server is busy. Please try again in a moment."},
        headers={"Retry-After": "15"},
    )

@app.exception_handler(Exception)
async def _unhandled_error_handler(request: Request, exc: Exception):
    """Return the real error message to the client while logging the stack."""
    logging.exception("Unhandled error during %s %s", request.method, request.url, exc_info=exc)
    detail = str(exc).strip() or exc.__class__.__name__
    return JSONResponse(status_code=500, content={"detail": detail})

@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(STATIC_DIR / "favicon.png", media_type="image/png")

@app.get("/login", include_in_schema=False)
def login_page():
    return HTMLResponse(_login_page())

@app.post("/login", include_in_schema=False)
async def login_submit(request: Request, password: str = Form(default="")):
    if password.strip() and hmac.compare_digest(password.strip(), ACCESS_PASSWORD):
        token = _make_session_token()
        response = RedirectResponse(url="/", status_code=303)
        response.set_cookie("session", token, httponly=True, samesite="lax", secure=True, max_age=60 * 60 * 24 * 7)
        return response
    await asyncio.sleep(1)  # slow down brute-force attempts
    error = "Incorrect passphrase. Please try again."
    return HTMLResponse(_login_page(error=error), status_code=401)

@app.get("/logout", include_in_schema=False)
def logout():
    response = RedirectResponse(url="/login", status_code=303)
    response.delete_cookie("session")
    return response

@app.get("/healthz", include_in_schema=False)
def healthz():
    return Response(content="OK", media_type="text/plain")

@app.get("/robots.txt", include_in_schema=False)
def robots():
    # Nothing here is worth indexing beyond the page itself, and the POST
    # endpoints would only be noise.
    return Response(
        content="User-agent: *\nDisallow: /trace/\nDisallow: /stl/\nDisallow: /pipeline/\n",
        media_type="text/plain",
    )

@app.get("/features", include_in_schema=False)
def features():
    return {
        "background_removal": REMBG_ENABLED,
        "image_generation": bool(os.environ.get("OPENAI_API_KEY")),
    }

# ── Stateless request handling ────────────────────────────────────────────────
# Nothing is kept between requests. Each one gets a scratch directory that is
# deleted before the response goes out; whatever the next step needs (the
# traced outline, the preview SVG, the generated STL) travels in the response
# and the browser posts it back when it wants more work done. The pipeline
# functions take file paths, which is the only reason a directory exists.

@contextlib.contextmanager
def _scratch_dir():
    with tempfile.TemporaryDirectory(prefix="ccm-") as tmp:
        yield Path(tmp)


# A trace is ~3 KB for a typical outline; this leaves room for very detailed
# ones while keeping a hostile client from posting something enormous.
MAX_TRACE_BYTES = _env_number("MAX_TRACE_BYTES", 4 * 1024 * 1024)


def _openai_detail(exc: BaseException) -> str:
    """Prefer the nested OpenAI error message if available."""
    # Newer openai client exposes .body with {'error': {'message': ...}}
    body: Any = getattr(exc, "body", None)
    if isinstance(body, dict):
        msg = body.get("error", {}).get("message") or body.get("message")
        if msg:
            return str(msg)
    msg = getattr(exc, "message", None)
    if msg:
        return str(msg)
    return str(exc).strip() or exc.__class__.__name__


async def _prompt_to_png(prompt: str, png_path: Path) -> None:
    if len(prompt) > 1000:
        raise HTTPException(status_code=400, detail="Prompt must be 1000 characters or fewer.")
    if not os.environ.get("OPENAI_API_KEY"):
        raise HTTPException(status_code=402, detail="OPENAI_API_KEY not set. Upload an image instead.")
    _log.info("Prompt — %r", prompt.strip()[:500])
    OPENAI_INFLIGHT.inc()
    try:
        await anyio.to_thread.run_sync(_generate_outline_png, prompt, str(png_path))
    except _openai_error_cls() as e:
        status = getattr(e, "status_code", 500) or 500
        detail = _openai_detail(e)
        logging.warning(
            "OpenAI image generation failed (status=%s, prompt=%s): %s",
            status, prompt.strip()[:200], detail,
        )
        raise HTTPException(status_code=status, detail=detail)
    finally:
        OPENAI_INFLIGHT.dec()


# ── Shared form parameters ────────────────────────────────────────────────────

class TraceSettings:
    """Outline settings shared by every image-tracing endpoint."""

    def __init__(
        self,
        threshold: int = Form(200),
        simplify: float = Form(SIMPLIFY),
        smooth_radius: float = Form(1.0),
        extraction_mode: str = Form("auto"),
        delta_e_threshold: float = Form(28.0),
        topology: str = Form("auto"),
        border: float | None = Form(
            None,
            description="Border round the drawing, as a percentage of the cookie's longer side (0 to 15). "
            "Leave it out to add one only when the drawing is in separate pieces.",
        ),
    ):
        self.threshold = threshold
        self.simplify = simplify
        self.smooth_radius = smooth_radius
        self.extraction_mode = extraction_mode
        self.delta_e_threshold = delta_e_threshold
        self.topology = topology
        self.border = border

    def png_kwargs(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "simplify_epsilon": self.simplify,
            "smooth_radius": self.smooth_radius,
            "extraction_mode": self.extraction_mode,
            "delta_e_threshold": self.delta_e_threshold,
            "topology": self.topology,
            "border": self.border,
        }

    def stl_kwargs(self) -> dict[str, Any]:
        return {"simplify_epsilon": self.simplify, "topology": self.topology}


class CutterSettings:
    """Physical cutter settings shared by every endpoint that builds an STL."""

    def __init__(
        self,
        width_mm: float = Form(90.0),
        wall_mm: float = Form(1.4),
        total_h_mm: float = Form(15.0),
        flange_h_mm: float = Form(3.5),
        flange_out_mm: float = Form(2.5),
        flange_chamfer_mm: float = Form(0.5),
        flange_all_lines: bool = Form(False),
        flange_corner_radius_mm: float = Form(1.5),
        bottom_wall_mm: float = Form(0.45, description="Thickness of the cutting edge. Less than 0.25 is built as 0.25."),
        cutting_wall_h_mm: float = Form(4.0),
        cleanup_mm: float = Form(0.5),
        tip_smooth_mm: float = Form(0.6),
        keep_holes: bool = Form(False, description="Cut the holes in the shape out of the cookie too."),
        min_component_area_mm2: float = Form(25.0),
        mirror: bool = Form(False, description="Flip the cookie left to right. Off, it matches the source."),
    ):
        self.width_mm = width_mm
        self.shape = {
            "wall_mm": wall_mm,
            "total_h_mm": total_h_mm,
            "flange_h_mm": flange_h_mm,
            "flange_out_mm": flange_out_mm,
            "flange_chamfer_mm": flange_chamfer_mm,
            "flange_all_lines": flange_all_lines,
            "flange_corner_radius_mm": flange_corner_radius_mm,
            "bottom_wall_mm": bottom_wall_mm,
            "cutting_wall_h_mm": cutting_wall_h_mm,
            "cleanup_mm": cleanup_mm,
            "tip_smooth_mm": tip_smooth_mm,
            "drop_holes": not keep_holes,
            "min_component_area_mm2": min_component_area_mm2,
            "mirror": mirror,
        }


# ── Building and returning a cutter ───────────────────────────────────────────

def _zip_bytes(files: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, data in files:
            zf.writestr(arcname, data)
    return buf.getvalue()


def _cutter_response(
    name: str,
    stl_path: Path,
    info: dict[str, Any],
    fmt: str = "stl",
    extras: list[Path] | None = None,
    trace: dict | None = None,
) -> Response:
    """Return the cutter itself as the response body.

    ``fmt="stl"`` sends the bare STL; ``fmt="zip"`` bundles it with whatever
    else the request produced. The size and topology summary rides along in
    the ``X-Cutter-Info`` header as JSON, so the body stays the file.
    """
    headers = {"X-Cutter-Info": json.dumps(info), "Cache-Control": "no-store"}
    if fmt == "zip":
        files = [(stl_path.name, stl_path.read_bytes())]
        files += [(p.name, p.read_bytes()) for p in (extras or []) if p.is_file()]
        if trace is not None:
            files.append(("trace.json", json.dumps(trace).encode("utf-8")))
        headers["Content-Disposition"] = f'attachment; filename="{name}.zip"'
        return Response(content=_zip_bytes(files), media_type="application/zip", headers=headers)
    headers["Content-Disposition"] = f'attachment; filename="{name}.stl"'
    return Response(content=stl_path.read_bytes(), media_type="model/stl", headers=headers)


async def _build_response(
    name: str, work: Path, traced: dict[str, Any], settings: CutterSettings, fmt: str, extras: list[Path],
) -> Response:
    """Build the cutter for a trace job's result and send it back."""
    stl_path = work / f"{name}.stl"
    info = await _job("build_cutter", traced["trace"], str(stl_path), settings.width_mm, settings.shape)
    if fmt == "zip" and traced["trace"].get("lines"):
        stamp_path = work / f"{name}-stamp.stl"
        await _job("build_stamp", traced["trace"], str(stamp_path), settings.width_mm, settings.shape)
        extras = [stamp_path, *extras]
    for key in ("source_width_mm", "source_height_mm"):
        if key in traced:
            info[key] = traced[key]
    return _cutter_response(name, stl_path, info, fmt, extras=extras, trace=traced["trace"])


def _safe_format(fmt: str) -> str:
    fmt = (fmt or "stl").strip().lower()
    if fmt not in ("stl", "zip"):
        raise HTTPException(status_code=400, detail="format must be 'stl' or 'zip'.")
    return fmt


# ── Step 1/2: trace a shape ───────────────────────────────────────────────────
# Re-tracing with new settings is the same call again: the browser still holds
# the source it uploaded, so it simply sends it back.

_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


async def _accept_image(file: UploadFile, dest: Path) -> None:
    if not (file.filename or "").lower().endswith(_IMAGE_SUFFIXES):
        raise HTTPException(status_code=400, detail="Upload a PNG, JPG or WebP image.")
    await _save_upload(file, dest)


async def _accept_stl(file: UploadFile, dest: Path) -> None:
    if not (file.filename or "").lower().endswith(".stl"):
        raise HTTPException(status_code=400, detail="Upload an STL file")
    await _save_upload(file, dest)


@app.post("/trace/from-png")
async def trace_from_png(
    file: UploadFile = File(...),
    name: str = Form("outline"),
    trace: TraceSettings = Depends(),
):
    name = _safe_name(name)
    with _scratch_dir() as work:
        png_path = work / f"{name}.png"
        await _accept_image(file, png_path)
        return await _job("trace_image", str(png_path), str(work / f"{name}.svg"), trace.png_kwargs())


@app.post("/trace/from-stl")
async def trace_from_stl(
    file: UploadFile = File(...),
    name: str = Form("outline"),
    simplify: float = Form(SIMPLIFY),
    topology: str = Form("auto"),
):
    name = _safe_name(name)
    with _scratch_dir() as work:
        stl_path = work / f"{name}_input.stl"
        await _accept_stl(file, stl_path)
        return await _job(
            "trace_model", str(stl_path), str(work / f"{name}.svg"),
            {"simplify_epsilon": simplify, "topology": topology},
        )


@app.post("/trace/from-grid")
async def trace_from_grid(
    name: str = Form("cookie_cutter"),
    cols: int = Form(...),
    rows: int = Form(...),
    cell_w_mm: float = Form(...),
    cell_h_mm: float = Form(0.0),
):
    """Grid Builder: create a lattice trace from explicit grid dimensions —
    no image or STL upload required. Cell sizes are exact millimetres,
    measured between wall centerlines. Pass cell_h_mm=0 for square cells."""
    name = _safe_name(name)
    with _scratch_dir() as work:
        return await _job("trace_grid", cols, rows, cell_w_mm, cell_h_mm, str(work / f"{name}.svg"))


@app.post("/outline/from-prompt")
async def outline_from_prompt(
    prompt: str = Form(...),
    name: str = Form("cookie_cutter"),
    smooth_radius: float = Form(1.0),
):
    """Draw an outline from a text prompt and trace it. The drawing comes back
    as ``png_base64`` so the browser can re-trace it later like any upload."""
    name = _safe_name(name)
    with _scratch_dir() as work:
        png_path = work / f"{name}.png"
        await _prompt_to_png(prompt, png_path)
        result = await _job(
            "trace_image", str(png_path), str(work / f"{name}.svg"),
            {"smooth_radius": smooth_radius, "topology": "single"},
        )
        result["png_base64"] = base64.b64encode(png_path.read_bytes()).decode("ascii")
        return result


# ── Step 3: build the cutter from a trace ─────────────────────────────────────

@app.post("/stl/generate")
async def stl_generate(
    trace: UploadFile = File(..., description="The `trace` object a /trace/* response returned, as JSON."),
    name: str = Form("cookie_cutter"),
    settings: CutterSettings = Depends(),
):
    """Build a cutter from a trace the client already holds. Returns the STL
    as the response body, with the size summary in ``X-Cutter-Info``."""
    return await _build_posted("build_cutter_from_upload", trace, _safe_name(name), settings.width_mm, settings.shape)


@app.post("/stl/stamp")
async def stl_stamp(
    trace: UploadFile = File(..., description="The `trace` object a /trace/* response returned, as JSON."),
    name: str = Form("cookie_cutter-stamp"),
    stamp_h_mm: float = Form(2.0, description="How far the lines stand up, which is how deep they press in."),
    settings: CutterSettings = Depends(),
):
    """Build the stamp for the lines inside a drawing. Send the settings the
    cutter was made with, so that the two fit. Only works for a trace that has
    ``lines``."""
    return await _build_posted(
        "build_stamp_from_upload", trace, _safe_name(name), settings.width_mm, {**settings.shape, "depth_mm": stamp_h_mm},
    )


async def _build_posted(job: str, trace: UploadFile, name: str, width_mm: float, shape: dict[str, Any]) -> Response:
    raw = await trace.read(MAX_TRACE_BYTES + 1)
    if len(raw) > MAX_TRACE_BYTES:
        raise HTTPException(status_code=413, detail="Trace is too large.")
    with _scratch_dir() as work:
        stl_path = work / f"{name}.stl"
        return _cutter_response(name, stl_path, await _job(job, raw, str(stl_path), width_mm, shape))


# ── One-shot endpoints for scripts and the API ────────────────────────────────
# Source in, cutter out, in one request. ``format=zip`` adds the source, the
# outline SVG and the trace to the download.

@app.post("/pipeline/from-png")
async def pipeline_from_png(
    file: UploadFile = File(...),
    name: str = Form("cookie_cutter"),
    format: str = Form("stl"),
    trace: TraceSettings = Depends(),
    settings: CutterSettings = Depends(),
):
    name = _safe_name(name)
    fmt = _safe_format(format)
    with _scratch_dir() as work:
        png_path = work / f"{name}.png"
        svg_path = work / f"{name}.svg"
        await _accept_image(file, png_path)
        traced = await _job("trace_image", str(png_path), str(svg_path), trace.png_kwargs())
        return await _build_response(name, work, traced, settings, fmt, extras=[png_path, svg_path])


@app.post("/pipeline/from-stl")
async def pipeline_from_stl(
    file: UploadFile = File(...),
    name: str = Form("cookie_cutter"),
    format: str = Form("stl"),
    simplify: float = Form(SIMPLIFY),
    topology: str = Form("auto"),
    settings: CutterSettings = Depends(),
):
    name = _safe_name(name)
    fmt = _safe_format(format)
    with _scratch_dir() as work:
        input_path = work / f"{name}_input.stl"
        svg_path = work / f"{name}.svg"
        await _accept_stl(file, input_path)
        traced = await _job(
            "trace_model", str(input_path), str(svg_path),
            {"simplify_epsilon": simplify, "topology": topology},
        )
        return await _build_response(name, work, traced, settings, fmt, extras=[input_path, svg_path])


@app.post("/pipeline/from-prompt")
async def pipeline_from_prompt(
    prompt: str = Form(...),
    name: str = Form("cookie_cutter"),
    format: str = Form("stl"),
    smooth_radius: float = Form(1.0),
    settings: CutterSettings = Depends(),
):
    name = _safe_name(name)
    fmt = _safe_format(format)
    with _scratch_dir() as work:
        png_path = work / f"{name}.png"
        svg_path = work / f"{name}.svg"
        await _prompt_to_png(prompt, png_path)
        traced = await _job(
            "trace_image", str(png_path), str(svg_path),
            {"smooth_radius": smooth_radius, "topology": "single"},
        )
        prompt_path = work / "prompt.txt"
        prompt_path.write_text(prompt, encoding="utf-8")
        return await _build_response(
            name, work, traced, settings, fmt, extras=[png_path, svg_path, prompt_path],
        )


@app.post("/pipeline/from-grid")
async def pipeline_from_grid(
    name: str = Form("cookie_cutter"),
    format: str = Form("stl"),
    cols: int = Form(...),
    rows: int = Form(...),
    cell_w_mm: float = Form(...),
    cell_h_mm: float = Form(0.0),
    settings: CutterSettings = Depends(),
):
    """One-shot Grid Builder: grid spec straight to STL."""
    name = _safe_name(name)
    fmt = _safe_format(format)
    with _scratch_dir() as work:
        svg_path = work / f"{name}.svg"
        traced = await _job("trace_grid", cols, rows, cell_w_mm, cell_h_mm, str(svg_path))
        return await _build_response(name, work, traced, settings, fmt, extras=[svg_path])


# Everything the app serves, for the metrics labels. Defined last so that every
# route above is included.
_ROUTE_PATHS = frozenset(getattr(route, "path", "") for route in app.routes)
