"""Runs pipeline jobs in a separate process, with a memory and a time limit.

Tracing and meshing cost whatever the input makes them cost. Run inside the web
server, one awkward picture could push the whole instance over its memory
limit, and the host would then kill the site for everyone. Out here the worst a
job can do is fail: the person who sent it gets a message, the worker is
replaced, and the server never notices.

This module must stay free of heavy imports. The server process loads it, and
the geometry stack belongs in the worker only.
"""

from __future__ import annotations

import functools
import logging
import multiprocessing
import os
import signal
import sys
import threading
import time
from typing import Any

_log = logging.getLogger(__name__)

# "fork" would copy a process that already has threads running, which can
# deadlock, so start workers from scratch on every platform.
_ctx = multiprocessing.get_context("spawn")

# How long a new worker may take to get ready. Importing the geometry stack is
# about a second of CPU, but free hosts hand out a tenth of a core, and with
# rembg on the very first start also downloads its 170 MB model.
BOOT_TIMEOUT_SECONDS = 600.0


class JobRejected(Exception):
    """The job hit a limit. The message is meant for the person who sent it."""


class WorkerUnavailable(Exception):
    """No worker could be started; the job itself was never tried."""


_ADVICE = "Try a simpler shape, a smaller file, or a grid with fewer cells."
TOO_BIG = f"That one is too large or detailed for this server to process. {_ADVICE}"
TOO_SLOW = f"That one took too long to process, so it was stopped. {_ADVICE}"


# ── Worker process ────────────────────────────────────────────────────────────

def _limit_memory(job_memory_mb: int) -> None:
    """Make allocations fail once a job uses more than this on top of what the
    libraries already occupy. Failing with a MemoryError here is the point: the
    host's own limit gives no such chance, it just kills the instance."""
    try:
        import resource

        with open("/proc/self/status", encoding="ascii") as fh:
            in_use_kb = next(int(line.split()[1]) for line in fh if line.startswith("VmData:"))
        _, hard = resource.getrlimit(resource.RLIMIT_DATA)
        resource.setrlimit(resource.RLIMIT_DATA, (in_use_kb * 1024 + job_memory_mb * 1024 * 1024, hard))
    except Exception:
        _log.warning("Job memory limit is not supported on this platform; running without one.")


def _prefer_as_oom_victim() -> None:
    """If memory does run out, have the kernel pick this process, not the server."""
    try:
        with open("/proc/self/oom_score_adj", "w", encoding="ascii") as fh:
            fh.write("1000")
    except OSError:
        pass


def _glibc():
    """The C library's malloc controls, or None where it isn't glibc."""
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6")
        libc.mallopt, libc.malloc_trim  # both missing on other C libraries
        return libc
    except (OSError, AttributeError):
        return None


_M_MMAP_THRESHOLD = -3  # from malloc.h


def _worker_main(conn, job_memory_mb: int) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C is the server's to handle
    _prefer_as_oom_victim()
    # Each BLAS thread reserves its own buffers, and nothing here does the kind
    # of matrix work that would use them. Has to be set before numpy loads.
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
    )
    from cutter_pipeline import jobs

    libc = _glibc()
    if libc:
        # Give blocks over 1 MB their own mapping, so that each goes back to
        # the system when freed. By default glibc starts keeping them, and one
        # big job leaves the worker hundreds of MB larger for good.
        libc.mallopt(_M_MMAP_THRESHOLD, 1024 * 1024)
    if job_memory_mb > 0:
        _limit_memory(job_memory_mb)
    conn.send(("ready", None))
    while True:
        try:
            name, args = conn.recv()
        except (EOFError, OSError):
            return  # the server is gone
        try:
            reply = ("ok", getattr(jobs, name)(*args))
        except ValueError as exc:
            reply = ("invalid", str(exc))
        except MemoryError:
            reply = ("memory", None)
        except Exception as exc:
            if "bad_alloc" in str(exc):  # how shapely reports running out
                reply = ("memory", None)
            else:
                _log.exception("Pipeline job %s failed", name)
                reply = ("error", str(exc).strip() or exc.__class__.__name__)
        try:
            conn.send(reply)
        except OSError:
            return
        del reply
        if libc:
            libc.malloc_trim(0)


# ── Server side ───────────────────────────────────────────────────────────────

class _Worker:
    def __init__(self, job_memory_mb: int):
        self._conn, theirs = _ctx.Pipe()
        self._process = _ctx.Process(
            target=_worker_main, args=(theirs, job_memory_mb), name="pipeline-worker", daemon=True
        )
        self._process.start()
        theirs.close()  # so our end sees EOF as soon as the worker dies
        self._ready = False
        self.jobs_done = 0

    @property
    def alive(self) -> bool:
        return self._process.is_alive()

    def _receive(self, timeout: float):
        """The next message, or None if the worker died or ran out of time."""
        if not self._conn.poll(timeout):
            return None
        try:
            return self._conn.recv()
        except (EOFError, OSError):
            return None

    def wait_until_ready(self) -> None:
        if not self._ready:
            if self._receive(BOOT_TIMEOUT_SECONDS) is None:
                raise WorkerUnavailable("The pipeline worker did not start.")
            self._ready = True

    def call(self, name: str, args: tuple, timeout: float) -> tuple[str, Any]:
        self.wait_until_ready()
        started = time.monotonic()
        try:
            self._conn.send((name, args))
        except OSError:
            return "crashed", None
        reply = self._receive(timeout)
        if reply is None:
            return ("timeout" if time.monotonic() - started >= timeout else "crashed"), None
        self.jobs_done += 1
        return reply

    def stop(self) -> None:
        self._process.kill()
        self._process.join(5)
        self._conn.close()


class WorkerPool:
    """Up to ``size`` workers, started when first needed and then reused.

    ``run`` blocks, so call it from a thread.
    """

    def __init__(self, size: int, job_memory_mb: int, timeout_seconds: float):
        self._slots = threading.BoundedSemaphore(size)
        self._lock = threading.Lock()
        self._idle: list[_Worker] = []
        self._job_memory_mb = job_memory_mb
        self._timeout = timeout_seconds

    def _take(self) -> _Worker:
        with self._lock:
            while self._idle:
                worker = self._idle.pop()
                if worker.alive:
                    return worker
                worker.stop()
        return _Worker(self._job_memory_mb)

    def _give_back(self, worker: _Worker) -> None:
        with self._lock:
            self._idle.append(worker)

    def warm(self) -> None:
        """Have one worker loaded and waiting, so the first job doesn't pay."""
        with self._slots:
            worker = self._take()
            try:
                worker.wait_until_ready()
            except BaseException:
                worker.stop()
                raise
            self._give_back(worker)

    def run(self, name: str, *args) -> Any:
        """Run ``cutter_pipeline.jobs.<name>(*args)`` in a worker.

        Raises ValueError for bad input, JobRejected if the job hit a limit,
        and RuntimeError if it failed for any other reason.
        """
        with self._slots:
            while True:
                worker = self._take()
                used = worker.jobs_done > 0
                keep = False
                try:
                    status, value = worker.call(name, args, self._timeout)
                    keep = status in ("ok", "invalid", "error")
                finally:
                    if keep:
                        self._give_back(worker)
                    else:
                        worker.stop()
                # A worker that has done other jobs can be short of memory
                # through no fault of this one. Only a failure in a fresh one
                # says anything about the input. "crashed" counts too: native
                # code tends to abort when it is refused memory.
                if used and status in ("memory", "crashed"):
                    _log.info("Job %s failed (%s) in a used worker; retrying in a new one.", name, status)
                    continue
                break
        if status == "ok":
            return value
        if status == "invalid":
            raise ValueError(value)
        if status == "error":
            raise RuntimeError(value)
        _log.error("Pipeline job %s was stopped (%s).", name, status)
        raise JobRejected(TOO_SLOW if status == "timeout" else TOO_BIG)


@functools.lru_cache(maxsize=None)
def shared_pool(size: int, job_memory_mb: int, timeout_seconds: float) -> WorkerPool:
    """One pool per configuration for the life of the process."""
    return WorkerPool(size, job_memory_mb, timeout_seconds)
