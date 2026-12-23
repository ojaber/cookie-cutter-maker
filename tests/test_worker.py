"""The worker process that keeps a bad job from taking the server with it."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from app.worker import TOO_BIG, TOO_SLOW, JobRejected, WorkerPool

ROOT = Path(__file__).resolve().parent.parent
GRID = ("trace_grid", 2, 2, 30.0, 0.0)


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.setenv("REMBG_ENABLED", "false")
    pool = WorkerPool(size=1, job_memory_mb=256, timeout_seconds=60)
    yield pool
    for worker in pool._idle:
        worker.stop()


def _grid(pool, tmp_path):
    return pool.run(*GRID, str(tmp_path / "g.svg"))


def test_jobs_reuse_one_worker(pool, tmp_path):
    pool.warm()
    pid = pool._idle[0]._process.pid
    assert pid != os.getpid()
    assert _grid(pool, tmp_path)["cols"] == 2
    assert _grid(pool, tmp_path)["cols"] == 2
    assert [w._process.pid for w in pool._idle] == [pid]


def test_bad_input_is_a_value_error_and_keeps_the_worker(pool, tmp_path):
    pool.warm()
    pid = pool._idle[0]._process.pid
    with pytest.raises(ValueError):
        pool.run("trace_grid", 0, 0, 30.0, 0.0, str(tmp_path / "g.svg"))
    assert [w._process.pid for w in pool._idle] == [pid]


def test_a_slow_job_is_stopped_and_the_next_one_works(pool, tmp_path):
    pool.warm()
    stuck = pool._idle[0]
    os.kill(stuck._process.pid, signal.SIGSTOP)  # as good as a job that never ends
    pool._timeout = 0.2
    with pytest.raises(JobRejected, match=TOO_SLOW[:30]):
        _grid(pool, tmp_path)
    assert not stuck.alive
    assert pool._idle == []
    pool._timeout = 60
    assert _grid(pool, tmp_path)["cols"] == 2


def test_a_fresh_worker_killed_mid_job_is_replaced(pool, tmp_path):
    """What the kernel does when the machine itself runs out of memory."""
    pool.warm()
    worker = pool._idle[0]
    os.kill(worker._process.pid, signal.SIGSTOP)  # so the job is caught in flight
    threading.Timer(0.5, worker._process.kill).start()
    with pytest.raises(JobRejected, match=TOO_BIG[:30]):
        _grid(pool, tmp_path)
    assert _grid(pool, tmp_path)["cols"] == 2


def test_a_worker_that_died_while_idle_is_replaced(pool, tmp_path):
    pool.warm()
    pool._idle[0]._process.kill()
    pool._idle[0]._process.join()
    assert _grid(pool, tmp_path)["cols"] == 2


@pytest.mark.parametrize("failure", ["memory", "crashed"])
def test_a_failure_in_a_used_worker_is_retried_in_a_new_one(pool, tmp_path, monkeypatch, failure):
    from app import worker as worker_module

    _grid(pool, tmp_path)
    used = pool._idle[0]
    real_call = worker_module._Worker.call

    def call(self, name, args, timeout):
        if self is used:
            return failure, None
        return real_call(self, name, args, timeout)

    monkeypatch.setattr(worker_module._Worker, "call", call)
    assert _grid(pool, tmp_path)["cols"] == 2


def test_the_server_process_stays_light():
    """The geometry stack is ~100 MB. On a 512 MB host that has to be loaded
    once, in the worker, and not a second time in the server."""
    code = (
        "import sys, app.main\n"
        "heavy = {'numpy', 'scipy', 'skimage', 'shapely', 'trimesh', 'PIL'} & set(sys.modules)\n"
        "assert not heavy, heavy"
    )
    env = {**os.environ, "REMBG_ENABLED": "false"}
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="needs /proc")
def test_the_worker_exits_with_the_server():
    code = (
        "import os, sys\n"
        "from app.worker import WorkerPool\n"
        "if __name__ == '__main__':\n"
        "    pool = WorkerPool(1, 256, 60); pool.warm()\n"
        "    print('worker', pool._idle[0]._process.pid, flush=True)\n"
        "    os.kill(os.getpid(), 9)  # no chance to clean up\n"
    )
    env = {**os.environ, "REMBG_ENABLED": "false"}
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True, timeout=60)
    pid = int(done.stdout.split('worker ')[1].split()[0])
    for _ in range(100):
        stat = Path(f"/proc/{pid}/stat")
        if not stat.exists() or stat.read_text().rsplit(")", 1)[1].split()[0] == "Z":
            return
        time.sleep(0.05)
    os.kill(pid, 9)
    pytest.fail("the worker outlived the server")
