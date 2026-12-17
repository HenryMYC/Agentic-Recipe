"""An optional, bounded, offline MLX worker. No application secrets in the child."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import select
import subprocess
import sys
from threading import Lock
from time import monotonic


class LocalGenerator:
    def __init__(self, model, python=None, timeout=12):
        self.model = Path(model).expanduser().resolve(strict=True)
        if not (self.model / "config.json").is_file():
            raise ValueError("模型目录缺少 config.json")
        self.python = str(Path(python or sys.executable).expanduser().absolute())
        self.timeout = float(timeout)
        if not math.isfinite(self.timeout) or not 0 < self.timeout <= 120:
            raise ValueError("模型超时应在 0 至 120 秒之间")
        self.lock = Lock()
        self.process = None

    def _read(self, end):
        data = bytearray()
        while len(data) < 32768:
            fd = self.process.stdout
            if not select.select([fd], [], [], max(0, end - monotonic()))[0]:
                raise TimeoutError
            chunk = os.read(fd.fileno(), 8192)
            if not chunk:
                raise RuntimeError("worker stopped")
            data.extend(chunk)
            if data.endswith(b"\n"):
                return json.loads(data)
        raise ValueError("worker output too long")

    def _start(self, end):
        env = {k: os.environ[k] for k in ("HOME", "PATH", "TMPDIR", "LANG") if k in os.environ}
        env.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", PYTHONIOENCODING="utf-8")
        self.process = subprocess.Popen(
            [self.python, "-u", str(Path(__file__).with_name("mlx_worker.py")), str(self.model)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
            env=env,
        )
        if self._read(end) != {"ready": True}:
            raise RuntimeError("worker startup failed")

    def _stop(self):
        proc, self.process = self.process, None
        if proc is not None:
            with proc:
                proc.kill()

    def __enter__(self):
        try:
            self._start(monotonic() + 90)
        except Exception:
            self._stop()
            raise
        return self

    def __exit__(self, *exc):
        with self.lock:
            self._stop()

    def generate(self, prompt, options):
        data = json.dumps(dict(prompt=prompt, options=options), ensure_ascii=False).encode() + b"\n"
        if len(data) > 32768:
            raise ValueError("request too large")
        end = monotonic() + self.timeout
        if not self.lock.acquire(timeout=self.timeout):
            raise TimeoutError
        try:
            if self.process is None:
                self._start(end)
            pipe = self.process.stdin
            while data:
                if not select.select([], [pipe], [], max(0, end - monotonic()))[1]:
                    raise TimeoutError
                data = data[os.write(pipe.fileno(), data[:512]) :]
            result = self._read(end)
            if type(result) is not dict or result.get("error"):
                raise RuntimeError("worker inference failed")
            return result
        except Exception:
            self._stop()
            raise
        finally:
            self.lock.release()
