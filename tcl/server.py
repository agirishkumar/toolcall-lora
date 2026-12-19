"""Start and stop one vLLM OpenAI-compatible server, optionally with LoRA adapters attached."""
import os
import signal
import subprocess
import sys
import time
import urllib.request

from .common import BASE_MODEL, LOGS, REVISION, log


class VLLMServer:
    def __init__(self, model=BASE_MODEL, adapters=None, port=8011, max_len=4096, gpu_util=0.80, extra=()):
        self.model, self.port = model, port
        self.url = f"http://127.0.0.1:{port}"
        self.cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model,
                    "--served-model-name", "base", "--host", "127.0.0.1", "--port", str(port),
                    "--max-model-len", str(max_len), "--gpu-memory-utilization", str(gpu_util),
                    "--dtype", "bfloat16", "--enable-auto-tool-choice", "--tool-call-parser", "hermes", *extra]
        if model == BASE_MODEL:
            self.cmd += ["--revision", REVISION]
        if adapters:
            self.cmd += ["--enable-lora", "--max-lora-rank", "64", "--lora-modules",
                         *(f"{name}={path}" for name, path in adapters.items())]

    def __enter__(self):
        LOGS.mkdir(exist_ok=True)
        self.log_path = LOGS / f"vllm_{time.strftime('%Y%m%d-%H%M%S')}.log"
        self.log_file = open(self.log_path, "w")
        bin_dir = os.path.dirname(sys.executable)  # vLLM's kernel compiler calls the environment's ninja
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1",
               "PATH": bin_dir + os.pathsep + os.environ.get("PATH", "")}
        t0 = time.time()
        self.proc = subprocess.Popen(self.cmd, stdout=self.log_file, stderr=subprocess.STDOUT, env=env,
                                     start_new_session=True)
        while time.time() - t0 < 600:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vLLM exited during start-up; see {self.log_path}")
            try:
                urllib.request.urlopen(self.url + "/health", timeout=2)
                log(f"vLLM ready in {time.time() - t0:.0f} s")
                return self
            except OSError:
                time.sleep(1)
        self.__exit__()
        raise TimeoutError(f"vLLM not ready after 600 s; see {self.log_path}")

    def __exit__(self, *exc):
        if self.proc.poll() is None:  # only the process group started here
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self.log_file.close()
