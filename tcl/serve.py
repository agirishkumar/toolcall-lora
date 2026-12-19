"""Keep one vLLM server up until Ctrl-C or SIGTERM, so several evaluations can share its start-up.

python -m tcl.serve                                   # base model
python -m tcl.serve --adapter toolace=runs/toolace_s0/adapter   # base and adapter side by side
"""
import argparse
import signal
import threading

from .common import BASE_MODEL
from .server import VLLMServer

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--adapter", action="append", default=[], help="name=path, repeatable")
    ap.add_argument("--no-prefix-cache", action="store_true", help="for benchmarks: no request reuses another's work")
    a = ap.parse_args()
    extra = ["--no-enable-prefix-caching"] if a.no_prefix_cache else []
    with VLLMServer(a.model, dict(x.split("=", 1) for x in a.adapter), extra=extra) as srv:
        print(srv.url, flush=True)
        stop = threading.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):  # set explicitly: background jobs start with SIGINT ignored
            signal.signal(sig, lambda *_: stop.set())
        stop.wait()
