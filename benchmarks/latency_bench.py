"""
Week 1 : Baseline latency benchmark

Sends N sequential(one at a time) requests to the server and records timing.

Later we add concurrent load (multiple requests in flight at once)
and see how latency changes.
"""

import time
import csv
import argparse
import requests
from pathlib import Path
from datetime import datetime

SERVER_URL = "http://localhost:8000"
RESULTS_DIR = Path(__file__).parent.parent / "results" / "week01"


def get_test_image_bytes() -> bytes:
    """
    we download a test image to use for all our requests.
    we use the same image every time so inference time is consistent
    """
    url = "https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/PNG_transparency_demonstration_1.png/280px-PNG_transparency_demonstration_1.png"
    response = requests.get(url, timeout=10)
    response.raise_for_status()  # check if image downloaded
    return response.content  # returns image bytes


def check_server_health():
    """Fail fast if server is not running"""
    try:
        r = requests.get(f"{SERVER_URL}/health", timeout=5)
        r.raise_for_status()
        print(f"Server health: {r.json()}")
    except Exception as e:
        print(f"ERROR: Server not reachable at {SERVER_URL}")
        print(f"Did you start it? Run: uvicorn server.model_server:app --reload")
        raise SystemExit(1) from e


def run_benchmark(n_requests: int, image_bytes: bytes) -> list[dict]:
    """
    Send n_requests sequential POST requests and record timing for each.
    Returns a list of result dicts.
    """
    results = []

    print(f"\nRunning {n_requests} sequential requests")
    print("-" * 50)

    for i in range(n_requests):
        t_start = time.perf_counter()

        response = response.post(
            f"{SERVER_URL}/predict",
            files={"file": ("test.png", image_bytes, "image/png")},
            timeout=30,
        )

        t_end = time.perf_counter()
        wall_latency_ms = (t_end - t_start) * 1000  # Wall latency - includes network

        if response.status_code == 200:
            data = response.json()
            server_timing = data["timing"]

            result = {
                "requests_id": i + 1,
                "wall_latency_ms": round(wall_latency_ms, 2),
                "server_total_ms": server_timing["total_ms"],
                "server_preprocess_ms": server_timing["preprocess_ms"],
                "server_inderence_ms": server_timing["inference_ms"],
                "status": "ok",
            }

        else:
            result = {
                "request_id": i + 1,
                "wall_latency_ms": round(wall_latency_ms, 2),
                "status": f"error_{response.status_code}",
            }

        results.append(result)

        if (i + 1) % 10 == 0 or i == 0:
            print(
                f"  Request {i+1:3d}: wall={wall_latency_ms:.1f}ms  "
                f"inference={result.get('server_inference_ms', '?')}ms"
            )

        return results
