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

SERVER_URL = "http://127.0.0.1:8000"
RESULTS_DIR = Path(__file__).parent.parent / "results" / "week01"


def get_test_image_bytes() -> bytes:
    """
    we download a test image to use for all our requests.
    we use the same image every time so inference time is consistent
    """
    image_path = Path(__file__).parent.parent / "data" / "test.jpg"
    if not image_path.exists():
        raise FileNotFoundError(
            f"Test image not found at {image_path}. "
            "Place a test image at data/test.jpg before running."
        ) 
    
    return image_path.read_bytes()
    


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

    print("Warming up server...")
    requests.post(f"{SERVER_URL}/predict",
              files={"file": ("warmup.png", image_bytes, "image/png")},
              timeout=30)
    print("Warmup complete.\n")

    for i in range(n_requests):
        t_start = time.perf_counter()

        response = requests.post(
            f"{SERVER_URL}/predict",
            files={"file": ("test.jpg", image_bytes, "image/jpeg")},
            timeout=30,
        )

        t_end = time.perf_counter()

        wall_latency_ms = (t_end - t_start) * 1000  # Wall latency - includes network

        if response.status_code == 200:
            data = response.json()
            server_timing = data["timing"]

            result = {
                "request_id": i + 1,
                "wall_latency_ms": round(wall_latency_ms, 2),
                "server_total_ms": server_timing["total_ms"],
                "server_preprocess_ms": server_timing["preprocess_ms"],
                "server_inference_ms": server_timing["inference_ms"],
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
    

def summarize(results: list[dict]):
    """Prints a quick stats summary"""
    ok = [r for r in results if r["status"] == "ok"]
    if not ok:
        print("There were no successful requests!")
        return
    
    #Extract latencies and inference for all successful requests
    latencies = [ r["wall_latency_ms"] for r in ok]
    inference = [ r["server_inference_ms"] for r in ok]


    latencies_sorted = sorted(latencies)
    n = len(latencies_sorted)    

    print("\n" + "=" * 50)
    print("RESULTS SUMMARY")
    print("=" * 50)
    print(f"Successful requests : {n}/{len(results)}")
    print(f"\nWall-clock latency (client perspective):")
    print(f"  Mean   : {sum(latencies_sorted)/n:.1f} ms")
    print(f"  Median : {latencies_sorted[n//2]:.1f}ms")
    print(f"  p95    : {latencies_sorted[int(n*0.95)]:.1f} ms")
    print(f"  p99    : {latencies_sorted[int(n*0.99)]:.1f} ms")
    print(f"  Min    : {latencies_sorted[0]:.1f} ms")
    print(f"  Max    : {latencies_sorted[-1]:.1f} ms")

    print(f"\nServer-side inference only:")
    print(f"  Mean   : {sum(inference)/n:.1f} ms")
    print(f"  p95    : {sorted(inference)[int(n*0.95)]:.1f} ms")

    #p95 means "95% of users experience this or better."
    print("\n(p95 = 95% of requests completed within this time)")


def save_csv(results: list[dict], n_requests: int):
    """Save raw results to graph them later"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = RESULTS_DIR / f"baseline_sequential_n{n_requests}_{timestamp}.csv"    
    fieldnames = ["request_id", "wall_latency_ms", "server_total_ms",
                  "server_preprocess_ms", "server_inference_ms", "status"]
    
    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    
    print(f"\nRaw results saved to: {filename}")
    return filename


def main():
    parser = argparse.ArgumentParser(description="Week 1 baseline latency benchmark")
    parser.add_argument("--n", type=int, default=50, help="Number of requests to send (default: 50)")
    args = parser.parse_args()

    check_server_health()

    print("Loading test image...")
    image_bytes = get_test_image_bytes()
    print(f"Image size: {len(image_bytes)} bytes")

    results = run_benchmark(args.n, image_bytes)
    summarize(results)
    save_csv(results, args.n)

if __name__ == "__main__":
    main()