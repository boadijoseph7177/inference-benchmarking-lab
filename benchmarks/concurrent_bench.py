"""
Week 2: Concurrent latency benchmark

Fires multiple requests simultaneously so the batching server
actually has something to batch. This is what Week 1's sequential
benchmark could never do.
"""
import time
import csv
import argparse
import requests
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed


SERVER_URL = "http://127.0.0.1:8001"
RESULTS_DIR = Path(__file__).parent.parent / "results" / "week02"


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
        print(f"Did you start it? Run: uvicorn server.model_server_batched:app --reload --port 8001")
        raise SystemExit(1) from e

def send_one_request(image_bytes: bytes) -> dict:
    """
    Send one POST request to the batched server and return timing info.

    This function is designed to be called by many threads at the same time.
    Each call represents one client sending one image.
    """
    t_start = time.perf_counter()

    try:
        response = requests.post(
            f"{SERVER_URL}/predict",
            files={"file": ("test.jpg", image_bytes, "image/jpeg")},
            timeout=30
        )

        t_end = time.perf_counter()
        wall_latency_ms = (t_end - t_start) * 1000

        if response.status_code == 200:
            data = response.json()
            timing = data["timing"]

            return {
                    "wall_latency_ms": round(wall_latency_ms, 2),
                    "queue_wait_ms": timing["queue_wait_ms"],
                    "server_total_ms": timing["total_ms"],
                    "server_preprocess_ms": timing["preprocess_ms"],
                    "server_inference_ms": timing["inference_ms"],
                    "batch_size": data["batch_size"],
                    "status": "ok",
                }
    
        return {
            "wall_latency_ms": round(wall_latency_ms, 2),
            "queue_wait_ms": None,
            "server_total_ms": None,
            "server_preprocess_ms": None,
            "server_inference_ms": None,
            "batch_size": None,
            "status": f"error_{response.status_code}",
            }

    except requests.exceptions.RequestException as e:
        t_end = time.perf_counter()
        wall_latency_ms = (t_end - t_start) * 1000

        return {
            "wall_latency_ms": round(wall_latency_ms, 2),
            "queue_wait_ms": None,
            "server_total_ms": None,
            "server_preprocess_ms": None,
            "server_inference_ms": None,
            "batch_size": None,
            "status": f"request_exception: {type(e).__name__}",
        }
    
def run_concurrent_benchmark(n_requests: int, concurrency: int, image_bytes: bytes) -> list[dict]:
    """
    Fire n_requests total, with `concurrency` requests in flight at once.
    Each worker thread calls send_one_request().
    This creates real concurrent load so the server's batch worker has
    multiple requests waiting in the queue at the same time.
    """
    results = []

    print(f"Running {n_requests} requests with concurrency={concurrency}")
    print("-" * 60)

    t_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = []

        for request_id in range(1, n_requests + 1):
            future = executor.submit(send_one_request, image_bytes)
            futures.append((request_id, future))
        
        for request_id, future in futures:
            result = future.result()
            result["request_id"] = request_id
            results.append(result)

            if request_id == 1 or request_id % 10 == 0:
                print(
                    f"Completed {request_id:3d}/{n_requests}: "
                    f"wall={result['wall_latency_ms']}ms  "
                    f"queue={result.get('queue_wait_ms', '?')}ms  "
                    f"batch={result.get('batch_size', '?')}"
                )
    
    elapsed= time.perf_counter() - t_start 
    throughput = n_requests / elapsed

    print("-" * 60)
    print(f"Total benchmark time: {elapsed:.2f}s")
    print(f"Throughput: {throughput:.2f} requests/sec")

    return results

    

def summarize(results: list[dict], concurrency: int):
    """
    Print a summary of benchmark statistics.

    Reports:
    - Wall-clock latency
    - Server-side inference latency
    - Average queue wait
    - Average batch size achieved
    """
    ok = [r for r in results if r["status"] == "ok"]

    if not ok:
        print("No successful requests!")
        return

    latencies = [r["wall_latency_ms"] for r in ok]
    inference = [r["server_inference_ms"] for r in ok]
    queue_wait = [r["queue_wait_ms"] for r in ok]
    batch_sizes = [r["batch_size"] for r in ok]

    latencies_sorted = sorted(latencies)
    inference_sorted = sorted(inference)

    n = len(ok)

    print("\n" + "=" * 60)
    print("WEEK 2 RESULTS SUMMARY")
    print("=" * 60)

    print(f"Successful requests : {n}/{len(results)}")
    print(f"Concurrency         : {concurrency}")

    print("\nWall-clock latency:")
    print(f"  Mean   : {sum(latencies)/n:.1f} ms")
    print(f"  Median : {latencies_sorted[n//2]:.1f} ms")
    print(f"  p95    : {latencies_sorted[int(n*0.95)]:.1f} ms")
    print(f"  p99    : {latencies_sorted[int(n*0.99)]:.1f} ms")
    print(f"  Min    : {latencies_sorted[0]:.1f} ms")
    print(f"  Max    : {latencies_sorted[-1]:.1f} ms")

    print("\nServer-side inference:")
    print(f"  Mean   : {sum(inference)/n:.1f} ms")
    print(f"  p95    : {inference_sorted[int(n*0.95)]:.1f} ms")

    print("\nBatching metrics:")
    print(f"  Avg queue wait : {sum(queue_wait)/n:.1f} ms")
    print(f"  Avg batch size : {sum(batch_sizes)/n:.2f}")

    print("\n(p95 = 95% of requests completed within this time)")



def save_csv(results: list[dict], n_requests: int, concurrency: int):
    """
    Save raw benchmark results for later analysis and plotting.
    """

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    filename = (
        RESULTS_DIR /
        f"concurrent_c{concurrency}_n{n_requests}_{timestamp}.csv"
    )

    fieldnames = [
        "request_id",
        "wall_latency_ms",
        "queue_wait_ms",
        "server_total_ms",
        "server_preprocess_ms",
        "server_inference_ms",
        "batch_size",
        "status",
    ]

    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nRaw results saved to: {filename}")

    return filename

def main():
    parser = argparse.ArgumentParser(description="Week 2 concurrent benchmark")
    parser.add_argument("--n", type=int, default=50, help="Total requests")
    parser.add_argument("--c", type=int, default=8, help="Concurrency level")
    args = parser.parse_args()

    check_server_health()
    image_bytes = get_test_image_bytes()

    results = run_concurrent_benchmark(args.n, args.c, image_bytes)
    summarize(results, args.c)
    save_csv(results, args.n, args.c)


if __name__ == "__main__":
    main()

