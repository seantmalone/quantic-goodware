"""Memory soak for the production image under the 512 MB limit (Render's free tier).

Builds a near-limit labeled CSV (default 19.5 MB, from samples/labeled_eval.csv repeated)
and measures container memory the way ``docker stats`` does (cgroup memory.current minus
inactive file cache), sampled every 50 ms from inside the container, so each step reports
its peak and the level it settles at.

Two phases:

``http``        against a running container (default ``gw-live``): per session, upload the
                file with ``POST /api/upload`` and score a row of it with ``POST /api/predict``
                (``record_ref`` ``file:<id>#1``, which re-parses the whole file). Sequential
                sessions, then two concurrently. No AI model is needed.
``dispatch``    ``evaluate_labeled`` and ``predict_batch`` have no HTTP route without the AI
                model, so this phase starts a second container from the image with the same
                512 MB limit and runs the app's own store and tool dispatcher in one process
                with threads (as a gunicorn gthread worker does): upload + evaluate_labeled +
                predict_batch per session, sequentially, then two sessions concurrently. It
                checks that every evaluation returns identical metrics.

    python scripts/memory_soak.py --phase http --url http://localhost:8099 \\
        --token localtesttoken123 --container gw-live
    python scripts/memory_soak.py --phase dispatch --image goodware:production
    python scripts/memory_soak.py --phase both --out reports/memory_soak.json

``--out`` writes a JSON report: date, image id and the commit it was built from, the memory
limit, the test file, each step's peak and settled MiB, OOM-kill state, whether evaluation
metrics were identical, and the overall peak.

Standard library only on the host. Production cookies are ``Secure``; the driver clears the
flag in its cookie jar so a session survives over plain http://localhost.
"""

from __future__ import annotations

import argparse
import datetime as dt
import http.cookiejar
import json
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLER = (
    "while :; do c=$(cat /sys/fs/cgroup/memory.current); "
    "i=$(sed -n 's/^inactive_file //p' /sys/fs/cgroup/memory.stat); "
    'echo "$c $i"; sleep 0.05; done'
)


def build_csv(source: Path, target_bytes: float, max_rows: int) -> bytes:
    lines = source.read_text().splitlines(keepends=True)
    header, rows = lines[0], lines[1:]
    out, size, i = [header], len(header), 0
    while size < target_bytes and len(out) <= max_rows:
        out.append(rows[i % len(rows)])
        size += len(rows[i % len(rows)])
        i += 1
    return "".join(out).encode()


class MemorySampler:
    """Reads the container's cgroup memory every 50 ms; ``mark()`` starts a new step."""

    def __init__(self, container: str):
        self.proc = subprocess.Popen(
            ["docker", "exec", container, "sh", "-c", SAMPLER],
            stdout=subprocess.PIPE,
            text=True,
        )
        self.lock = threading.Lock()
        self.latest = 0.0
        self.peak = 0.0
        threading.Thread(target=self._read, daemon=True).start()
        time.sleep(0.5)

    def _read(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            try:
                current, inactive = (int(x) for x in line.split())
            except ValueError:
                continue
            mib = (current - inactive) / 2**20
            with self.lock:
                self.latest = mib
                self.peak = max(self.peak, mib)

    def mark(self) -> None:
        with self.lock:
            self.peak = self.latest

    def read(self) -> tuple[float, float]:
        time.sleep(0.3)
        with self.lock:
            return self.peak, self.latest

    def stop(self) -> None:
        self.proc.kill()


def docker_stats(container: str) -> str:
    return subprocess.run(
        ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", container],
        capture_output=True,
        text=True,
    ).stdout.strip()


def oom_killed(container: str) -> str:
    return subprocess.run(
        ["docker", "inspect", "--format", "{{.State.OOMKilled}} {{.State.Status}}", container],
        capture_output=True,
        text=True,
    ).stdout.strip()


def inspect(ref: str, fmt: str) -> str:
    return subprocess.run(
        ["docker", "inspect", "--format", fmt, ref], capture_output=True, text=True
    ).stdout.strip()


def state(container: str) -> dict:
    killed, _, status = oom_killed(container).partition(" ")
    return {"container": container, "image_id": inspect(container, "{{.Image}}"),
            "oom_killed": killed == "true", "status": status}  # fmt: skip


def image_info(image: str) -> dict:
    """Image id and build time; the source commit is the last commit before the build, since
    a local build does not stamp GIT_COMMIT (``/health`` then reports ``dev``)."""
    created = inspect(image, "{{.Created}}")
    commit = subprocess.run(
        ["git", "log", "-1", "--format=%h", f"--before={created}"],
        cwd=ROOT, capture_output=True, text=True,
    ).stdout.strip()  # fmt: skip
    return {"ref": image, "id": inspect(image, "{{.Id}}"), "created": created,
            "source_commit": commit or None}  # fmt: skip


def step(phase: str, label: str, peak: float, settled: float, **extra) -> dict:
    return {"phase": phase, "step": label, "peak_mib": round(peak, 1),
            "settled_mib": round(settled, 1)} | extra  # fmt: skip


# --- http phase ---------------------------------------------------------------------------


class Client:
    def __init__(self, url: str, token: str):
        self.url = url.rstrip("/")
        self.token = token
        self.jar = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.jar))

    def post(self, path: str, body: bytes = b"{}", ctype: str = "application/json"):
        headers = {"Authorization": f"Bearer {self.token}", "Content-Type": ctype}
        req = urllib.request.Request(self.url + path, data=body, headers=headers, method="POST")
        try:
            with self.opener.open(req, timeout=600) as r:
                status, text = r.status, r.read()
        except urllib.error.HTTPError as exc:
            status, text = exc.code, exc.read()
        for cookie in self.jar:
            cookie.secure = False
        return status, json.loads(text)

    def session(self, data: bytes) -> str:
        self.post("/api/session/new")
        boundary = "soakBOUNDARY"
        body = (
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                f'filename="big.csv"\r\nContent-Type: text/csv\r\n\r\n'
            ).encode()
            + data
            + f"\r\n--{boundary}--\r\n".encode()
        )
        status, up = self.post("/api/upload", body, f"multipart/form-data; boundary={boundary}")
        if status != 200:
            raise RuntimeError(f"upload failed: {status} {up}")
        ref = json.dumps({"record_ref": f"file:{up['file_id']}#1"}).encode()
        status, pred = self.post("/api/predict", ref)
        if status != 200:
            raise RuntimeError(f"predict failed: {status} {pred}")
        return f"{up['rows']} rows, row 1 {pred['predicted_class']} {pred['malware_score']}"


def run_http(args, data: bytes) -> list[dict]:
    sampler = MemorySampler(args.container)
    steps: list[dict] = []
    print(f"start: {docker_stats(args.container)}")
    for i in range(args.sessions):
        sampler.mark()
        what = Client(args.url, args.token).session(data)
        peak, now = sampler.read()
        steps.append(step("http", f"session-{i + 1}", peak, now))
        print(f"http session {i + 1} ({what}): peak {peak:.0f} MiB, after {now:.0f} MiB; "
              f"docker stats {docker_stats(args.container)}")  # fmt: skip
    for round_ in range(args.concurrent_rounds):
        sampler.mark()
        results: list[str] = []

        def worker(out: list[str] = results) -> None:
            out.append(Client(args.url, args.token).session(data))

        threads = [threading.Thread(target=worker) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        peak, now = sampler.read()
        steps.append(step("http", f"2-concurrent-{round_ + 1}", peak, now, ok=len(results)))
        print(
            f"http 2 concurrent sessions (round {round_ + 1}, {len(results)} ok): peak "
            f"{peak:.0f} MiB, after {now:.0f} MiB; docker stats {docker_stats(args.container)}"
        )
    sampler.stop()
    print(f"OOMKilled/status: {oom_killed(args.container)}")
    return steps


# --- dispatch phase -----------------------------------------------------------------------


def run_dispatch(args, data: bytes, report: dict) -> list[dict]:
    name = args.soak_container
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    subprocess.run(
        ["docker", "run", "-d", "--name", name, "--platform", args.platform, "-m", "512m",
         "--memory-swap", "512m", "--entrypoint", "sleep", args.image, "infinity"],
        check=True, capture_output=True,
    )  # fmt: skip
    try:
        return _drive_dispatch(args, name, data, report)
    finally:
        print(f"soak container OOMKilled/status: {oom_killed(name)}")
        report["containers"].append(state(name))
        if not args.keep:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)


def _drive_dispatch(args, name: str, data: bytes, report: dict) -> list[dict]:
    # The file goes in through docker cp; stdin carries go-ahead lines so the host can
    # read memory between steps without the process holding anything across them.
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder) / "big.csv"
        tmp.write_bytes(data)
        subprocess.run(["docker", "cp", str(tmp), f"{name}:/tmp/big.csv"], check=True)
    code = INSIDE_DRIVER.format(sessions=args.sessions, rounds=args.concurrent_rounds)
    proc = subprocess.Popen(
        ["docker", "exec", "-i", name, "python", "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    sampler = MemorySampler(name)
    steps: list[dict] = []
    reference = None
    for line in proc.stdout:
        line = line.strip()
        if line.startswith("READY"):
            print(f"dispatch start (model loaded): {docker_stats(name)}")
        elif line.startswith("BEGIN"):
            sampler.mark()
        elif line.startswith("END"):
            _, label, payload = line.split(" ", 2)
            peak, now = sampler.read()
            results = json.loads(payload)
            reference = reference or results[0]
            same = all(r == reference for r in results)
            steps.append(step("dispatch", label, peak, now, metrics_identical=same))
            print(f"dispatch {label}: peak {peak:.0f} MiB, after {now:.0f} MiB; docker stats "
                  f"{docker_stats(name)}; metrics identical: {same}")  # fmt: skip
            if not same:
                print(f"  MISMATCH: {results} vs {reference}")
        else:
            print(f"  [inside] {line}")
            continue
        proc.stdin.write("go\n")
        proc.stdin.flush()
    proc.wait()
    sampler.stop()
    if reference:
        print(f"evaluation metrics: {json.dumps(reference)}")
        report["evaluation_metrics"] = reference
    if proc.returncode != 0:
        print(f"inside process exited with {proc.returncode}")
        report["dispatch_exit_code"] = proc.returncode
        steps.append(step("dispatch", "exit", float("inf"), float("inf")))
    return steps


INSIDE_DRIVER = """
import json, sys, threading
from goodware.ml.artifact import load_production
from goodware.tools.registry import ToolDispatcher
from goodware.tools.store import SessionStore, new_session_id

data = open("/tmp/big.csv", "rb").read()
store = SessionStore("/tmp/goodware-soak")
dispatcher = ToolDispatcher(load_production(), store)
KEYS = ("accuracy", "auc", "tp", "tn", "fp", "fn", "correct")

def one(out):
    sid = new_session_id()
    info = store.save_upload(sid, "big.csv", data)
    ev = dispatcher.dispatch(sid, "evaluate_labeled", {{"file_id": info.file_id}})
    batch = dispatcher.dispatch(sid, "predict_batch", {{"file_id": info.file_id}})
    assert ev.ok and batch.ok, (ev.result, batch.result)
    out.append({{k: ev.result[k] for k in KEYS}} | {{"batch": batch.result["counts"]}})

def step(label, n):
    print("BEGIN", flush=True); sys.stdin.readline()
    out = []
    threads = [threading.Thread(target=one, args=(out,)) for _ in range(n)]
    for t in threads: t.start()
    for t in threads: t.join()
    print("END", label, json.dumps(out), flush=True); sys.stdin.readline()

print("READY", flush=True); sys.stdin.readline()
for i in range({sessions}):
    step(f"session-{{i + 1}}", 1)
for r in range({rounds}):
    step(f"2-concurrent-{{r + 1}}", 2)
"""


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--phase", choices=["http", "dispatch", "both"], default="both")
    p.add_argument("--url", default="http://localhost:8099")
    p.add_argument("--token", default="localtesttoken123")
    p.add_argument("--container", default="gw-live", help="running container (http phase)")
    p.add_argument("--image", default="goodware:production", help="image (dispatch phase)")
    p.add_argument("--soak-container", default="gw-soak")
    p.add_argument("--platform", default="linux/amd64")
    p.add_argument("--sessions", type=int, default=8)
    p.add_argument("--concurrent-rounds", type=int, default=2)
    p.add_argument("--target-mb", type=float, default=19.5)
    p.add_argument("--max-rows", type=int, default=9999)
    p.add_argument("--limit-mib", type=float, default=400, help="pass/fail peak threshold")
    p.add_argument("--keep", action="store_true", help="keep the dispatch container")
    p.add_argument("--out", type=Path, help="write a JSON report to this path")
    args = p.parse_args()

    data = build_csv(ROOT / "samples" / "labeled_eval.csv", args.target_mb * 1e6, args.max_rows)
    rows = data.count(b"\n") - 1
    print(f"test file: {rows} rows, {len(data) / 1e6:.1f} MB")
    report: dict = {
        "date": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "image": image_info(args.image),
        "memory_limit_mib": 512,
        "swap": False,
        "file": {"bytes": len(data), "mb": round(len(data) / 1e6, 1), "rows": rows},
        "sessions": args.sessions,
        "concurrent_rounds": args.concurrent_rounds,
        "containers": [],
        "steps": [],
    }
    if args.phase in ("http", "both"):
        report["steps"] += run_http(args, data)
        report["containers"].append(state(args.container))
    if args.phase in ("dispatch", "both"):
        report["steps"] += run_dispatch(args, data, report)
    worst = max((s["peak_mib"] for s in report["steps"]), default=0.0)
    verdict = "PASS" if worst <= args.limit_mib else "FAIL"
    flags = [s["metrics_identical"] for s in report["steps"] if "metrics_identical" in s]
    report |= {
        "oom_killed": any(c["oom_killed"] for c in report["containers"]),
        "metrics_identical": all(flags) if flags else None,
        "peak_mib": worst,
        "threshold_mib": args.limit_mib,
        "verdict": verdict,
    }
    print(f"{verdict}: highest peak {worst:.0f} MiB (threshold {args.limit_mib:.0f} MiB)")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {args.out}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
