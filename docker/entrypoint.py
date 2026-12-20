from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import yaml

APP_DIR = Path("/app")
DATA_MOUNT = Path("/data")
OUT_DIR = Path("/out")
WORK_DIR = Path("/tmp/ev_workdir")
BAKED_SLUG = "west-cairo-10km"
SEED = 42

_shutdown_requested = threading.Event()
_active_process: subprocess.Popen[bytes] | None = None
_http_server: ThreadingHTTPServer | None = None


def _visible_dataset_files(directory: Path) -> bool:
    try:
        return any(
            not child.name.startswith(".")
            and child.name != "lost+found"
            and child.is_file()
            and (child.suffix == ".npy" or child.name == "manifest.json")
            for child in directory.iterdir()
        )
    except OSError:
        return False


def resolve_data_source() -> tuple[Path, str, str]:
    if DATA_MOUNT.is_dir():
        try:
            entries = sorted(
                (
                    child
                    for child in DATA_MOUNT.iterdir()
                    if not child.name.startswith(".") and child.name != "lost+found"
                ),
                key=lambda child: child.name,
            )
        except OSError:
            entries = []

        dataset_dirs = [
            child
            for child in entries
            if child.is_dir() and _visible_dataset_files(child)
        ]
        if dataset_dirs:
            if len(dataset_dirs) > 1:
                print(
                    f"Multiple mounted datasets found; selecting {dataset_dirs[0].name}",
                    flush=True,
                )
            selected = dataset_dirs[0]
            return selected, selected.name, "mounted:/data"

        if _visible_dataset_files(DATA_MOUNT):
            return DATA_MOUNT, "mounted-data", "mounted:/data"

    baked_data = APP_DIR / "data" / "processed" / BAKED_SLUG
    print(
        f"No dataset found in {DATA_MOUNT}; falling back to baked data at {baked_data}",
        flush=True,
    )
    return baked_data, BAKED_SLUG, "baked:/app/data"


def _request_shutdown(signum: int, _frame: object) -> None:
    print(f"Received signal {signum}; shutting down cleanly", flush=True)
    _shutdown_requested.set()
    if _active_process is not None and _active_process.poll() is None:
        _active_process.terminate()
    if _http_server is not None:
        threading.Thread(target=_http_server.shutdown, daemon=True).start()


def _prepare_workdir(dataset_dir: Path, slug: str, source: str) -> Path:
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True)

    (WORK_DIR / "weights").symlink_to(APP_DIR / "weights", target_is_directory=True)
    processed = WORK_DIR / "data" / "processed"
    processed.mkdir(parents=True)
    (processed / slug).symlink_to(dataset_dir, target_is_directory=True)
    (WORK_DIR / "data" / "raw").mkdir(parents=True)

    config_path = APP_DIR / "configs" / "env_config.yaml"
    mounted_config = dataset_dir / "env_config.yaml"
    if source == "mounted:/data" or slug != BAKED_SLUG:
        selected_config = mounted_config if mounted_config.is_file() else config_path
        with selected_config.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        config["study_area"]["slug"] = slug
        config.setdefault("paths", {})["processed_dir"] = "data/processed"
        config["paths"]["raw_dir"] = "data/raw"
        config_path = WORK_DIR / "runtime_config.yaml"
        config_path.write_text(
            yaml.safe_dump(config, sort_keys=False),
            encoding="utf-8",
        )

    return config_path


def _run(command: list[str], cwd: Path) -> None:
    global _active_process

    print(f"Running: {' '.join(command)}", flush=True)
    _active_process = subprocess.Popen(command, cwd=cwd)
    try:
        return_code = _active_process.wait()
    finally:
        _active_process = None

    if _shutdown_requested.is_set():
        raise SystemExit(0)
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)


def _generate_outputs(config_path: Path, slug: str, source: str) -> tuple[str, float]:
    started = time.monotonic()
    best_checkpoint = APP_DIR / "weights" / "dfcn_dqn_best.pt"
    final_checkpoint = APP_DIR / "weights" / "dfcn_dqn_final.pt"
    checkpoint = best_checkpoint if best_checkpoint.is_file() else final_checkpoint
    if not checkpoint.is_file():
        raise FileNotFoundError("No DFCN-DQN checkpoint is available in /app/weights")
    print(f"Evaluation checkpoint: {checkpoint}", flush=True)

    # Run baselines first: ev-preview writes a baseline-only summary CSV.
    _run(
        [
            sys.executable,
            "-c",
            "from core.cli import preview_main; raise SystemExit(preview_main())",
            "--config",
            str(config_path),
            "--policy",
            "all",
            "--seed",
            str(SEED),
        ],
        WORK_DIR,
    )
    _run(
        [
            sys.executable,
            str(APP_DIR / "evaluate.py"),
            "--config",
            str(config_path),
            "--seed",
            str(SEED),
            "--device",
            "cpu",
        ],
        WORK_DIR,
    )
    if _shutdown_requested.is_set():
        raise SystemExit(0)

    output_dir = WORK_DIR / "outputs" / slug
    output_dir.mkdir(parents=True, exist_ok=True)
    if source == "baked:/app/data":
        artifacts = APP_DIR / "training_artifacts"
        training_out = output_dir / "training"
        training_out.mkdir(exist_ok=True)
        for name in ("dfcn_dqn_curve.png", "dfcn_dqn_seed42.csv"):
            shutil.copy2(artifacts / name, training_out / name)

    preliminary_run_info = {
        "slug": slug,
        "source": source,
        "seed": SEED,
        "checkpoint_used": checkpoint.name,
        "runtime_seconds": round(time.monotonic() - started, 3),
        "serve_root": "/out",
        "explorer_path": "/presentation_explorer.html",
    }
    (output_dir / "run_info.json").write_text(
        json.dumps(preliminary_run_info, indent=2) + "\n",
        encoding="utf-8",
    )

    os.chdir(WORK_DIR)
    from env.rollout_explorer import export_presentation_explorer

    export_presentation_explorer(
        config_path=config_path,
        output_path=output_dir / "presentation_explorer.html",
        device="cpu",
        artifacts_dir=output_dir,
        run_info=preliminary_run_info,
    )

    expected_files = (
        "results_per_layout.csv",
        "results_summary.csv",
        "stats_comparison.csv",
        "presentation_explorer.html",
        *(f"{policy}/preview.{extension}" for policy in (
            "dfcn_dqn",
            "efficiency_greedy",
            "random",
            "reward_greedy",
        ) for extension in ("gpkg", "html", "png")),
    )
    missing = [name for name in expected_files if not (output_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Evaluation outputs missing: {', '.join(missing)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for entry in output_dir.iterdir():
        destination = OUT_DIR / entry.name
        if entry.is_dir():
            shutil.copytree(entry, destination, dirs_exist_ok=True)
        else:
            shutil.copy2(entry, destination)

    runtime_seconds = time.monotonic() - started
    run_info = {
        **preliminary_run_info,
        "runtime_seconds": round(runtime_seconds, 3),
    }
    (OUT_DIR / "run_info.json").write_text(
        json.dumps(run_info, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Outputs ready at {OUT_DIR} in {runtime_seconds:.2f}s "
        f"(slug={slug}, source={source})",
        flush=True,
    )
    return checkpoint.name, runtime_seconds


class OutputHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, directory=str(OUT_DIR), **kwargs)

    def _rewrite_path(self) -> None:
        parsed = urlsplit(self.path)
        if parsed.path in ("", "/", "/index.html"):
            self.path = urlunsplit(
                ("", "", "/presentation_explorer.html", parsed.query, "")
            )

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        if parsed.path == "/healthz":
            body = b"ok\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self._rewrite_path()
        super().do_GET()

    def do_HEAD(self) -> None:
        self._rewrite_path()
        super().do_HEAD()


def main() -> int:
    signal.signal(signal.SIGTERM, _request_shutdown)
    dataset_dir, slug, source = resolve_data_source()
    config_path = _prepare_workdir(dataset_dir, slug, source)
    _generate_outputs(config_path, slug, source)
    if _shutdown_requested.is_set():
        return 0

    global _http_server
    _http_server = ThreadingHTTPServer(("0.0.0.0", 8000), OutputHandler)
    print("Serving /out on http://0.0.0.0:8000", flush=True)
    try:
        _http_server.serve_forever()
    finally:
        _http_server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
