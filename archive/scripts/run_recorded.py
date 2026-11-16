"""Run one command with an immutable result directory and reproducibility records.

Example: python scripts/run_recorded.py --name preflight -- python scripts/preflight.py
         --output {run_dir}/preflight.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time
import traceback
import zipfile
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
TZ = ZoneInfo("Asia/Shanghai")


def now():
    return datetime.now(TZ).isoformat()


def write_json(path, obj):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def file_record(path):
    path = path.resolve()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def probe(command):
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=60)
    return {"command": command, "exit_code": result.returncode,
            "stdout": result.stdout, "stderr": result.stderr}


def environment(python):
    code = """import sys, platform, json, importlib.metadata as m
names=sorted({p.metadata['Name'] for p in m.distributions() if p.metadata.get('Name')})
d={'python':sys.version,'executable':sys.executable,'platform':platform.platform(),
   'packages':{name:m.version(name) for name in names}}
try:
 import torch
 d.update(torch=torch.__version__,cuda_build=torch.version.cuda,cuda_available=torch.cuda.is_available())
 d['gpus']=[{'name':torch.cuda.get_device_name(i),'memory_bytes':torch.cuda.get_device_properties(i).total_memory} for i in range(torch.cuda.device_count())]
except Exception as e: d['torch_error']=repr(e)
print(json.dumps(d))"""
    result = probe([python, "-c", code])
    if result["exit_code"] == 0:
        return json.loads(result["stdout"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--mask-seed", type=int)
    parser.add_argument("--split", default="none")
    parser.add_argument("--evaluation-object", default="engineering_check")
    parser.add_argument("--data", type=Path, action="append", default=[])
    parser.add_argument("--checkpoint", type=Path, action="append", default=[])
    parser.add_argument("--python", default=sys.executable, help="Interpreter to inspect")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a command after -- is required")
    name = re.sub(r"[^a-zA-Z0-9_-]", "_", args.name)
    run_id = datetime.now(TZ).strftime("%Y%m%d_%H%M%S_%f") + "_" + name
    output = ROOT / "result" / run_id
    output.mkdir(parents=True, exist_ok=False)
    command = [v.replace("{run_dir}", str(output)) for v in command]
    record = {"experiment_id": run_id, "status": "initializing", "started_at": now(),
              "timezone": "Asia/Shanghai", "cwd": str(ROOT), "command": command,
              "shell_command": shlex.join(command), "seed": args.seed,
              "mask_seed": args.mask_seed, "split": args.split,
              "evaluation_object": args.evaluation_object, "pid": os.getpid()}
    write_json(output / "run.json", record)
    print(f"RUN_DIR={output}", flush=True)
    started = time.perf_counter()
    child = None
    code = 1
    previous_handlers = {}

    def interrupted(signum, frame):
        if child is not None and child.poll() is None:
            child.send_signal(signum)
        raise KeyboardInterrupt(f"signal {signum}")

    for signum in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[signum] = signal.signal(signum, interrupted)
    with (output / "console.log").open("w", encoding="utf-8") as log:
        try:
            record["data"] = [file_record(p) for p in args.data]
            record["checkpoints"] = [file_record(p) for p in args.checkpoint]
            paths = []
            paths += [p for p in (ROOT/'README.md',ROOT/'requirements-autodl.txt',
                                  ROOT/'requirements-experiment.txt',ROOT/'run_preflight.sh') if p.is_file()]
            for folder in ("scripts", "legacy_training", "legacy_inference", "research"):
                base = ROOT / folder
                if base.exists():
                    paths += [p for p in base.rglob("*") if p.is_file()
                              and p.suffix in {".py", ".json", ".txt", ".md", ".sh"}
                              and not {"__pycache__", "weights", "hf"}.intersection(p.parts)]
            record["source_files"] = [file_record(p) for p in sorted(paths)]
            record["code_sha256"] = hashlib.sha256(json.dumps(record["source_files"], sort_keys=True).encode()).hexdigest()
            with zipfile.ZipFile(output / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
                for path in sorted(paths):
                    archive.write(path, path.relative_to(ROOT))
            record["environment_before"] = environment(args.python)
            record["nvidia_smi"] = probe(["nvidia-smi"])
            record["status"] = "running"
            write_json(output / "run.json", record)
            log.write(f"$ {shlex.join(command)}\n")
            log.flush()
            print(f"$ {shlex.join(command)}",flush=True)
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
                       OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "8"),
                       MKL_NUM_THREADS=os.environ.get("MKL_NUM_THREADS", "8"))
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1)
            record["child_pid"] = child.pid
            write_json(output / "run.json", record)
            for line in child.stdout:
                log.write(line)
                log.flush()
                sys.stdout.write(line)
                sys.stdout.flush()
            code = child.wait()
            record["status"] = "succeeded" if code == 0 else "failed"
        except KeyboardInterrupt:
            record["status"] = "interrupted"
            code = 130
            if child is not None and child.poll() is None:
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            log.write(traceback.format_exc())
        except Exception:
            record["status"] = "failed"
            log.write(traceback.format_exc())
            traceback.print_exc()
        finally:
            record.update(exit_code=code, ended_at=now(), elapsed_seconds=time.perf_counter() - started)
            try:
                record["environment_after"] = environment(args.python)
            except Exception as error:
                record["environment_after_error"] = repr(error)
            write_json(output / "run.json", record)
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)
    row = {k: record.get(k) for k in ("experiment_id", "status", "seed", "mask_seed", "split",
                                    "evaluation_object", "elapsed_seconds", "exit_code", "code_sha256")}
    metrics_path = output / "metrics.json"
    if metrics_path.exists():
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        row.update(payload.get("metrics", {}))
        row["n"] = payload.get("n")
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    text = f"# {run_id}\n\n" + "\n".join(f"- {k}: {v}" for k, v in row.items())
    text += f"\n\n开始：{record['started_at']}\n\n结束：{record['ended_at']}\n\n```bash\n{record['shell_command']}\n```\n"
    (output / "summary.md").write_text(text, encoding="utf-8")
    print(f"RUN_STATUS={record['status']} EXIT_CODE={code} RUN_DIR={output}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
