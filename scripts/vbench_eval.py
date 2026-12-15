"""Run VBench (1.0) on generated video directories.

One `evaluate.py` process per (config, dimension); finished jobs are skipped so a restart costs
nothing. Requires a VBench checkout (default: third_party/VBench) and its evaluation weights.

  python scripts/vbench_eval.py --videos_root videos --configs dense,obs_s15,obs_s25 \
      --dims subject_consistency,dynamic_degree --out eval

Paths come from the environment so nothing is tied to one machine:
  VBENCH_REPO    VBench checkout (default third_party/VBench)
  VBENCH_PYTHON  interpreter that has VBench's deps (default: this interpreter)
  VBENCH_CACHE_DIR, HF_HOME, TORCH_HOME   as expected by VBench's init_submodules
"""
import argparse
import json
import math
import os
import pathlib
import subprocess
import sys
import time

DEFAULT_DIMS = ["subject_consistency", "background_consistency", "motion_smoothness",
                "dynamic_degree", "aesthetic_quality", "imaging_quality"]


def env_for_eval():
    e = {**os.environ}
    for k in ("VBENCH_CACHE_DIR", "HF_HOME", "TORCH_HOME"):
        if os.environ.get(k):
            e[k] = os.environ[k]
    e.setdefault("HF_HUB_OFFLINE", "1")
    e.setdefault("TRANSFORMERS_OFFLINE", "1")
    e.setdefault("TOKENIZERS_PARALLELISM", "false")
    e.setdefault("PYTHONUNBUFFERED", "1")
    return e


def check_result(out, dim):
    """VBench exits 0 on an empty video list and reports NaN, so verify what it actually matched."""
    res, info = list(out.glob("*_eval_results.json")), list(out.glob("*_full_info.json"))
    if not res or not info:
        return False, 0, None
    n = sum(len(e.get("video_list", [])) for e in json.load(open(info[0])))
    score = json.load(open(res[0]))[dim][0]
    ok = n > 0 and isinstance(score, (int, float)) and math.isfinite(score)
    return ok, n, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos_root", default="videos", help="<root>/<config>/*.mp4")
    ap.add_argument("--configs", required=True)
    ap.add_argument("--dims", default=",".join(DEFAULT_DIMS))
    ap.add_argument("--out", default="eval")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--port_base", type=int, default=29700)
    ap.add_argument("--max_tries", type=int, default=2)
    args = ap.parse_args()

    repo = pathlib.Path(os.environ.get("VBENCH_REPO", "third_party/VBench")).resolve()
    py = os.environ.get("VBENCH_PYTHON", sys.executable)
    full_info = repo / "vbench" / "VBench_full_info.json"
    if not full_info.exists():
        sys.exit(f"VBench not found at {repo} (set VBENCH_REPO); expected {full_info}")

    videos = pathlib.Path(args.videos_root).resolve()
    res = pathlib.Path(args.out).resolve()
    logs = res / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = env_for_eval()

    jobs = [(c, d) for c in args.configs.split(",") for d in args.dims.split(",")]
    todo = [j for j in jobs if not check_result(res / j[0] / j[1], j[1])[0]]
    tries = {j: 0 for j in todo}
    free = [int(g) for g in args.gpus.split(",")]
    running, port = {}, args.port_base
    print(f"{len(jobs)} jobs, {len(todo)} to run on GPUs {free}", flush=True)

    while todo or running:
        while todo and free:
            job = todo.pop(0)
            cfg, dim = job
            gpu = free.pop(0)
            out = res / cfg / dim
            out.mkdir(parents=True, exist_ok=True)
            cmd = [py, "evaluate.py", "--videos_path", str(videos / cfg), "--dimension", dim,
                   "--full_json_dir", str(full_info), "--output_path", str(out),
                   "--load_ckpt_from_local", "True"]
            jenv = {**env, "CUDA_VISIBLE_DEVICES": str(gpu), "MASTER_PORT": str(port)}
            port += 1
            tries[job] += 1
            log = open(logs / f"{cfg}__{dim}__try{tries[job]}.log", "w")
            running[job] = (subprocess.Popen(cmd, cwd=repo, env=jenv, stdout=log,
                                             stderr=subprocess.STDOUT), gpu, time.time())
            print(f"start {cfg}/{dim} on gpu{gpu}", flush=True)
        time.sleep(10)
        for job, (proc, gpu, t0) in list(running.items()):
            if proc.poll() is None:
                continue
            del running[job]
            free.append(gpu)
            ok, n, score = check_result(res / job[0] / job[1], job[1])
            ok = ok and proc.returncode == 0
            print(f"{'done' if ok else 'FAIL'} {job[0]}/{job[1]} rc={proc.returncode} "
                  f"videos={n} score={score} {(time.time() - t0) / 60:.1f} min", flush=True)
            if not ok and tries[job] < args.max_tries:
                todo.append(job)

    bad = [j for j in jobs if not check_result(res / j[0] / j[1], j[1])[0]]
    print("all done" if not bad else f"FAILED: {bad}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
