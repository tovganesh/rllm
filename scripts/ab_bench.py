#!/usr/bin/env python3
"""Interleaved A/B of two rllm builds on the same machine.

Usage: python3 scripts/ab_bench.py [--rounds N] [--threads T] [--device cpu|metal] [--base-env K=V] [--new-env K=V]
                                   BASE_BIN NEW_BIN <model.gguf> ...

For each model, alternates `BASE_BIN bench` and `NEW_BIN bench` (pp128 and tg64) for
N rounds and prints the median tokens/s of each build and the change. With
`--base-env K=V` / `--new-env K=V` the base / new runs get that environment variable
(e.g. the same binary with `RLLM_NO_VNNI=1` against itself). Alternating
cancels slow drift in machine load (shared CI runners, background apps), which a run
of one build followed by a run of the other does not.
"""
import os, re, statistics, subprocess, sys

args = sys.argv[1:]
rounds, threads, device, base_env, new_env = 3, None, "cpu", {}, {}
for flag in ("--rounds", "--threads", "--device", "--base-env", "--new-env"):
    if flag in args:
        i = args.index(flag)
        val = args[i + 1]
        del args[i:i + 2]
        if flag == "--rounds":
            rounds = int(val)
        elif flag == "--threads":
            threads = val
        elif flag in ("--base-env", "--new-env"):
            key, _, value = val.partition("=")
            (base_env if flag == "--base-env" else new_env)[key] = value
        else:
            device = val
base, new, models = args[0], args[1], args[2:]


def run(binary, model, env=None):
    cmd = [binary, "--device", device] + (["--threads", threads] if threads else [])
    cmd += ["bench", "--model", model, "--prompt-tokens", "128", "--generate-tokens", "64", "--repetitions", "2"]
    out = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, **(env or {})}).stdout
    return {t: float(v) for t, v in re.findall(r"\| (pp\d+|tg\d+) \| ([0-9.]+) \|", out)}


print("| model | test | base t/s | new t/s | change |")
print("| --- | --- | ---: | ---: | ---: |")
for model in models:
    res = {"base": {}, "new": {}}
    for _ in range(rounds):
        for name, binary, env in (("base", base, base_env), ("new", new, new_env)):
            for test, v in run(binary, model, env).items():
                res[name].setdefault(test, []).append(v)
    name = model.rsplit("/", 1)[-1].replace(".gguf", "")
    for test in sorted(res["base"]):
        b, n = statistics.median(res["base"][test]), statistics.median(res["new"].get(test, [0]))
        print(f"| {name} | {test} | {b:,.1f} | {n:,.1f} | {(n / b - 1) * 100:+.1f}% |")
    sys.stdout.flush()
