#!/usr/bin/env python3
"""Interleaved A/B of two rllm builds on the same machine.

Usage: python3 scripts/ab_bench.py [--rounds N] [--threads T] [--device cpu|metal] BASE_BIN NEW_BIN <model.gguf> ...

For each model, alternates `BASE_BIN bench` and `NEW_BIN bench` (pp128 and tg64) for
N rounds and prints the median tokens/s of each build and the change. Alternating
cancels slow drift in machine load (shared CI runners, background apps), which a run
of one build followed by a run of the other does not.
"""
import re, statistics, subprocess, sys

args = sys.argv[1:]
rounds, threads, device = 3, None, "cpu"
for flag in ("--rounds", "--threads", "--device"):
    if flag in args:
        i = args.index(flag)
        val = args[i + 1]
        del args[i:i + 2]
        if flag == "--rounds":
            rounds = int(val)
        elif flag == "--threads":
            threads = val
        else:
            device = val
base, new, models = args[0], args[1], args[2:]


def run(binary, model):
    cmd = [binary, "--device", device] + (["--threads", threads] if threads else [])
    cmd += ["bench", "--model", model, "--prompt-tokens", "128", "--generate-tokens", "64", "--repetitions", "2"]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    return {t: float(v) for t, v in re.findall(r"\| (pp\d+|tg\d+) \| ([0-9.]+) \|", out)}


print("| model | test | base t/s | new t/s | change |")
print("| --- | --- | ---: | ---: | ---: |")
for model in models:
    res = {"base": {}, "new": {}}
    for _ in range(rounds):
        for name, binary in (("base", base), ("new", new)):
            for test, v in run(binary, model).items():
                res[name].setdefault(test, []).append(v)
    name = model.rsplit("/", 1)[-1].replace(".gguf", "")
    for test in sorted(res["base"]):
        b, n = statistics.median(res["base"][test]), statistics.median(res["new"].get(test, [0]))
        print(f"| {name} | {test} | {b:,.1f} | {n:,.1f} | {(n / b - 1) * 100:+.1f}% |")
    sys.stdout.flush()
