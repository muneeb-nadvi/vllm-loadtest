"""Load test an OpenAI-compatible completions endpoint (vLLM, TGI, etc).

Measures time to first token (TTFT), inter-token latency (ITL) and total
output tokens/s at a few concurrency levels, with a mix of short and long
prompts. I wrote it to see how much a long-prompt burst hurts short
requests sharing the same server.

    python loadtest.py --url http://localhost:8000 --model Qwen/Qwen2.5-1.5B-Instruct \
        --concurrency 1 4 16 --requests 64 --long-frac 0.25
"""
import argparse
import asyncio
import csv
import json
import random
import time

import httpx
import numpy as np

FILLER = (
    "The caller asked about the status of their loan application and wanted to know "
    "whether the documents they uploaded last week were received. "
)


def make_prompt(long, rng):
    reps = rng.randint(120, 180) if long else rng.randint(2, 6)
    return FILLER * reps + "\nSummarise the call in one sentence."


async def one(client, args, prompt, kind):
    body = {
        "model": args.model,
        "prompt": prompt,
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "stream": True,
        "ignore_eos": True,  # vLLM extension, keeps output length fixed
    }
    t0 = time.perf_counter()
    stamps = []
    async with client.stream("POST", f"{args.url}/v1/completions", json=body) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data.strip() == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk["choices"][0].get("text"):
                stamps.append(time.perf_counter())
    if not stamps:
        return None
    gaps = np.diff(stamps) if len(stamps) > 1 else np.array([0.0])
    return {
        "kind": kind,
        "ttft_ms": (stamps[0] - t0) * 1000,
        "itl_ms": float(np.mean(gaps) * 1000),
        "tokens": len(stamps),
        "total_s": stamps[-1] - t0,
    }


async def run_level(args, conc, rng):
    sem = asyncio.Semaphore(conc)
    jobs = []
    for _ in range(args.requests):
        long = rng.random() < args.long_frac
        jobs.append(("long" if long else "short", make_prompt(long, rng)))

    async with httpx.AsyncClient(timeout=args.timeout) as client:
        async def guarded(kind, prompt):
            async with sem:
                try:
                    return await one(client, args, prompt, kind)
                except httpx.HTTPError as e:
                    print("  request failed:", e)
                    return None

        t0 = time.perf_counter()
        res = await asyncio.gather(*(guarded(k, p) for k, p in jobs))
        wall = time.perf_counter() - t0
    res = [r for r in res if r]
    for r in res:
        r["concurrency"] = conc
    return res, wall


def pct(vals, q):
    return float(np.percentile(vals, q)) if vals else float("nan")


def report(conc, res, wall):
    toks = sum(r["tokens"] for r in res)
    print(f"\nconcurrency {conc}: {len(res)} ok, {toks / wall:.0f} output tok/s")
    for kind in ("short", "long"):
        sub = [r for r in res if r["kind"] == kind]
        if not sub:
            continue
        ttft = [r["ttft_ms"] for r in sub]
        itl = [r["itl_ms"] for r in sub]
        print(
            f"  {kind:5} n={len(sub):3}  ttft p50 {pct(ttft, 50):7.0f}  p99 {pct(ttft, 99):7.0f}"
            f"   itl p50 {pct(itl, 50):5.1f}  p99 {pct(itl, 99):5.1f} ms"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--requests", type=int, default=64)
    ap.add_argument("--long-frac", type=float, default=0.25)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--csv", help="write every request to this file")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    rows = []
    for conc in args.concurrency:
        rng = random.Random(args.seed)
        res, wall = asyncio.run(run_level(args, conc, rng))
        report(conc, res, wall)
        rows += res

    if args.csv and rows:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
