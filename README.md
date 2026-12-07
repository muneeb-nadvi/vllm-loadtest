# vllm-loadtest

One-file load tester for an OpenAI-compatible `/v1/completions` endpoint. I mostly point it at a local vLLM.

It sends a batch of streaming requests at a few concurrency levels and reports, separately for short and long prompts:

- TTFT (time to first token), p50 and p99
- ITL (average gap between tokens per request), p50 and p99
- overall output tokens per second

The short/long split is the reason this exists. When long prompts land in the same batch as short ones, prefill for the long ones stalls everyone, and you see it as a jump in short-request TTFT p99 long before the averages move.

## Usage

Start vLLM somewhere, for example:

```
vllm serve Qwen/Qwen2.5-1.5B-Instruct --enable-prefix-caching
```

Then:

```
pip install -r requirements.txt
python loadtest.py --model Qwen/Qwen2.5-1.5B-Instruct --concurrency 1 4 16 32 --long-frac 0.3 --csv run1.csv
```

Run it once with `--long-frac 0` and once with something like 0.3 and compare the short-prompt p99 lines.

Notes:
- `ignore_eos` is a vLLM option so every request generates exactly `--max-tokens`. Other servers may reject it, remove it from the body if so.
- Token counts are counted from streamed chunks, which is one token per chunk on vLLM but not guaranteed elsewhere.
- Prompts repeat the same filler text, so with prefix caching on the long prompts get cheaper after the first one. That is realistic for agent traffic (shared system prompts) but keep it in mind.
