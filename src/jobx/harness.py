"""Async extraction harness for any OpenAI-compatible server (vLLM, llama.cpp, OpenAI).

What it does for every posting:
1. builds the same chat prompt used in training (prompts.build_messages);
2. asks for JSON constrained by the schema (structured outputs / constrained decoding);
3. parses and validates the answer with pydantic;
4. on a validation error, sends the error back once and asks for a fix (repair);
5. retries network errors with exponential backoff and jitter;
6. appends each result to a JSONL file at once, so a crash loses nothing and a rerun
   skips finished ids (checkpointing).

Example:
    python -m jobx.harness --input data/gold_candidates.jsonl \\
        --output runs/preds/qwen7b-awq.jsonl --model Qwen/Qwen2.5-7B-Instruct-AWQ \\
        --base-url http://localhost:8000/v1 --concurrency 32
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

from openai import AsyncOpenAI
from pydantic import ValidationError

from jobx.data import read_jsonl
from jobx.prompts import PROMPT_VERSION, build_messages
from jobx.schema import Vacancy, response_format


@dataclass
class RunConfig:
    model: str
    base_url: str | None = "http://localhost:8000/v1"
    api_key: str = "EMPTY"
    concurrency: int = 16
    max_tokens: int = 512
    temperature: float = 0.0
    structured: bool = True
    few_shot: bool = True
    repair: bool = True
    retries: int = 4
    timeout_s: float = 120.0


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_output(content: str | None) -> tuple[dict | None, str | None]:
    """Parse and validate model output. Returns (clean dict, None) or (None, error)."""
    if not content or not content.strip():
        return None, "empty response"
    text = _FENCE.sub("", content.strip())
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None, "no JSON object in response"
    try:
        raw = json.loads(text[start : end + 1])
    except json.JSONDecodeError as e:
        return None, f"invalid JSON: {e.msg}"
    try:
        return Vacancy.model_validate(raw).model_dump(mode="json"), None
    except ValidationError as e:
        errors = "; ".join(
            f"{'.'.join(map(str, err['loc'])) or 'root'}: {err['msg']}" for err in e.errors()
        )
        return None, f"schema: {errors}"


class Extractor:
    def __init__(self, cfg: RunConfig, client: AsyncOpenAI | None = None) -> None:
        self.cfg = cfg
        self.client = client or AsyncOpenAI(
            base_url=cfg.base_url, api_key=cfg.api_key, timeout=cfg.timeout_s, max_retries=0
        )
        self.sem = asyncio.Semaphore(cfg.concurrency)

    async def _chat(self, messages: list[dict]):
        kwargs: dict = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
        }
        if self.cfg.structured:
            kwargs["response_format"] = response_format()
        for attempt in range(self.cfg.retries):
            try:
                return await self.client.chat.completions.create(**kwargs)
            except Exception:
                if attempt == self.cfg.retries - 1:
                    raise
                await asyncio.sleep(2**attempt + random.random())
        raise RuntimeError("unreachable")

    async def extract(self, item: dict) -> dict:
        async with self.sem:
            t0 = time.perf_counter()
            messages = build_messages(item["text"], few_shot=self.cfg.few_shot)
            usage = {"prompt_tokens": 0, "completion_tokens": 0}
            calls = 0
            output, error = None, None
            try:
                resp = await self._chat(messages)
                calls += 1
                _add_usage(usage, resp)
                content = resp.choices[0].message.content
                output, error = parse_output(content)
                if output is None and self.cfg.repair:
                    repair_msgs = messages + [
                        {"role": "assistant", "content": content or ""},
                        {
                            "role": "user",
                            "content": f"The JSON is invalid ({error}). "
                            "Return the corrected JSON only.",
                        },
                    ]
                    resp = await self._chat(repair_msgs)
                    calls += 1
                    _add_usage(usage, resp)
                    output, error = parse_output(resp.choices[0].message.content)
            except Exception as e:  # network or server failure after all retries
                error = f"request failed: {type(e).__name__}: {e}"
            return {
                "id": item["id"],
                "model": self.cfg.model,
                "prompt_version": PROMPT_VERSION,
                "output": output,
                "error": error,
                "calls": calls,
                "latency_s": round(time.perf_counter() - t0, 3),
                **usage,
            }


def _add_usage(usage: dict, resp) -> None:  # noqa: ANN001
    u = getattr(resp, "usage", None)
    if u is not None:
        usage["prompt_tokens"] += u.prompt_tokens or 0
        usage["completion_tokens"] += u.completion_tokens or 0


async def run(
    items: list[dict], out_path: str | Path, cfg: RunConfig, client: AsyncOpenAI | None = None
) -> dict:
    """Process items not yet in out_path, append results, return a summary."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in read_jsonl(out_path)}
    todo = [it for it in items if it["id"] not in done]
    extractor = Extractor(cfg, client)

    t0 = time.perf_counter()
    n_ok = n_done = tokens_out = 0
    with out_path.open("a", encoding="utf-8") as f:
        for fut in asyncio.as_completed([extractor.extract(it) for it in todo]):
            rec = await fut
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n_done += 1
            n_ok += rec["output"] is not None
            tokens_out += rec["completion_tokens"]
            if n_done % 50 == 0 or n_done == len(todo):
                el = time.perf_counter() - t0
                print(f"{n_done}/{len(todo)}  valid {n_ok}  {n_done / el:.2f} it/s", flush=True)
    elapsed = time.perf_counter() - t0
    return {
        "processed": n_done,
        "skipped_existing": len(done),
        "valid": n_ok,
        "valid_rate": round(n_ok / n_done, 4) if n_done else None,
        "elapsed_s": round(elapsed, 1),
        "items_per_s": round(n_done / elapsed, 3) if elapsed else None,
        "completion_tokens_per_s": round(tokens_out / elapsed, 1) if elapsed else None,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Run extraction over a JSONL of postings.")
    p.add_argument("--input", required=True, help="JSONL with fields id, text")
    p.add_argument("--output", required=True, help="JSONL to append results to")
    p.add_argument("--model", required=True)
    p.add_argument(
        "--base-url",
        default="http://localhost:8000/v1",
        help="Server URL; pass '' to use the OpenAI API",
    )
    p.add_argument("--api-key", default="EMPTY")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--limit", type=int, default=None, help="Only the first N items")
    p.add_argument(
        "--no-structured",
        action="store_true",
        help="Do not send response_format (to measure its effect)",
    )
    p.add_argument("--no-few-shot", action="store_true")
    p.add_argument("--no-repair", action="store_true")
    args = p.parse_args()

    cfg = RunConfig(
        model=args.model,
        base_url=args.base_url or None,
        api_key=args.api_key,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
        structured=not args.no_structured,
        few_shot=not args.no_few_shot,
        repair=not args.no_repair,
    )
    items = read_jsonl(args.input)[: args.limit]
    summary = asyncio.run(run(items, args.output, cfg))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
