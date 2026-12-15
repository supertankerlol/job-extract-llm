import asyncio
import json
from types import SimpleNamespace

from jobx.data import read_jsonl
from jobx.harness import RunConfig, parse_output, run


def _resp(content: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50),
    )


class FakeClient:
    """Mimics AsyncOpenAI: returns scripted answers in order, records requests."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.requests.append(kwargs)
        await asyncio.sleep(0)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return _resp(answer)


def test_parse_output_accepts_fenced_json(good):
    out, err = parse_output("```json\n" + json.dumps(good) + "\n```")
    assert err is None and out["title"] == "Python Developer"


def test_parse_output_reports_errors(good):
    assert parse_output("")[1] == "empty response"
    assert parse_output("no json here")[1] == "no JSON object in response"
    assert parse_output("{bad json}")[1].startswith("invalid JSON")
    good["seniority"] = "guru"
    out, err = parse_output(json.dumps(good))
    assert out is None and err.startswith("schema: seniority")


async def test_repair_call_fixes_invalid_answer(tmp_path, good):
    bad = dict(good, seniority="guru")
    client = FakeClient([json.dumps(bad), json.dumps(good)])
    cfg = RunConfig(model="m", concurrency=2)
    summary = await run([{"id": "a", "text": "posting"}], tmp_path / "o.jsonl", cfg, client)
    rec = read_jsonl(tmp_path / "o.jsonl")[0]
    assert summary["valid"] == 1 and rec["calls"] == 2
    assert rec["completion_tokens"] == 100
    repair_turn = client.requests[1]["messages"][-1]["content"]
    assert "seniority" in repair_turn
    assert client.requests[0]["response_format"]["type"] == "json_schema"


async def test_checkpoint_skips_done_items(tmp_path, good):
    out = tmp_path / "o.jsonl"
    items = [{"id": "a", "text": "x"}, {"id": "b", "text": "y"}]
    await run(items[:1], out, RunConfig(model="m"), FakeClient([json.dumps(good)]))
    client = FakeClient([json.dumps(good)])
    summary = await run(items, out, RunConfig(model="m"), client)
    assert summary == summary | {"processed": 1, "skipped_existing": 1}
    assert len(client.requests) == 1
    assert {r["id"] for r in read_jsonl(out)} == {"a", "b"}


async def test_network_failure_is_recorded_not_raised(tmp_path):
    client = FakeClient([RuntimeError("down")] * 2)
    cfg = RunConfig(model="m", retries=2)
    summary = await run([{"id": "a", "text": "x"}], tmp_path / "o.jsonl", cfg, client)
    rec = read_jsonl(tmp_path / "o.jsonl")[0]
    assert summary["valid"] == 0 and rec["error"].startswith("request failed")


async def test_unstructured_mode_omits_response_format(tmp_path, good):
    client = FakeClient([json.dumps(good)])
    cfg = RunConfig(model="m", structured=False, few_shot=False)
    await run([{"id": "a", "text": "x"}], tmp_path / "o.jsonl", cfg, client)
    req = client.requests[0]
    assert "response_format" not in req
    assert len(req["messages"]) == 2  # system + user, no few-shot pair
