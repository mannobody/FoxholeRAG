"""Measure source recall on the Foxhole RAG V2 evaluation cases."""

import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

import aiohttp

from foxhole_rag.search_v2 import V2Search
from foxhole_rag_pipe_v2 import V2Valves, v2_evidence, v2_history


DEFAULT_CASES = Path(__file__).with_name("cases.jsonl")


def matches(payload, expected):
    if "url" in expected and payload.get("url") != expected["url"]:
        return False
    if "path" in expected:
        if Path(str(payload.get("source") or "")).name != Path(expected["path"]).name:
            return False
    if "article_title" in expected and payload.get("article_title") != expected["article_title"]:
        return False
    if "message_ids" in expected:
        return str(payload.get("message_id")) in set(map(str, expected["message_ids"]))
    if "lines" in expected:
        lines = payload.get("lines") or []
        if not lines:
            return False
        return min(lines) <= max(expected["lines"]) and min(expected["lines"]) <= max(lines)
    return True


async def evaluate(args):
    valves = V2Valves(
        QDRANT_URL=args.qdrant, OLLAMA_URL=args.ollama, TOP_K=args.top_k,
        MIN_COSINE=args.min_cosine, DISCORD_ENABLED=bool(args.discord_channels),
        DISCORD_CHANNEL_IDS=args.discord_channels, DISCORD_GUILD_ID=args.discord_guild,
    )
    if args.discord_channels and not valves.discord_archive_enabled():
        raise SystemExit("Для архива укажи числовые ID сервера и хотя бы одного канала.")
    cases = [json.loads(line) for line in args.cases.read_text(encoding="utf-8").splitlines() if line.strip()]
    correct = total = degraded = skipped = 0
    async with aiohttp.ClientSession() as session:
        for case in cases:
            expected = case["expected_sources"]
            if expected and all("message_ids" in target for target in expected) and not valves.discord_archive_enabled():
                skipped += 1
                continue
            start = perf_counter()
            result = await V2Search(session, valves).retrieve(case["question"], v2_history(case["history"]))
            evidence = v2_evidence(result.sources)
            ranks = [
                i for i, source in enumerate(evidence, 1)
                if any(matches(source, target) for target in expected)
            ]
            if expected:
                total += 1
                correct += bool(ranks)
            degraded += bool(result.unavailable)
            print(json.dumps({
                "case": case["id"], "source_count": len(evidence), "expected_ranks": ranks,
                "answerable": case["answerable"], "expected_source": bool(expected),
                "unavailable": result.unavailable, "search_ms": round((perf_counter() - start) * 1000),
            }, ensure_ascii=False))
    print(f"Источник в контексте: {correct}/{total}. Вопросов со сбоями поиска: {degraded}/{len(cases) - skipped}.")
    if skipped:
        print(f"Пропущено вопросов по отключённому архиву Discord: {skipped}.")
    return int(not cases or degraded > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--qdrant", default="http://127.0.0.1:6333")
    parser.add_argument("--ollama", default="http://127.0.0.1:11436")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--min-cosine", type=float, default=0.42)
    parser.add_argument("--discord-guild", default="")
    parser.add_argument("--discord-channels", default="")
    args = parser.parse_args()
    if bool(args.discord_guild) != bool(args.discord_channels):
        parser.error("Укажи --discord-guild и --discord-channels вместе.")
    raise SystemExit(asyncio.run(evaluate(args)))


if __name__ == "__main__":
    main()
