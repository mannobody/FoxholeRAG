"""Candidate retrieval and ranking over the existing Foxhole collections."""

import asyncio
import logging
import re
from dataclasses import dataclass, field
from urllib.parse import quote

import aiohttp

from foxhole_rag.wiki_scope import is_wiki_translation

V2_LOG = logging.getLogger("foxhole_rag.v2")
V2_WORD = re.compile(r"[^\W_]+")
V2_LOOKUP = re.compile(
    r"^(?:что такое|что значит|что означает|как расшифровывается|what is|what are) "
)
V2_FOLLOWUP = re.compile(
    r"\b(?:его|её|ее|их|ему|ней|них|этого|этой|этих|it|its|them|they|their|that)\b"
    r"|^(?:а\s|тогда\s|and\s|what about\s)"
)
V2_QUERY_INSTRUCTION = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
V2_VEHICLE_ALIASES = {"аутлав": "outlaw", "аутло": "outlaw"}
V2_WIKI_ITEM_ALIASES = {
    "B2 Varsi Anti-Tank Grenade": {"варси", "b2 varsi", "varsi"},
    "Anti-Tank Sticky Bomb": {"стик", "стики", "стика", "стиком", "стиков", "стикки", "sticky", "stickies", "sticky bomb"},
}
V2_WIKI_ITEM_FIELDS = (
    (
        re.compile(r"\b(?:урон\w*|damage)\b", re.I),
        re.compile(r"^Raw Damage:[ \t]*(\d+(?:\.\d+)?)\b", re.MULTILINE),
        "Raw damage before target resistance",
    ),
    (
        re.compile(r"\b(?:задерж\w*|фитил\w*|взрывател\w*|детонац\w*|до взрыва|delays?|fu[sz]e|detonation)\b", re.I),
        re.compile(r"^Fuze Type:[ \t]*([^\n]+)", re.MULTILINE),
        "Detonation delay and trigger",
    ),
)
V2_LORE_REQUEST = re.compile(r"\b(?:лор\w*|предыстори\w*|биографи\w*|lore|backstory|biography)\b", re.I)
V2_NO_LORE = re.compile(r"\b(?:без лор\w*|(?:no|without) lore)\b", re.I)
V2_PATCH_REQUEST = re.compile(
    r"\b(?:патч\w*|обновлени\w*|изменил\w*|понерф\w*|patch\w*|update\w*|changelog|nerf\w*|"
    r"(?:версии|version)\s+\d+)\b", re.I,
)
V2_PATCH_PAGE = re.compile(r"^Update\s+\d", re.I)


class V2ServiceError(RuntimeError):
    """An upstream service gave no usable response."""


async def v2_post(session, service, url, payload, **options):
    try:
        async with session.post(url, json=payload, allow_redirects=False, **options) as response:
            if response.status != 200:
                raise V2ServiceError(f"{service}: HTTP {response.status}")
            return await response.json()
    except (aiohttp.ClientError, TimeoutError, ValueError) as error:
        raise V2ServiceError(f"{service}: {type(error).__name__}") from error


def v2_words(text):
    return V2_WORD.findall(text.casefold().replace("ё", "е"))


def v2_aliases(question):
    words = v2_words(question)
    key = V2_LOOKUP.sub("", " ".join(words))
    key = re.sub(r"^what does (.+) mean$", r"\1", key)
    words = key.split()[:32]
    phrases = dict.fromkeys(
        " ".join(words[start:start + size])
        for size in range(5, 0, -1)
        for start in range(len(words) - size + 1)
    )
    phrases.update(dict.fromkeys(V2_VEHICLE_ALIASES[word] for word in words if word in V2_VEHICLE_ALIASES))
    return list(phrases)


def v2_wiki_relevant(record, question):
    if is_wiki_translation(record):
        return False
    title = record.get("title") or ""
    headings = {part.casefold().strip() for part in title.split(" — ")}
    headings.update(part.casefold().strip() for part in record.get("section_path", []))
    if headings & {"lore", "backstory", "trivia", "in-game description", "characters"}:
        if not V2_LORE_REQUEST.search(question) or V2_NO_LORE.search(question):
            return False
    if headings & {"update history", "version history", "patch notes"} or V2_PATCH_PAGE.match(title):
        return bool(V2_PATCH_REQUEST.search(question))
    return True


def v2_queries(question, history):
    if not history or len(question) > 240 or not V2_FOLLOWUP.search(question.casefold()):
        return [question]
    previous = history[-2:]
    context = [message["content"][:350] for message in previous]
    return [question, "\n".join([question, *context])]


def v2_wiki_items(aliases, history):
    items = [title for title, names in V2_WIKI_ITEM_ALIASES.items() if names.intersection(aliases)]
    if items:
        return items
    for message in reversed(history):
        if message["role"] != "user":
            continue
        previous = message["content"]
        aliases = v2_aliases(previous)
        items = [title for title, names in V2_WIKI_ITEM_ALIASES.items() if names.intersection(aliases)]
        if items or not V2_FOLLOWUP.search(previous.casefold()):
            break
    return items


@dataclass
class V2SearchResult:
    sources: list[dict] = field(default_factory=list)
    unavailable: list[str] = field(default_factory=list)
    search_succeeded: bool = False


def v2_rank(batches, question, limit, min_cosine):
    words = set(v2_words(question))
    aliases = set(v2_aliases(question))
    ranked = {}
    for corpus, points in batches:
        for point in points:
            payload = point["payload"]
            title = payload.get("article_title") or payload.get("title") or ""
            lookup_keys = payload.get("alias_keys", []) + [
                " ".join(v2_words(name)) for name in [title, *payload.get("vehicle_aliases", [])]
            ]
            anchor = max((len(key.split()) for key in aliases.intersection(lookup_keys)), default=0)
            exact = "score" not in point
            score = point.get("score", 0)
            if not exact and score < min_cosine:
                continue
            overlap = len(words.intersection(v2_words(title + " " + payload["text"][:1100])))
            rank = max(score, 0.78 if exact else 0) + min(overlap, 8) * 0.015
            rank += min(anchor, 4) * 0.045 + point.get("rank_bonus", 0)
            if corpus == "wiki":
                rank += 0.025
            key = (corpus, str(point["id"]))
            if key not in ranked or rank > ranked[key][0]:
                ranked[key] = rank, corpus, payload, point.get("replies", [])
    candidates = sorted(ranked.values(), key=lambda item: item[0], reverse=True)
    selected = []
    per_article = {}
    seen = set()
    for _, corpus, payload, replies in candidates:
        article = payload.get("url") if corpus == "wiki" else None
        if article and per_article.get(article, 0) >= 2:
            continue
        for item in [payload, *replies]:
            # The same passage can have different point IDs after different Wiki imports.
            key = (item.get("message_id"), corpus, " ".join(item["text"].casefold().split()))
            if key in seen:
                continue
            seen.add(key)
            selected.append(item)
            if article:
                per_article[article] = per_article.get(article, 0) + 1
            if len(selected) == limit:
                return selected
    return selected


class V2Search:
    def __init__(self, session, valves):
        self.session = session
        self.valves = valves
        self.search_succeeded = False

    async def points(self, collection, endpoint, *, rank_weight=0.0, **payload):
        base = self.valves.QDRANT_URL.rstrip("/")
        result = await v2_post(
            self.session, "Qdrant", f"{base}/collections/{quote(collection, safe='')}/points/{endpoint}",
            {"with_payload": True, "with_vector": False, **payload},
            timeout=aiohttp.ClientTimeout(total=8),
        )
        try:
            points = result["result"]["points"]
            if not isinstance(points, list):
                raise TypeError("points")
            valid = [
                point for point in points
                if isinstance(point, dict) and "id" in point
                and isinstance(point.get("payload"), dict)
                and isinstance(point["payload"].get("text"), str)
                and point["payload"]["text"].strip()
            ]
        except (KeyError, TypeError) as error:
            raise V2ServiceError("Qdrant: неожиданный формат ответа") from error
        if rank_weight:
            for position, point in enumerate(valid, 1):
                point["rank_bonus"] = rank_weight / position ** 0.65
        self.search_succeeded = True
        return valid

    async def embed(self, queries):
        base = self.valves.OLLAMA_URL.rstrip("/")
        if self.valves.EMBEDDING_MODEL.partition(":")[0] == "qwen3-embedding":
            queries = [V2_QUERY_INSTRUCTION + query for query in queries]
        result = await v2_post(
            self.session, "Ollama", f"{base}/api/embed",
            {"model": self.valves.EMBEDDING_MODEL, "input": queries},
            timeout=aiohttp.ClientTimeout(total=min(self.valves.TIMEOUT_SECONDS, 45)),
        )
        vectors = result.get("embeddings") if isinstance(result, dict) else None
        if not isinstance(vectors, list) or len(vectors) != len(queries) or not all(vectors):
            raise V2ServiceError("Ollama: отсутствуют эмбеддинги")
        return vectors

    @staticmethod
    def collect(results, label, unavailable):
        points = []
        failures = []
        for result in results:
            if isinstance(result, V2ServiceError):
                failures.append(result)
            elif isinstance(result, BaseException):
                raise result
            else:
                points.extend(result)
        if failures:
            unavailable.append(label)
            V2_LOG.warning("%s: %s", label, "; ".join(map(str, failures)))
        return points

    def vector_jobs(self, collection, vectors, filters, *, candidate_limit=None):
        # Cosine scores from different follow-up queries can have different ranges.
        rank_weight = 0.12 if len(vectors) > 1 else 0.0
        for vector in vectors:
            yield self.points(
                collection, "query", query=vector, filter=filters,
                limit=candidate_limit or min(30, 3 * self.valves.TOP_K),
                score_threshold=self.valves.MIN_COSINE,
                rank_weight=rank_weight,
            )

    async def wiki_item_cards(self, titles, fields):
        sections = {f"{title} — Information": title for title in titles}
        points = await self.points(
            self.valves.WIKI_COLLECTION, "scroll", limit=4 * len(sections),
            filter={"must": [{"key": "title", "match": {"any": list(sections)}}]},
        )
        cards = {}
        for point in points:
            payload = point["payload"]
            title = sections.get(payload.get("title"))
            values = [pattern.search(payload["text"]) for pattern, _ in fields]
            if title and all(values) and not is_wiki_translation(payload):
                facts = [f"{label}: {value[1].strip()}" for (_, label), value in zip(fields, values)]
                cards.setdefault(title, {
                    **payload, "text": ". ".join([title, *facts]) + ".",
                })
        return [cards[title] for title in titles] if len(cards) == len(titles) else []

    async def wiki(self, vectors, aliases, unavailable, question):
        collection = self.valves.WIKI_COLLECTION
        # Leave room for canonical results when translations occupy the top ranks.
        jobs = list(self.vector_jobs(collection, vectors, {}, candidate_limit=max(30, 4 * self.valves.TOP_K)))
        if aliases:
            jobs.append(self.points(collection, "scroll", limit=24, filter={"should": [
                {"key": "alias_keys", "match": {"any": aliases}},
                {"must": [
                    {"key": "record_type", "match": {"value": "vehicle_infobox"}},
                    {"key": "vehicle_aliases", "match": {"any": aliases}},
                ]},
            ]}))
        points = [
            point for point in self.collect(await asyncio.gather(*jobs, return_exceptions=True), "Wiki", unavailable)
            if v2_wiki_relevant(point["payload"], question)
        ]
        redirects = {
            name.casefold() for point in points for name in point["payload"].get("wiki_aliases", [])
        }
        return [
            point for point in points
            if point["payload"].get("record_type") != "vehicle_infobox"
            or point["payload"].get("article_title", "").casefold() not in redirects
        ]

    async def slang(self, vectors, aliases, unavailable):
        collection = self.valves.SLANG_COLLECTION
        local_failures = []
        points = []
        if collection:
            jobs = list(self.vector_jobs(collection, vectors, {}))
            if aliases:
                jobs.append(self.points(collection, "scroll", limit=16, filter={"must": [
                    {"key": "alias_keys", "match": {"any": aliases}},
                ]}))
            points = self.collect(await asyncio.gather(*jobs, return_exceptions=True), "словарь", local_failures)
            if points:
                unavailable.extend(local_failures)
                return points
        if vectors and self.valves.COLLECTION:
            filters = {
                "must": [{"is_empty": {"key": "message_id"}}],
                "must_not": [{"is_empty": {"key": "lines"}}],
            }
            results = await asyncio.gather(
                *self.vector_jobs(self.valves.COLLECTION, vectors, filters), return_exceptions=True,
            )
            return [
                point for point in self.collect(results, "старый словарь", unavailable)
                if point["payload"].get("lines") and not point["payload"].get("message_id")
            ]
        unavailable.extend(local_failures)
        return points

    async def discord(self, vectors, unavailable):
        collection = self.valves.COLLECTION
        names = [f"discord_qa_{channel}.jsonl" for channel in self.valves.discord_channels()]
        allowed_sources = names + [f"data/raw/{name}" for name in names]
        scope = {"key": "source", "match": {"any": allowed_sources}}
        filters = {"must": [scope], "must_not": [{"is_empty": {"key": "message_id"}}]}
        results = await asyncio.gather(
            *self.vector_jobs(collection, vectors, filters), return_exceptions=True,
        )
        points = [
            point for point in self.collect(results, "Discord", unavailable)
            if point["payload"].get("source") in allowed_sources and point["payload"].get("message_id")
        ]
        ids = list(dict.fromkeys(point["payload"]["message_id"] for point in points))
        if not ids:
            return points
        parent_ids = list(dict.fromkeys(
            point["payload"]["reply_to"] for point in points if point["payload"].get("reply_to")
        ))
        thread_matches = [{"key": "reply_to", "match": {"any": ids}}]
        if parent_ids:
            thread_matches.append({"key": "message_id", "match": {"any": parent_ids}})
        try:
            related = await self.points(collection, "scroll", limit=min(90, 4 * len(ids)), filter={
                "must": [scope], "should": thread_matches,
            })
        except V2ServiceError as error:
            self.collect([error], "ответы Discord", unavailable)
            return points
        by_parent = {}
        by_id = {}
        for point in related:
            payload = point["payload"]
            if payload.get("source") not in allowed_sources or not payload.get("message_id"):
                continue
            channel = payload["source"].rsplit("/", 1)[-1]
            by_parent.setdefault((channel, payload.get("reply_to")), []).append(payload)
            by_id[channel, payload["message_id"]] = payload
        for point in points:
            payload = point["payload"]
            channel = payload["source"].rsplit("/", 1)[-1]
            replies = by_parent.get((channel, payload["message_id"]), [])[:2]
            parent = by_id.get((channel, payload.get("reply_to")))
            point["replies"] = [*replies, parent] if parent else replies
        return points

    async def retrieve(self, question, history):
        result = V2SearchResult()
        unavailable = result.unavailable
        use_discord = self.valves.discord_archive_enabled()
        use_slang = bool(self.valves.SLANG_COLLECTION or self.valves.COLLECTION)
        if not (self.valves.WIKI_COLLECTION or use_slang or use_discord):
            return result
        aliases = v2_aliases(question)
        queries = v2_queries(question, history)
        fields = [(pattern, label) for request, pattern, label in V2_WIKI_ITEM_FIELDS if request.search(question)]
        if self.valves.WIKI_COLLECTION and fields:
            items = v2_wiki_items(aliases, history if len(queries) > 1 else ())
            if 2 <= len(items) <= self.valves.TOP_K:
                try:
                    result.sources = await self.wiki_item_cards(items, fields)
                except V2ServiceError as error:
                    V2_LOG.warning("Характеристики предметов: %s", error)
                if result.sources:
                    result.search_succeeded = True
                    return result
        try:
            vectors = await self.embed(queries)
        except V2ServiceError as error:
            vectors = self.collect([error], "семантический поиск", unavailable)
        jobs = {}
        if self.valves.WIKI_COLLECTION:
            jobs["wiki"] = self.wiki(vectors, aliases, unavailable, question)
        if use_slang:
            jobs["slang"] = self.slang(vectors, aliases, unavailable)
        if use_discord and vectors:
            jobs["discord"] = self.discord(vectors, unavailable)
        batches = zip(jobs, await asyncio.gather(*jobs.values()))
        result.sources = v2_rank(batches, question, self.valves.TOP_K, self.valves.MIN_COSINE)
        result.unavailable = sorted(set(unavailable))
        result.search_succeeded = self.search_succeeded
        return result
