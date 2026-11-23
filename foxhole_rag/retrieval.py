"""Retrieve material from the Ollama and Qdrant services."""

import asyncio
import re


def alias_key(text):
    return " ".join(re.findall(r"[^\W_]+", text.casefold().replace("ё", "е")))


class RetrievalMixin:
    async def post(self, session, service, url, data):
        async with session.post(url, json=data) as response:
            if not response.ok:
                raise RuntimeError(f"{service} вернул HTTP {response.status}.")
            return await response.json()

    async def vehicle_cards(self, session, filters):
        qdrant = self.valves.QDRANT_URL.rstrip("/")
        url = f"{qdrant}/collections/{self.valves.WIKI_COLLECTION}/points/scroll"
        filters = {"record_type": "vehicle_infobox", **filters}
        request = {
            "filter": {"must": [{"key": key, "match": {"value": value}} for key, value in filters.items()]},
            "limit": 32,
            "with_payload": True,
            "with_vector": False,
        }
        cards = []
        while True:
            async with session.post(url, json=request) as response:
                if response.status == 404:
                    return []
                if not response.ok:
                    raise RuntimeError(f"Qdrant вернул HTTP {response.status} при поиске карточек техники.")
                result = (await response.json())["result"]
            cards.extend(point["payload"] for point in result["points"])
            if result.get("next_page_offset") is None:
                break
            request["offset"] = result["next_page_offset"]

        # A legacy Wiki import can still contain a card under a redirect title.
        redirect_titles = {title.casefold() for card in cards for title in card.get("wiki_aliases", ())}
        canonical_cards = (card for card in cards if card["article_title"].casefold() not in redirect_titles)
        return sorted(canonical_cards, key=lambda card: card["vehicle_name"].casefold())

    async def vehicle_wiki_sources(self, session, query_data, vehicle):
        query_data = {**query_data, "filter": {
            "must": [{"key": "url", "match": {"value": vehicle["url"]}}],
            "must_not": [{"key": "record_type", "match": {"value": "vehicle_infobox"}}],
        }}
        return await self.wiki_sources(session, query_data, preferred_title=vehicle["article_title"])

    async def retrieve(self, session, query, wiki_titles=(), vehicle=None, *, comparison=()):
        ollama = self.valves.OLLAMA_URL.rstrip("/")
        collection = self.valves.COLLECTION
        points_url = f"{self.valves.QDRANT_URL.rstrip('/')}/collections/{collection}/points"
        embedded = await self.post(
            session,
            "Ollama",
            f"{ollama}/api/embed",
            {"model": self.valves.EMBEDDING_MODEL, "input": query},
        )
        query_data = {"query": embedded["embeddings"][0], "limit": self.valves.TOP_K, "with_payload": True}
        if comparison:
            articles = await asyncio.gather(*(
                self.vehicle_wiki_sources(session, query_data, card) for card in comparison
            ))
            return [*comparison, *(source for article in articles for source in article)]
        if vehicle:
            return [vehicle, *await self.vehicle_wiki_sources(session, query_data, vehicle)]
        if wiki_titles:
            title_match = {"any": list(wiki_titles)}
            query_data["filter"] = {"should": [
                {"key": key, "match": title_match} for key in ("article_title", "title", "wiki_aliases")
            ]}
            return await self.wiki_sources(session, query_data, preferred_title=wiki_titles[0])

        slang, wiki = await asyncio.gather(
            self.slang_sources(session, query_data, query.split("\n", 1)[0]),
            self.wiki_sources(session, query_data),
        )
        archive = []
        if self.valves.DISCORD_ENABLED or not slang:
            archive_query = query_data.copy()
            message_field = {"is_empty": {"key": "message_id"}}
            if slang:
                archive_query["filter"] = {"must_not": [message_field]}
            elif not self.valves.DISCORD_ENABLED:
                archive_query["filter"] = {"must": [message_field]}
            archive = await self.archive_sources(session, points_url, archive_query)

        remaining = 10 - len(wiki)
        archive_limit = remaining - min(len(slang), (remaining + 1) // 2)
        archive = archive[:archive_limit]
        return [*wiki, *slang[:remaining - len(archive)], *archive]

    async def slang_sources(self, session, query_data, question):
        collection = self.valves.SLANG_COLLECTION
        if not collection:
            return []
        points = f"{self.valves.QDRANT_URL.rstrip('/')}/collections/{collection}/points"
        key = alias_key(question)
        key = re.sub(r"^(?:что такое|что значит|что означает|как расшифровывается|what is|what are) ", "", key)
        key = re.sub(r"^what does (.+) mean$", r"\1", key)
        requests = []
        if key and len(key.split()) <= 5:
            requests.append(("scroll", {
                "filter": {"must": [{"key": "alias_keys", "match": {"value": key}}]},
                "limit": query_data["limit"], "with_payload": True, "with_vector": False,
            }))
        requests.append(("query", query_data))
        for endpoint, request in requests:
            async with session.post(f"{points}/{endpoint}", json=request) as response:
                if response.status == 404:
                    return []
                if not response.ok:
                    raise RuntimeError(f"Qdrant вернул HTTP {response.status} при поиске по словарю.")
                hits = (await response.json())["result"]["points"]
            sources = [hit["payload"] for hit in hits if (hit.get("payload") or {}).get("text")]
            if sources:
                return sources
        return []

    async def archive_sources(self, session, points_url, query_data):
        result = await self.post(session, "Qdrant", f"{points_url}/query", query_data)
        hits = result["result"]["points"]
        message_ids = [
            hit["payload"]["message_id"]
            for hit in hits
            if hit.get("payload", {}).get("message_id")
        ]
        replies = {}
        if message_ids:
            expanded = await self.post(
                session,
                "Qdrant",
                f"{points_url}/scroll",
                {
                    "filter": {"must": [{"key": "reply_to", "match": {"any": message_ids}}]},
                    "limit": 3 * self.valves.TOP_K,
                    "with_payload": True,
                },
            )
            for reply in expanded["result"]["points"]:
                replies.setdefault(reply["payload"]["reply_to"], []).append(reply)

        sources = []
        seen = set()
        for hit in hits:
            payload = hit.get("payload") or {}
            for point in [hit, *replies.get(payload.get("message_id"), [])[:2]]:
                info = point.get("payload") or {}
                if info.get("text") and point["id"] not in seen:
                    sources.append(info)
                    seen.add(point["id"])
        return sources

    async def wiki_sources(self, session, query_data, preferred_title=None):
        if not self.valves.WIKI_COLLECTION:
            return []
        qdrant = self.valves.QDRANT_URL.rstrip("/")
        url = f"{qdrant}/collections/{self.valves.WIKI_COLLECTION}/points/query"
        async with session.post(url, json=query_data) as response:
            if response.status == 404:
                return []
            if not response.ok:
                raise RuntimeError(f"Qdrant вернул HTTP {response.status} при поиске по Wiki.")
            data = await response.json()
        sources = []
        per_article = {}
        hits = data["result"]["points"]
        if preferred_title:
            hits.sort(key=lambda hit: preferred_title not in (
                hit["payload"].get("article_title"), hit["payload"].get("title"),
                *hit["payload"].get("wiki_aliases", ()),
            ))
        for hit in hits:
            payload = hit["payload"]
            url = payload["url"]
            if per_article.get(url, 0) < 2:
                sources.append(payload)
                per_article[url] = per_article.get(url, 0) + 1
            if len(sources) == 3:
                break
        return sources
