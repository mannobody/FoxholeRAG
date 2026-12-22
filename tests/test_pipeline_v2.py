import json
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch

from deploy_foxhole_rag import PIPE_V2_MODULES, build_pipe_source
from foxhole_rag.search_v2 import V2Search, V2SearchResult, V2ServiceError, v2_aliases, v2_queries, v2_rank, v2_wiki_relevant
from foxhole_rag_pipe_v2 import (
    Pipe,
    V2_INVALID_ANSWER,
    V2_NO_EVIDENCE,
    V2_PARTIAL_SEARCH,
    V2_SEARCH_FAILED,
    V2Valves,
    v2_materials,
    v2_render,
)


def point(point_id, text, score=None, **fields):
    data = {"id": point_id, "payload": {"text": text, **fields}}
    if score is not None:
        data["score"] = score
    return data


class V2SearchTest(IsolatedAsyncioTestCase):
    async def test_fuze_followup_loads_both_cards_from_the_previous_user_question(self):
        search = V2Search(None, V2Valves())
        search.embed = AsyncMock()
        titles = ["B2 Varsi Anti-Tank Grenade", "Anti-Tank Sticky Bomb"]
        fuzes = ["4s timer", "2.5s (after contact)"]
        search.points = AsyncMock(return_value=[
            point(str(i), f"Raw Damage: 400\nFuze Type: {fuze}\nRange: 7.2 meters",
                  title=f"{title} — Information")
            for i, (title, fuze) in enumerate(zip(titles, fuzes))
        ])
        history = [
            {"role": "user", "content": "У чего больше урона у варси или стики?"},
            {"role": "assistant", "content": "У первой урон выше."},
        ]
        result = await search.retrieve("а какие у них задержки", history)
        search.embed.assert_not_awaited()
        self.assertEqual(
            [source["text"] for source in result.sources],
            [f"{title}. Detonation delay and trigger: {fuze}." for title, fuze in zip(titles, fuzes)],
        )

    async def test_damage_comparison_loads_the_information_card_for_both_slang_names(self):
        search = V2Search(None, V2Valves())
        search.embed = AsyncMock()
        titles = ["B2 Varsi Anti-Tank Grenade", "Anti-Tank Sticky Bomb"]
        cards = [
            point(str(i), f"Raw Damage: {damage} ({nominal})", title=f"{title} — Information")
            for i, (title, (damage, nominal)) in enumerate(zip(titles, [(412, 425), (407, 450)]))
        ]
        search.points = AsyncMock(return_value=cards[::-1])
        result = await search.retrieve("у чего больше урон, у варси или у стики?", [])
        search.embed.assert_not_awaited()
        self.assertEqual(
            [source["text"] for source in result.sources],
            [f"{title}. Raw damage before target resistance: {damage}." for title, damage in zip(titles, (412, 407))],
        )
        self.assertEqual(
            search.points.await_args.kwargs["filter"],
            {"must": [{"key": "title", "match": {"any": [f"{title} — Information" for title in titles]}}]},
        )

    def test_vehicle_lookup_keeps_gameplay_and_allows_lore_or_patches_on_request(self):
        question = "галахер аутлав"
        self.assertIn("outlaw", v2_aliases(question))
        card = {"title": "Gallagher Outlaw Mk. II — Vehicle Infobox"}
        lore = {"title": "Gallagher Outlaw Mk. II — Trivia", "section_path": ["Trivia"]}
        patch = {"title": "Update 0.49 — New Vehicles"}
        self.assertTrue(v2_wiki_relevant(card, question))
        self.assertFalse(v2_wiki_relevant(lore, question))
        self.assertFalse(v2_wiki_relevant(patch, question))
        self.assertTrue(v2_wiki_relevant(lore, "расскажи лор аутлава"))
        self.assertFalse(v2_wiki_relevant(lore, "расскажи про аутлав без лора"))
        self.assertTrue(v2_wiki_relevant(patch, "что изменилось в патче 0.49?"))

    async def test_wiki_skips_translation_subpages_and_prefers_exact_catalog(self):
        search = V2Search(None, V2Valves(SLANG_COLLECTION="", COLLECTION=""))
        search.embed = AsyncMock(return_value=[[0.1]])
        base = "https://foxhole.wiki.gg/wiki/"
        translated = [
            point("1", "Translated Vehicles", 0.94, url=base + "Vehicles/zh"),
            point("2", "Translated Vehicles", 0.88, title="Vehicles/de — Abschnitt"),
        ]
        canonical_subpage = point("3", "Table", 0.64, url=base + "Movement_Speed/Table")
        translated_catalog = point("4", "Translated catalog", url=base + "Large_Ships/zh/about")
        catalog = point("5", "Список крупных кораблей", url=base + "Large_Ships",
                        alias_keys=["большие корабли"])

        async def points(collection, endpoint, **kwargs):
            if endpoint == "query":
                return [*translated, canonical_subpage]
            self.assertIn("большие корабли", kwargs["filter"]["should"][0]["match"]["any"])
            return [translated_catalog, catalog]

        search.points = AsyncMock(side_effect=points)
        found = await search.retrieve("Какие есть большие корабли?", [])
        self.assertEqual(found.sources, [catalog["payload"], canonical_subpage["payload"]])

    async def test_search_continues_when_one_corpus_fails(self):
        search = V2Search(None, V2Valves(COLLECTION=""))
        search.embed = AsyncMock(return_value=[[0.1]])

        async def points(collection, endpoint, **kwargs):
            if collection == search.valves.WIKI_COLLECTION:
                raise V2ServiceError("Qdrant: HTTP 503")
            if endpoint == "scroll":
                return [point("term", "Бматы — строительный ресурс.", alias_keys=["бматы"])]
            return [point("irrelevant", "Другой термин", 0.38)]

        search.points = AsyncMock(side_effect=points)
        with self.assertLogs("foxhole_rag.v2", level="WARNING"):
            found = await search.retrieve("Что такое бматы?", [])
        self.assertEqual([source["text"] for source in found.sources], ["Бматы — строительный ресурс."])
        self.assertEqual(found.unavailable, ["Wiki"])

    async def test_discord_filter_is_applied_to_search_and_thread_expansion(self):
        valves = V2Valves(DISCORD_ENABLED=True, DISCORD_CHANNEL_IDS="123", DISCORD_GUILD_ID="456")
        search = V2Search(None, valves)
        search.embed = AsyncMock(return_value=[[0.1]])
        source = "data/raw/discord_qa_123.jsonl"
        parent = point("a", "Вопрос", 0.8, source=source, message_id="10", reply_to="9")
        reply = point("b", "Ответ", source=source, message_id="11", reply_to="10")
        unrelated = point("c", "Закрытый канал", source="discord_qa_999.jsonl", message_id="12", reply_to="10")
        context = point("d", "Контекст вопроса", source=source, message_id="9")

        async def points(collection, endpoint, **kwargs):
            if collection != valves.COLLECTION:
                return []
            conditions = kwargs["filter"]["must"]
            if {"is_empty": {"key": "message_id"}} in conditions:
                return []
            self.assertIn({"key": "source", "match": {"any": ["discord_qa_123.jsonl", source]}}, conditions)
            return [parent] if endpoint == "query" else [reply, unrelated, context]

        search.points = AsyncMock(side_effect=points)
        found = await search.retrieve("Вопрос", [])
        self.assertEqual([source["message_id"] for source in found.sources], ["10", "11", "9"])
        self.assertEqual(
            [material.get("reply_to_source_id") for material in v2_materials(found.sources, "456")],
            [3, 1, None],
        )
        valves.CHAT_PROVIDER = "deepseek"
        self.assertFalse(valves.discord_archive_enabled())
        valves.CHAT_PROVIDER = "ollama"
        valves.DISCORD_CHANNEL_IDS = ""
        self.assertFalse(valves.discord_archive_enabled())

    def test_followup_keeps_original_and_adds_recent_context(self):
        history = [
            {"role": "user", "content": "Что добывать для логистики?"},
            {"role": "assistant", "content": "Компоненты."},
        ]
        self.assertEqual(v2_queries("Как починить танкетку?", history), ["Как починить танкетку?"])
        question = "А куда их свозить?"
        original, contextual = v2_queries(question, history)
        self.assertEqual(original, question)
        self.assertIn("Компоненты.", contextual)

    def test_ranking_rejects_weak_candidates_and_deduplicates_imports(self):
        wiki = "https://foxhole.wiki.gg/wiki/Basic_Materials"
        points = [
            point("1", "Basic Materials", 0.74, url=wiki),
            point("2", "Basic  Materials", 0.71, url=wiki),
            point("3", "Другой фрагмент той же статьи", 0.69, url=wiki),
            point("4", "Ещё один фрагмент той же статьи", 0.68, url=wiki),
            point("5", "Посторонний материал", 0.23),
        ]
        result = v2_rank([("wiki", points)], "Basic Materials", 6, 0.42)
        self.assertEqual(result, [points[0]["payload"], points[2]["payload"]])


class V2PipeTest(IsolatedAsyncioTestCase):
    async def test_normal_entry_point_validates_and_formats_citations_in_both_modes(self):
        pipe = Pipe()
        body = {"messages": [{"role": "user", "content": "Что такое бматы?"}]}
        source = point("1", "Basic Materials — construction resource", 0.8, source="foxhole_wiki",
                       title="Basic Materials", url="https://foxhole.wiki.gg/wiki/Basic_Materials")

        async def post(session, service, url, payload, **kwargs):
            if url.endswith("/api/embed"):
                return {"embeddings": [[0.1]]}
            if url.endswith("/api/chat"):
                self.assertIn("format", payload)
                self.assertFalse(payload["stream"])
                prompt = json.loads(payload["messages"][-1]["content"])
                self.assertEqual(prompt["materials"][0]["id"], 1)
                return {"done": True, "message": {"content": json.dumps({
                    "status": "answer", "parts": [{"text": "Бматы — строительный ресурс.", "source_ids": [1]}],
                })}}
            if pipe.valves.WIKI_COLLECTION in url:
                return {"result": {"points": [source] if url.endswith("/query") else []}}
            raise V2ServiceError("Qdrant: HTTP 503")

        with (patch("foxhole_rag.search_v2.v2_post", post),
              patch("foxhole_rag_pipe_v2.v2_post", post),
              self.assertLogs("foxhole_rag.v2", level="WARNING")):
            result = await pipe.pipe(body)
            streamed = await pipe.pipe({**body, "stream": True})
            self.assertEqual(result, "".join([chunk async for chunk in streamed]))
        self.assertIn("Бматы — строительный ресурс. [1]", result)
        self.assertIn("https://foxhole.wiki.gg/wiki/Basic_Materials", result)
        self.assertIn(V2_PARTIAL_SEARCH, result)

    async def test_rejects_unknown_citation_and_distinguishes_empty_search_from_failure(self):
        pipe = Pipe()
        body = {"messages": [{"role": "user", "content": "Что такое бматы?"}]}
        with patch("foxhole_rag_pipe_v2.V2Search.retrieve", new_callable=AsyncMock) as retrieve:
            retrieve.return_value = V2SearchResult(search_succeeded=True)
            self.assertEqual(await pipe.pipe(body), V2_NO_EVIDENCE)
            retrieve.return_value = V2SearchResult(unavailable=["Wiki"])
            self.assertEqual(await pipe.pipe(body), V2_SEARCH_FAILED)
            retrieve.return_value = V2SearchResult(sources=[{"text": "Источник"}], search_succeeded=True)
            with patch("foxhole_rag_pipe_v2.V2Chat.complete", new_callable=AsyncMock) as complete:
                complete.return_value = '{"status":"answer","parts":[{"text":"Ответ","source_ids":[2]}]}'
                with self.assertLogs("foxhole_rag.v2", level="WARNING"):
                    self.assertEqual(await pipe.pipe(body), V2_INVALID_ANSWER)


class V2BundleTest(TestCase):
    def test_abstention_never_cites_unrelated_sources(self):
        sources = [{
            "source": "foxhole_wiki",
            "url": "https://foxhole.wiki.gg/wiki/Production",
            "text": "Бматы получают в Refinery.",
        }]
        refusal = {"text": "В доступных материалах Foxhole нет информации по этому вопросу.", "source_ids": [1]}
        for status in ("answer", "insufficient"):
            answer = json.dumps({"status": status, "parts": [refusal]})
            self.assertEqual(v2_render(answer, sources, ""), V2_NO_EVIDENCE)
        mixed = json.dumps({"status": "answer", "parts": [
            refusal, {"text": "Бматы получают в Refinery.", "source_ids": [1]},
        ]})
        rendered = v2_render(mixed, sources, "")
        self.assertIn(V2_NO_EVIDENCE + "\n\nБматы получают в Refinery. [1]", rendered)
        self.assertEqual(rendered.count("https://foxhole.wiki.gg/wiki/Production"), 1)

    def test_citations_share_one_number_for_the_same_url_across_paragraphs(self):
        wiki = "https://foxhole.wiki.gg/wiki/"
        sources = [
            {"source": "foxhole_wiki", "url": wiki + "Anti-Tank", "title": "Anti-Tank", "text": "Список"},
            {"source": "foxhole_wiki", "url": wiki + "Vehicles", "title": "Vehicles", "text": "Обзор"},
            {"source": "foxhole_wiki", "url": wiki + "Anti-Tank", "title": "Anti-Tank — Vehicles", "text": "Техника"},
        ]
        answer = json.dumps({"status": "answer", "parts": [
            {"text": "Первая часть.", "source_ids": [3, 1, 2]},
            {"text": "Вторая часть.", "source_ids": [1]},
        ]})
        rendered = v2_render(answer, sources, "")
        self.assertIn("Первая часть. [1] [2]\n\nВторая часть. [1]", rendered)
        self.assertEqual(rendered.count(wiki + "Anti-Tank"), 1)
        self.assertEqual(rendered.count(wiki + "Vehicles"), 1)

    def test_discord_channel_mention_must_appear_in_a_cited_excerpt(self):
        sources = [{"text": "Уточните в <#123>."}, {"text": "Тема обсуждения."}]
        answer = '{"status":"answer","parts":[{"text":"Спросите в <#123>.","source_ids":[1]}]}'
        self.assertIn("<#123>.", v2_render(answer, sources, ""))
        with self.assertRaises(ValueError):
            v2_render(answer.replace("[1]", "[2]"), sources, "")

    def test_open_webui_bundle_loads_without_package_imports(self):
        source = build_pipe_source(PIPE_V2_MODULES)
        namespace = {}
        self.assertNotIn("from foxhole_rag.", source)
        exec(compile(source, "<v2-pipe>", "exec"), namespace)
        self.assertEqual(namespace["Pipe"]().valves.CHAT_PROVIDER, "ollama")
