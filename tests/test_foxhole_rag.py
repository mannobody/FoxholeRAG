import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, MagicMock, patch

from deploy_foxhole_rag import build_pipe_source, update_function
from foxhole_rag_pipe import Pipe, vehicle_query, vehicle_specification, vehicle_variant_list
from index_foxhole_wiki import wiki_chunks


class VehicleImportTest(TestCase):
    def test_infobox_has_stable_id_and_preserves_article_chunk(self):
        with TemporaryDirectory() as folder:
            export = Path(folder) / "wiki.xml"
            export.write_text(
                """<mediawiki><page><title>Titan</title><ns>0</ns><revision><id>123</id>
                <text>{{Vehicle Infobox|name=Titan|type=Battleship|faction=Col
                |vehicle_hp=85960|crew=12|A1_ArmamentName=2 x Triple 150mm Cannon}}

                Colonial battleship.
                </text></revision></page></mediawiki>""",
                encoding="utf-8",
            )
            card, article = list(wiki_chunks(export))
            self.assertEqual(list(wiki_chunks(export, vehicles_only=True)), [card])
        self.assertNotEqual(card[0], article[0])
        self.assertEqual(card[1]["vehicle_class"], "battleship")
        self.assertEqual(card[1]["vehicle_faction"], "colonial")
        self.assertIn("Health (HP): 85960", card[1]["text"])
        self.assertIn("Crew: 12", card[1]["text"])
        self.assertIn("2 x Triple 150mm Cannon", card[1]["text"])
        self.assertEqual(article[1]["text"], "Colonial battleship.")
        summary = vehicle_specification(card[1], "характеристика линкора колонии")
        self.assertIn("85960", summary)
        self.assertIn("2 x Triple 150mm Cannon", summary)
        self.assertIn("/wiki/Titan", summary)
        self.assertEqual(vehicle_specification(card[1], "характеристика линкора колонии и как его построить?"), "")

    def test_collects_short_name_and_model_number_from_infobox(self):
        import mwparserfromhell

        from index_foxhole_wiki import vehicle_record

        title = "85K-a “Spatha”"
        document = mwparserfromhell.parse(f"{{{{Vehicle Infobox|name={title}}}}}")
        self.assertEqual(vehicle_record(document, title)["vehicle_aliases"], ["85k-a", "85k-a “spatha”", "spatha"])

    def test_collects_variants_from_infobox(self):
        import mwparserfromhell

        from index_foxhole_wiki import vehicle_record

        document = mwparserfromhell.parse(
            "{{Vehicle Infobox|name=Dunne Transport|variants=Dunne Leatherback 2a, Dunne Landrunner 12c}}"
        )
        card = vehicle_record(document, "Dunne Transport")
        self.assertEqual(card["vehicle_variants"], ["Dunne Leatherback 2a", "Dunne Landrunner 12c"])


class VehicleSearchTest(IsolatedAsyncioTestCase):
    async def test_resolves_dunne_variant_requests_and_links_the_wiki(self):
        pipe = Pipe()
        card = {
            "vehicle_name": "Dunne Transport",
            "vehicle_variants": ["Dunne Leatherback 2a", "Dunne Landrunner 12c"],
            "url": "https://foxhole.wiki.gg/wiki/Dunne_Transport",
            "source": "foxhole_wiki",
        }
        for question in ("какие есть виды дюн", "какие модификации есть у грузовика Дюны", "variants of Dunne"):
            pipe.vehicle_cards = AsyncMock(return_value=[card])
            self.assertEqual(await pipe.resolve_vehicle(None, question, []), ("", card))
            pipe.vehicle_cards.assert_awaited_once_with(None, {"article_title": "Dunne Transport"})
            rendered = vehicle_variant_list(card, question)
            self.assertIn("Dunne Leatherback 2a", rendered)
            self.assertIn("Dunne Landrunner 12c", rendered)
            self.assertIn(card["url"], rendered)
            self.assertNotIn("Loadlugger", rendered)

    async def test_resolves_spatha_by_short_name_and_russian_forms(self):
        pipe = Pipe()
        card = {"vehicle_name": "85K-a “Spatha”"}
        for question, lookup in (
            ("характеристики спаты", {"article_title": "85K-a “Spatha”"}),
            ("ТТХ танка Спаты", {"article_title": "85K-a “Spatha”"}),
            ("характеристики Spatha", {"vehicle_aliases": "spatha"}),
        ):
            pipe.vehicle_cards = AsyncMock(return_value=[card])
            self.assertEqual(await pipe.resolve_vehicle(None, question, []), ("", card))
            pipe.vehicle_cards.assert_awaited_once_with(None, lookup)

    async def test_resolves_glossary_aliases_without_merging_distinct_models(self):
        pipe = Pipe()
        for question, title in (
            ("характеристики силверхенд", "Silverhand - Mk. IV"),
            ("характеристики Сильвэрхэнд", "Silverhand - Mk. IV"),
            ("характеристики Сильверхэнда", "Silverhand - Mk. IV"),
            ("характеристики Чифтейн", "Silverhand Chieftain - Mk. VI"),
            ("характеристики Балиста", "HC-7 “Ballista”"),
        ):
            card = {"vehicle_name": title}
            pipe.vehicle_cards = AsyncMock(return_value=[card])
            self.assertEqual(await pipe.resolve_vehicle(None, question, []), ("", card))
            pipe.vehicle_cards.assert_awaited_once_with(None, {"article_title": title})

    async def test_routes_by_class_and_faction(self):
        pipe = Pipe()
        for question, faction, name in (
            ("характеристика линкора колонии", "colonial", "Titan"),
            ("характеристика линкора варденов", "warden", "Callahan"),
        ):
            card = {"vehicle_name": name}
            pipe.vehicle_cards = AsyncMock(return_value=[card])
            self.assertEqual(await pipe.resolve_vehicle(None, question, []), ("", card))
            pipe.vehicle_cards.assert_awaited_once_with(
                None, {"vehicle_class": "battleship", "vehicle_faction": faction}
            )
        self.assertEqual(vehicle_query("сравни все линкоры"), {})
        self.assertEqual(vehicle_query("что такое емат"), {})

    async def test_reports_missing_faction_without_using_other_factions_card(self):
        pipe = Pipe()
        colonial = {
            "vehicle_faction": "colonial",
            "vehicle_name": "Actaeon",
            "source": "foxhole_wiki",
            "url": "https://foxhole.wiki.gg/wiki/T12",
        }
        pipe.vehicle_cards = AsyncMock(side_effect=[[], [colonial]])
        answer, card = await pipe.resolve_vehicle(None, "характеристики танкетки варденов", [])
        self.assertIsNone(card)
        self.assertIn("нет техники класса **Tankette** у варденов", answer)
        self.assertIn("**Actaeon** относится к технике колониалов", answer)
        self.assertIn(colonial["url"], answer)

        shared = {**colonial, "vehicle_faction": "both"}
        pipe.vehicle_cards = AsyncMock(side_effect=[[], [colonial, shared]])
        self.assertEqual(
            await pipe.resolve_vehicle(None, "характеристики танкетки варденов", []),
            ("", shared),
        )

    async def test_asks_only_when_multiple_models_fit_and_resolves_reply(self):
        pipe = Pipe()
        titan = {"vehicle_name": "Titan", "article_title": "Titan"}
        callahan = {"vehicle_name": "Callahan", "article_title": "Callahan (Battleship)"}
        pipe.vehicle_cards = AsyncMock(return_value=[callahan, titan])
        question = "какие характеристики у линкора"
        clarification, card = await pipe.resolve_vehicle(None, question, [])
        self.assertIsNone(card)
        self.assertIn("Callahan, Titan", clarification)
        history = [{"role": "user", "content": question}, {"role": "assistant", "content": clarification}]
        self.assertEqual(await pipe.resolve_vehicle(None, "про Titan", history), ("", titan))
        self.assertEqual(await pipe.resolve_vehicle(None, "Callahan", history), ("", callahan))

    async def test_legacy_redirect_card_does_not_duplicate_callahan(self):
        pipe = Pipe()
        legacy = {
            "vehicle_name": "Callahan", "article_title": "Callahan (Battleship)",
            "url": "https://foxhole.wiki.gg/wiki/Callahan_%28Battleship%29",
            "source": "foxhole_wiki", "vehicle_stats": {"vehicle_hp": "49000"},
        }
        canonical = {
            **legacy, "article_title": "Callahan", "url": "https://foxhole.wiki.gg/wiki/Callahan",
            "wiki_aliases": ["Callahan (Battleship)"], "vehicle_aliases": ["callahan", "callahan (battleship)"],
            "vehicle_stats": {"vehicle_hp": "50000"},
        }
        titan = {"vehicle_name": "Titan", "article_title": "Titan"}
        response = MagicMock(status=200, ok=True)
        response.json = AsyncMock(return_value={"result": {"points": [
            {"payload": card} for card in [legacy, titan, canonical]
        ]}})
        request = MagicMock()
        request.__aenter__.return_value = response
        question = "какие характеристики у линкора"
        history = [{"role": "user", "content": question}]
        with patch("aiohttp.ClientSession.post", return_value=request):
            clarification = await pipe.pipe({"messages": history})
            self.assertEqual(clarification, "Какую модель ты имеешь в виду? Callahan, Titan.")
            history.append({"role": "assistant", "content": clarification})
            for name in ("Callahan", "Callahan (Battleship)"):
                answer = await pipe.pipe({"messages": [*history, {"role": "user", "content": name}]})
                self.assertIn("50000", answer)
                self.assertIn(canonical["url"] + ")", answer)

    async def test_rocket_tankette_followup_limits_retrieval_to_the_selected_article(self):
        pipe = Pipe()
        actaeon = {"vehicle_name": "T12 “Actaeon” Tankette", "article_title": "T12 “Actaeon” Tankette"}
        deioneus = {
            "vehicle_name": "T13 “Deioneus” Rocket Battery",
            "article_title": "T13 “Deioneus” Rocket Battery",
            "vehicle_aliases": ["t13", "deioneus", "rocket tankette"],
            "vehicle_faction": "colonial",
            "vehicle_class": "tankette",
            "url": "https://foxhole.wiki.gg/wiki/T13_%E2%80%9CDeioneus%E2%80%9D_Rocket_Battery",
            "source": "foxhole_wiki",
            "text": "T13 “Deioneus” Rocket Battery. Class: Tankette.",
        }
        pipe.vehicle_cards = AsyncMock(return_value=[actaeon, deioneus])
        history = [{"role": "user", "content": "расскажи про танкетки"}]
        clarification = await pipe.pipe({"messages": history})
        self.assertIn(deioneus["vehicle_name"], clarification)
        history.append({"role": "assistant", "content": clarification})
        for choice in ("ракетную", "про ракетную!", "rocket", "T13", "Deioneus", "ракетную танкетку"):
            with self.subTest(choice=choice):
                self.assertEqual(await pipe.resolve_vehicle(None, choice, history), ("", deioneus))
        self.assertEqual(await pipe.resolve_vehicle(None, "ракетную платформу", history), ("", None))
        self.assertEqual(await pipe.resolve_vehicle(None, "ракетную", []), ("", None))

        pipe.wiki_sources = AsyncMock(return_value=[])
        pipe.post = AsyncMock(side_effect=[
            {"embeddings": [[0.1]]},
            {"message": {"content": "T13 “Deioneus” Rocket Battery [1]."}},
        ])
        history.append({"role": "user", "content": "ракетную"})
        answer = await pipe.pipe({"messages": history})
        self.assertIn(deioneus["url"], answer)
        self.assertEqual([call.args[1] for call in pipe.post.await_args_list], ["Ollama", "Ollama"])
        self.assertEqual(pipe.wiki_sources.await_args.args[1]["filter"]["must"], [
            {"key": "url", "match": {"value": deioneus["url"]}},
        ])


class VehicleComparisonTest(IsolatedAsyncioTestCase):
    async def test_routes_named_comparisons_to_both_articles(self):
        pipe = Pipe()
        cards = {
            alias: {
                "vehicle_name": title, "article_title": title, "vehicle_class": kind,
                "url": f"https://foxhole.wiki.gg/wiki/{title}",
                "source": "foxhole_wiki", "text": f"{title}. Class: {kind}.",
                "vehicle_stats": {"vehicle_hp": "85960" if kind == "battleship" else "25000"},
            }
            for alias, title, kind in (
                ("callahan", "Callahan", "battleship"), ("titan", "Titan", "battleship"),
                ("conqueror", "Conqueror", "destroyer"),
            )
        }

        async def lookup(session, filters):
            card = cards.get(filters["vehicle_aliases"])
            return [card] if card and filters.get("vehicle_class", card["vehicle_class"]) == card["vehicle_class"] else []

        pipe.vehicle_cards = AsyncMock(side_effect=lookup)
        for question, second in (
            ("чем каллахан отличается от титана", "Titan"),
            ("Каллахан и Титан", "Titan"),
            ("Compare Callahan vs. Titan", "Titan"),
            ("сравни линкор Каллахан с эсминцем Conqueror", "Conqueror"),
        ):
            with self.subTest(question=question):
                pipe.wiki_sources = AsyncMock(return_value=[])
                pipe.post = AsyncMock(side_effect=[
                    {"embeddings": [[0.1]]}, {"message": {"content": f"Callahan [1] / {second} [2]."}},
                ])
                answer = await pipe.pipe({"messages": [{"role": "user", "content": question}]})
                titles = [call.kwargs["preferred_title"] for call in pipe.wiki_sources.await_args_list]
                self.assertEqual(titles, ["Callahan", second])
                for call, title in zip(pipe.wiki_sources.await_args_list, titles):
                    url = f"https://foxhole.wiki.gg/wiki/{title}"
                    self.assertEqual(call.args[1]["filter"]["must"], [{"key": "url", "match": {"value": url}}])
                    self.assertIn(url, answer)
                prompt = pipe.post.await_args.args[-1]["messages"][0]["content"]
                self.assertIn(f"Callahan и {second}", prompt)
                self.assertEqual("Прочность (HP) — 85960" in prompt, second == "Titan")
        answer = await pipe.pipe({"messages": [{"role": "user", "content": "расскажи про Каллахана"}]})
        self.assertIn("персонажа", answer)
        self.assertIn("линкор Callahan", answer)

    async def test_uses_shared_class_for_ambiguous_alias_and_asks_when_pairs_tie(self):
        from foxhole_rag.routing import resolve_vehicle_comparison

        left = {"article_title": "A", "vehicle_class": "tankette"}
        other = {"article_title": "B", "vehicle_class": "destroyer"}
        right = {"article_title": "C", "vehicle_class": "tankette"}
        cards = AsyncMock(side_effect=[[left, other], [right]])
        self.assertEqual(await resolve_vehicle_comparison(None, ("first", "second"), cards), ("", (left, right)))
        cards = AsyncMock(side_effect=[[left, other], [right, {"article_title": "D", "vehicle_class": "destroyer"}]])
        prompt, pair = await resolve_vehicle_comparison(None, ("first", "second"), cards)
        self.assertFalse(pair)
        self.assertIn("A / C", prompt)
        self.assertIn("B / D", prompt)


class ThinkingTest(IsolatedAsyncioTestCase):
    async def test_thinking_is_optional_and_only_final_answer_is_returned(self):
        pipe = Pipe()
        pipe.retrieve = AsyncMock(return_value=[{"text": "Пример данных для ответа."}])
        messages = {"messages": [{"role": "user", "content": "Расскажи про игру"}]}
        for enabled, task, expected_think, expected_limit in (
            (False, None, False, 2048),
            (True, None, True, 3072),
            (True, "title_generation", False, 750),
        ):
            pipe.valves.THINK_ENABLED = enabled
            pipe.post = AsyncMock(return_value={"message": {"thinking": "internal", "content": "Ответ"}})
            self.assertEqual(await pipe.pipe(messages, task), "Ответ")
            request = pipe.post.await_args.args[-1]
            self.assertIs(request["think"], expected_think)
            self.assertEqual(request["options"]["num_predict"], expected_limit)


class SlangSearchTest(IsolatedAsyncioTestCase):
    async def test_pipe_replaces_generated_bibliography_in_both_response_modes(self):
        pipe = Pipe()
        pipe.valves.WIKI_COLLECTION = ""
        url = "https://foxhole.wiki.gg/wiki/Basic_Materials"
        pipe.retrieve = AsyncMock(return_value=[
            {"source": "foxhole_wiki", "title": "Basic Materials", "text": "Bmats", "url": url},
        ])
        body = "Бматы — основной строительный ресурс в Foxhole. " * 3 + "[1]"
        chunks = [body, "\n\n**Ист", "очники**", "\n- [1] [Выдуманная ссылка](https://example.com)"]
        pipe.post = AsyncMock(return_value={"message": {"content": "".join(chunks)}})
        expected = f"{body}\n\n**Источники**\n- [1] [Foxhole Wiki: Basic Materials]({url})"
        request = {"messages": [{"role": "user", "content": "Что такое бматы?"}]}
        self.assertEqual(await pipe.pipe(request), expected)

        session = MagicMock()
        response = session.post.return_value.__aenter__.return_value
        response.content.__aiter__.return_value = [
            json.dumps({"message": {"content": chunk}}).encode() for chunk in chunks
        ]
        context = MagicMock()
        context.__aenter__.return_value = session
        with patch("aiohttp.ClientSession", return_value=context):
            stream = await pipe.pipe({**request, "stream": True})
            emitted = [chunk async for chunk in stream]
        self.assertEqual("".join(emitted), expected)
        self.assertTrue(body.startswith(emitted[0]))

    async def test_pipe_prefers_exact_alias_and_cites_the_steam_guide(self):
        pipe = Pipe()
        pipe.valves.WIKI_COLLECTION = ""
        url = "https://steamcommunity.com/sharedfiles/filedetails/?id=2794582818"
        card = {"record_type": "slang_term", "title": "База-бункер", "text": "ББшка — база-бункер.", "url": url}
        pipe.post = AsyncMock(side_effect=[
            {"embeddings": [[0.1]]},
            {"message": {"content": "ББшка — база-бункер [1]."}},
        ])
        session = MagicMock()
        response = session.post.return_value.__aenter__.return_value
        response.status = 200
        response.json = AsyncMock(return_value={"result": {"points": [{"payload": card}]}})
        context = MagicMock()
        context.__aenter__.return_value = session
        with patch("aiohttp.ClientSession", return_value=context):
            answer = await pipe.pipe({"messages": [{"role": "user", "content": "Что значит «ББшка»?"}]})
        self.assertIn(f"[Словарь Foxhole: База-бункер]({url})", answer)
        self.assertTrue(session.post.call_args.args[0].endswith("/foxhole_slang_qwen3_06b/points/scroll"))
        self.assertEqual(session.post.call_args.kwargs["json"]["filter"], {
            "must": [{"key": "alias_keys", "match": {"value": "ббшка"}}],
        })
        self.assertEqual(session.post.call_count, 1)

    async def test_archive_query_keeps_discord_and_legacy_slang_separate(self):
        pipe = Pipe()
        pipe.valves.WIKI_COLLECTION = ""
        pipe.post = AsyncMock(return_value={"embeddings": [[0.1]]})
        pipe.archive_sources = AsyncMock(return_value=[{"text": "Архив"}])
        pipe.slang_sources = AsyncMock(return_value=[{"text": "Карточка"}])

        self.assertEqual(await pipe.retrieve(None, "Вопрос"), [{"text": "Карточка"}])
        pipe.archive_sources.assert_not_awaited()
        pipe.valves.DISCORD_ENABLED = True
        self.assertEqual(await pipe.retrieve(None, "Вопрос"), [{"text": "Карточка"}, {"text": "Архив"}])
        self.assertEqual(pipe.archive_sources.await_args.args[-1]["filter"], {"must_not": [{"is_empty": {"key": "message_id"}}]})

        pipe.valves.DISCORD_ENABLED = False
        session = MagicMock()
        session.post.return_value.__aenter__.return_value.status = 404
        del pipe.slang_sources
        self.assertEqual(await pipe.retrieve(session, "Вопрос"), [{"text": "Архив"}])
        self.assertEqual(pipe.archive_sources.await_args.args[-1]["filter"], {"must": [{"is_empty": {"key": "message_id"}}]})


class DeployTest(TestCase):
    def test_bundled_pipe_runs_without_the_project_package(self):
        source = build_pipe_source()
        self.assertTrue(source.startswith('"""\ntitle: Foxhole RAG\n'))
        smoke = dedent("""
            import asyncio
            import runpy
            import sys
            from unittest.mock import AsyncMock

            pipe = runpy.run_path(sys.argv[1])["Pipe"]()
            pipe.vehicle_cards = AsyncMock(return_value=[{
                "source": "foxhole_wiki",
                "title": "85K-a Spatha — Vehicle Infobox",
                "url": "https://foxhole.wiki.gg/wiki/Spatha",
                "vehicle_name": "Spatha",
                "vehicle_stats": {"vehicle_hp": "3000"},
            }])
            reply = asyncio.run(pipe.pipe({"messages": [{"role": "user", "content": "ТТХ Спаты"}]}))
            assert "**Spatha** [1]" in reply and "3000" in reply, reply
            assert "https://foxhole.wiki.gg/wiki/Spatha" in reply, reply
            assert "foxhole_rag" not in sys.modules
        """)
        with TemporaryDirectory() as folder:
            bundle = Path(folder) / "foxhole_rag_bundle.py"
            bundle.write_text(source, encoding="utf-8")
            run = subprocess.run(
                [sys.executable, "-I", "-c", smoke, str(bundle)],
                cwd=folder,
                capture_output=True,
                text=True,
                timeout=15,
            )
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    @patch("deploy_foxhole_rag.json.load")
    @patch("deploy_foxhole_rag.build_opener")
    def test_updates_existing_pipe_and_checks_saved_code(self, build_opener, load):
        current = {"id": "foxhole_rag", "type": "pipe", "name": "Foxhole RAG", "meta": {}, "content": "old"}
        saved = {**current, "content": "new"}
        load.side_effect = [current, saved, saved, saved]
        open_request = build_opener.return_value.open = MagicMock()
        update_function("http://localhost:3000", "foxhole_rag", "test-key", "new")
        update_function("http://localhost:3000", "foxhole_rag", "test-key", "new")
        requests = [call.args[0] for call in open_request.call_args_list]
        self.assertEqual([request.get_method() for request in requests], ["GET", "POST", "GET", "GET"])
        self.assertTrue(requests[1].full_url.endswith("/id/foxhole_rag/update"))
        self.assertEqual(
            json.loads(requests[1].data),
            {"id": "foxhole_rag", "name": "Foxhole RAG", "meta": {}, "content": "new"},
        )
