import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from sync_foxhole_wiki import archive_plan, index_archive, open_archive, store_page, sync_archive
from wiki_html import html_sections


class WikiHTMLTest(TestCase):
    def test_hidden_nested_and_lazy_panels(self):
        source = """
        <h2>General Info</h2><div class="tabber">
          <nav><a role="tab" id="engine-label">Engine &amp; Mobility</a>
               <a role="tab" id="features-label">Features</a></nav>
          <article role="tabpanel" aria-labelledby="engine-label" hidden>
            <h3>Engine &amp; Mobility</h3>
            The truck has 900 <a href="/wiki/Health">HP</a> and a 100 L fuel tank.
            <div class="tabber">
              <nav><a role="tab" id="road-label">On road</a></nav>
              <article role="tabpanel" aria-labelledby="road-label">
                <table><tr><th>Stat</th><th>Value</th></tr>
                <tr><td>Speed</td><td>17.32 m/s</td></tr></table>
              </article>
            </div>
          </article>
          <article role="tabpanel" aria-labelledby="features-label">
            <div data-mw-tabber-page="Towing" data-mw-tabber-revision="34">Placeholder</div>
          </article>
        </div>
        """
        load = Mock(return_value="<p>Can tow trailers.</p>")
        self.assertEqual(dict(html_sections(source, load)), {
            ("General Info", "Engine & Mobility"): ["The truck has 900 HP and a 100 L fuel tank."],
            ("General Info", "Engine & Mobility", "On road"): ["Stat: Speed | Value: 17.32 m/s"],
            ("General Info", "Features"): ["Can tow trailers."],
        })
        load.assert_called_once_with("Towing", "34")

    def test_content_between_panel_wrappers_belongs_to_preceding_tab(self):
        source = """
        <div class="tabber"><nav><a role="tab" id="a">A</a><a role="tab" id="b">B</a></nav>
        <section class="tabber__section">
            <article role="tabpanel" aria-labelledby="a"><p>Start.</p></article>
        </section>
        <h2>Details</h2><p>Still part of A.</p>
        <article role="tabpanel" aria-labelledby="b"><p>Part of B.</p></article></div>
        """
        self.assertEqual(dict(html_sections(source, Mock())), {
            ("A",): ["Start."], ("A", "Details"): ["Still part of A."], ("B",): ["Part of B."],
        })


class WikiArchiveTest(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = open_archive(Path(folder.name) / "wiki.sqlite3")
        self.addCleanup(self.db.close)
        self.article = {"pageid": 1, "title": "Vehicle", "ns": 0, "lastrevid": 10, "contentmodel": "wikitext"}
        self.template = {"pageid": 2, "title": "Template:Vehicle", "ns": 10, "lastrevid": 20}
        self.record = {"url": "https://foxhole.wiki.gg/wiki/Vehicle", "title": "Vehicle",
                       "text": "Vehicle: 900 HP", "wiki_page_id": 1}
        store_page(self.db, self.article, {}, "<p>Vehicle: 900 HP</p>", [self.record], ["Template:Vehicle"])
        store_page(self.db, self.template, {})

    def test_template_change_and_article_removal(self):
        catalog = {1: self.article, 2: self.template}
        self.assertEqual(archive_plan(self.db, catalog, False), (set(), set()))
        self.assertEqual(archive_plan(self.db, {**catalog, 2: {**self.template, "lastrevid": 21}}, False),
                         ({1, 2}, set()))
        self.assertEqual(archive_plan(self.db, {2: self.template}, False), (set(), {1}))

    def test_incremental_sync_updates_render_at_same_article_revision(self):
        wiki = Mock()
        wiki.inventory.return_value = [self.article, {**self.template, "lastrevid": 21}]
        wiki.sources.return_value = {21: {"main": {"content": "1000 HP"}}}
        wiki.parse.return_value = {
            "pageid": 1, "title": "Vehicle", "revid": 10, "text": "<p>Vehicle: 1000 HP</p>",
            "wikitext": "{{Vehicle}}", "templates": [{"title": "Template:Vehicle"}],
        }
        sync_archive(self.db, wiki)
        wiki.parse.assert_called_once_with(pageid=1)
        revision, records = self.db.execute("SELECT revision, records FROM pages WHERE page_id = 1").fetchone()
        self.assertEqual(revision, 10)
        self.assertEqual(json.loads(records)[0]["text"], "Vehicle: 1000 HP")
        sync_archive(self.db, wiki)
        wiki.parse.assert_called_once_with(pageid=1)

    @patch("sync_foxhole_wiki.json_request")
    @patch("sync_foxhole_wiki.upsert_chunks")
    @patch("sync_foxhole_wiki.wiki_collection", return_value="http://qdrant/collections/wiki")
    def test_index_replaces_only_stale_generations(self, _, upsert, delete):
        batches = []

        def store(chunks, *_):
            batches.append(list(chunks))
            return len(batches[-1])

        upsert.side_effect = store
        index_archive(self.db, "qdrant", "ollama")
        index_archive(self.db, "qdrant", "ollama")
        self.assertEqual(len(batches), 1)
        with self.db:
            self.db.execute("UPDATE pages SET records = ? WHERE page_id = 1",
                            (json.dumps([{**self.record, "text": "Vehicle: 1000 HP"}]),))
        index_archive(self.db, "qdrant", "ollama")
        old_id, _ = batches[0][0]
        new_id, new_record = batches[1][0]
        self.assertNotEqual(old_id, new_id)
        filters = delete.call_args.args[1]["filter"]
        self.assertEqual(filters["must_not"][0]["match"]["value"], new_record["wiki_generation"])
        with self.db:
            self.db.execute("DELETE FROM pages WHERE page_id = 1")
        index_archive(self.db, "qdrant", "ollama")
        self.assertNotIn("must_not", delete.call_args.args[1]["filter"])
