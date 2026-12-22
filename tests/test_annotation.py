import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from annotation.core import Store, archive, case, export, target, thread
from eval.run_v2 import matches


class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / "annotations.sqlite3"
        self.path = self.root / "discord_qa_123.jsonl"
        with self.path.open("w") as file:
            for mid, text, parent in [
                (1, "Контекст", None),
                (2, "Вопрос?", 1),
                (3, "Ответ", 2),
                (4, "Добавление", 3),
                (5, "Другой?", None),
            ]:
                print(
                    json.dumps(
                        dict(id=mid, content=text, reply_to=parent, author={}, created_at="2026-01-01")
                    ),
                    file=file,
                )

    def test_thread(self):
        messages, children, queue = archive([self.path])
        self.assertEqual(queue, ["2", "5"])
        self.assertEqual(thread("2", messages, children), ["1", "3", "4"])

    def test_targets(self):
        for source in [
            dict(source="abc", lines=[1, 2]),
            dict(url="wiki"),
            dict(article_title="Name"),
            dict(message_id=12, source="abc"),
        ]:
            self.assertTrue(matches(source, target(source)))
        self.assertIsNone(target({"text": "No ID"}))

    def test_validation(self):
        draft = dict(question="?", facts="Нет данных", history="user: Что?", answerable=True, refs=[])
        with self.assertRaises(ValueError):
            case("x", draft)
        draft.update(answerable=False, refs=[{"url": "ignore"}])
        self.assertEqual(case("x", draft)["expected_sources"], [])
        self.assertEqual(case("x", draft)["history"][0]["content"], "Что?")
        draft["history"] = "oops"
        with self.assertRaises(ValueError):
            case("x", draft)

    def test_ui(self):
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest("Install requirements-annotation.txt for UI tests")
        path = str(Path(__file__).resolve().parents[1] / "annotation/app.py")

        def click(app, label):
            next(b for b in app.button if label in b.label).click().run()
            self.assertFalse(app.exception)

        with patch.dict(os.environ, ANNOTATION_RAW=str(self.root), ANNOTATION_DB=str(self.db)):
            app = AppTest.from_file(path, default_timeout=10).run()
            self.assertFalse(app.exception)
            app.checkbox[1].check().run()
            app.text_area[-1].input("Факт").run()
            self.assertFalse(export(Store(self.db).read()[0]))
            click(app, "Готово и далее")
            rows, cursor = Store(self.db).read()
            self.assertEqual(cursor, "5")
            self.assertEqual(json.loads(export(rows))["expected_sources"][0]["message_ids"], ["3"])
            app = AppTest.from_file(path, default_timeout=10).run()
            self.assertEqual(app.text_area[0].value, "Другой?")
            click(app, "Свой вопрос")
            app.text_area[0].input("Свой?").run()
            hits = [dict(title="Wiki", text="Факт", ref={"url": "wiki"})]
            with patch("annotation.services.retrieve", return_value=(hits, [])):
                click(app, "Искать через")
            app.radio[0].set_value("3 · Полностью").run()
            app.checkbox[-1].check().run()
            rows, cursor = Store(self.db).read()
            self.assertEqual(rows[cursor]["refs"], [{"url": "wiki"}])
            self.assertEqual(rows[cursor]["search"]["hits"][0]["grade"], 3)
            app.text_area[0].input("Изменён?").run()
            self.assertFalse(Store(self.db).read()[0][cursor]["refs"])

    def test_interactive_guide(self):
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest("Install requirements-annotation.txt for UI tests")
        path = str(Path(__file__).resolve().parents[1] / "annotation/app.py")
        with patch.dict(os.environ, ANNOTATION_RAW=str(self.root), ANNOTATION_DB=str(self.db)):
            app = AppTest.from_file(path, default_timeout=10)
            app.query_params["guide"] = "1"
            app.run()

            def button(label):
                return next(b for b in app.button if label in b.label)

            def click(label):
                self.assertFalse(button(label).disabled)
                button(label).click().run()
                self.assertFalse(app.exception)

            self.assertTrue(button("Далее").disabled)
            click("переработать скрап")
            click("Далее")
            app.checkbox[0].check().run()
            click("Вставить пример факта")
            self.assertTrue(button("Далее").disabled)
            app.checkbox[0].uncheck().run()
            app.checkbox[1].check().run()
            click("Далее")
            click("Назад")
            self.assertTrue(app.checkbox[1].value)
            click("Далее")
            click("Искать через")
            app.radio[0].set_value(app.radio[0].options[0]).run()
            self.assertTrue(app.warning)
            for i, grade in enumerate([1, 2, 3, 0]):
                app.radio[i].set_value(app.radio[i].options[grade]).run()
            click("Далее")
            app.checkbox[0].uncheck().run()
            click("Вставить пример причины")
            click("Готово и далее")
            self.assertEqual(len(app.json), 2)
            self.assertEqual(json.loads(app.json[1].value)["expected_sources"], [])
            click("Начать заново")
            self.assertTrue(button("Далее").disabled)
            self.assertFalse(self.db.exists())
            click("К рабочей очереди")
            self.assertEqual(app.text_area[0].value, "Вопрос?")
