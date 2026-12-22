"""Local Discord queue and reviewed cases for eval.run_v2."""

import json
import sqlite3
from collections import defaultdict, deque
from contextlib import closing


def archive(paths):
    messages = {}
    children = defaultdict(list)
    for path in paths:
        with path.open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                row = json.loads(line)
                mid = str(row["id"])
                parent = str(row.get("reply_to") or "")
                if parent:
                    children[parent].append(mid)
                messages[mid] = dict(
                    text=(row.get("content") or "").strip(),
                    date=row["created_at"][:16].replace("T", " "),
                    bot=row["author"].get("bot", False),
                    parent=parent,
                    path=str(path),
                )
    questions = [mid for mid, m in messages.items() if "?" in m["text"] and not m["bot"]]
    questions.sort(key=lambda mid: (bool(children.get(mid)), messages[mid]["date"]), reverse=True)
    return messages, children, questions


def thread(mid, messages, children):
    seen = {mid}
    before, after = [], []
    parent = messages[mid]["parent"]
    while parent in messages and parent not in seen:
        seen.add(parent)
        before.append(parent)
        parent = messages[parent]["parent"]
    queue = deque(children.get(mid, []))
    while queue:
        child = queue.popleft()
        if child not in seen:
            seen.add(child)
            after.append(child)
            queue.extend(children.get(child, []))
    return before[::-1] + after


def target(source):
    if source.get("message_id"):
        ref = {"message_ids": [str(source["message_id"])]}
        if source.get("source"):
            ref["path"] = source["source"]
        return ref
    if source.get("lines") and source.get("source"):
        return {"path": source["source"], "lines": source["lines"]}
    for key in ("url", "article_title"):
        if source.get(key):
            return {key: source[key]}
    return None


def case(mid, draft):
    question = draft["question"].strip()
    facts = [line.strip() for line in draft["facts"].splitlines() if line.strip()]
    refs = []
    if draft["answerable"]:
        for ref in draft["refs"]:
            if ref and ref not in refs:
                refs.append(ref)
        if not refs:
            raise ValueError("Выберите хотя бы один источник ответа.")
    if not question or not facts:
        raise ValueError("Заполните вопрос и ожидаемые факты или причину отказа.")
    history = parse_history(draft["history"])
    return dict(
        id=f"review-{mid}",
        question=question,
        history=history,
        answerable=draft["answerable"],
        expected_sources=refs,
        expected_facts=facts,
    )


def parse_history(text):
    history = []
    for line in text.splitlines():
        if line.strip():
            role, sep, content = line.partition(":")
            if not sep or role.strip() not in ("assistant", "user") or not content.strip():
                raise ValueError(
                    "В истории каждая строка начинается с user: или assistant: и содержит текст."
                )
            history.append({"role": role.strip(), "content": content.strip()})
    return history


class Store:
    def __init__(self, path):
        self.path = path
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS reviews (id TEXT PRIMARY KEY, body TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS cursor_state (slot INTEGER PRIMARY KEY, id TEXT)")

    def read(self):
        with closing(sqlite3.connect(self.path)) as db:
            cursor = db.execute("SELECT id FROM cursor_state WHERE slot=1").fetchone()
            rows = db.execute("SELECT id, body FROM reviews")
            return {mid: json.loads(body) for mid, body in rows}, cursor and cursor[0]

    def save(self, mid, draft, cursor):
        if draft.get("status") == "Готово":
            case(mid, draft)
        with closing(sqlite3.connect(self.path)) as db, db:
            if draft["status"] != "Новые":
                db.execute(
                    "INSERT OR REPLACE INTO reviews VALUES (?,?)",
                    (mid, json.dumps(draft, ensure_ascii=False)),
                )
            db.execute("INSERT OR REPLACE INTO cursor_state VALUES (1,?)", (cursor,))


def export(rows):
    return "".join(
        json.dumps(case(mid, row), ensure_ascii=False) + "\n"
        for mid, row in rows.items()
        if row["status"] == "Готово"
    )
