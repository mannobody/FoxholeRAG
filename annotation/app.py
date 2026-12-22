"""Start from the repository root with python -m streamlit run annotation/app.py."""

import asyncio
import json
import os
import random
from copy import deepcopy
from collections import Counter
from pathlib import Path
from uuid import uuid4

import aiohttp
import streamlit as st

from annotation.core import Store, archive, case, export, thread, target
from annotation.guide import guide
from index_foxhole_slang import cards, SOURCE
from annotation.services import retrieve, suggest

st.set_page_config(page_title="Foxhole · Разметка", layout="wide")
TOPICS = [
    "Общее",
    "Логистика",
    "Производство",
    "Техника",
    "Строительство",
    "Механики",
    "Сленг",
    "Правила сообщества",
]
GRADES = ["0 · Не по теме", "1 · По теме", "2 · Частично", "3 · Полностью"]
ERRORS = (aiohttp.ClientError, TimeoutError, ValueError, RuntimeError, KeyError)


@st.cache_resource
def load(files):
    return archive([path for path, _ in files])


@st.cache_resource
def catalog(raw):
    with Path("data/wiki_seed.jsonl").open(encoding="utf-8") as file:
        entries = [json.loads(line) for line in file if line.strip()]
    slang = raw / SOURCE.name
    if slang.exists():
        try:
            entries.extend(card for _, card in cards(slang))
        except ValueError as error:
            st.warning(str(error))
    return {f'{entry["title"]} · {n}': entry for n, entry in enumerate(entries, 1)}


def review_search(draft, key, refs, texts):
    query = [draft["question"], draft["history"]]
    guild = st.session_state.guild
    channels = st.session_state.channels
    search = draft.get("search", {})
    if search:
        st.caption("Повторный поиск заменит текущую выдачу и её оценки.")
    if st.button("Искать через RAG V2", type="primary"):
        try:
            with st.spinner("Поиск по локальным коллекциям…"):
                hits, failures = asyncio.run(retrieve(*query, guild, channels))
            if hits or not failures:
                search = draft["search"] = dict(
                    query=query, hits=hits, failures=failures, run=uuid4().hex
                )
            else:
                st.warning("Поиск недоступен. Проверьте Qdrant и Ollama. Прошлая выдача сохранена.")
        except ERRORS as error:
            st.error(f"Ошибка поиска. {error}")
    if not search:
        st.caption("Здесь появятся фрагменты, которые V2 передаст модели.")
        return
    if search["query"] != query:
        st.warning("Вопрос или история изменились. Повторите поиск для выбора источников.")
        return
    if search["failures"]:
        st.warning("Недоступны отдельные источники — " + ", ".join(search["failures"]))
    hits = search["hits"]
    if not hits:
        st.info("Подходящих фрагментов нет.")
    blind = st.toggle("Скрыть позиции и перемешать выдачу", value=True)
    order = list(enumerate(hits, 1))
    if blind:
        random.Random(search["run"]).shuffle(order)
    for rank, hit in order:
        prefix = key + search["run"] + str(rank)
        with st.container(border=True):
            st.text(("" if blind else f"#{rank}  ") + hit["title"])
            st.text(hit["text"])
            st.caption(json.dumps(hit["ref"], ensure_ascii=False))
            grade = st.radio(
                "Оценка релевантности",
                GRADES,
                horizontal=True,
                index=hit.get("grade"),
                key=prefix + "grade",
            )
            hit["grade"] = GRADES.index(grade) if grade else None
            hit["selected"] = st.checkbox(
                "Источник ответа",
                value=hit.get("selected", False),
                disabled=not hit["ref"],
                key=prefix + "source",
            )
            if hit["selected"]:
                refs.append(hit["ref"])
                texts.append(hit["text"])


def statistics(rows, total):
    counts = Counter(row["status"] for row in rows.values())
    done = counts["Готово"]
    cols = st.columns(4)
    for col, label in zip(cols, ["Готово", "Черновик", "Пропущено", "Новые"]):
        col.metric(label, total - len(rows) if label == "Новые" else counts[label])
    st.progress(done / total, text=f"Проверено {done} из {total}")
    ratings = []
    for mid, row in rows.items():
        search = row.get("search", {})
        if search.get("query") != [row["question"], row["history"]]:
            continue
        for rank, hit in enumerate(search["hits"], 1):
            if hit.get("grade") is not None:
                ratings.append(dict(id=f"review-{mid}", rank=rank, question=row["question"], **hit))
    grades = Counter(item["grade"] for item in ratings)
    st.subheader("Оценки текущей выдачи")
    st.bar_chart(dict(zip(GRADES, [[grades[i]] for i in range(4)])))
    st.caption(
        "В эталоны попадут только готовые вопросы. Проверьте текст на личные данные перед передачей."
    )
    st.download_button("Скачать эталоны JSONL", export(rows), "reviewed.jsonl", disabled=not done)
    st.download_button(
        "Скачать оценки с фрагментами JSONL",
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ratings),
        "ratings.jsonl",
        disabled=not ratings,
    )


def main():
    if st.query_params.get("guide") == "1":
        return guide(GRADES)
    raw = Path(os.getenv("ANNOTATION_RAW", "data/raw"))
    messages, children, questions = load(
        tuple((p, p.stat().st_mtime_ns) for p in sorted(raw.glob("discord_qa_*.jsonl")))
    )
    store = Store(os.getenv("ANNOTATION_DB", "data/annotations.sqlite3"))
    rows, cursor = store.read()
    queue = list(dict.fromkeys([i for i in rows if i.startswith("manual-")] + questions + list(rows)))
    mid = st.session_state.get("current", cursor)
    if mid not in queue and not (mid or "").startswith("manual-"):
        mid = queue[0] if queue else "manual-" + uuid4().hex
    st.session_state.current = mid
    if mid not in queue:
        queue.insert(0, mid)
    old = rows.get(
        mid,
        dict(
            question=messages.get(mid, {}).get("text", ""),
            history="",
            selected=[],
            refs=[],
            topic=TOPICS[0],
            flags=[],
            answerable=True,
            facts="",
            catalog=[],
            status="Черновик" if mid.startswith("manual-") else "Новые",
        ),
    )
    key = mid + "-"
    with st.sidebar:
        st.subheader("Foxhole  /  Очередь")
        new = st.button("＋ Свой вопрос", width="stretch")
        status = st.selectbox("Статус", ["Все", "Новые", "Черновик", "Пропущено", "Готово"])
        term = st.text_input("Поиск по тексту или ID").casefold()

        def label(i):
            return rows.get(i, {}).get("question", messages.get(i, {}).get("text", ""))

        filtered = [
            i
            for i in queue
            if (status == "Все" or rows.get(i, {}).get("status", "Новые") == status)
            and (not term or term in i or term in label(i).casefold())
        ]
        st.caption(f"Найдено {len(filtered)} из {len(queue)}")
        jump = None
        if filtered:
            page = st.number_input("Страница", 1, (len(filtered) + 9) // 10, key=f"{term}-{status}")
            for i in filtered[(page - 1) * 10 : page * 10]:
                if st.button(
                    (label(i) or "Без названия")[:70],
                    key="go" + i,
                    width="stretch",
                    type="primary" if i == mid else "secondary",
                    help=i,
                ):
                    jump = i
        with st.expander("Discord в поиске V2"):
            st.text_input("ID сервера", key="guild")
            st.text_input("ID каналов через запятую", key="channels")

    heading, help_col = st.columns([3, 1], vertical_alignment="center")
    heading.title("Разметка Foxhole")
    help_col.link_button("Интерактивный гайд", "?guide=1", icon=":material/school:", width="stretch")
    if notice := st.session_state.pop("notice", None):
        st.success(notice)
    st.caption(f'{old.get("status", "Новые")}  ·  {mid}  ·  Автосохранение после выхода из поля')
    dialog, search, stats = st.tabs(["Разметка диалогов", "Проверка поиска", "Статистика"])
    draft = deepcopy(old)
    refs, texts = [], []
    selected = []
    left, right = dialog.columns([1, 1])
    with left:
        st.subheader("Ветка Discord")
        if mid in messages:
            st.caption(messages[mid]["date"] + " · Исходный вопрос")
            st.text(messages[mid]["text"])
            branch = thread(mid, messages, children)
            if not branch:
                st.info("Связанных сообщений нет. Можно выбрать источники в проверке поиска.")
            for i in branch:
                m = messages[i]
                with st.container(border=True):
                    st.caption(f'{m["date"]} · {i} ↩ {m["parent"] or "—"}')
                    st.text(m["text"] or "Нет текста")
                    if st.checkbox(
                        "Источник ответа",
                        i in old.get("selected", []),
                        key=key + i,
                        disabled=not m["text"],
                    ):
                        selected.append(i)
                        refs.append({"path": m["path"], "message_ids": [i]})
                        texts.append(m["text"])
        else:
            st.info("Введите свой вопрос и выберите источники на вкладке проверки поиска.")
        entries = catalog(raw)
        draft["catalog"] = st.multiselect(
            "Конспекты Wiki и словарь",
            list(entries),
            [v for v in old["catalog"] if v in entries],
            key=key + "catalog",
        )
        for item in draft["catalog"]:
            st.text(entries[item]["text"])
            refs.append(target(entries[item]))
            texts.append(entries[item]["text"])
    draft["selected"] = selected
    with right:
        st.subheader("Эталон")
        draft["question"] = st.text_area("Вопрос", label(mid), key=key + "q")
        draft["history"] = st.text_area(
            "История диалога",
            old.get("history", ""),
            key=key + "h",
            placeholder="user: Что добывать?\nassistant: Компоненты.",
        )
        draft["topic"] = st.selectbox(
            "Тема", TOPICS, TOPICS.index(old.get("topic", TOPICS[0])), key=key + "t"
        )
        draft["flags"] = st.multiselect(
            "Метки",
            ["Устарело", "Нужен контекст", "Сомнительно", "Сленг"],
            old.get("flags", []),
            key=key + "f",
        )
        draft["answerable"] = st.checkbox("Есть ответ", old.get("answerable", True), key=key + "a")
    with search:
        st.text(draft["question"])
        review_search(draft, key, refs, texts)
    draft["refs"] = refs
    with right:
        st.caption(
            f"Выбрано источников — {len(refs)}"
            if draft["answerable"]
            else "Источники не попадут в экспорт."
        )
        hint_context = [draft["question"], draft["history"], refs]
        if hint_context != old.get("hint_context"):
            draft.pop("hint", None)
            draft.pop("hint_context", None)
        if st.button("Предложить факты через Ollama", disabled=not texts or not draft["answerable"]):
            try:
                draft["hint"] = asyncio.run(suggest(draft["question"], draft["history"], texts))
                draft["hint_context"] = hint_context
            except ERRORS as error:
                st.error(f"Подсказка недоступна. {error}")
        if draft.get("hint") and st.toggle("Показать подсказку", key=key + "show", value=True):
            st.text(draft["hint"])
        draft["facts"] = st.text_area(
            "Ожидаемые факты или причина отказа · по одному на строку",
            old.get("facts", ""),
            height=145,
            key=key + "facts",
        )
        a, b = st.columns(2)
        finish = a.button("Готово и далее", type="primary", shortcut="Ctrl+S")
        skip = b.button("Пропустить", shortcut="Ctrl+Shift+K")
    if draft != old:
        draft["status"] = "Черновик"
    if finish:
        try:
            case(mid, draft)
            draft["status"] = "Готово"
            st.session_state.notice = "Эталон сохранён."
        except ValueError as error:
            right.error(str(error))
            finish = False
    if skip:
        draft["status"] = "Пропущено"
    if finish or skip:
        start = filtered.index(mid) + 1 if mid in filtered else 0
        jump = next(
            (
                i
                for i in filtered[start:] + filtered[:start]
                if i != mid and rows.get(i, {}).get("status") not in ("Готово", "Пропущено")
            ),
            mid,
        )
    if new:
        jump = "manual-" + uuid4().hex
    if draft != old or jump or cursor != mid or (mid not in rows and mid.startswith("manual-")):
        store.save(mid, draft, jump or mid)
    if draft["status"] != "Новые":
        rows[mid] = draft
    if jump or old["status"] != draft["status"]:
        st.session_state.current = jump or mid
        st.rerun()
    with stats:
        statistics(rows, len(queue))


main()
