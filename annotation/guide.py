"""Practice with fictional examples in the browser session, without a Store."""

import streamlit as st

from annotation.core import case, export

STEPS = ("Выбор вопроса", "Источник и факты", "Оценка поиска", "Когда ответа нет", "Экспорт")
QUESTION = "Где переработать скрап и что из него получится?"
ANSWER = "На заводе Refinery из скрапа получают бматы."
PRIVATE = "Сколько бматов сейчас на моём личном складе?"
REASON = "В материалах нет данных о текущих запасах игрока."
FRAGMENTS = (
    ("Как привезти бматы на фронт?", 1, "Тема совпадает, но про переработку здесь ничего нет."),
    ("Скрап перерабатывают на Refinery.", 2, "Указано место, но отсутствует результат."),
    (ANSWER, 3, "Указаны и место, и результат переработки."),
    ("Как изменить громкость голосового чата?", 0, "Речь о настройках игры."),
)


def reset():
    for key in list(st.session_state):
        if key.startswith("lesson_"):
            del st.session_state[key]


def choose(data):
    st.write(
        "В боковой панели рабочей очереди можно искать по тексту или ID. Найдите вопрос про **скрап** и выберите его."
    )
    term = st.text_input("Поиск по тексту или ID", data.get("term", ""), key="lesson_term")
    data["term"] = term
    choices = {"101": PRIVATE, "102": QUESTION, "103": "Как отремонтировать мост?"}
    for mid, text in choices.items():
        if term.strip().casefold() in f"{mid} {text}".casefold():
            if st.button(text, key="lesson_pick" + mid, width="stretch"):
                data["picked"] = mid
    if data.get("picked") == "102":
        st.success("Вопрос выбран. В рабочем интерфейсе откроется связанная ветка Discord.")
        return True
    if data.get("picked"):
        st.info("Нужен вопрос о переработке. Попробуйте поиск по ID 102.")
    elif not any(term.strip().casefold() in f"{i} {q}".casefold() for i, q in choices.items()):
        st.info("Нет совпадений. Введите «скрап» или 102.")
    st.caption("Чтобы добавить свой пример, в рабочей очереди нажмите «＋ Свой вопрос».")


def evidence(data):
    st.write(
        "Отметьте только реплику, которая подтверждает ответ. Запишите факт своими словами или вставьте пример."
    )
    left, right = st.columns(2)
    with left:
        st.markdown("#### Ветка Discord")
        st.write(QUESTION)
        for key, text in [("noise", "Меня тоже интересует этот вопрос."), ("source", ANSWER)]:
            with st.container(border=True):
                st.write(text)
                data[key] = st.checkbox("Источник ответа", data.get(key, False), key="lesson_" + key)
    with right:
        st.markdown("#### Эталон")
        st.caption(
            "У самостоятельного вопроса история пустая. Для уточнения запишите предыдущие реплики в таком формате."
        )
        st.code("user: Что добывать?\nassistant: Скрап.", language=None)
        st.session_state.setdefault("lesson_facts", data.get("facts", ""))
        if st.button("Вставить пример факта"):
            data["facts"] = ANSWER
            st.session_state.lesson_facts = ANSWER
        data["facts"] = st.text_area("Ожидаемые факты · по одному на строку", key="lesson_facts")
        st.caption(
            "В рабочей форме можно добавить тему «Производство», метку «Сленг» и материалы из «Конспектов Wiki и словаря»."
        )
    if data["noise"]:
        st.warning("Первая реплика повторяет интерес к вопросу. Снимите отметку с неё.")
    elif data["source"] and data["facts"].strip():
        st.success(
            "Источник выбран, поле заполнено. Сверьте, что в факте есть и место, и результат переработки."
        )
        return True
    else:
        st.caption("Для продолжения нужны источник и текст факта.")


def grading(data, grades):
    st.write(QUESTION)
    st.caption(
        "На вкладке «Проверка поиска» нажмите «Искать через RAG V2». Здесь выдача учебная. Повторный поиск в рабочем режиме заменяет оценки."
    )
    if not data.get("searched") and st.button("Искать через RAG V2"):
        data["searched"] = True
    if not data.get("searched"):
        return False
    st.write(
        "Оцените все четыре фрагмента. Оценка показывает полезность, а флажок «Источник ответа» отдельно добавляет подтверждение в эталон."
    )
    correct = 0
    for i, (text, expected, why) in enumerate(FRAGMENTS):
        key = f"grade{i}"
        with st.container(border=True):
            st.write(text)
            answer = st.radio(
                "Оценка релевантности", grades, index=data.get(key), horizontal=True, key="lesson_" + key
            )
            if answer is not None:
                data[key] = grades.index(answer)
                if data[key] == expected:
                    correct += 1
                    st.success("Верно. " + why)
                else:
                    st.warning(why + " Попробуйте ещё раз.")
    st.caption(
        f"Верно — {correct} из 4. В рабочем режиме можно скрыть позиции, чтобы порядок выдачи не влиял на оценку."
    )
    return correct == len(FRAGMENTS)


def missing(data):
    st.write(PRIVATE)
    st.write(
        "В архиве есть только общая инструкция по складам. Укажите, можно ли установить точное количество, и объясните решение."
    )
    data["answerable"] = st.checkbox("Есть ответ", data.get("answerable", True), key="lesson_answer")
    if data["answerable"]:
        st.info("Инструкция не показывает остаток конкретного игрока. Снимите флажок «Есть ответ».")
        return False
    st.session_state.setdefault("lesson_reason", data.get("reason", ""))
    if st.button("Вставить пример причины"):
        data["reason"] = REASON
        st.session_state.lesson_reason = REASON
    data["reason"] = st.text_area("Причина отказа", key="lesson_reason")
    if data["reason"].strip():
        st.success(
            "При сохранении список источников останется пустым. В рабочей очереди Ctrl+S подтверждает эталон."
        )
        return True
    st.caption(
        "Если вы просто хотите вернуться к вопросу позже, используйте «Пропустить» (Ctrl+Shift+K)."
    )


def result(data):
    rows = {
        "demo-1": dict(
            question=QUESTION,
            facts=data["facts"],
            answerable=True,
            refs=[{"message_ids": ["demo-102-reply"]}],
            history="",
            status="Готово",
        ),
        "demo-2": dict(
            question=PRIVATE,
            facts=data["reason"],
            answerable=False,
            refs=[],
            history="",
            status="Готово",
        ),
    }
    st.success("Гайд пройден. Вы подготовили два учебных эталона и оценили четыре фрагмента.")
    st.write(
        "В «Статистике» нажмите «Скачать эталоны JSONL». В файл попадают только готовые записи. Раскройте примеры и сравните поля answerable и expected_sources."
    )
    for mid, row in rows.items():
        with st.expander(row["question"]):
            st.json(case(mid, row))
    st.download_button(
        "Скачать учебные эталоны JSONL", export(rows), "demo.jsonl", mime="application/x-ndjson"
    )
    st.caption(
        "В учебном файле вымышленные ID. Для оценки поиска используйте рабочую выгрузку. Оценки с фрагментами скачиваются отдельно и могут содержать личные данные."
    )


def leave():
    st.query_params.pop("guide", None)


def guide(grades):
    data = st.session_state.setdefault("lesson_data", {"step": 0})
    step = data["step"]
    with st.sidebar:
        st.subheader("Гайд по разметке")
        for i, title in enumerate(STEPS):
            if i == step:
                st.info(f"{i+1}. {title}")
            else:
                st.write(("✓ " if i < step else f"{i+1}. ") + title)
        st.button("Начать заново", on_click=reset, width="stretch")
        st.button("К рабочей очереди", width="stretch", on_click=leave)
    st.caption("FOXHOLE  /  ТРЕНИРОВКА  ·  Примеры вымышлены. Рабочая база не меняется.")
    st.progress((step + 1) / len(STEPS), text=f"Шаг {step+1} из {len(STEPS)}")
    st.header(STEPS[step])
    lessons = (choose, evidence, lambda d: grading(d, grades), missing, result)
    ready = lessons[step](data)
    st.divider()
    back, forward = st.columns(2)
    if back.button("← Назад", disabled=step == 0):
        data["step"] -= 1
        st.rerun()
    if step < len(STEPS) - 1:
        label = "Готово и далее" if step == 3 else "Далее →"
        if forward.button(label, type="primary", disabled=not ready):
            data["step"] += 1
            st.rerun()
    else:
        forward.button("Перейти к разметке", type="primary", on_click=leave)
