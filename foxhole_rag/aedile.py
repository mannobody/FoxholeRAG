import re

import aiohttp


AEDILE_URL = "http://127.0.0.1:8765"
AEDILE_SOURCE = "https://github.com/olted/aedilebot"
AEDILE_EN = re.compile(
    r"how (?:many|much) (?P<weapon>.+?) to (?P<operation>kill|destroy|disable|dehusk) (?P<target>.+)",
    re.IGNORECASE,
)
AEDILE_RU = re.compile(
    r"сколько (?:нужно )?(?P<weapon>.+?)(?: нужно)?(?:,? чтобы| для того,? чтобы| для) "
    r"(?P<operation>уничтожить|уничтожения|убить|убийства|сломать|вывести из строя) (?P<target>.+)",
    re.IGNORECASE,
)


async def aedile_answer(session, url, question):
    """Return a calculator reply for explicit Foxhole hit-count questions."""
    if not url or len(question) > 400:
        return None
    question = " ".join(question.split()).rstrip("?.!")
    match = AEDILE_EN.fullmatch(question)
    russian = match is None
    match = match or AEDILE_RU.fullmatch(question)
    if not match:
        return None

    payload = match.groupdict()
    operation = payload["operation"].casefold()
    if russian:
        payload["weapon"] = re.sub(r"^(?:снарядов|выстрелов)\s+", "", payload["weapon"], flags=re.I)
        payload["weapon"] = re.sub(r"(\d+(?:[.,]\d+)?)\s*мм\b", r"\1mm", payload["weapon"], flags=re.I)
    if operation == "вывести из строя":
        operation = "disable"
    payload["operation"] = operation if operation in {"disable", "dehusk"} else "kill"

    try:
        async with session.post(
            url.rstrip("/") + "/calculate",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=3),
            allow_redirects=False,
        ) as response:
            response.raise_for_status()
            result = await response.json()
        answer, version = result["answer"], result["game_version"]
        if not isinstance(answer, str) or not answer.strip() or not isinstance(version, str) or not version:
            raise ValueError("Invalid Aedile reply")
    except (aiohttp.ClientError, TimeoutError, ValueError, KeyError, TypeError):
        if russian:
            return "Игровой калькулятор Aedile сейчас недоступен. Попробуйте позже."
        return "The Aedile game calculator is currently unavailable. Try again later."

    label = "данные игры" if russian else "game data"
    return f"{answer}\n\n[Aedile]({AEDILE_SOURCE}) · {label} {version}"
