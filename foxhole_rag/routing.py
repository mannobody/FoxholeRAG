"""Recognize named entities and route vehicle questions to Wiki cards."""

import asyncio
from itertools import product
import re

from foxhole_rag.sources import source_title


CALLAHAN_CLARIFICATION = {
    "ru": "Ты про Иэна Каллахана (персонажа), клан Каллаханов, регион Callahan’s Passage или линкор Callahan?",
    "en": "Do you mean Iain Callahan (the character), the Callahan clan, Callahan’s Passage (the region), or the Callahan battleship?",
}
CALLAHAN_NAME = re.compile(r"\b(?:каллахан(?:а|у|е|ом|ов)?|callahan)\b")
CALLAHAN_BATTLESHIP_TITLES = ("Callahan", "Callahan (Battleship)", "Callahan (Battleship) — General Info")
CALLAHAN_SENSES = (
    (r"\b(?:и[эе]н\w*|ай[эе]н\w*|iain|персонаж\w*|(?:историческ\w* )?личност\w*|архонт\w*|character|archon)\b",
     ("Characters — Iain Callahan",)),
    (r"\b(?:клан\w*|род|clan)\b", ("Characters — Callahan Clan",)),
    (r"\b(?:регион\w*|карт\w*|пассаж\w*|passage|region|map)\b",
     ("Callahan's Passage", "Callahan's Passage — Map")),
    (r"\b(?:линкор\w*|корабл\w*|battleship|ship)\b", CALLAHAN_BATTLESHIP_TITLES),
)
WIKI_QUERY_HINTS = {
    "Characters — Iain Callahan": "Iain Callahan biography and role in the history of the Wardens",
}
VEHICLE_CLASSES = {
    "battleship": r"линкор\w*|battleships?",
    "destroyer": r"эсмин\w*|destroyers?",
    "light frigate": r"фрегат\w*|(?:light )?frigates?",
    "submarine": r"подлод\w*|подводн\w+ лод\w*|submarines?",
    "gunboat": r"канонерк\w*|ганбоут\w*|gunboats?",
    "aircraft carrier": r"авианос\w*|aircraft carriers?",
    "battle tank": r"бт|боев\w+ танк\w*|battle tanks?",
    "super tank": r"супертанк\w*|super tanks?",
    "light tank": r"л[её]гк\w+ танк\w*|light tanks?",
    "tankette": r"танкет\w*|tankettes?",
    "armoured car": r"бронеавтомобил\w*|бронемашин\w*|armou?red cars?",
    "truck": r"грузовик\w*|trucks?",
}
VEHICLE_FACTION_PATTERNS = {
    "colonial": r"колони(?:я|и|й|ю|ями|ям|ях|ей)|колониал\w*|колониальн\w*|colonials?",
    "warden": r"варден\w*|warden(?:s|s')?",
}
VEHICLE_CLARIFICATION = {
    "ru": "Какую модель ты имеешь в виду?",
    "en": "Which model do you mean?",
}
ROCKET_DESCRIPTOR = r"ракетн\w*|rocket"
ROCKET_TANKETTE = re.compile(rf"\b(?:{ROCKET_DESCRIPTOR})\s+(?:{VEHICLE_CLASSES['tankette']})\b")
ROCKET_MODEL_NAME = re.compile(r"\brocket\b", re.IGNORECASE)
VEHICLE_SPEC_REQUEST = re.compile(
    r"^(?:(?:дай|напиши|покажи)\s+)?(?:характеристик[аи]|ттх)\s+"
    r"|^какие характеристики\s+|^(?:show(?: me)?\s+)?(?:specs|specifications)\s+"
    r"|^what are the (?:specs|specifications)\s+"
)
VEHICLE_VARIANT_REQUEST = re.compile(
    r"^(?:(?:какие(?: бывают| есть)?|перечисли|список)\s+)?(?:виды|варианты|разновидности|модификации)(?:\s+есть)?\s+"
    r"|^(?:what are the |show me the |list the )?(?:variants|versions)\s+"
)
VEHICLE_NAME_PREFIX = re.compile(r"^(?:(?:у|of|for|танка?|танку|грузовика?|грузовику)\s+)+")
# Model names cross-checked against Virulent's glossary (lines 93–114) and the Wiki.
VEHICLE_SLANG = {
    "Silverhand - Mk. IV": ("сильверхэнд", "сильверхэнда", "silverhand", "svh"),
    "85K-b “Falchion”": ("мпт", "mpt", "фальшион"),
    "Noble Widow MK. XIV": ("вдова", "widow", "htd"),
    "King Spire Mk. I": ("чайник",),
    "King Gallant Mk. II": ("утюг",),
    "HC-7 “Ballista”": ("балиста", "баллиста"),
    "Silverhand Chieftain - Mk. VI": ("чифтейн",),
    "Dunne Transport": ("дюна", "дюны", "дюн", "dunne"),
    "R-1 Hauler": ("хаулер",),
    "85K-a “Spatha”": ("спата", "спаты", "спате", "спату", "спатой", "спатою"),
}
VEHICLE_SLANG_CHARS = str.maketrans({"ь": None, "э": "е", "ё": "е"})
VEHICLE_SLANG_TITLES = {
    name.translate(VEHICLE_SLANG_CHARS): title
    for title, names in VEHICLE_SLANG.items()
    for name in names
}
VEHICLE_LOCAL_ALIASES = {
    "каллахан": "callahan",
    "титан": "titan",
}
RUSSIAN_NAME_ENDINGS = re.compile(r"(?:ом|а|у|е)$")
COMPARISON_PATTERNS = tuple(map(re.compile, (
    r"чем (.+?) отлича(?:ется|ются) от (.+)",
    r"чем отлича(?:ется|ются) (.+?) от (.+)",
    r"(?:(?:в ч[её]м|какая) разница между|сравни(?:те)?|сравнение) (.+?) (?:и|с|со) (.+)",
    r"(?:(?:what(?:'s| is) the )?difference between|compare) (.+?) (?:and|with|to|against) (.+)",
    r"how (?:does|do) (.+?) differ from (.+)",
    r"(?:(?:compare|сравни(?:те)?) )?(.+?) (?:vs\.?|versus|против) (.+)",
)))
NAME_PAIR = re.compile(r"(.+?) (?:и|and|/) (.+)")
VEHICLE_CLASS_PREFIX = re.compile(
    r"^(?:the\s+)?(?P<type>" + "|".join(VEHICLE_CLASSES.values()) + r")\s+"
)


def comparison_operands(question):
    normalized = " ".join(question.casefold().split()).rstrip(".?!")
    for pattern in COMPARISON_PATTERNS:
        match = pattern.fullmatch(normalized)
        if match:
            return match.groups(), True
    names = NAME_PAIR.fullmatch(normalized)
    return (names.groups() if names else ()), False


def unquote_name(name):
    name = name.strip()
    if name.startswith(("«", "“", '"')) and name.endswith(("»", "”", '"')):
        return name[1:-1].strip()
    return name


async def comparison_candidates(session, operand, vehicle_cards):
    operand = unquote_name(operand)
    prefix = VEHICLE_CLASS_PREFIX.match(operand)
    name = operand[prefix.end():] if prefix else operand.removeprefix("the ")
    name = unquote_name(name)
    title = VEHICLE_SLANG_TITLES.get(name.translate(VEHICLE_SLANG_CHARS))
    alias = VEHICLE_LOCAL_ALIASES.get(name) or VEHICLE_LOCAL_ALIASES.get(RUSSIAN_NAME_ENDINGS.sub("", name), name)
    filters = {"article_title": title} if title else {"vehicle_aliases": alias}
    if prefix:
        filters.update(vehicle_query(prefix["type"]))
    return await vehicle_cards(session, filters)


async def resolve_vehicle_comparison(session, operands, vehicle_cards):
    left, right = await asyncio.gather(*(comparison_candidates(session, operand, vehicle_cards) for operand in operands))
    pairs = [(a, b) for a, b in product(left, right) if a["article_title"] != b["article_title"]]
    if len(pairs) == 1:
        return "", pairs[0]
    if not pairs:
        return "", ()
    same_class = [(a, b) for a, b in pairs if a["vehicle_class"] and a["vehicle_class"] == b["vehicle_class"]]
    if len(same_class) == 1:
        return "", same_class[0]

    ru = bool(re.search(r"[а-яё]", " ".join(operands)))
    options = same_class or pairs
    if len(options) > 4:
        return ("Укажи полные названия двух моделей." if ru else "Please specify both full model names."), ()
    labels = [f"{a['article_title']} / {b['article_title']}" for a, b in options]
    prompt = "Какие модели сравнить? Укажи оба названия." if ru else "Which models should I compare? Give both names."
    return prompt + "\n" + "\n".join(f"- {label}" for label in labels), ()


def vehicle_query(question):
    normalized = question.casefold()
    if re.search(r"\b(?:список|вс[её]|всех|перечисл\w*|сравн\w*|отлич\w*|list|all|compar\w*|versus|vs)\b", normalized):
        return {}
    classes = [name for name, pattern in VEHICLE_CLASSES.items() if re.search(rf"\b(?:{pattern})\b", normalized)]
    factions = [
        name for name, pattern in VEHICLE_FACTION_PATTERNS.items()
        if re.search(rf"\b(?:{pattern})\b", normalized)
    ]
    if len(classes) != 1 or len(factions) > 1:
        return {}
    filters = {"vehicle_class": classes[0]}
    if factions:
        filters["vehicle_faction"] = factions[0]
    return filters


def resolve_callahan(question, history):
    previous = history[-1]["content"] if history and history[-1]["role"] == "assistant" else ""
    pending = previous in CALLAHAN_CLARIFICATION.values()
    normalized = question.casefold()
    named = bool(CALLAHAN_NAME.search(normalized))
    if not pending and not named:
        return "", ()

    if not named:
        # Accept a short choice after the question. Other requests use normal retrieval.
        choice = re.sub(r"^(?:(?:про|о|об|the|about)\s+)+", "", normalized).rstrip(" .!?")
        matches = [titles for pattern, titles in CALLAHAN_SENSES if re.fullmatch(pattern, choice)]
        return "", matches[0] if len(matches) == 1 else ()

    who = re.match(r"^(?:кто такой|who (?:is|was))\s+(\w+)", normalized)
    if who and CALLAHAN_NAME.fullmatch(who[1]):
        return "", CALLAHAN_SENSES[0][1]
    matches = [titles for pattern, titles in CALLAHAN_SENSES if re.search(pattern, normalized)]
    if len(matches) == 1:
        return "", matches[0]
    if not matches:
        if re.search(r"\b(?:где находится|where is)\b", normalized):
            return "", CALLAHAN_SENSES[2][1]
        if re.search(r"\b(?:чем вооруж[её]н|вооружение|armament)\b", normalized):
            return "", CALLAHAN_SENSES[3][1]
    language = "ru" if re.search(r"[а-яё]", normalized) else "en"
    return CALLAHAN_CLARIFICATION[language], ()


def rocket_tankette(cards):
    rockets = [card for card in cards if ROCKET_MODEL_NAME.search(card["vehicle_name"])]
    return rockets[0] if len(rockets) == 1 else None


async def find_vehicle(session, question, history, vehicle_cards):
    normalized = question.casefold().strip()
    filters = vehicle_query(question)
    pending = (
        len(history) >= 2
        and history[-1]["role"] == "assistant"
        and history[-2]["role"] == "user"
        and history[-1]["content"].startswith(tuple(VEHICLE_CLARIFICATION.values()))
    )
    if not filters and pending:
        choice = re.sub(r"^(?:(?:про|о|об|the|about)\s+)+", "", normalized).strip(" .!?«»\"")
        previous_filters = vehicle_query(history[-2]["content"])
        if previous_filters and choice:
            cards = await vehicle_cards(session, previous_filters)
            named = [
                card for card in cards
                if choice in (
                    card["vehicle_name"].casefold(), card["article_title"].casefold(),
                    *card.get("vehicle_aliases", ()),
                )
            ]
            if len(named) == 1:
                return "", named[0]
            if previous_filters["vehicle_class"] == "tankette" and re.fullmatch(ROCKET_DESCRIPTOR, choice):
                rocket = rocket_tankette(cards)
                if rocket:
                    return "", rocket

    variant_request = VEHICLE_VARIANT_REQUEST.match(normalized)
    name_request = variant_request or (VEHICLE_SPEC_REQUEST.match(normalized) if not filters else None)
    if name_request:
        name = VEHICLE_NAME_PREFIX.sub("", normalized[name_request.end():]).strip(" .!?«»\"")
        if name:
            title = VEHICLE_SLANG_TITLES.get(name.translate(VEHICLE_SLANG_CHARS))
            lookup = {"article_title": title} if title else {"vehicle_aliases": name}
            cards = await vehicle_cards(session, lookup)
            if not cards:
                cards = await vehicle_cards(session, {"vehicle_name_key": name})
            if len(cards) == 1:
                return "", cards[0]
    if not filters or variant_request:
        return "", None
    cards = await vehicle_cards(session, filters)
    faction = filters.get("vehicle_faction")
    if not cards and faction and VEHICLE_SPEC_REQUEST.match(normalized.strip()):
        class_cards = await vehicle_cards(session, {"vehicle_class": filters["vehicle_class"]})
        cards = [card for card in class_cards if card["vehicle_faction"] == "both"]
        other_faction = "colonial" if faction == "warden" else "warden"
        sample = next((card for card in class_cards if card["vehicle_faction"] == other_faction), None)
        if not cards and sample:
            title, url = source_title(sample, "")
            vehicle_class = filters["vehicle_class"].title()
            if re.search(r"[а-яё]", normalized):
                factions = {"warden": "варденов", "colonial": "колониалов"}
                answer = f"В карточках Foxhole Wiki нет техники класса **{vehicle_class}** у {factions[faction]}."
                example = f"**{sample['vehicle_name']}** относится к технике {factions[other_faction]}"
            else:
                answer = f"The Foxhole Wiki index has no **{vehicle_class}** for the {faction.title()} faction."
                example = f"**{sample['vehicle_name']}** belongs to the {other_faction.title()} faction"
            return f"{answer} {example}. [{title}]({url})", None
    named = [
        card for card in cards
        if any(
            re.search(rf"(?<!\w){re.escape(name)}(?!\w)", normalized)
            for name in card.get("vehicle_aliases", [card["vehicle_name"].casefold()])
        )
    ]
    if len(named) == 1:
        return "", named[0]
    if filters["vehicle_class"] == "tankette" and ROCKET_TANKETTE.search(normalized):
        rocket = rocket_tankette(cards)
        if rocket:
            return "", rocket
    if len(cards) == 1:
        return "", cards[0]
    if 1 < len(cards) <= 10:
        language = "ru" if re.search(r"[а-яё]", normalized) else "en"
        options = ", ".join(card["vehicle_name"] for card in cards)
        return f"{VEHICLE_CLARIFICATION[language]} {options}.", None
    return "", None
