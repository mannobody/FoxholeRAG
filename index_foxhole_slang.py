"""Build and optionally index cards for the local export of Steam guide 2794582818."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.error import HTTPError
from uuid import NAMESPACE_URL, uuid5

from foxhole_rag.retrieval import alias_key
from index_foxhole_wiki import json_request, upsert_chunks


SOURCE = Path("data/raw/virulents_slang_18_09_2026.txt")
SOURCE_SHA256 = "92a15b0f5d133ee52173a1f6982f9df06309a01c148d3152aa51d4fe6b76d773"
GUIDE = "https://steamcommunity.com/sharedfiles/filedetails/?id=2794582818"
COLLECTION = "foxhole_slang_qwen3_06b"
SECTIONS = {1, 2, 11, 28, 39, 53, 58, 75, 88, 116, 131, 141, 151}
WEAPON_SUBSECTIONS = {2, 11, 28, 39, 53}
CONTINUATIONS = {21, 85, 135, 138}
SEPARATOR = re.compile(r"\s*—\s*|\s*-\s+")

# Use the supplied export's line numbers for editorial splits and clarifications.
EDITED_ENTRIES = {
    19: (
        ("Бейн", "ПТ РПГ колонистов под снаряды AP/RPG."),
        ("Веном", "ПТ РПГ колонистов под снаряды AP/RPG."),
        ("Карникс", "Лаунчер под снаряды AP/RPG, добавленный в обновлении 60."),
    ),
    34: (
        ("Фраги/Осколочные гранаты", "Общее название осколочных гранат. У варденов это Харпа, у колонистов — Бомбмастон."),
        ("Харпа", "Варденская осколочная граната."),
        ("Бомбмастон", "Колонистская осколочная граната."),
    ),
    61: (
        ("Металлолом/Salvage/сальвага/скрап/scrap", "Из скрапа (металлолома) на перерабатывающем заводе (Refinery) можно получить бматы (Basic Materials), дизель и ематы."),
    ),
    92: (
        ("Бронеавтомобиль/АЦ/Ацешка/Armored Car", "Лёгкая бронемашина. В словаре выделены варианты ATAC, HAC, TAC, Бонвагон, FAC и GAC."),
        ("ATAC/АТАС", "Колонистский бронеавтомобиль с противотанковым ружьём."),
        ("HAC", "Варденский бронеавтомобиль с 40-мм орудием."),
        ("TAC/ТАС", "Варденская гусеничная версия бронеавтомобиля."),
        ("Бонвагон", "Варденский бронеавтомобиль с гранатомётом, стреляющим по дуге."),
        ("FAC", "Варденский бронеавтомобиль с огнемётом."),
        ("GAC", "Варденский бронеавтомобиль с тремольным гранатомётом."),
    ),
    93: (
        ("King Spire Mk. I/Чайник/Скаут-танк", "Варденский лёгкий разведывательный танк."),
        ("King Gallant Mk. II/Утюг/Gallant Mk. II", "Модификация варденского разведывательного танка с 30-мм орудием."),
    ),
    96: (
        ("HC-7 Ballista/Балиста/Баллиста", "Штурмовой осадный танк с орудием 250 мм."),
        ("Silverhand Chieftain/Чифтейн", "Штурмовой осадный танк с орудием 250 мм."),
    ),
    98: (
        ("Халфтрак/ХТ/HT", "Модульный полугусеничный броневик."),
        ("МХТ", "Колонистский миномётный халфтрак."),
        ("АТХТ", "Варденский противотанковый халфтрак."),
    ),
    102: (
        ("Лёгкий танк/ЛТ", "Класс лёгких танков. В словаре выделены варианты FLT, МЛТ, Кранеска и ЛТД."),
        ("FLT", "Колонистский огнемётный лёгкий танк."),
        ("МЛТ", "Варденский миномётный лёгкий танк."),
        ("Кранеска", "Колонистский лёгкий танк с форсажем."),
        ("ЛТД", "Колонистская лёгкая противотанковая САУ."),
    ),
    114: (
        ("Тяжёлый грузовик/Хеви трак/heavy truck/hevy truck", "Класс легкобронированных логистических машин с высокой и низкой передачей для буксировки."),
        ("Кнут/Cnute Cliffwrest", "Варденский тяжёлый грузовик на колёсной базе."),
        ("Таурин/AU-A150 Taurine Rigger/Шишига/Мотолыга", "Колонистский тяжёлый грузовик."),
    ),
    121: (
        ("Раптура/Ruptura", "Колонистское стационарное орудие, 75 мм."),
        ("Старбрейкер/Starbreaker", "Варденское стационарное орудие, 94,5 мм."),
    ),
    143: (
        ("Десантный корабль/Лэндинг шип", "Класс кораблей для высадки. В словаре как пример указан Лонгхук с точкой возрождения."),
        ("Лонгхук/Longhook", "Десантный корабль с точкой возрождения."),
    ),
    147: (
        ("Фрегат/Фриг", "Класс средних боевых кораблей. В словаре указан Блэкстил."),
        ("Блэкстил/Blacksteele", "Корабль класса фрегат."),
    ),
}
NAMES = {
    42: "Бинокль/глаз/глаза",
    62: "Бматы/Bmats/Basic Materials",
    67: "Бетон/Конкрит/конк",
    81: "База-бункер/Bunker Base/ББ/ББшка/Бобка",
    86: "Наблюдательная башня/Observation Tower/ОBS/OBS",
    89: "Строительная машина/ЦВ/СV/CV",
    90: "Флэтбэд/Пакмул/BMS - Packmule Flatbed",
    94: "РСЗО/MLRS/MRLS",
    97: "Скорпион/IST/Infantry Support Tank",
    130: "Болт/Стига/Стиган/Stygian",
    136: "Курф/QRF/курфануть/курфить",
    140: "Грязная броня",
    145: "Линкор/BS/БC/БС/Баттл шип",
    162: "Принтер/Большой принтер/Малый принтер",
}

# Relations refer to the primary name, which is resolved to a stable point ID below.
RELATIONS = {
    "Металлолом": {"перерабатывается в": ("Бматы", "Дизель", "Ематы")},
    "Бматы": {"производятся из": ("Металлолом",)},
    "King Gallant Mk. II": {"модификация": ("King Spire Mk. I",)},
    "Фраги": {"варианты": ("Харпа", "Бомбмастон")},
    "Бронеавтомобиль": {"варианты": ("ATAC", "HAC", "TAC", "Бонвагон", "FAC", "GAC")},
    "Халфтрак": {"варианты": ("МХТ", "АТХТ")},
    "Лёгкий танк": {"варианты": ("FLT", "МЛТ", "Кранеска", "ЛТД")},
    "Тяжёлый грузовик": {"модели": ("Кнут", "Таурин")},
    "Десантный корабль": {"модели": ("Лонгхук",)},
    "Фрегат": {"модели": ("Блэкстил",)},
}


def cards(source):
    lines = source.read_text(encoding="utf-8").splitlines()
    # The editorial overrides refer to line numbers in this revision.
    if sha256("\n".join(lines).encode("utf-8")).hexdigest() != SOURCE_SHA256:
        raise ValueError(f"{source}: текст словаря изменился, нужно сверить номера строк в разметке")
    section = []
    records = []
    for number, line in enumerate(lines, 1):
        line = line.strip()
        if not line or number in CONTINUATIONS:
            continue
        if number in SECTIONS:
            heading = "Медицинское снаряжение" if number == 53 else line
            section = [section[0], heading] if number in WEAPON_SUBSECTIONS else [heading]
            continue
        end = number + 1 if number + 1 in CONTINUATIONS else number
        entries = EDITED_ENTRIES.get(number)
        if entries is None:
            if number == 77:
                entries = (("Структуры игроков", line),)
            else:
                names, definition = SEPARATOR.split(line, maxsplit=1)
                if end != number:
                    definition += " " + lines[end - 1].strip()
                entries = ((NAMES.get(number, names), definition),)
        for names, definition in entries:
            title, *aliases = (word.strip() for word in names.split("/"))
            point_id = str(uuid5(NAMESPACE_URL, f"{GUIDE}#term:{alias_key(title)}"))
            records.append((point_id, {
                "record_type": "slang_term",
                "source": source.as_posix(),
                "url": GUIDE,
                "section": section,
                "lines": [number, end],
                "title": title,
                "aliases": aliases,
                "alias_keys": sorted({alias_key(name) for name in [title, *aliases]}),
                "definition": definition,
                "text": f"{title} ({', '.join(aliases)}) — {definition}" if aliases else f"{title} — {definition}",
            }))
    ids = {data["title"]: point_id for point_id, data in records}
    if len(ids) != len(records) or len(set(ids.values())) != len(records):
        raise ValueError("Повторяющиеся идентификаторы словарных карточек")
    for point_id, data in records:
        data["relations"] = [
            {"type": relation, "target_id": ids[target]}
            for relation, targets in RELATIONS.get(data["title"], {}).items()
            for target in targets
        ]
        yield point_id, data


def index_cards(records, qdrant, ollama):
    collection = f"{qdrant.rstrip('/')}/collections/{COLLECTION}"
    try:
        json_request(collection)
    except HTTPError as error:
        if error.code != 404:
            raise
        json_request(collection, {"vectors": {"size": 1024, "distance": "Cosine"}}, "PUT")
    return upsert_chunks(records, collection, ollama)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Output JSONL")
    parser.add_argument("--source", type=Path, default=SOURCE, help="Local text export in the original line order")
    parser.add_argument("--index", action="store_true", help="Upsert cards into Qdrant")
    parser.add_argument("--qdrant", default="http://127.0.0.1:6333")
    parser.add_argument("--ollama", default="http://127.0.0.1:11436")
    args = parser.parse_args()
    records = list(cards(args.source))
    with args.output.open("w", encoding="utf-8") as file:
        for point_id, payload in records:
            file.write(json.dumps({"id": point_id, "payload": payload}, ensure_ascii=False) + "\n")
    print(f"{args.output}: {len(records)} карточек", flush=True)
    if args.index:
        print(f"{COLLECTION}: {index_cards(records, args.qdrant, args.ollama)} карточек")
