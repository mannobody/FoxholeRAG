"""Index local Foxhole Wiki notes or a MediaWiki XML export in Qdrant."""

import argparse
import bz2
import gzip
from itertools import islice
import json
from pathlib import Path
import re
import textwrap
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen
import uuid
import xml.etree.ElementTree as ET

from foxhole_rag.wiki_scope import is_wiki_translation


COLLECTION = "foxhole_wiki_qwen3_06b"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"
WIKI_ROOT = "https://foxhole.wiki.gg/wiki/"
VEHICLE_FIELDS = {
    "vehicle_hp": "Health (HP)",
    "armour_hp": "Armour (HP)",
    "crew": "Crew",
    "passengers": "Passengers",
    "slots": "Inventory slots",
    "fueltype": "Fuel type",
    "fuelcap": "Fuel capacity (L)",
    "speed": "Road speed",
    "offspeed": "Off-road speed",
    "waterspeed": "Water speed",
}
VEHICLE_FACTIONS = {"Col": "Colonial", "War": "Warden", "Both": "Both"}


def json_request(url, data=None, method=None):
    request = Request(
        url,
        data=None if data is None else json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
        method=method,
    )
    with urlopen(request, timeout=120) as response:
        return json.load(response)


def vehicle_record(document, title):
    for template in document.filter_templates(recursive=False):
        name = template.name.strip().replace("_", " ").casefold()
        if name == "vehicle infobox":
            break
    else:
        return None

    fields = {
        param.name.strip(): " ".join(param.value.strip_code(normalize=True).split())
        for param in template.params
    }
    vehicle_name = fields.get("name") or title
    vehicle_class = fields.get("type", "")
    faction = VEHICLE_FACTIONS.get(fields.get("faction"), "")
    summary = [vehicle_name]
    if vehicle_class:
        summary.append(f"Class: {vehicle_class}")
    if faction:
        summary.append(f"Faction: {faction}")
    stats = {key: fields[key] for key in VEHICLE_FIELDS if fields.get(key)}
    summary.extend(f"{VEHICLE_FIELDS[key]}: {value}" for key, value in stats.items())
    weapons = [
        value for key, value in fields.items()
        if value and re.fullmatch(r"A\d+_ArmamentName", key)
    ]
    if weapons:
        summary.append("Armament: " + ", ".join(weapons))
    quoted_name = re.search(r'“([^”]+)”|"([^"]+)"', vehicle_name)
    names = [vehicle_name, title]
    if quoted_name:
        names.extend([vehicle_name[:quoted_name.start()].strip(), quoted_name[1] or quoted_name[2]])
    return {
        "title": f"{title} — Vehicle Infobox",
        "record_type": "vehicle_infobox",
        "article_title": title,
        "vehicle_name": vehicle_name,
        "vehicle_name_key": vehicle_name.casefold(),
        "vehicle_aliases": sorted({name.casefold() for name in names if name}),
        "vehicle_class": vehicle_class.casefold(),
        "vehicle_faction": faction.casefold(),
        "vehicle_stats": stats,
        "vehicle_armament": weapons,
        "vehicle_variants": [name.strip() for name in fields.get("variants", "").split(",") if name.strip()],
        "text": ". ".join(summary) + ".",
    }


def export_records(path, vehicles_only=False):
    try:
        import mwparserfromhell
    except ImportError as error:
        raise SystemExit("Для разбора XML нужен пакет mwparserfromhell.") from error

    open_export = {".gz": gzip.open, ".bz2": bz2.open}.get(path.suffix, open)
    with open_export(path, "rb") as file:
        events = ET.iterparse(file, events=("start", "end"))
        _, root = next(events)
        for event, page in events:
            if event != "end" or page.tag.rsplit("}", 1)[-1] != "page":
                continue
            title = page.findtext("{*}title")
            is_article = page.findtext("{*}ns") == "0" and page.find("{*}redirect") is None
            revisions = page.findall("{*}revision") if is_article and title else []
            if revisions:
                revision = max(revisions, key=lambda node: node.findtext("{*}timestamp", default=""))
                revision_id = revision.findtext("{*}id", default="")
                source = revision.findtext("{*}text", default="")
                url = WIKI_ROOT + quote(title.replace(" ", "_"), safe="/")
                metadata = {"url": url, "revision": revision_id}
                document = mwparserfromhell.parse(source)
                vehicle = vehicle_record(document, title)
                if vehicle:
                    yield {**metadata, **vehicle}
                if not vehicles_only:
                    for section in document.get_sections(flat=True):
                        headings = section.filter_headings(recursive=False)
                        heading = headings[0].title.strip_code().strip() if headings else ""
                        if headings:
                            section.remove(headings[0])
                        text = section.strip_code(normalize=True).strip()
                        if text:
                            yield {
                                **metadata,
                                "title": f"{title} — {heading}" if heading else title,
                                "text": text,
                            }
            root.remove(page)


def wiki_chunks(path, vehicles_only=False):
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as file:
            yield from record_chunks((json.loads(line) for line in file if line.strip()), "notes")
    else:
        yield from record_chunks(export_records(path, vehicles_only), "xml")


def section_chunks(text, combine):
    current = ""
    for paragraph in re.split(r"\n\s*\n", text):
        lines = textwrap.wrap(" ".join(paragraph.split()), width=720)
        for line in lines:
            if not combine:
                yield line
                continue
            if current and len(current) + len(line) + 1 > 720:
                yield current
                current = ""
            current = f"{current}\n{line}" if current else line
    if current:
        yield current


def record_chunks(records, origin):
    offsets = {}
    for record in records:
        url = record["url"]
        if not re.fullmatch(r"https://foxhole\.wiki\.gg/wiki/[^\s()<>]+", url):
            raise ValueError(f"Invalid Foxhole Wiki URL: {url}")
        if is_wiki_translation(record):
            continue
        record = {**record, "source": "foxhole_wiki", "license": "CC BY-SA 4.0"}
        if record.get("record_type") == "vehicle_infobox":
            yield str(uuid.uuid5(uuid.NAMESPACE_URL, f"{url}#vehicle-infobox")), record
            continue
        for chunk in section_chunks(record["text"], origin == "mediawiki_html"):
            offset = offsets.get(url, 0)
            offsets[url] = offset + 1
            point_id = uuid.uuid5(uuid.NAMESPACE_URL, f"{url}#{origin}:{offset}")
            yield str(point_id), {**record, "text": chunk}


def wiki_collection(qdrant):
    collection = f"{qdrant.rstrip('/')}/collections/{COLLECTION}"
    try:
        json_request(collection)
    except HTTPError as error:
        if error.code != 404:
            raise
        json_request(collection, {"vectors": {"size": 1024, "distance": "Cosine"}}, "PUT")

    return collection


def upsert_chunks(points, collection, ollama):
    points = iter(points)
    count = 0
    while batch := list(islice(points, 32)):
        result = json_request(
            f"{ollama.rstrip('/')}/api/embed",
            {"model": EMBEDDING_MODEL, "input": [f"{r['title']}\n{r['text']}" for _, r in batch]},
        )
        payload = [
            {"id": point_id, "vector": vector, "payload": data}
            for (point_id, data), vector in zip(batch, result["embeddings"], strict=True)
        ]
        json_request(f"{collection}/points?wait=true", {"points": payload}, "PUT")
        count += len(batch)
    return count


def index_wiki(path, qdrant, ollama, vehicles_only=False):
    count = upsert_chunks(wiki_chunks(path, vehicles_only), wiki_collection(qdrant), ollama)
    if not count:
        raise ValueError(f"В {path} нет текстовых фрагментов Foxhole Wiki")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="JSONL, MediaWiki XML, XML.GZ, or XML.BZ2")
    parser.add_argument("--qdrant", default="http://127.0.0.1:6333")
    parser.add_argument("--ollama", default="http://127.0.0.1:11436")
    parser.add_argument("--vehicles-only", action="store_true", help="Index only vehicle infoboxes from XML")
    args = parser.parse_args()
    if args.vehicles_only and args.source.suffix == ".jsonl":
        parser.error("--vehicles-only requires a MediaWiki XML export")
    print(f"{COLLECTION}: {index_wiki(args.source, args.qdrant, args.ollama, args.vehicles_only)} фрагментов")
