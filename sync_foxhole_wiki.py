"""Archive Foxhole Wiki, export RAG records, and optionally update Qdrant."""

import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import fcntl
import gzip
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
from threading import Lock
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
import uuid

from index_foxhole_wiki import (
    WIKI_ROOT, json_request, record_chunks, upsert_chunks, vehicle_record, wiki_collection,
)
from wiki_html import html_sections


API_URL = "https://foxhole.wiki.gg/api.php"
USER_AGENT = "FoxholeRAG/1.0 (local research mirror; MediaWiki Action API)"
REDIRECT = re.compile(r"^\s*#redirect\s*:?\s*\[\[([^\]|]+)", re.IGNORECASE)
TAB_TRANSCLUDE = re.compile(r"<tabbertransclude\b[^>]*>(.*?)</tabbertransclude>", re.I | re.S)
EXTRACTOR_VERSION = 2
INDEX_VERSION = 2


class MediaWiki:
    def __init__(self, endpoint=API_URL, interval=0.5):
        self.endpoint = endpoint
        self.interval = interval
        self.next_request = 0.0
        self.request_lock = Lock()

    def request(self, **params):
        query = urlencode({"format": "json", "formatversion": 2, "maxlag": 5, **params})
        request = Request(f"{self.endpoint}?{query}", headers={
            "User-Agent": USER_AGENT, "Accept": "application/json", "Accept-Encoding": "gzip",
        })
        for attempt in range(5):
            with self.request_lock:
                time.sleep(max(0, self.next_request - time.monotonic()))
                self.next_request = time.monotonic() + self.interval
            retry_after = None
            reason = None
            try:
                with urlopen(request, timeout=45) as response:
                    data = response.read()
                    if response.headers.get("Content-Encoding") == "gzip":
                        data = gzip.decompress(data)
                result = json.loads(data)
                error = result.get("error")
                if not error:
                    return result
                if error["code"] not in {"maxlag", "ratelimited", "readonly"}:
                    raise RuntimeError(f"MediaWiki {params['action']}: {error['code']}: {error['info']}")
                reason = error["code"]
            except HTTPError as error:
                if error.code not in {429, 500, 502, 503, 504} or attempt == 4:
                    raise
                reason = f"HTTP {error.code}"
                retry_after = error.headers.get("Retry-After")
            except (URLError, TimeoutError) as error:
                if attempt == 4:
                    raise
                reason = str(error)
            if attempt < 4:
                delay = 2 ** (attempt + 1)
                if retry_after:
                    if retry_after.isdecimal():
                        delay = max(delay, int(retry_after))
                    else:
                        retry_time = parsedate_to_datetime(retry_after)
                        delay = max(delay, (retry_time - datetime.now(timezone.utc)).total_seconds())
                with self.request_lock:
                    self.next_request = max(self.next_request, time.monotonic() + delay)
                print(f"MediaWiki {params['action']}: {reason}; пауза {delay:.0f} с.",
                      file=sys.stderr, flush=True)
        raise RuntimeError(f"MediaWiki {params['action']}: запрос временно недоступен")

    def inventory(self):
        info = self.request(action="query", meta="siteinfo", siprop="namespaces")
        for namespace in info["query"]["namespaces"].values():
            if namespace["id"] < 0:
                continue
            params = {"action": "query", "generator": "allpages", "prop": "info",
                      "gaplimit": "max", "gapnamespace": namespace["id"]}
            while True:
                result = self.request(**params)
                yield from result.get("query", {}).get("pages", ())
                if "continue" not in result:
                    break
                params.update(result["continue"])

    def parse(self, include_source=True, **page):
        props = "text|revid|templates"
        if include_source:
            props += "|wikitext"
        return self.request(action="parse", prop=props, disableeditsection=1, disabletoc=1, **page)["parse"]

    def page_infos(self, page_ids):
        return self.request(action="query", prop="info",
                            pageids="|".join(map(str, page_ids)))["query"]["pages"]

    def page_info(self, page_id):
        return self.page_infos([page_id])[0]

    def sources(self, revision_ids):
        response = self.request(action="query", prop="revisions", rvslots="*",
                                rvprop="ids|content|contentmodel", revids="|".join(map(str, revision_ids)))
        return {
            revision["revid"]: revision["slots"]
            for page in response["query"]["pages"] for revision in page.get("revisions", ())
        }


def normalize_title(title):
    title = " ".join(title.replace("_", " ").split()).split("#", 1)[0].strip()
    return title[:1].upper() + title[1:]


def render_article(wiki, page):
    import mwparserfromhell

    source = page["wikitext"]
    title = page["title"]
    dependencies = set()

    def read_dependencies(parsed):
        dependencies.update(normalize_title(item["title"]) for item in parsed["templates"])
        for match in TAB_TRANSCLUDE.finditer(parsed["wikitext"]):
            dependencies.update(normalize_title(line.partition("|")[0])
                                for line in match[1].splitlines() if line.strip())

    def load_tab(target, _revision):
        dependencies.add(normalize_title(target))
        parsed = wiki.parse(page=target, redirects=1)
        read_dependencies(parsed)
        dependencies.add(normalize_title(parsed["title"]))
        return parsed["text"]

    read_dependencies(page)
    metadata = {"article_title": title, "wiki_page_id": page["pageid"], "revision": str(page["revid"]),
                "url": WIKI_ROOT + quote(title.replace(" ", "_"), safe="/")}
    records = [
        {**metadata, "section_path": path, "title": " — ".join((title, *path)),
         "text": "\n\n".join(paragraphs)}
        for path, paragraphs in html_sections(page["text"], load_tab, (title,))
    ]
    if "{{vehicle infobox" in source.lower().replace("_", " "):
        if card := vehicle_record(mwparserfromhell.parse(source), title):
            records.insert(0, {**metadata, **card})
    return records, sorted(dependencies - {""})


def open_archive(path):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS pages (
            page_id INTEGER PRIMARY KEY, title TEXT NOT NULL, namespace INTEGER NOT NULL,
            revision INTEGER NOT NULL, redirect INTEGER NOT NULL, target TEXT,
            source BLOB NOT NULL, html BLOB, records TEXT NOT NULL, dependencies TEXT NOT NULL,
            extractor INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS pending (page_id INTEGER PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS indexed (
            collection TEXT NOT NULL, page_id INTEGER NOT NULL, generation TEXT NOT NULL,
            PRIMARY KEY (collection, page_id)
        );
    """)
    return db


def archive_plan(db, catalog, refresh):
    current = {row["page_id"]: row for row in db.execute(
        "SELECT page_id, title, namespace, revision, redirect, dependencies, extractor FROM pages"
    )}
    removed = current.keys() - catalog.keys()
    changed = {
        page_id for page_id, page in catalog.items()
        if page_id not in current or (
            page["title"], page["ns"], page["lastrevid"], int(page.get("redirect", False))
        ) != tuple(current[page_id][key] for key in ("title", "namespace", "revision", "redirect"))
    }
    dirty = set(changed)
    reverse_dependencies = defaultdict(set)
    for page_id, row in current.items():
        for title in json.loads(row["dependencies"]):
            reverse_dependencies[title].add(page_id)
    titles = [current[key]["title"] for key in (changed & current.keys()) | removed]
    titles.extend(catalog[key]["title"] for key in changed)
    queue = deque(map(normalize_title, titles))
    seen = set(queue)
    while queue:
        for page_id in reverse_dependencies[queue.popleft()]:
            if page_id in catalog:
                dirty.add(page_id)
                title = normalize_title(catalog[page_id]["title"])
                if title not in seen:
                    queue.append(title)
                    seen.add(title)
    dirty.update(
        page_id for page_id, page in catalog.items()
        if is_article(page) and (refresh or
                                 (page_id in current and current[page_id]["extractor"] != EXTRACTOR_VERSION))
    )
    return dirty, removed


def is_article(page):
    return page["ns"] == 0 and not page.get("redirect") and page.get("contentmodel") == "wikitext"


def store_page(db, page, slots, html=None, records=(), dependencies=()):
    source = slots.get("main", {}).get("content", "")
    redirect = bool(page.get("redirect"))
    match = REDIRECT.match(source) if redirect else None
    with db:
        db.execute("INSERT OR REPLACE INTO pages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (
            page["pageid"], page["title"], page["ns"], page["lastrevid"], redirect,
            normalize_title(match[1]) if match else None,
            gzip.compress(json.dumps(slots, ensure_ascii=False).encode()),
            gzip.compress(html.encode()) if html is not None else None,
            json.dumps(records, ensure_ascii=False), json.dumps(dependencies), EXTRACTOR_VERSION,
        ))
        db.execute("DELETE FROM pending WHERE page_id = ?", (page["pageid"],))


def sync_archive(db, wiki, refresh=False, workers=2):
    catalog = {page["pageid"]: page for page in wiki.inventory() if page["lastrevid"]}
    if not any(is_article(page) for page in catalog.values()):
        raise RuntimeError("Каталог MediaWiki не содержит статей; архив сохранён.")
    stale = [
        page_id for page_id, revision in db.execute("SELECT page_id, revision FROM pages")
        if page_id in catalog and catalog[page_id]["lastrevid"] < revision
    ]
    for offset in range(0, len(stale), 50):
        for page in wiki.page_infos(stale[offset:offset + 50]):
            if page.get("lastrevid"):
                catalog[page["pageid"]] = page
    dirty, removed = archive_plan(db, catalog, refresh)
    with db:
        db.executemany("INSERT OR IGNORE INTO pending VALUES (?)", ((key,) for key in dirty))
    queue = [catalog[key] for (key,) in db.execute("SELECT page_id FROM pending ORDER BY page_id") if key in catalog]
    articles = [page for page in queue if is_article(page)]
    sources = [page for page in queue if not is_article(page)]
    print(f"Каталог: {len(catalog)} страниц. HTML к обновлению: {len(articles)}. Остальные исходники: {len(sources)}.",
          flush=True)
    for offset in range(0, len(sources), 50):
        batch = sources[offset:offset + 50]
        slots = wiki.sources([page["lastrevid"] for page in batch])
        for page in batch:
            store_page(db, page, slots[page["lastrevid"]])
        if (offset + len(batch)) % 1000 == 0 or offset + len(batch) == len(sources):
            print(f"Исходники сохранены: {offset + len(batch)}/{len(sources)}", flush=True)

    def fetch_article(page):
        def matches(rendered, page):
            return (rendered["pageid"], rendered["revid"], rendered["title"]) == (
                page["pageid"], page["lastrevid"], page["title"]
            )

        try:
            rendered = wiki.parse(pageid=page["pageid"])
        except HTTPError as error:
            if error.code != 403:
                raise
            rendered = wiki.parse(page=page["title"])
        if not matches(rendered, page):
            latest = wiki.page_info(page["pageid"])
            if not is_article(latest):
                raise RuntimeError("Страница перемещена или удалена во время синхронизации.")
            if not matches(rendered, latest):
                rendered = wiki.parse(page=latest["title"], include_source=False)
                if matches(rendered, latest):
                    slots = wiki.sources([latest["lastrevid"]])[latest["lastrevid"]]
                    rendered["wikitext"] = slots["main"]["content"]
            if not matches(rendered, latest):
                raise RuntimeError("HTML и исходная ревизия MediaWiki расходятся. Повторите запуск.")
            page = latest
        records, dependencies = render_article(wiki, rendered)
        return page, rendered, records, dependencies

    number = 0
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for offset in range(0, len(articles), 16):
            futures = {executor.submit(fetch_article, page): page for page in articles[offset:offset + 16]}
            for future in as_completed(futures):
                try:
                    page, rendered, records, dependencies = future.result()
                except (HTTPError, URLError, TimeoutError, RuntimeError, ValueError) as error:
                    if isinstance(error, HTTPError) and error.code == 429:
                        raise
                    title = futures[future]["title"]
                    failures.append(title)
                    print(f"Страница осталась в очереди: {title}: {error}", file=sys.stderr, flush=True)
                    continue
                store_page(db, page, {"main": {"contentmodel": "wikitext", "content": rendered["wikitext"]}},
                           rendered["text"], records, dependencies)
                number += 1
                if number % 50 == 0 or number == len(articles):
                    print(f"HTML сохранён: {number}/{len(articles)}", flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} статей остались в очереди. Повторите запуск.")
    with db:
        db.executemany("DELETE FROM pages WHERE page_id = ?", ((key,) for key in removed))
        db.execute("DELETE FROM pending")


def page_records(db):
    redirects = {row["title"]: row["target"] for row in db.execute(
        "SELECT title, target FROM pages WHERE target IS NOT NULL"
    )}
    aliases = defaultdict(list)
    for title, target in redirects.items():
        seen = {title}
        while target in redirects and target not in seen:
            seen.add(target)
            target = redirects[target]
        if target not in seen:
            aliases[target].append(title)
    for page_id, title, raw in db.execute("SELECT page_id, title, records FROM pages WHERE html IS NOT NULL ORDER BY page_id"):
        records = json.loads(raw)
        names = sorted(aliases[title])
        for record in records:
            if names:
                record["wiki_aliases"] = names
                if record.get("record_type") == "vehicle_infobox":
                    record["vehicle_aliases"] = sorted(set(record["vehicle_aliases"]) | {name.casefold() for name in names})
        yield page_id, records


def export_jsonl(db, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            count = 0
            for _, records in page_records(db):
                for record in records:
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    count += 1
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"{path}: {count} записей", flush=True)


def index_archive(db, qdrant, ollama):
    if db.execute("SELECT 1 FROM pending LIMIT 1").fetchone():
        raise RuntimeError("В архиве есть незавершённое обновление. Сначала завершите выгрузку.")
    collection = wiki_collection(qdrant)
    indexed = dict(db.execute("SELECT page_id, generation FROM indexed WHERE collection = ?", (collection,)))
    seen = set()

    def delete(page_id, keep=None):
        filters = {"must": [
            {"key": "wiki_import", "match": {"value": "mediawiki_html"}},
            {"key": "wiki_page_id", "match": {"value": page_id}},
        ]}
        if keep is not None:
            filters["must_not"] = [{"key": "wiki_generation", "match": {"value": keep}}]
        json_request(f"{collection}/points/delete?wait=true", {"filter": filters})

    def points(page_id, generation, records):
        return (
            (point_id if record.get("record_type") == "vehicle_infobox"
             else str(uuid.uuid5(uuid.NAMESPACE_URL, f"{point_id}:{page_id}:{generation}")),
             {**record, "wiki_import": "mediawiki_html", "wiki_generation": generation})
            for point_id, record in record_chunks(records, "mediawiki_html")
        )

    def write_batch(batch):
        with db:
            db.executemany("INSERT OR IGNORE INTO indexed VALUES (?, ?, '')",
                           ((collection, page_id) for page_id, _, _ in batch))
        count = upsert_chunks(chain.from_iterable(points(*item) for item in batch), collection, ollama)
        for page_id, generation, _ in batch:
            delete(page_id, keep=generation)
            with db:
                db.execute("INSERT OR REPLACE INTO indexed VALUES (?, ?, ?)", (collection, page_id, generation))
        return count

    updated = count = 0
    batch = []
    for page_id, records in page_records(db):
        seen.add(page_id)
        generation = sha256(json.dumps([INDEX_VERSION, records], sort_keys=True).encode()).hexdigest()
        if indexed.get(page_id) == generation:
            continue
        batch.append((page_id, generation, records))
        if len(batch) == 16:
            count += write_batch(batch)
            updated += len(batch)
            batch.clear()
            if updated % 64 == 0:
                print(f"Индекс: обновлено статей {updated}", flush=True)
    if batch:
        count += write_batch(batch)
        updated += len(batch)
    removed = indexed.keys() - seen
    for page_id in removed:
        delete(page_id)
        with db:
            db.execute("DELETE FROM indexed WHERE collection = ? AND page_id = ?", (collection, page_id))
    print(f"Qdrant: обновлено статей {updated}, точек {count}, удалено статей {len(removed)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/foxhole_wiki.sqlite3"))
    parser.add_argument("--jsonl", type=Path, default=Path("data/raw/foxhole_wiki_rendered.jsonl"))
    parser.add_argument("--api", default=API_URL)
    parser.add_argument("--interval", type=float, default=0.5, help="Minimum seconds between API requests")
    parser.add_argument("--workers", type=int, default=2, help="Number of concurrent article requests")
    parser.add_argument("--qdrant", default="http://127.0.0.1:6333")
    parser.add_argument("--ollama", default="http://127.0.0.1:11436")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--page", help="Print extracted JSONL for one page without changing the archive")
    mode.add_argument("--index-only", action="store_true", help="Update Qdrant from an existing archive")
    mode.add_argument("--refresh", action="store_true", help="Render every article again")
    parser.add_argument("--index", action="store_true", help="Update Qdrant after synchronization")
    args = parser.parse_args()
    if args.interval < 0:
        parser.error("--interval must be non-negative")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.index_only and not args.archive.is_file():
        parser.error(f"Archive does not exist: {args.archive}")
    if args.archive.resolve() == args.jsonl.resolve():
        parser.error("--archive and --jsonl must be different files")
    wiki = MediaWiki(args.api, args.interval)
    if args.page:
        records, _ = render_article(wiki, wiki.parse(page=args.page, redirects=1))
        for record in records:
            print(json.dumps(record, ensure_ascii=False))
        return
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    with args.archive.with_suffix(args.archive.suffix + ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Archive is already in use: {args.archive}")
        with closing(open_archive(args.archive)) as db:
            if not args.index_only:
                sync_archive(db, wiki, args.refresh, args.workers)
                export_jsonl(db, args.jsonl)
            if args.index or args.index_only:
                index_archive(db, args.qdrant, args.ollama)


if __name__ == "__main__":
    main()
