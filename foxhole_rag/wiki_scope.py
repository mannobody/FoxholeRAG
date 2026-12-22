"""Recognize localized Wiki subpages in new and legacy index records."""

from urllib.parse import unquote, urlsplit


WIKI_TRANSLATION_CODES = frozenset(
    "cs de es es-419 fr hu id it ja ko nl pl pt pt-br ro ru th tr uk vi zh zh-cn zh-hans zh-hant zh-tw".split()
)


def is_wiki_translation(record):
    url = record.get("url")
    if url:
        title = unquote(urlsplit(url).path.removeprefix("/wiki/"))
    else:
        title = record.get("article_title") or (record.get("title") or "").split(" — ", 1)[0]
    # MediaWiki translations can have subpages of their own, e.g. Page/zh/about.
    return any(part in WIKI_TRANSLATION_CODES for part in title.split("/")[1:])
