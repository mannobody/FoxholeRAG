"""Format source labels and citations for the chat response."""

import re


SOURCE_HEADING_LOOKBEHIND = 64
# Keep the maximum heading width below the streaming lookbehind.
SOURCE_HEADING = re.compile(
    r"^[ \t]{0,3}(?:#{1,6}[ \t]{1,3})?(?:\*\*|__)?"
    r"(?:источники|sources|references)[ \t]{0,3}:?(?:\*\*|__)?"
    r"[ \t]{0,3}:?[ \t]{0,3}\r?\n",
    re.IGNORECASE | re.MULTILINE,
)


def source_title(payload, guild_id):
    if payload.get("record_type") == "slang_term":
        url = payload.get("url") or ""
        title = f"Словарь Foxhole: {payload.get('title') or 'термин'}"
        return title, url if re.fullmatch(r"https://steamcommunity\.com/sharedfiles/filedetails/\?id=[0-9]+", url) else None
    if payload.get("source") == "foxhole_wiki":
        url = payload.get("url", "")
        title = f"Foxhole Wiki: {payload.get('title') or 'статья'}"
        return title, url if re.fullmatch(r"https://foxhole\.wiki\.gg/wiki/[^\s()<>]+", url) else None
    source = str(payload.get("source", "")).rsplit("/", 1)[-1]
    message_id = str(payload.get("message_id", ""))
    channel = re.fullmatch(r"discord_qa_(\d+)\.jsonl", source)
    date = str(payload.get("created_at") or "")[:10]
    if channel and message_id.isdecimal():
        title = f"Discord {date}".strip()
        if guild_id.isdecimal():
            return title, f"https://discord.com/channels/{guild_id}/{channel[1]}/{message_id}"
        return f"{title}, сообщение {message_id}", None
    lines = payload.get("lines")
    if isinstance(lines, list) and lines:
        line_numbers = list(dict.fromkeys(map(str, lines)))
        label = "строка" if len(line_numbers) == 1 else "строки"
        return f"Словарь Foxhole, {label} {', '.join(line_numbers)}", None
    return source or "Материалы Foxhole", None


def render_references(answer, sources, guild_id):
    references = []
    for number in sorted({int(m) for m in re.findall(r"\[([0-9]{1,2})\]", answer)}):
        if 1 <= number <= len(sources):
            title, link = source_title(sources[number - 1], guild_id)
            label = f"[{title}]({link})" if link else title
            references.append(f"- [{number}] {label}")
    if references:
        return "\n\n**Источники**\n" + "\n".join(references)
    return ""
