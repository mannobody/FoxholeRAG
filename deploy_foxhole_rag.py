"""Update the existing Foxhole RAG function through the Open WebUI API."""

import argparse
import json
import os
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener


PIPE = Path(__file__).with_name("foxhole_rag_pipe.py")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def update_function(base_url, function_id, key, content, dry_run=False):
    if not re.fullmatch(r"[A-Za-z0-9_]+", function_id):
        raise ValueError("Укажи существующий ID функции Open WebUI в OPEN_WEBUI_FUNCTION_ID.")
    path = f"{base_url.rstrip('/')}/api/v1/functions/id/{function_id}"
    opener = build_opener(NoRedirect())

    def request(suffix="", payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        with opener.open(Request(path + suffix, data=data, headers=headers), timeout=30) as response:
            return json.load(response)

    current = request()
    if not current or current["id"] != function_id or current["type"] != "pipe":
        raise ValueError("Указанный ID должен принадлежать существующей Pipe-функции.")
    if current["content"] == content:
        return "Open WebUI уже использует этот код."
    if dry_run:
        return "Доступ к функции подтверждён. Код отличается от локального."

    request(
        "/update",
        {
            "id": function_id,
            "name": current["name"],
            "meta": current["meta"],
            "content": content,
        },
    )
    if request()["content"] != content:
        raise ValueError("Код в Open WebUI после обновления отличается от локального.")
    return "Код Foxhole RAG обновлён и проверен через API."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Check access and compare code without updating")
    args = parser.parse_args()
    key = os.environ.get("OPEN_WEBUI_API_KEY")
    if not key:
        parser.exit(1, "Нужен ключ администратора Open WebUI в OPEN_WEBUI_API_KEY.\n")
    base_url = os.environ.get("OPEN_WEBUI_URL") or "http://127.0.0.1:3000"
    function_id = os.environ.get("OPEN_WEBUI_FUNCTION_ID") or "foxhole_rag"
    content = PIPE.read_text(encoding="utf-8")
    compile(content, str(PIPE), "exec")
    try:
        print(update_function(base_url, function_id, key, content, args.dry_run))
    except HTTPError as error:
        parser.exit(1, f"Open WebUI вернул HTTP {error.code}. Проверь ID, ключ и доступ к API функций.\n")
    except (URLError, TimeoutError, ValueError) as error:
        parser.exit(1, f"Обновление Open WebUI не завершено. {error}\n")


if __name__ == "__main__":
    main()
