"""Update the existing Foxhole RAG function through the Open WebUI API."""

import argparse
import ast
import json
import os
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener


PIPE_MODULES = (
    "foxhole_rag/aedile.py",
    "foxhole_rag/sources.py",
    "foxhole_rag/routing.py",
    "foxhole_rag/rendering.py",
    "foxhole_rag/retrieval.py",
    "foxhole_rag_pipe.py",
)
PIPE_V2_MODULES = (
    "foxhole_rag/aedile.py",
    "foxhole_rag/sources.py",
    "foxhole_rag/wiki_scope.py",
    "foxhole_rag/search_v2.py",
    "foxhole_rag_pipe_v2.py",
)


def build_pipe_source(modules=PIPE_MODULES):
    """Bundle the modules in dependency order for Open WebUI's single-file loader."""
    root = Path(__file__).parent
    metadata = ""
    imports = {}
    bodies = []
    for filename in modules:
        path = root / filename
        source = path.read_text(encoding="utf-8")
        module = ast.parse(source, filename=str(path))
        lines = source.splitlines()
        if ast.get_docstring(module, clean=False) is not None:
            docstring = module.body[0]
            if filename == modules[-1]:
                metadata = ast.get_source_segment(source, docstring)
            start, end = docstring.lineno - 1, docstring.end_lineno
            lines[start:end] = [""] * (end - start)
        for node in module.body:
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            start, end = node.lineno - 1, node.end_lineno
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("foxhole_rag."):
                if any(name.asname or name.name == "*" for name in node.names):
                    raise ValueError(f"Use explicit, unaliased local imports in {filename}.")
            else:
                imports["\n".join(lines[start:end])] = None
            lines[start:end] = [""] * (end - start)
        bodies.append("\n".join(lines).strip())
    return "\n\n\n".join([metadata + "\n\n" + "\n".join(imports), *bodies]) + "\n"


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
    parser.add_argument("--pipeline", choices=("v1", "v2"), default="v1", help="Select the Pipe implementation")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--dry-run", action="store_true", help="Check access and compare code without updating")
    options.add_argument("--build", action="store_true", help="Print the standalone Open WebUI Pipe")
    args = parser.parse_args()
    modules = PIPE_V2_MODULES if args.pipeline == "v2" else PIPE_MODULES
    content = build_pipe_source(modules)
    compile(content, modules[-1], "exec")
    if args.build:
        print(content, end="")
        return
    key = os.environ.get("OPEN_WEBUI_API_KEY")
    if not key:
        parser.exit(1, "Нужен ключ администратора Open WebUI в OPEN_WEBUI_API_KEY.\n")
    base_url = os.environ.get("OPEN_WEBUI_URL") or "http://127.0.0.1:3000"
    if args.pipeline == "v2":
        function_id = os.environ.get("OPEN_WEBUI_V2_FUNCTION_ID") or "foxhole_rag_v2"
    else:
        function_id = os.environ.get("OPEN_WEBUI_FUNCTION_ID") or "foxhole_rag"
    try:
        print(update_function(base_url, function_id, key, content, args.dry_run))
    except HTTPError as error:
        parser.exit(1, f"Open WebUI вернул HTTP {error.code}. Проверь ID, ключ и доступ к API функций.\n")
    except (URLError, TimeoutError, ValueError) as error:
        parser.exit(1, f"Обновление Open WebUI не завершено. {error}\n")


if __name__ == "__main__":
    main()
