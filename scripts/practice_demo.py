# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "aiohttp>=3.9,<4",
#     "mwparserfromhell>=0.6,<1",
#     "pydantic>=2,<3",
#     "streamlit>=1.68,<2",
# ]
# ///
"""Run the tests and bring up a loopback-only practice demo on Linux."""

import fcntl
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, HTTPRedirectHandler, Request

ROOT = Path(__file__).resolve().parents[1]
STATE = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "document-assistant-demo"
WEB = "http://127.0.0.1:13000"
QDRANT = "http://127.0.0.1:16333"
OLLAMA = "http://127.0.0.1:12436"
EMBED_MODEL = "qwen3-embedding:0.6b"
CHAT_MODEL = "qwen3:8b"
PIPE_ID = "practice_assistant"
WEB_IMAGE = "ghcr.io/open-webui/open-webui@sha256:64a254765925c463730074700b4a242c3d6b05c3a4ab22da50aae88a50663e62"
QDRANT_IMAGE = "qdrant/qdrant@sha256:d277592721d2e3b73f9b797b53cf05e6a5bb21382afbcac"
LABEL = "dev.practice.document-assistant"


class LocalOnly(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def api(url, data=None, token=None, timeout=30):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    payload = None if data is None else json.dumps(data).encode()
    opener = build_opener(LocalOnly())
    with opener.open(Request(url, data=payload, headers=headers), timeout=timeout) as response:
        return json.load(response)


def wait_for(url, process=None):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if process and process.poll() is not None:
            raise RuntimeError(f"Ollama завершился. Проверьте {STATE / 'ollama.log'}.")
        try:
            api(url, timeout=2)
            return
        except (URLError, TimeoutError, ValueError):
            time.sleep(2)
    raise RuntimeError(f"Сервис не запустился: {url}")


def run(*args, **kwargs):
    return subprocess.run(args, cwd=ROOT, check=True, **kwargs)


def container(name, image, *options):
    listing = run("docker", "ps", "-aq", "--filter", f"name=^/{name}$",
                  "--filter", f"label={LABEL}", capture_output=True, text=True)
    if listing.stdout.strip():
        run("docker", "start", name)
    else:
        run("docker", "run", "-d", "--name", name, "--label", LABEL, *options, image)


def start_ollama():
    env = dict(os.environ, OLLAMA_HOST=OLLAMA.removeprefix("http://"),
               OLLAMA_MODELS=str(STATE / "models"), OLLAMA_NO_CLOUD="1",
               OLLAMA_NUM_PARALLEL="1", OLLAMA_MAX_LOADED_MODELS="2")
    try:
        api(f"{OLLAMA}/api/tags", timeout=2)
    except URLError:
        with (STATE / "ollama.log").open("ab") as log:
            process = subprocess.Popen(
                ["ollama", "serve"], env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
        wait_for(f"{OLLAMA}/api/tags", process)
    for model in (EMBED_MODEL, CHAT_MODEL):
        installed = api(f"{OLLAMA}/api/tags")["models"]
        if not any(item["name"] == model for item in installed):
            run("ollama", "pull", model, env=env)


def verify_generation_gpu():
    api(f"{OLLAMA}/api/chat", {
        "model": CHAT_MODEL,
        "messages": [{"role": "user", "content": "Ответь одним словом: готов."}],
        "stream": False,
        "think": False,
        "options": {"num_ctx": 8192, "num_predict": 16},
    }, timeout=180)
    models = api(f"{OLLAMA}/api/ps")["models"]
    model = next((item for item in models if item["name"] == CHAT_MODEL), None)
    if not model or model["size_vram"] <= 0:
        raise RuntimeError(f"{CHAT_MODEL} не использует GPU. Проверьте драйвер и доступ Ollama к видеокарте.")
    print(f"{CHAT_MODEL}: Ollama сообщает {model['size_vram'] / 2**30:.2f} ГиБ в VRAM.")


def signin():
    path = STATE / "password"
    if not path.exists():
        path.write_text(secrets.token_urlsafe(27), encoding="utf-8")
    credentials = {"email": "practice@demo.local", "password": path.read_text().strip()}
    base = f"{WEB}/api/v1/auths"
    try:
        session = api(f"{base}/signin", credentials)
    except HTTPError as error:
        if error.code != 400:
            raise
        session = api(f"{base}/signup", dict(credentials, name="Практика"))
    return session["token"]


def deploy_pipe(token):
    pipe = ROOT / "foxhole_rag_pipe_v2.py"
    args = ("--pipeline", "v2") if pipe.is_file() else ()
    content = run(sys.executable, "deploy_foxhole_rag.py", *args, "--build",
                  capture_output=True, text=True).stdout
    base = f"{WEB}/api/v1/functions"
    url = f"{base}/id/{PIPE_ID}"
    form = {"id": PIPE_ID, "name": "Ассистент по документам", "content": content,
            "meta": {"description": "Поиск по справочным материалам"}}
    functions = api(f"{base}/", token=token)
    function = api(url, token=token) if any(item["id"] == PIPE_ID for item in functions) else None
    if function is None:
        function = api(f"{base}/create", form, token)
    elif function["content"] != content:
        function = api(f"{url}/update", form, token)
    if not function["is_active"]:
        api(f"{url}/toggle", {}, token)
    api(f"{url}/valves/update", {
        "OLLAMA_URL": OLLAMA, "QDRANT_URL": QDRANT, "CHAT_MODEL": CHAT_MODEL,
        "COLLECTION": "", "SLANG_COLLECTION": "", "DISCORD_ENABLED": False,
    }, token)
    if not api(url, token=token)["is_active"]:
        raise RuntimeError("Обработчик запросов не активирован.")
    models = api(f"{WEB}/api/models", token=token)["data"]
    if not any(model["id"] == PIPE_ID for model in models):
        raise RuntimeError("Обработчик отсутствует в списке моделей Open WebUI.")


def main():
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Стенд использует сеть Docker host и рассчитан на Linux.")
    os.umask(0o077)
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests")
        start_ollama()
        container("practice-assistant-qdrant", QDRANT_IMAGE, "-p", "127.0.0.1:16333:6333")
        container("practice-assistant-web", WEB_IMAGE, "--network", "host", "-e", "CORS_ALLOW_ORIGIN=http://127.0.0.1:13000",
                  "-e", "HOST=127.0.0.1", "-e", "PORT=13000", "-e", "OFFLINE_MODE=true",
                  "-e", "ENABLE_OLLAMA_API=false", "-e", "ENABLE_OPENAI_API=false",
                  "-e", "ENABLE_SIGNUP=false", "-e", "ENABLE_COMMUNITY_SHARING=false",
                  "-e", "ENABLE_VERSION_UPDATE_CHECK=false")
        wait_for(f"{QDRANT}/collections")
        wait_for(f"{WEB}/health")
        run(sys.executable, "-B", "index_foxhole_wiki.py", "data/wiki_seed.jsonl",
            "--qdrant", QDRANT, "--ollama", OLLAMA)
        verify_generation_gpu()
        deploy_pipe(signin())
        print(f"Стенд доступен по адресу {WEB}\n"
              f"Вход: practice@demo.local\nПароль: {STATE / 'password'}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"Проверка стенда завершилась ошибкой: {error}")
