# FoxholeRAG

FoxholeRAG is a self-hosted Q&A assistant for the game Foxhole, built for Russian-speaking players. Ask about gameplay, logistics, vehicles, or community slang. The assistant uses recent messages to interpret follow-up questions and cites the material it used to answer.

For example, ask “What are bmats in Foxhole?” and then “What are they made from?” The assistant can use the first question to understand that the follow-up is about Basic Materials.

## How it works

The assistant uses retrieval-augmented generation (RAG). It searches Foxhole Wiki excerpts, structured vehicle records, and glossary entries, then gives the language model the relevant passages and recent conversation. The V2 pipeline combines exact matches for terms and aliases with semantic search. Open WebUI hosts the pipeline, Qdrant stores the search index, and Ollama runs the embedding model (`qwen3-embedding:0.6b`) and chat model (`qwen3:8b`) locally.

## First-semester practice demo

This branch includes a runnable demo for the first-semester university practice report. On Linux, with Docker running, `uv` and Ollama installed, and a GPU available to Ollama, run this command from the repository root.

```sh
uv run scripts/practice_demo.py
```

The script runs the automated tests, starts the local services, indexes the bundled wiki sample, and checks that Ollama uses GPU memory for generation. The first run downloads the Docker images and Ollama models. When the script prints the sign-in details, open [Open WebUI](http://127.0.0.1:13000), sign in, and select **Ассистент по документам** (Document Assistant).

The demo binds to loopback. Ollama uses port `12436`, Open WebUI uses `13000`, and Qdrant uses `16333`. The demo stores the Ollama models and sign-in password in `$XDG_STATE_HOME/document-assistant-demo`, which defaults to `~/.local/state/document-assistant-demo`. Qdrant and Open WebUI use Docker storage.

## Data and evaluation

The bundled [wiki sample](data/wiki_seed.jsonl) contains Russian-language summaries and is enough to run the demo. The wiki material is available under CC BY-SA 4.0. [Foxhole Wiki copyright policy](https://foxhole.wiki.gg/wiki/Foxhole_Wiki:Copyrights)

To evaluate retrieval on a larger corpus, populate the corresponding Qdrant collections and run the evaluator from a Python environment with the project's dependencies installed. Pass service URLs and, if needed, a JSONL file with your own evaluation cases.

```sh
python3 -m eval.run_v2 --qdrant http://127.0.0.1:6333 --ollama http://127.0.0.1:11434
```

The evaluator reports where expected sources rank and how long retrieval takes. Discord archive search is disabled by default and requires an index you supply. Keep private exports, generated indexes, and credentials outside version control.
