# FoxholeRAG

FoxholeRAG is a self-hosted Q&A assistant for the game Foxhole, built for Russian-speaking players. Ask about gameplay, logistics, vehicles, or community slang. The assistant uses recent messages to interpret follow-up questions and cites the material it used to answer.

For example, ask “What are bmats in Foxhole?” and then “What are they made from?” The assistant can use the first question to understand that the follow-up is about Basic Materials.

## How it works

The assistant uses retrieval-augmented generation (RAG). It searches Foxhole Wiki excerpts, structured vehicle records, and glossary entries, then gives the language model the relevant passages and recent conversation. It handles exact slang aliases and uses semantic search to find related material. Open WebUI hosts the pipeline, Qdrant stores the search index, and Ollama runs the embedding model (`qwen3-embedding:0.6b`) and chat model (`qwen3:8b`) locally.

## Quick start

With Python 3.12 installed, start Ollama, Qdrant, and Open WebUI. From the repository root, pull the models, index the bundled wiki sample, and build the Open WebUI Pipe.

```sh
ollama pull qwen3-embedding:0.6b
ollama pull qwen3:8b
python3 index_foxhole_wiki.py data/wiki_seed.jsonl
python3 deploy_foxhole_rag.py --build > /tmp/foxhole_rag_open_webui.py
```

For a fresh wiki-only setup, create an empty collection for the Pipe’s fallback glossary lookup if the collection is absent.

```sh
curl -fsS -X PUT http://127.0.0.1:6333/collections/foxhole_full_qwen3_06b \
  -H 'Content-Type: application/json' \
  -d '{"vectors":{"size":1024,"distance":"Cosine"}}'
```

Import the generated file as a Pipe Function with ID `foxhole_rag` and enable it. In the Pipe settings, set `OLLAMA_URL` and `QDRANT_URL` to addresses reachable from Open WebUI. The indexer defaults to Ollama on port `11434` and Qdrant on port `6333`. Select **Foxhole RAG** in chat and ask how Basic Materials are made.

## Data and privacy

The bundled [wiki sample](data/wiki_seed.jsonl) contains Russian-language summaries. To build a larger index, install `mwparserfromhell` in your Python environment and run `python3 sync_foxhole_wiki.py --index`. The wiki material is available under CC BY-SA 4.0. [Foxhole Wiki copyright policy](https://foxhole.wiki.gg/wiki/Foxhole_Wiki:Copyrights)

Discord archive search is disabled by default and requires an index you supply. Keep private exports, generated indexes, and credentials outside version control.
