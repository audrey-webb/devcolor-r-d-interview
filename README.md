# /dev/color FAQ RAG Chatbot

A minimal command-line **Retrieval-Augmented Generation (RAG)** system. Each numbered question in `devcolorfaq.txt` is one corpus entry. For each user query, the bot retrieves the most relevant FAQ entries, then uses a local **Ollama** model to answer from that context only.

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com) (local LLM — **no API key required**)

Retrieval runs locally (bag-of-words cosine similarity); no cloud LLM or embedding API is needed.

## Setup

### 1. Install Ollama and pull a model

```bash
# macOS (Homebrew)
brew install ollama

# Or download the app from https://ollama.com/download
```

Start Ollama (the desktop app does this automatically, or run in a terminal):

```bash
ollama serve
```

Pull the default model (one-time download, ~2GB):

```bash
ollama pull llama3.2
```

### 2. Python dependencies

```bash
cd ~/devcolor
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Interactive chat:

```bash
python rag_bot.py
```

Type `exit`, `quit`, or `q` to stop.

Optional environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_MODEL` | `llama3.2` | Model name (`ollama pull <name>`) |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama API base URL |

## How it works

1. **Load** — Parse `devcolorfaq.txt` into 10 Q&A documents.
2. **Retrieve** — Rank documents with cosine similarity on token frequencies; use top 4.
3. **Generate** — Send retrieved excerpts + query to Ollama with instructions to answer from context only.
4. **Loop** — Repeat until the user exits.
