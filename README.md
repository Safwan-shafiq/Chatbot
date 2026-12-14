# Chatbot — My AI Agent

A tool-using AI chatbot built with LangGraph and Groq, available as both a Streamlit web app and a terminal agent.

## Overview

A plain LLM can only answer from what it already knows. This project wraps a Groq-hosted LLM in a LangGraph **ReAct agent** so the model can decide when to call a tool — searching the web for current information, doing exact arithmetic instead of guessing, or counting words — and then answer using the tool's result.

The same agent is exposed two ways:

- **Web UI** (`my-agent/streamlit_app.py`) — a Streamlit chat interface with model/temperature controls and conversation history.
- **Terminal version** (`my-agent/agent.py`) — a simple command-line chat loop using the same core tools.

## Features

- **ReAct agent loop** built with LangGraph's `create_react_agent` — the model reasons, calls tools when needed, and responds with the results.
- **Web search tool** — searches DuckDuckGo and returns the top 3 results (title + snippet) to the agent for questions needing current information.
- **Calculator tool** — evaluates basic arithmetic expressions (digits and `+ - * / ( ) . %`) with an allowlist check, so math answers are computed, not hallucinated.
- **Word counter tool** (web UI) — counts words and characters in a piece of text.
- **Model picker** (web UI) — choose between `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, and `qwen/qwen3.8-27b` on Groq.
  
- **Temperature slider** (web UI) — adjust response creativity from 0.0 to 1.0 (default 0.7).
- **Conversation history** (web UI) — previous user/assistant messages in the session are sent with each new prompt, so follow-up questions keep context. A **Clear Chat** button resets the session.
- **Bring your own key** (web UI) — visitors can paste their own Groq API key in the sidebar (password field); if they don't, the app falls back to the server-side `GROQ_API_KEY`.
- **Terminal mode** — chat from the command line; type `exit`, `quit`, or `bye` to end the session.

## Tech Stack

| Layer | Technology |
| --- | --- |
| Language | Python |
| Agent framework | LangGraph (`create_react_agent`), LangChain Core |
| LLM provider | Groq (`langchain-groq`) |
| Web interface | Streamlit |
| Web search | DuckDuckGo Search (`duckduckgo-search`) |
| Config | `python-dotenv`, Streamlit secrets |

## Project Structure

```text
Chatbot/
├── README.md
└── my-agent/
    ├── streamlit_app.py   # Streamlit web UI: sidebar settings, chat, 3 tools
    ├── agent.py           # Terminal version: chat loop, 2 tools (search + calculator)
    └── requirements.txt   # Python dependencies
```

## Getting Started

### Prerequisites

- Python 3.10+ 
- A free [Groq API key](https://console.groq.com)

### Setup

```bash
git clone https://github.com/Safwan-shafiq/Chatbot.git
cd Chatbot/my-agent

# Optional but recommended: create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### Environment Variables

Create a `.env` file in the **repository root** (one level above `my-agent/`, which is where the code looks for it when run from `my-agent/`):

```env
GROQ_API_KEY=your_groq_api_key_here
```

| Variable | Required | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | Yes for terminal mode; optional for the web UI if the user enters a key in the sidebar | Authenticates requests to Groq |

For Streamlit deployments, the same key can instead be provided through Streamlit secrets (`GROQ_API_KEY` in `.streamlit/secrets.toml` or your host's secrets settings) — the app checks `st.secrets` automatically.

> Never commit your real `.env` file or API key to GitHub.

### Run

Web UI:

```bash
cd my-agent
streamlit run streamlit_app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`).

Terminal version:

```bash
cd my-agent
python agent.py
```

## Usage

Ask questions naturally — the agent picks a tool when one helps:

- *"What is 1847 × 23 + 512?"* → uses the **calculator**
- *"What are the latest headlines about Pakistan cricket?"* → uses **web search**
- *"How many words are in this paragraph: …"* → uses the **word counter** (web UI)
- General questions are answered directly by the model, with conversation context in the web UI.

In the web UI sidebar you can switch models, adjust temperature, enter your own Groq key, or clear the chat.

## Live Demo

A public live demo is not linked yet. Run it locally with the steps above.

## Status & Limitations

This is a learning/portfolio project, and it is honest about its current scope:

- No automated tests yet.
- Dependencies in `requirements.txt` are unpinned, and a few listed packages (`langchain`, `langchain-community`, `wikipedia`) are not currently used by the code.
- The terminal version has no conversation memory — each message is answered independently — and it does not include the word counter tool.
- Web search returns only the top 3 DuckDuckGo snippets without source URLs, so answers can't cite links.
- Chat history in the web UI keeps user/assistant text only; tool calls from earlier turns are not replayed.
- Model availability depends on Groq; if a model ID is retired, pick another from the sidebar.
- Tool code is duplicated between `agent.py` and `streamlit_app.py` rather than shared from one module.

## Author

Built by [Muhammad Safwan Shafique](https://github.com/Safwan-shafiq) — BS Artificial Intelligence student at UMT Lahore, learning Agentic AI through PIAIC/Panaversity.
