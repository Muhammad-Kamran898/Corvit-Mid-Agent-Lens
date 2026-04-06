# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

AgentLens is an AI-powered assistant that helps developers, researchers, and AI students discover and compare LLMs suited for agentic AI projects and workflows.

### Core Functionality
- Accepts natural language queries (e.g., "I'm building a marketing agentic flow — recommend the best LLMs")
- Searches the web for latest model information using OpenAI's Responses API with built-in web search
- Enriches results with local Ollama model data
- Outputs structured LLM recommendations with: Model Name, Description, Parameters (size), Key Features, and Tool/Function Calling Support

This is a Python project using `pyproject.toml` for dependency management. It requires Python 3.11.14 or higher.

## Common Commands

### Running the project
```bash
python main.py
```

### Running with uv (if preferred)
```bash
uv run main.py
```

### Installing dependencies
```bash
pip install -e .
```

## Project Structure

```
agentlens/
├── main.py                   # CLI entry point
├── pyproject.toml            # Project configuration
├── agentlens/
│   ├── __init__.py           # Package init
│   ├── query_parser.py       # Natural language query parsing
│   ├── web_search.py         # OpenAI Responses API + web search
│   ├── ollama_client.py      # Local Ollama model integration
│   ├── data_enricher.py      # Merge and deduplicate results
│   └── formatter.py         # Rich table output formatting
```

## Development Notes

- Dependencies: `openai`, `rich`, `requests`
- OpenAI API key via `OPENAI_API_KEY` env var
- Ollama runs on localhost:11434 (graceful fallback if unavailable)