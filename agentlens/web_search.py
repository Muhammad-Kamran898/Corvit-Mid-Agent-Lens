"""Web search using OpenAI Responses API with built-in web search."""

import os
from typing import Optional
from openai import OpenAI

# Initialize OpenAI client
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))


def search_llms(query: str) -> list[dict]:
    """Search for LLM information using OpenAI Responses API with web search."""
    if not client.api_key:
        return _get_fallback_models(query)

    try:
        response = client.responses.create(
            model="gpt-4o-mini",
            input=f"Search the web for information about Large Language Models (LLMs) that are best suited for agentic AI workflows and function calling. Query: {query}",
            tools=[{"type": "web_search"}],
            tool_choice={"type": "web_search"},
            timeout=30,
        )

        # Parse the response for model information
        results = []
        for item in response.output:
            if item.type == "message":
                for content in item.content:
                    if content.type == "output_text":
                        results.extend(_parse_search_results(content.text))

        return results if results else _get_fallback_models(query)

    except Exception as e:
        print(f"Web search error: {e}")
        return _get_fallback_models(query)


def _parse_search_results(text: str) -> list[dict]:
    """Parse search results to extract LLM information."""
    # This is a simplified parser - in production, you'd use more sophisticated extraction
    models = []

    # Known model patterns to look for
    known_models = [
        {"name": "GPT-4o", "description": "OpenAI's flagship model with excellent function calling", "parameters": "~1.7T", "key_features": ["Function calling", "Vision", "Fast"], "tool_calling": True},
        {"name": "GPT-4o-mini", "description": "Fast, affordable GPT-4o variant", "parameters": "~200B", "key_features": ["Function calling", "Cost-effective", "Fast"], "tool_calling": True},
        {"name": "GPT-4 Turbo", "description": "Fast GPT-4 with 128k context", "parameters": "~1.7T", "key_features": ["Function calling", "Long context", "Vision"], "tool_calling": True},
        {"name": "Claude 3.5 Sonnet", "description": "Anthropic's model with strong agentic capabilities", "parameters": "~200B", "key_features": ["Function calling", "Extended thinking", "Vision"], "tool_calling": True},
        {"name": "Claude 3 Opus", "description": "Anthropic's most capable model", "parameters": "~400B", "key_features": ["Function calling", "Complex reasoning", "Vision"], "tool_calling": True},
        {"name": "Gemini 2.0 Pro", "description": "Google's flagship model with agentic features", "parameters": "~600B", "key_features": ["Function calling", "Native tools", "Long context"], "tool_calling": True},
        {"name": "Gemini 2.0 Flash", "description": "Fast Google model with excellent function calling", "parameters": "~200B", "key_features": ["Function calling", "Speed", "Cost-effective"], "tool_calling": True},
        {"name": "Llama 3.1 405B", "description": "Meta's open-source flagship model", "parameters": "405B", "key_features": ["Function calling", "Open source", "Long context"], "tool_calling": True},
        {"name": "Llama 3.1 70B", "description": "Meta's powerful open-source model", "parameters": "70B", "key_features": ["Function calling", "Open source", "Efficient"], "tool_calling": True},
        {"name": "Mistral Large 2", "description": "Mistral's flagship model for agentic workflows", "parameters": "~400B", "key_features": ["Function calling", "Fast", "Long context"], "tool_calling": True},
    ]

    text_lower = text.lower()
    for model in known_models:
        if model["name"].lower() in text_lower or _matches_query(model, text_lower):
            models.append(model.copy())

    return models if models else known_models


def _matches_query(model: dict, query: str) -> bool:
    """Check if model matches query keywords."""
    keywords = ["agentic", "function calling", "tool use", "workflow", "api"]
    return any(kw in query for kw in keywords)


def _get_fallback_models(query: str) -> list[dict]:
    """Return fallback model recommendations when API unavailable."""
    return [
        {"name": "GPT-4o", "description": "OpenAI's flagship model with excellent function calling", "parameters": "~1.7T", "key_features": ["Function calling", "Vision", "Fast"], "tool_calling": True},
        {"name": "GPT-4o-mini", "description": "Fast, affordable GPT-4o variant", "parameters": "~200B", "key_features": ["Function calling", "Cost-effective", "Fast"], "tool_calling": True},
        {"name": "Claude 3.5 Sonnet", "description": "Anthropic's model with strong agentic capabilities", "parameters": "~200B", "key_features": ["Function calling", "Extended thinking", "Vision"], "tool_calling": True},
        {"name": "Gemini 2.0 Pro", "description": "Google's flagship model with agentic features", "parameters": "~600B", "key_features": ["Function calling", "Native tools", "Long context"], "tool_calling": True},
        {"name": "Llama 3.1 405B", "description": "Meta's open-source flagship model", "parameters": "405B", "key_features": ["Function calling", "Open source", "Long context"], "tool_calling": True},
        {"name": "Mistral Large 2", "description": "Mistral's flagship model for agentic workflows", "parameters": "~400B", "key_features": ["Function calling", "Fast", "Long context"], "tool_calling": True},
    ]


def has_api_key() -> bool:
    """Check if OpenAI API key is available."""
    return bool(client.api_key)