"""AgentLens Chatbot - LLM Recommendation Chat Interface."""

import os
import requests
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel
from rich.console import Console
from rich.table import Table

# Load environment variables from .env
load_dotenv()

console = Console()

# Initialize OpenAI client
api_key = os.environ.get("OPENAI_API_KEY")
if not api_key:
    raise ValueError(
        "OPENAI_API_KEY not set. Get your key at https://platform.openai.com/api-keys\n"
        "Then set it in the .env file as OPENAI_API_KEY=your-key"
    )

client = OpenAI(api_key=api_key)


# Pydantic models for structured output
class LLMRecommendation(BaseModel):
    model_name: str
    description: str
    parameters: str
    key_features: str
    tool_calling: str


class RecommendationsResponse(BaseModel):
    recommendations: list[LLMRecommendation]
    summary: str | None = None


# Web search function using Ollama
def web_search(query: str) -> str:
    """Search the web for current LLM information."""
    try:
        # Using Brave Search API (free tier available)
        brave_api_key = os.environ.get("BRAVE_API_KEY")
        if brave_api_key:
            url = "https://api.search.brave.com/res/v1/web/search"
            headers = {
                "X-Subscription-Token": brave_api_key,
                "Accept": "application/json",
            }
            params = {"q": query, "count": 10}
            response = requests.get(url, headers=headers, params=params, timeout=10)
            if response.status_code == 200:
                data = response.json()
                results = []
                for item in data.get("web", {}).get("results", [])[:5]:
                    results.append(
                        f"- {item.get('title')}: {item.get('description', '')}"
                    )
                return "\n".join(results) if results else "No results found"
    except Exception as e:
        pass

    # Fallback: Use DuckDuckGo HTML search
    try:
        url = "https://html.duckduckgo.com/html/"
        data = {"q": query}
        response = requests.post(url, data=data, timeout=10)
        if response.status_code == 200:
            from bs4 import BeautifulSoup

            soup = BeautifulSoup(response.text, "html.parser")
            results = []
            for result in soup.select(".result__snippet")[:5]:
                if result.get_text():
                    results.append(f"- {result.get_text()}")
            return "\n".join(results) if results else "Search unavailable"
    except Exception:
        pass

    return "Web search temporarily unavailable"


def get_available_models() -> list[str]:
    """Get list of available OpenAI models."""
    try:
        models = client.models.list()
        return [m.id for m in models.data]
    except Exception:
        pass
    return []


def display_recommendations(json_str: str) -> None:
    """Display recommendations in a formatted table."""
    import json

    try:
        data = json.loads(json_str)
        recommendations = data.get("recommendations", [])

        table = Table(
            title="LLM Recommendations", show_header=True, header_style="bold magenta"
        )
        table.add_column("Model Name", style="cyan", width=20)
        table.add_column("Description", style="white", width=30)
        table.add_column("Parameters", style="yellow", width=12)
        table.add_column("Key Features", style="green", width=25)
        table.add_column("Tool Calling", style="red", width=12)

        for rec in recommendations:
            table.add_row(
                rec.get("model_name", "N/A"),
                rec.get("description", "N/A"),
                rec.get("parameters", "N/A"),
                rec.get("key_features", "N/A"),
                rec.get("tool_calling", "N/A"),
            )

        console.print(table)

        if summary := data.get("summary"):
            console.print(f"\n[bold]Summary:[/bold] {summary}")

    except Exception:
        console.print(json_str)


def chat_with_llm(prompt: str, model: str = "gpt-4o") -> str:
    """Send prompt to OpenAI and get structured response."""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": """You are AgentLens, an AI assistant specialized in helping developers discover and compare Large Language Models (LLMs) for agentic AI projects and workflows.

When a user asks about LLMs for their project or workflow, you must provide recommendations in JSON format with this structure:

{
  "recommendations": [
    {
      "model_name": "Model Name",
      "description": "Brief description",
      "parameters": "e.g., 70B, 405B",
      "key_features": "Feature 1, Feature 2",
      "tool_calling": "Yes/No"
    }
  ],
  "summary": "Optional brief summary"
}

Guidelines:
- Always prioritize models with strong function calling capabilities for agentic workflows
- Include a mix of: OpenAI, Anthropic, Google, Meta, Mistral, and open-source models
- Consider the user's specific use case (coding, marketing, research, etc.)
- Mention both cloud APIs and local options when relevant
- If unsure about specific model capabilities, indicate "Check documentation"

Current LLM landscape knowledge:
- GPT-4o and Claude 3.5 Sonnet are top-tier for agentic workflows
- Llama 3.1 models are excellent open-source options
- Mistral Large 2 and Gemini 2.0 Pro are strong contenders

You can use the web_search tool to get real-time information about the latest LLM releases and capabilities.""",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.7,
            max_tokens=2000,
            response_format={"type": "json_object"},
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error: {str(e)}"


def main():
    """Main chatbot loop."""
    print("=" * 60)
    print("  AgentLens Chatbot - LLM Discovery Assistant")
    print("=" * 60)
    print("\nAsk me about LLMs for your agentic project!")
    print("Example: 'I'm building a marketing agent, recommend LLMs'")
    print("Type 'quit' to exit.\n")

    # Check OpenAI status
    models = get_available_models()
    if models:
        print(f"[+] OpenAI connected. Available models: {', '.join(models[:5])}...")
    else:
        print("[-] OpenAI not accessible. Check OPENAI_API_KEY.\n")

    print("-" * 60)

    while True:
        try:
            user_input = input("\nYou: ").strip()

            if user_input.lower() in ["quit", "exit", "q"]:
                print("\nGoodbye! Happy building with LLMs!")
                break

            if not user_input:
                continue

            # Check if user wants web search
            needs_web_search = any(
                kw in user_input.lower()
                for kw in [
                    "latest",
                    "newest",
                    "recent",
                    "2024",
                    "2025",
                    "current",
                    "best",
                ]
            )

            if needs_web_search:
                print("\n[Searching the web for latest LLM info...]")
                search_results = web_search(
                    "latest LLM models 2025 agentic workflows function calling"
                )
                print(f"[Web search results]\n{search_results}\n")

            response = chat_with_llm(user_input)
            display_recommendations(response)

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()
