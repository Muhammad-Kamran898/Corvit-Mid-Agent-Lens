"""AgentLens Chatbot - Ollama (OpenAI-compatible) LLM Recommendation Interface."""

import os
import requests
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel
from rich.console import Console
from rich.table import Table

# Load environment variables
load_dotenv()

console = Console()

# 🔥 Use Ollama as OpenAI-compatible backend
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",  # dummy key
)


# -------------------------------
# Pydantic Models
# -------------------------------
class LLMRecommendation(BaseModel):
    model_name: str
    description: str
    parameters: str
    key_features: str
    tool_calling: str


class RecommendationsResponse(BaseModel):
    recommendations: list[LLMRecommendation]
    summary: str | None = None


# -------------------------------
# Web Search (Optional)
# -------------------------------
def web_search(query: str) -> str:
    try:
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
    except:
        pass

    return "Web search unavailable"


# -------------------------------
# Get Ollama Models
# -------------------------------
def get_available_models() -> list[str]:
    try:
        res = requests.get("http://localhost:11434/api/tags")
        data = res.json()
        return [m["name"] for m in data.get("models", [])]
    except:
        return []


# -------------------------------
# Display Table
# -------------------------------
def display_recommendations(json_str: str) -> None:
    import json

    try:
        data = json.loads(json_str)
        recommendations = data.get("recommendations", [])

        table = Table(
            title="LLM Recommendations",
            show_header=True,
            header_style="bold magenta",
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
        console.print("\nRaw Response:\n")
        console.print(json_str)


# -------------------------------
# Chat with Ollama (OpenAI format)
# -------------------------------
def chat_with_llm(prompt: str, model: str = "llama3.2:latest") -> str:
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": """You are AgentLens, an AI assistant specialized in helping developers discover and compare Large Language Models (LLMs).

IMPORTANT:
- Always return ONLY valid JSON
- No explanation outside JSON

Format:
{
  "recommendations": [
    {
      "model_name": "Model Name",
      "description": "Brief description",
      "parameters": "e.g., 7B",
      "key_features": "Feature 1, Feature 2",
      "tool_calling": "Yes/No"
    }
  ],
  "summary": "Optional summary"
}
""",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.7,
            max_tokens=1500,
        )

        return response.choices[0].message.content

    except Exception as e:
        return f"Error: {str(e)}"


# -------------------------------
# Main Loop
# -------------------------------
def main():
    print("=" * 60)
    print("  AgentLens Chatbot (Ollama Local LLMs)")
    print("=" * 60)

    print("\nAsk about LLMs for your project!")
    print("Example: 'Recommend LLMs for coding agent'")
    print("Type 'quit' to exit.\n")

    # Check Ollama models
    models = get_available_models()

    if models:
        print(f"[+] Ollama connected. Models: {', '.join(models)}")
    else:
        print("[-] Ollama not running or no models found.")
        print("Run: ollama pull llama3\n")

    print("-" * 60)

    while True:
        try:
            user_input = input("\nYou: ").strip()

            if user_input.lower() in ["quit", "exit", "q"]:
                print("\nGoodbye! 🚀")
                break

            if not user_input:
                continue

            # Optional web search trigger
            if any(
                kw in user_input.lower()
                for kw in ["latest", "new", "2025", "current", "best"]
            ):
                print("\n[Web Search]")
                print(
                    web_search(
                        "latest LLM models 2025 agentic workflows function calling"
                    )
                )

            response = chat_with_llm(user_input, model="llama3.2:latest")
            display_recommendations(response)

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()
