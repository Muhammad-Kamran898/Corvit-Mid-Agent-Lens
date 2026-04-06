"""AgentLens - AI-powered LLM discovery assistant for agentic workflows."""

import os
import sys
from typing import Optional

from rich.console import Console
from rich.prompt import Prompt
from rich.markdown import Markdown

from agentlens import query_parser, web_search, ollama_client, data_enricher, formatter

console = Console()
#


def main():
    """Main entry point for AgentLens CLI."""
    formatter.print_header("AgentLens - LLM Discovery Assistant")

    console.print("\n[bold]Welcome to AgentLens![/bold]")
    console.print(
        "I'll help you discover and compare LLMs for your agentic AI projects."
    )
    console.print("Type 'quit' or 'exit' to end the session.\n")

    # Check API key status
    _check_api_status()

    # Main interaction loop
    while True:
        try:
            user_query = Prompt.ask(
                "[cyan]What are you building?[/cyan]\n(e.g., 'I need a marketing agent - recommend LLMs')",
                default="recommend LLMs for agentic workflows",
            )

            if user_query.lower() in ["quit", "exit", "q"]:
                console.print("\n[dim]Thank you for using AgentLens! Goodbye.[/dim]")
                break

            if not user_query.strip():
                continue

            # Process the query
            _process_query(user_query)

            console.print()

        except KeyboardInterrupt:
            console.print("\n\n[dim]Goodbye![/dim]")
            break
        except Exception as e:
            formatter.print_error(f"An error occurred: {e}")
            continue


def _check_api_status():
    """Check and display API status."""
    has_api = web_search.has_api_key()
    has_ollama = ollama_client.is_ollama_running()

    if has_api:
        formatter.print_success("OpenAI API connected")
    else:
        formatter.print_warning("OpenAI API key not found (using fallback data)")
        console.print(
            "  [dim]Set OPENAI_API_KEY environment variable for live search[/dim]"
        )

    if has_ollama:
        formatter.print_success("Ollama is running")
    else:
        formatter.print_warning("Ollama not detected (local models unavailable)")
        console.print("  [dim]Run 'ollama serve' to enable local models[/dim]")

    console.print()


def _process_query(user_query: str):
    """Process a user query and display results."""
    # Step 1: Parse the query
    parsed = query_parser.parse_query(user_query)
    formatter.print_info(f"Searching for: {parsed['search_terms']}")

    # Step 2: Fetch from web and local sources
    web_models = web_search.search_llms(parsed["search_terms"])
    local_models = (
        ollama_client.list_models() if ollama_client.is_ollama_running() else []
    )

    # Step 3: Enrich and merge results
    recommendations = data_enricher.enrich_recommendations(web_models, local_models)

    # Step 4: Filter by requirements
    if parsed["requirements"]:
        recommendations = data_enricher.filter_by_requirements(
            recommendations, parsed["requirements"]
        )

    # Step 5: Rank by relevance
    recommendations = data_enricher.rank_by_relevance(
        recommendations, parsed["search_terms"]
    )

    # Step 6: Display results
    console.print()
    title = f"LLM Recommendations for: {parsed['use_case'].title()} Use Case"
    formatter.format_table(recommendations, title=title)

    # Show suggestions
    _show_suggestions(parsed["use_case"])


def _show_suggestions(use_case: str):
    """Show follow-up query suggestions."""
    suggestions = query_parser.suggest_follow_up(use_case)
    console.print("\n[dim]Try asking:[/dim]")
    for i, suggestion in enumerate(suggestions, 1):
        console.print(f"  [dim]{i}.[/dim] {suggestion}")


if __name__ == "__main__":
    main()
