"""Output formatter for LLM recommendations."""

import json
from typing import Optional
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.markdown import Markdown


console = Console()


def format_table(recommendations: list[dict], title: str = "LLM Recommendations") -> None:
    """Format and display recommendations as a rich table.

    Args:
        recommendations: List of model recommendation dictionaries
        title: Table title
    """
    if not recommendations:
        console.print("[yellow]No models found matching your query.[/yellow]")
        return

    table = Table(
        title=title,
        show_header=True,
        header_style="bold magenta",
        border_style="blue",
        expand=True,
    )

    table.add_column("Model", style="cyan", no_wrap=False, width=18)
    table.add_column("Parameters", style="green", width=10)
    table.add_column("Description", style="white", width=35)
    table.add_column("Key Features", style="yellow", width=20)
    table.add_column("Tool Calling", style="red", width=12)

    for model in recommendations:
        features = ", ".join(model.get("key_features", [])[:3])
        tool_calling = "Yes" if model.get("tool_calling", False) else "No"

        table.add_row(
            model.get("name", "Unknown"),
            model.get("parameters", "Unknown"),
            model.get("description", "")[:50] + "..." if len(model.get("description", "")) > 50 else model.get("description", ""),
            features,
            tool_calling,
        )

    console.print(table)
    console.print(f"\n[dim]Showing {len(recommendations)} models[/dim]")


def format_json(recommendations: list[dict], pretty: bool = True) -> str:
    """Format recommendations as JSON.

    Args:
        recommendations: List of model recommendation dictionaries
        pretty: Whether to pretty-print the JSON

    Returns:
        JSON string
    """
    if pretty:
        return json.dumps(recommendations, indent=2)
    return json.dumps(recommendations)


def format_markdown(recommendations: list[dict]) -> str:
    """Format recommendations as Markdown.

    Args:
        recommendations: List of model recommendation dictionaries

    Returns:
        Markdown formatted string
    """
    lines = [
        "# LLM Recommendations",
        "",
        "| Model | Parameters | Description | Key Features | Tool Calling |",
        "|-------|------------|-------------|--------------|--------------|",
    ]

    for model in recommendations:
        features = ", ".join(model.get("key_features", [])[:3])
        tool_calling = "Yes" if model.get("tool_calling", False) else "No"
        name = model.get("name", "Unknown")
        params = model.get("parameters", "Unknown")
        desc = model.get("description", "")[:40]
        if len(model.get("description", "")) > 40:
            desc += "..."

        lines.append(f"| {name} | {params} | {desc} | {features} | {tool_calling} |")

    return "\n".join(lines)


def format_panel(model: dict) -> None:
    """Format a single model as a rich panel.

    Args:
        model: Model dictionary
    """
    name = model.get("name", "Unknown")
    params = model.get("parameters", "Unknown")
    desc = model.get("description", "No description available")
    features = "\n".join([f"• {f}" for f in model.get("key_features", [])])
    tool_calling = "✅ Yes" if model.get("tool_calling", False) else "❌ No"

    content = f"""[bold]Parameters:[/bold] {params}

[bold]Description:[/bold] {desc}

[bold]Key Features:[/bold]
{features}

[bold]Tool/Function Calling:[/bold] {tool_calling}"""

    panel = Panel(
        content,
        title=f"[cyan]{name}[/cyan]",
        border_style="blue",
        expand=False,
    )
    console.print(panel)


def print_header(title: str) -> None:
    """Print a styled header.

    Args:
        title: Header text
    """
    console.print(Panel.fit(
        f"[bold cyan]{title}[/bold cyan]",
        border_style="blue",
        padding=(0, 2),
    ))


def print_success(message: str) -> None:
    """Print a success message.

    Args:
        message: Message text
    """
    console.print(f"[green]+[/green] {message}")


def print_error(message: str) -> None:
    """Print an error message.

    Args:
        message: Error text
    """
    console.print(f"[red]x[/red] {message}")


def print_warning(message: str) -> None:
    """Print a warning message.

    Args:
        message: Warning text
    """
    console.print(f"[yellow]![/yellow] {message}")


def print_info(message: str) -> None:
    """Print an info message.

    Args:
        message: Info text
    """
    console.print(f"[blue]i[/blue] {message}")