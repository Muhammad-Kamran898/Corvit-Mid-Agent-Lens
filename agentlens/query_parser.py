"""Query parser for natural language queries."""

import re
from typing import Optional


def parse_query(user_query: str) -> dict:
    """Parse natural language query to extract search parameters.

    Args:
        user_query: The user's natural language query

    Returns:
        Dictionary with parsed query parameters:
        - use_case: The intended use case (marketing, coding, etc.)
        - requirements: List of requirements (function calling, low cost, etc.)
        - search_terms: Refined search terms for web search
    """
    query_lower = user_query.lower()

    # Extract use cases
    use_case = _extract_use_case(query_lower)

    # Extract requirements
    requirements = _extract_requirements(query_lower)

    # Build refined search terms
    search_terms = _build_search_terms(query_lower, use_case, requirements)

    return {
        "use_case": use_case,
        "requirements": requirements,
        "search_terms": search_terms,
        "original_query": user_query,
    }


def _extract_use_case(query: str) -> str:
    """Extract the primary use case from query."""
    use_cases = {
        "marketing": ["marketing", "content", "copywriting", "advertising"],
        "coding": ["coding", "programming", "developer", "code", "software"],
        "research": ["research", "analysis", "academic", "data analysis"],
        "customer_service": ["customer", "support", "chatbot", "service"],
        "creative": ["creative", "writing", "storytelling", "creative writing"],
        "general": ["general", "default", "any"],
    }

    for use_case, keywords in use_cases.items():
        if any(kw in query for kw in keywords):
            return use_case

    return "general"


def _extract_requirements(query: str) -> list[str]:
    """Extract requirements/preferences from query."""
    requirements = []

    # Cost-related
    if any(kw in query for kw in ["cheap", "affordable", "low cost", "budget"]):
        requirements.append("low_cost")

    # Performance-related
    if any(kw in query for kw in ["fast", "quick", "speed", "realtime"]):
        requirements.append("fast")

    # Quality-related
    if any(kw in query for kw in ["best", "high quality", "powerful", "advanced"]):
        requirements.append("high_quality")

    # Privacy-related
    if any(kw in query for kw in ["privacy", "local", "private", "on-premise"]):
        requirements.append("local")

    # Open source
    if any(kw in query for kw in ["open source", "open-source", "oss"]):
        requirements.append("open_source")

    # Function calling (critical for agentic)
    if any(kw in query for kw in ["function", "tool", "agentic", "workflow", "api"]):
        requirements.append("function_calling")

    return requirements


def _build_search_terms(query: str, use_case: str, requirements: list[str]) -> str:
    """Build refined search terms from query."""
    terms = ["LLMs"]

    # Add use case
    if use_case != "general":
        terms.append(use_case)

    # Add agentic/workflow focus
    if any(kw in query for kw in ["agent", "agentic", "workflow", "tool", "function"]):
        terms.append("agentic AI")
        terms.append("function calling")

    # Add specific requirements
    if "low_cost" in requirements:
        terms.append("affordable")
    if "fast" in requirements:
        terms.append("low latency")
    if "open_source" in requirements:
        terms.append("open source")

    return " ".join(terms)


def suggest_follow_up(use_case: str) -> list[str]:
    """Suggest follow-up queries based on use case."""
    suggestions = {
        "marketing": [
            "What are the best LLMs for content generation?",
            "Which models excel at marketing copy?",
        ],
        "coding": [
            "Best LLMs for code completion?",
            "Which models have the best developer tools?",
        ],
        "research": [
            "Best LLMs for data analysis?",
            "Which models handle long documents best?",
        ],
        "customer_service": [
            "Best LLMs for chatbot development?",
            "Which models are best for customer support?",
        ],
        "creative": [
            "Best LLMs for creative writing?",
            "Which models excel at storytelling?",
        ],
        "general": [
            "What are the best LLMs for agentic workflows?",
            "Which models have the best function calling?",
        ],
    }
    return suggestions.get(use_case, suggestions["general"])