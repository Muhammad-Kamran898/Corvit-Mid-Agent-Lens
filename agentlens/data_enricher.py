"""Data enricher - merge and deduplicate web and local model data."""

from typing import Optional


def enrich_recommendations(web_models: list[dict], local_models: list[dict]) -> list[dict]:
    """Merge web search results with local Ollama models.

    Args:
        web_models: Models from web search
        local_models: Models from local Ollama

    Returns:
        Deduplicated, merged list of model recommendations
    """
    # Start with web models (typically more comprehensive)
    merged = {model["name"]: model for model in web_models}

    # Merge local models, preferring web data when available
    for local in local_models:
        name = local.get("name", "")
        if name in merged:
            # Merge, fill in missing fields from local
            existing = merged[name]
            merged[name] = _merge_model_data(existing, local)
        else:
            # Add as new (mark as local)
            local["source"] = "local"
            merged[name] = local

    # Add source to web models
    for name in merged:
        if merged[name].get("source") != "local":
            merged[name]["source"] = "web"

    return list(merged.values())


def _merge_model_data(web_model: dict, local_model: dict) -> dict:
    """Merge data from web and local for the same model."""
    merged = web_model.copy()

    # Fill in missing fields from local
    if not merged.get("parameters") or merged.get("parameters") == "Unknown":
        merged["parameters"] = local_model.get("parameters", "Unknown")

    # Add local-specific features
    if local_model.get("key_features"):
        local_features = local_model["key_features"]
        existing_features = merged.get("key_features", [])
        for feat in local_features:
            if feat not in existing_features:
                existing_features.append(feat)
        merged["key_features"] = existing_features

    # Mark as both if we have both sources
    if web_model.get("source") == "web":
        merged["source"] = "web + local"
    elif web_model.get("source") == "local":
        merged["source"] = "local + web"

    return merged


def filter_by_requirements(models: list[dict], requirements: list[str]) -> list[dict]:
    """Filter models based on user requirements.

    Args:
        models: List of model recommendations
        requirements: List of requirement keywords

    Returns:
        Filtered list of models
    """
    if not requirements:
        return models

    filtered = []
    for model in models:
        if _matches_requirements(model, requirements):
            filtered.append(model)

    # If no models match, return all
    return filtered if filtered else models


def _matches_requirements(model: dict, requirements: list[str]) -> bool:
    """Check if model matches the requirements."""
    model_name = model.get("name", "").lower()
    model_desc = model.get("description", "").lower()
    model_features = " ".join(model.get("key_features", [])).lower()

    model_text = f"{model_name} {model_desc} {model_features}"

    for req in requirements:
        if req == "low_cost":
            if any(term in model_text for term in ["mini", "fast", "affordable", "cheap"]):
                return True
        elif req == "fast":
            if any(term in model_text for term in ["fast", "mini", "flash", "speed"]):
                return True
        elif req == "high_quality":
            if any(term in model_text for term in ["gpt-4", "claude 3", "opus", "large"]):
                return True
        elif req == "local":
            if "local" in model_text or "ollama" in model_text:
                return True
        elif req == "open_source":
            if any(term in model_text for term in ["llama", "mistral", "open source", "meta"]):
                return True
        elif req == "function_calling":
            if model.get("tool_calling", False):
                return True

    return False


def rank_by_relevance(models: list[dict], search_terms: str) -> list[dict]:
    """Rank models by relevance to search terms.

    Args:
        models: List of model recommendations
        search_terms: The search query terms

    Returns:
        Sorted list of models (most relevant first)
    """
    search_lower = search_terms.lower()
    terms = search_lower.split()

    def score_model(model: dict) -> int:
        score = 0
        name = model.get("name", "").lower()
        desc = model.get("description", "").lower()
        features = " ".join(model.get("key_features", [])).lower()

        # Prioritize function calling for agentic workflows
        if "agentic" in search_lower or "workflow" in search_lower or "tool" in search_lower:
            if model.get("tool_calling", False):
                score += 10
            if "function calling" in features:
                score += 10

        # Score based on keyword matches
        for term in terms:
            if term in name:
                score += 5
            if term in desc:
                score += 2
            if term in features:
                score += 3

        return score

    return sorted(models, key=score_model, reverse=True)