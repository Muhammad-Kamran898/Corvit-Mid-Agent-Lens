"""Ollama local model client."""

import requests
from typing import Optional

OLLAMA_BASE_URL = "http://localhost:11434"


def list_models() -> list[dict]:
    """Get all available local Ollama models."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        response.raise_for_status()
        data = response.json()
        return [
            {
                "name": model.get("name", ""),
                "model": model.get("name", ""),
                "parameters": _extract_parameters(model),
                "description": model.get("details", {}).get("format", "Ollama model"),
                "key_features": ["Local execution", "Privacy-focused", "No API costs"],
                "tool_calling": _check_tool_support(model),
            }
            for model in data.get("models", [])
        ]
    except requests.exceptions.RequestException as e:
        return []


def get_model_info(model_name: str) -> Optional[dict]:
    """Get detailed information for a specific model."""
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/show",
            json={"name": model_name},
            timeout=5,
        )
        response.raise_for_status()
        data = response.json()
        return {
            "name": data.get("model", model_name),
            "parameters": data.get("parameters", "Unknown"),
            "description": data.get("model", model_name),
            "key_features": _parse_modelfile(data),
            "tool_calling": False,
        }
    except requests.exceptions.RequestException:
        return None


def _extract_parameters(model: dict) -> str:
    """Extract parameter size from model data."""
    details = model.get("details", {})
    param_size = details.get("parameter_size", "")
    if param_size:
        return param_size
    return "Unknown"


def _check_tool_support(model: dict) -> bool:
    """Check if model supports tools/functions."""
    # Ollama models generally don't support tools in the same way
    # This is a simplified check
    return False


def _parse_modelfile(data: dict) -> list[str]:
    """Parse model capabilities from modelfile."""
    features = ["Local execution"]
    if data.get("supports", []):
        features.append("Multi-modal")
    return features


def is_ollama_running() -> bool:
    """Check if Ollama service is running."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=2)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False