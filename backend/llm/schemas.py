"""Convert tool JSON Schemas into the subset that structured-output decoders accept."""

from __future__ import annotations

from typing import Any, Dict

_KEEP = {"type", "properties", "required", "items", "enum", "const", "description", "anyOf"}


def structured_output_schema(schema: Dict[str, Any], required_only: bool = True) -> Dict[str, Any]:
    """Strip validation-only keywords (lengths, ranges, patterns) and close every object.

    Constrained decoders support a core subset of JSON Schema. The original
    schema is still enforced locally after generation, so nothing is lost.
    With ``required_only`` the model is asked only for required fields; tool
    defaults cover the optional ones.
    """
    result: Dict[str, Any] = {key: value for key, value in schema.items() if key in _KEEP}
    if schema.get("type") == "object":
        properties = schema.get("properties", {})
        required = list(schema.get("required", []))
        names = required if required_only else list(properties)
        result["properties"] = {
            name: structured_output_schema(properties[name], required_only) for name in names if name in properties
        }
        result["required"] = [name for name in names if name in properties]
        result["additionalProperties"] = False
    if "items" in schema and isinstance(schema["items"], dict):
        result["items"] = structured_output_schema(schema["items"], required_only)
    if "anyOf" in schema:
        result["anyOf"] = [structured_output_schema(option, required_only) for option in schema["anyOf"]]
    return result
