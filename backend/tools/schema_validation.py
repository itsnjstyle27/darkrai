"""Small, dependency-free JSON Schema validator for trusted tool contracts.

Supports the common Draft 2020-12 keywords used by the tool registry. Unknown
keywords are ignored so tools can add documentation metadata without changing
runtime behavior.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List

try:
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import SchemaError
except ImportError:  # Lightweight fallback for a local checkout before requirements are installed.
    Draft202012Validator = None
    SchemaError = ValueError


def validate_json_schema(value: Any, schema: Dict[str, Any], path: str = "$") -> List[str]:
    json_issue = _json_compatibility_issue(value, path)
    if json_issue:
        return [json_issue]
    if Draft202012Validator is not None:
        try:
            Draft202012Validator.check_schema(schema)
            validator = Draft202012Validator(schema)
            schema_errors = sorted(validator.iter_errors(value), key=lambda error: list(error.absolute_path))
            return [
                f"{path}{''.join(f'[{part}]' if isinstance(part, int) else f'.{part}' for part in error.absolute_path)}: {error.message}"
                for error in schema_errors
            ]
        except SchemaError as exc:
            return [f"{path}: invalid tool schema: {exc.message}"]

    errors: List[str] = []
    if not isinstance(schema, dict):
        return [f"{path}: schema must be an object"]

    for subschema in schema.get("allOf", []):
        errors.extend(validate_json_schema(value, subschema, path))
    for subschema in schema.get("anyOf", []):
        if not any(not validate_json_schema(value, candidate, path) for candidate in subschema):
            errors.append(f"{path}: does not match any allowed schema")
    if "oneOf" in schema:
        matching = sum(not validate_json_schema(value, candidate, path) for candidate in schema["oneOf"])
        if matching != 1:
            errors.append(f"{path}: must match exactly one allowed schema")
    if "not" in schema and not validate_json_schema(value, schema["not"], path):
        errors.append(f"{path}: matches a forbidden schema")

    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: must equal {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: must be one of {schema['enum']!r}")

    expected = schema.get("type")
    expected_types = expected if isinstance(expected, list) else [expected] if expected else []
    type_checks = {
        "object": lambda x: isinstance(x, dict),
        "array": lambda x: isinstance(x, list),
        "string": lambda x: isinstance(x, str),
        "boolean": lambda x: isinstance(x, bool),
        "integer": lambda x: isinstance(x, int) and not isinstance(x, bool),
        "number": lambda x: isinstance(x, (int, float)) and not isinstance(x, bool),
        "null": lambda x: x is None,
    }
    if expected_types and not any(type_checks.get(t, lambda _: False)(value) for t in expected_types):
        errors.append(f"{path}: expected type {' or '.join(expected_types)}, got {type(value).__name__}")
        return errors

    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}.{key}: required property is missing")
        properties = schema.get("properties", {})
        for key, child in value.items():
            if key in properties:
                errors.extend(validate_json_schema(child, properties[key], f"{path}.{key}"))
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}.{key}: additional property is not allowed")
            elif isinstance(schema.get("additionalProperties"), dict):
                errors.extend(validate_json_schema(child, schema["additionalProperties"], f"{path}.{key}"))
        if len(value) < schema.get("minProperties", 0):
            errors.append(f"{path}: has fewer than {schema['minProperties']} properties")
        if "maxProperties" in schema and len(value) > schema["maxProperties"]:
            errors.append(f"{path}: has more than {schema['maxProperties']} properties")
    elif isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            errors.append(f"{path}: has fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: has more than {schema['maxItems']} items")
        if schema.get("uniqueItems") and len(value) != len({repr(item) for item in value}):
            errors.append(f"{path}: items must be unique")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, child in enumerate(value):
                errors.extend(validate_json_schema(child, item_schema, f"{path}[{index}]"))
    elif isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            errors.append(f"{path}: is shorter than {schema['minLength']} characters")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: is longer than {schema['maxLength']} characters")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errors.append(f"{path}: does not match the required pattern")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and not math.isfinite(value):
            errors.append(f"{path}: must be a finite JSON number")
            return errors
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: is below the minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: is above the maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: must be greater than {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
            errors.append(f"{path}: must be less than {schema['exclusiveMaximum']}")
    return errors


def _json_compatibility_issue(value: Any, path: str) -> str | None:
    """Reject Python-only values before schema evaluation or JSON persistence."""
    if value is None or isinstance(value, (str, bool, int)):
        return None
    if isinstance(value, float):
        return None if math.isfinite(value) else f"{path}: must be a finite JSON number"
    if isinstance(value, list):
        for index, child in enumerate(value):
            issue = _json_compatibility_issue(child, f"{path}[{index}]")
            if issue:
                return issue
        return None
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                return f"{path}: JSON object keys must be strings"
            issue = _json_compatibility_issue(child, f"{path}.{key}")
            if issue:
                return issue
        return None
    return f"{path}: {type(value).__name__} cannot be represented as JSON"
