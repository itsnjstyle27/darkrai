"""Prompt template shared by goal-parser training and inference."""

GOAL_JSON_TOKENS = ("{", "}")


def add_goal_json_tokens(tokenizer, model=None) -> int:
    """Teach a T5 tokenizer about JSON braces, which its base vocab maps to <unk>."""
    added = tokenizer.add_tokens(list(GOAL_JSON_TOKENS))
    if model is not None and len(tokenizer) > model.get_input_embeddings().num_embeddings:
        model.resize_token_embeddings(len(tokenizer))
    return added


def build_goal_prompt(goal_text: str) -> str:
    return (
        "Extract a goal into exactly one valid JSON object with keys: "
        '"objective" (string), "entities" (list of strings), '
        '"constraints" (object), and "required_output" (string). '
        "Return only JSON without explanation.\n"
        f"Goal: {goal_text}\n"
        "JSON:"
    )
