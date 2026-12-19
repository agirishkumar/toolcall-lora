"""Pick which served model answers a chat request: the adapter only when tools are offered.

The adapter is better at tool calls and worse at plain instructions. vLLM holds both in one server, so the
choice is one field per request.
"""


def route(payload, adapter="toolace", base="base"):
    use_tools = bool(payload.get("tools")) and payload.get("tool_choice") != "none"
    return {**payload, "model": adapter if use_tools else base}
