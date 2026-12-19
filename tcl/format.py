"""The exact text the model is trained to emit. It must match Qwen3's chat template and vLLM's hermes parser."""
import json


def render_calls(calls):
    """[(name, args)] -> the assistant turn as Qwen3's template writes tool calls."""
    return "\n".join('<tool_call>\n' + json.dumps({"name": n, "arguments": a}, ensure_ascii=False) + '\n</tool_call>'
                     for n, a in calls)
