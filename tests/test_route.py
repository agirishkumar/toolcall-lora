from tcl.route import route


def test_adapter_only_when_tools_can_be_called():
    tools = [{"type": "function"}]
    assert route({"tools": tools})["model"] == "toolace"
    for p in ({}, {"tools": []}, {"tools": None}, {"tools": tools, "tool_choice": "none"}):
        assert route(p)["model"] == "base", p


def test_request_is_not_modified():
    p = {"model": "x", "messages": [1]}
    assert route(p) == {"model": "base", "messages": [1]} and p["model"] == "x"
