from tcl import plain

TEST = ["Write a 300+ word summary of the wikipedia page about raymond the third count of tripoli without commas"]


def row(instruction, category="open_qa", context=""):
    return {"instruction": instruction, "context": context, "category": category, "response": "unused"}


def test_select_drops_duplicates_long_prompts_and_test_overlap():
    rows = [row("Why is the sky blue?"), row("Why is the sky blue?"), row("x " * 2000), row("  "),
            row("Please write a 300+ word summary of the wikipedia page about raymond the third count of tripoli"),
            row("Summarise this.", "summarization", "Camels store fat in their humps.")]
    got, stats = plain.select(rows, TEST, 10)
    assert sorted(p["prompt"] for p in got) == ["Summarise this.\n\nCamels store fat in their humps.",
                                                "Why is the sky blue?"]
    assert stats == {"dropped: duplicate": 1, "dropped: too long": 1, "dropped: empty": 1,
                     "dropped: overlaps IFEval": 1}


def test_select_is_even_across_categories_and_repeatable():
    rows = [row(f"question number {i} about topic {c}", c) for c in ("a", "b", "c") for i in range(50)]
    got, _ = plain.select(rows, TEST, 30, seed=1)
    assert [sum(p["category"] == c for p in got) for c in ("a", "b", "c")] == [10, 10, 10]
    assert got == plain.select(rows, TEST, 30, seed=1)[0] != plain.select(rows, TEST, 30, seed=2)[0]
