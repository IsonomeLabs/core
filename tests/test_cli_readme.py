"""The README's CLI section is generated, not hand-copied (iteration-060, DEP-052).

Pin: the block between the markers in ``README.md`` equals what
``examples/gen_cli_readme.py`` renders from the live Typer app, and it names
every leaf command.
"""

from __future__ import annotations

from examples.gen_cli_readme import (
    BEGIN,
    END,
    README,
    apply_block,
    leaf_rows,
    render_block,
)


def test_readme_block_is_byte_identical_to_the_generator() -> None:
    text = README.read_text(encoding="utf-8")
    assert BEGIN in text and END in text
    assert apply_block(text, render_block()) == text, (
        "README.md CLI section is stale; run `python examples/gen_cli_readme.py`"
    )


def test_markers_appear_exactly_once() -> None:
    text = README.read_text(encoding="utf-8")
    assert text.count(BEGIN) == 1
    assert text.count(END) == 1


def test_readme_lists_every_leaf_command_once() -> None:
    rows = leaf_rows()
    assert len(rows) == 8
    text = README.read_text(encoding="utf-8")
    for sig, desc in rows:
        assert f"| `{sig}` | {desc} |" in text


def test_signatures_come_from_the_params() -> None:
    sigs = [sig for sig, _ in leaf_rows()]
    assert "isonome init <name>" in sigs
    assert "isonome cache lookup <topology_hash> <task_type> <vla_version> [options]" in sigs
    # A required option is part of the invocation and is spelled out.
    assert "isonome calibrate --topology-hash [options]" in sigs
    # Commands without options do not get a dangling "[options]".
    assert "isonome init <name> [options]" not in sigs


def test_block_carries_the_exit_code_table_and_docs_link() -> None:
    block = render_block()
    assert "Exit codes: `0` success, `1` command failed, `2` usage error, `3` input " in block
    assert "`5` already exists." in block
    assert "`error: <message>`" in block
    assert "https://github.com/IsonomeLabs/core#cli" in block


def test_apply_block_round_trips() -> None:
    text = "# Title\n\n" + BEGIN + "\nSTALE-BODY\n" + END + "\n\n## Next\n"
    updated = apply_block(text, render_block())
    assert "## Next" in updated
    assert "STALE-BODY" not in updated
    assert apply_block(updated, render_block()) == updated