import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import todo


def test_add_assigns_increasing_ids():
    tasks = []
    todo.add_task(tasks, "birinchi")
    todo.add_task(tasks, "ikkinchi")
    assert [t["id"] for t in tasks] == [1, 2]


def test_id_not_reused_after_remove():
    tasks = []
    todo.add_task(tasks, "a")
    todo.add_task(tasks, "b")
    todo.remove_task(tasks, 1)
    assert todo.add_task(tasks, "c")["id"] == 3


def test_empty_text_rejected():
    with pytest.raises(ValueError):
        todo.add_task([], "   ")


def test_done_and_missing():
    tasks = []
    todo.add_task(tasks, "x")
    assert todo.mark_done(tasks, 1)["done"] is True
    with pytest.raises(KeyError):
        todo.mark_done(tasks, 99)


def test_format_only_open():
    tasks = []
    todo.add_task(tasks, "a")
    todo.add_task(tasks, "b")
    todo.mark_done(tasks, 1)
    out = todo.format_tasks(tasks, only_open=True)
    assert "b" in out and "[x]" not in out
    assert todo.format_tasks([]) == "Vazifalar yo'q."


def test_cli_roundtrip_with_uzbek_text(tmp_path, capsys):
    f = str(tmp_path / "t.json")
    assert todo.main(["--file", f, "add", "Oʻqish: gʻoya"]) == 0
    assert todo.main(["--file", f, "done", "1"]) == 0
    assert todo.main(["--file", f, "list"]) == 0
    assert "[x] Oʻqish: gʻoya" in capsys.readouterr().out
    assert "Oʻqish" in Path(f).read_text(encoding="utf-8")


def test_cli_error_exit_code(tmp_path):
    assert todo.main(["--file", str(tmp_path / "t.json"), "done", "5"]) == 1


def test_corrupt_file(tmp_path):
    f = tmp_path / "t.json"
    f.write_text("{buzuq", encoding="utf-8")
    with pytest.raises(SystemExit):
        todo.load(f)
