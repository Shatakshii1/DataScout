import json

import pytest

from datascout.cli import main
from datascout.splits import (SplitError, check_integrity, config_fingerprint, freeze, load_lock, load_questions,
                              record_test_run, row_hash, select_rows)


def rows():
    return [{"id": "a", "split": "dev", "question": "dev q", "expected": {}},
            {"id": "b", "split": "test", "question": "test q1", "expected": {"abstain": True}},
            {"id": "c", "split": "test", "question": "test q2", "expected": {}}]


def write(tmp_path, rs):
    p = tmp_path / "q.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rs))
    return p


def test_dev_selection_never_contains_test_rows(tmp_path):
    lock = freeze(rows(), tmp_path / "lock.json")
    assert [r["id"] for r in select_rows(rows(), "dev", lock)] == ["a"]
    assert [r["id"] for r in select_rows(rows(), "dev", None)] == ["a"]          # unfrozen dev still works


def test_test_split_needs_a_freeze_and_the_final_flag(tmp_path):
    with pytest.raises(SplitError, match="not frozen"):
        select_rows(rows(), "test", None, final=True)
    lock = freeze(rows(), tmp_path / "lock.json")
    with pytest.raises(SplitError, match="--final"):
        select_rows(rows(), "test", lock, final=False)
    assert [r["id"] for r in select_rows(rows(), "test", lock, final=True)] == ["b", "c"]


def test_freeze_refuses_to_overwrite_without_force(tmp_path):
    freeze(rows(), tmp_path / "lock.json")
    with pytest.raises(SplitError, match="already exists"):
        freeze(rows(), tmp_path / "lock.json")
    freeze(rows(), tmp_path / "lock.json", force=True)


@pytest.mark.parametrize("mutate,msg", [
    (lambda rs: rs[1].update(question="easier test q1"), "edited after freezing"),
    (lambda rs: rs[1].update(split="dev"), "moved out of the test split"),
    (lambda rs: rs.pop(2), "was deleted"),
    (lambda rs: rs.append({"id": "d", "split": "test", "question": "new", "expected": {}}), "added after freezing"),
])
def test_tampering_with_frozen_test_questions_is_detected_even_on_dev_runs(tmp_path, mutate, msg):
    lock = freeze(rows(), tmp_path / "lock.json")
    rs = rows()
    mutate(rs)
    with pytest.raises(SplitError, match=msg):
        select_rows(rs, "dev", lock)
    with pytest.raises(SplitError, match=msg):
        check_integrity(rs, lock)


def test_editing_dev_questions_is_allowed(tmp_path):
    lock = freeze(rows(), tmp_path / "lock.json")
    rs = rows()
    rs[0]["question"] = "reworded dev question"
    assert select_rows(rs, "dev", lock)[0]["question"] == "reworded dev question"


def test_questions_need_unique_ids_and_valid_splits(tmp_path):
    with pytest.raises(SplitError, match="unique"):
        load_questions(write(tmp_path, [rows()[0], rows()[0]]))
    with pytest.raises(SplitError, match="split"):
        load_questions(write(tmp_path, [{"id": "z", "split": "val", "question": "q"}]))


def test_hash_is_order_independent_and_content_sensitive():
    assert row_hash({"a": 1, "b": 2}) == row_hash({"b": 2, "a": 1}) and row_hash({"a": 1}) != row_hash({"a": 2})


def test_test_run_log_flags_a_changed_system(tmp_path):
    log = tmp_path / "runs.jsonl"
    assert record_test_run(log, {"n": 8}, "aaa") == (1, False)
    assert record_test_run(log, {"n": 8}, "aaa") == (2, False)          # re-run, same system: still logged
    assert record_test_run(log, {"n": 8}, "bbb") == (3, True)           # system changed between test runs: tuning
    assert len(log.read_text().splitlines()) == 3


def test_fingerprint_changes_when_source_changes(tmp_path):
    (tmp_path / "m.py").write_text("x = 1")
    before = config_fingerprint(tmp_path)
    (tmp_path / "m.py").write_text("x = 2")
    assert config_fingerprint(tmp_path) != before


def test_cli_enforces_the_split(tmp_path, capsys):
    q, lock = write(tmp_path, rows()), tmp_path / "lock.json"
    base = ["fin", "eval", "--questions", str(q), "--lock", str(lock), "--verified", "eval/verified_values.csv",
            "--skip-retrieval", "--skip-agent"]
    with pytest.raises(SystemExit, match="not frozen"):
        main(base + ["--split", "test", "--final"])
    main(["fin", "freeze", "--questions", str(q), "--lock", str(lock)])
    with pytest.raises(SystemExit, match="--final"):
        main(base + ["--split", "test"])
    main(base + ["--split", "test", "--final"])                          # allowed
    assert "split=test: 2 questions" in capsys.readouterr().out
    q.write_text(q.read_text().replace("test q1", "easier test q1"))     # tamper after freezing
    with pytest.raises(SystemExit, match="edited after freezing"):
        main(base + ["--split", "dev"])
