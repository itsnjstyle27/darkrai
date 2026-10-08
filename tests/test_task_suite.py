"""The evaluation suite must be deterministic, leakage-free, and correctly checked."""

from experiments.task_suite import EvalTask, check_output, generate_split, generate_tasks


def test_generation_is_deterministic_per_seed():
    first = [task.to_dict() for task in generate_tasks(seed=3, per_category=4)]
    second = [task.to_dict() for task in generate_tasks(seed=3, per_category=4)]
    assert first == second
    assert first != [task.to_dict() for task in generate_tasks(seed=4, per_category=4)]


def test_train_and_test_splits_never_share_prompts():
    train, test = generate_split(seed=5, train_per_category=10, test_per_category=8)
    assert not {task.prompt for task in train} & {task.prompt for task in test}
    assert len({task.task_id for task in train + test}) == len(train) + len(test)


def test_checkers_accept_correct_and_reject_wrong_outputs():
    number = EvalTask("t", "arithmetic", "p", "calculator", {"type": "number", "value": 467})
    assert check_output(number, [{"result": 467}]) and not check_output(number, [{"result": 466}])
    line = EvalTask("t", "list_stats", "p", "python", {"type": "exact_line", "value": "[7, 11, 31]"})
    assert check_output(line, [{"stdout": "[7, 11, 31]\n", "stderr": ""}])
    assert not check_output(line, [{"stdout": "[7, 11]\n", "stderr": ""}])
    final = EvalTask("t", "multi_step", "p", "calculator", {"type": "final_number", "value": 600})
    assert check_output(final, [{"result": 300}, {"result": 600}])
    assert not check_output(final, [{"result": 600}, {"result": 300}])
    passage = EvalTask("t", "document_qa", "p", "document_search", {"type": "contains", "value": "24 days"})
    assert check_output(passage, [{"matches": [{"document": "h.md", "text": "receive 24 days of paid leave"}]}])
