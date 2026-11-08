from oattt.envs.base import Task
from oattt.stream.task_order import make_stream, probe_set

TASKS = [Task(f"t{i:03d}", "x", "p") for i in range(100)]


def test_orders_permute_same_subset():
    a, b = make_stream(TASKS, 30, 0), make_stream(TASKS, 30, 1)
    assert {t.task_id for t in a} == {t.task_id for t in b}
    assert [t.task_id for t in a] != [t.task_id for t in b]
    assert [t.task_id for t in a] == [t.task_id for t in make_stream(TASKS, 30, 0)]


def test_probe_is_prefix():
    s = make_stream(TASKS, 30, 2)
    assert probe_set(s, 5) == s[:5]
