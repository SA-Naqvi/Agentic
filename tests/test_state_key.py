from oattt.envs.alfworld_state import AlfworldStateTracker


def run(steps, abstraction="coarse", goal="pick_and_place_simple"):
    tr = AlfworldStateTracker(goal, abstraction)
    for a, o in steps:
        tr.update(a, o)
    return tr


def test_canonical_tracking():
    tr = run([("go to countertop 1", "You arrive at countertop 1. On the countertop 1, you see an apple 1."),
              ("take apple 1 from countertop 1", "You pick up the apple 1 from the countertop 1."),
              ("go to fridge 1", "You arrive at fridge 1. The fridge 1 is closed."),
              ("open fridge 1", "You open the fridge 1. The fridge 1 is open. In it, you see nothing.")])
    goal, loc, hold, opened, mod = tr.canonical()
    assert loc == "fridge" and hold == ("apple",) and opened == ("fridge",)


def test_put_and_failed_goto():
    tr = run([("take apple 1 from countertop 1", "You pick up the apple 1 from the countertop 1."),
              ("go to sinkbasin 1", "Nothing happens."),
              ("move apple 1 to countertop 1", "You move the apple 1 to the countertop 1.")])
    _, loc, hold, _, _ = tr.canonical()
    assert loc == "start" and hold == ()


def test_coarse_key_recurs_across_instances():
    a = run([("go to drawer 1", "You arrive at drawer 1. The drawer 1 is closed.")])
    b = run([("go to drawer 3", "You arrive at drawer 3. The drawer 3 is closed.")])
    assert a.key() == b.key()
    af = run([("go to drawer 1", "x")], "fine")
    bf = run([("go to drawer 3", "x")], "fine")
    assert af.key() != bf.key()


def test_goal_type_in_key():
    assert run([], goal="pick_and_place_simple").key() != run([], goal="look_at_obj_in_light").key()


def test_heat_marker():
    tr = run([("heat apple 1 with microwave 1", "You heat the apple 1 using the microwave 1.")])
    assert "heat:apple" in tr.canonical()[4]
