"""The independent-sampling mode of the designer (feedback=False; docs/plan_after_v1.md §2.2): every request shows only
the start program and the instruction, never scores, failures, rejections or other programs."""
from advevolve.designer import prompts
from advevolve.designer.evolve import Designer

SLOT = "pibt.generator"


def designer(tmp_path, feedback):
    return Designer("pibt", SLOT, evaluator=None, llm=None, run_dir=tmp_path / "d", feedback=feedback)


def test_sample_prompt_shows_only_the_start_program(tmp_path):
    d = designer(tmp_path, feedback=False)
    seed = d.programs[d.seed_key]
    # a scored, failing program in the pool must not leak into a sampling request
    other = d.add_program("def generate(order, step, view):\n    return None\n", [seed.key], "improve", idea="x")
    other.fitness, other.solved, other.n = 0.9, 50, 60
    assert set(d.ops) == {"sample"}
    for _ in range(5):
        user, parents = d._prompt("sample")
        assert [p.key for p in parents] == [seed.key]
        assert seed.source.strip() in user
        assert other.source.strip() not in user
        for leak in ("fitness", "solved", "Parent", "rejected", "Instances where"):
            assert leak not in user
        assert user == prompts.user_prompt_sample(seed.source)


def test_feedback_mode_is_unchanged(tmp_path):
    d = designer(tmp_path, feedback=True)
    assert set(d.ops) == {"improve", "combine", "explore", "simplify"}
    assert d.feedback
