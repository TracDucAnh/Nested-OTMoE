"""Inference-time baselines use the grids of their papers, and selections made on an older grid re-run."""
import json
import os

import torch

from otmoe.interventions import INCLINE_GRID, STEERING_GRID, steering_args, steering_grid


def test_paper_grids():
    assert {g["steer_tau"] for g in STEERING_GRID} == {0.25, 0.3, 0.4, 0.5}
    assert {g["steer_mode"] for g in STEERING_GRID} == {"soft", "hard"}
    assert all(g["steer_lambda"] == 0.5 for g in STEERING_GRID if g["steer_mode"] == "soft")
    assert [g["alpha"] for g in INCLINE_GRID] == [round(0.1 * k, 1) for k in range(-10, 11)]
    hard = steering_args({"steer_tau": 0.3, "steer_mode": "hard"}, [10, 20])
    assert hard.steering == "hard" and hard.steer_layers == [11, 21]


def test_relative_tau_fallback_keeps_the_grid_shape():
    delta = torch.zeros(30, 8)
    delta[12, 3] = 0.1                        # no paper tau selects anything
    grid = steering_grid(delta, list(range(10, 21)))
    assert len(grid) == len(STEERING_GRID) and all(g["relative_tau_fallback"] for g in grid)
    assert max(g["steer_tau"] for g in grid) < 0.1     # the largest tau still selects the top expert


def test_incline_fit_is_plain_least_squares():
    from otmoe.interventions.incline import Incline

    torch.manual_seed(0)
    x, w = torch.randn(64, 8, dtype=torch.float64), torch.randn(8, 8, dtype=torch.float64)
    inc = Incline.__new__(Incline)
    inc._last_token_states = lambda dec, tok, texts, *a: {0: x} if texts == "src" else {0: x @ w}
    inc.fit(None, None, "src", "tgt", "cpu")
    assert torch.allclose(inc.W[0].double(), w, atol=1e-4)


def test_selection_on_an_old_grid_reruns(tmp_path):
    from otmoe.pipeline import Job, selection_outdated

    out = tmp_path / "select" / "incline" / "s42"
    out.mkdir(parents=True)
    (out / "DONE.json").write_text("{}")
    (out / "selected.json").write_text(json.dumps({"config": {"alpha": 0.5}}))
    job = Job("select/incline/s42", "select", str(out), [], lambda: ["true"])
    assert "selection grid" in selection_outdated(job)
    from otmoe.interventions import save_selected
    save_selected(os.path.join(out, "selected.json"), "incline", {"alpha": 0.5}, [])
    assert selection_outdated(job) is None
