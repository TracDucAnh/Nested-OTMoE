import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    from fixtures import make_data, make_tiny_model

    base = tmp_path_factory.mktemp("tiny")
    return {"model": make_tiny_model(str(base / "model")), "data": make_data(str(base / "data")), "root": str(base)}


@pytest.fixture(scope="session")
def clean(tiny, tmp_path_factory):
    from fixtures_clean import ALIGN_CONFIG, FT_CONFIG, make_tiny_granite, make_xtreme

    from otmoe.align.data import build_alignment_set, save_alignment_set

    root = tmp_path_factory.mktemp("clean")
    data = tiny["data"]
    obj = build_alignment_set(os.path.join(data, "processed_alignment"), ["flores", "ntrex", "ted"],
                              ["eng_Latn", "deu_Latn", "fra_Latn", "vie_Latn", "zho_Hans"], 6, 42)
    align_set = str(root / "align_set.json")
    save_alignment_set(obj, align_set)
    # no align_data_dir: Nested-OTMoE must probe the shared alignment set only (same data as every arm)
    (root / "align.yaml").write_text(ALIGN_CONFIG + "align_data_dir: /nonexistent\n")
    (root / "ft.yaml").write_text(FT_CONFIG)
    return {"root": str(root), "model": tiny["model"], "data": data, "align_set": align_set,
            "xtreme": make_xtreme(str(root)), "granite": make_tiny_granite(str(root / "granite"), tiny["model"]),
            "align_cfg": str(root / "align.yaml"), "ft_cfg": str(root / "ft.yaml")}
