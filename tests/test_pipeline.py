"""End-to-end smoke test on CPU with a tiny random MoE (see fixtures.py). Checks that every entry point runs
and writes its outputs -- not model quality."""

import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANGS = ["eng_Latn", "deu_Latn", "fra_Latn", "vie_Latn", "zho_Hans"]


def _common_train(tiny, out):
    d = tiny["data"]
    return ["--model_name_or_path", tiny["model"], "--output_dir", out, "--dtype", "float32",
            "--attn_implementation", "eager", "--device", "cpu", "--layers", "2-3", "--num_train_epochs", "1",
            "--batch_size", "4", "--save_steps", "1000", "--log_every", "1", "--task_max_length", "256",
            "--snli_file", f"{d}/english_task/snli/train.json", "--squad_file", f"{d}/english_task/squad/train.json",
            "--mmlu_file", f"{d}/english_task/mmlu/auxiliary_train.json"]


def _train(argv):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import train

    train.main(argv)


def _lines(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def test_train_sft_and_midalign(tiny, tmp_path):
    out = str(tmp_path / "sft")
    _train(["--config", f"{ROOT}/configs/train/sft.yaml"] + _common_train(tiny, out))
    assert os.path.exists(f"{out}/final/adapter_config.json")
    assert {r["type"] for r in _lines(f"{out}/diagnostics/train_log.jsonl")} == {"task"}

    out = str(tmp_path / "midalign")
    _train(["--config", f"{ROOT}/configs/train/midalign.yaml"] + _common_train(tiny, out) + [
        "--align_data_dir", f"{tiny['data']}/processed_alignment", "--align_pairs_per_lang", "5",
        "--align_batch_size", "4", "--align_micro_batch_size", "2"])
    log = _lines(f"{out}/diagnostics/train_log.jsonl")
    assert [r["type"] for r in log[:4]] == ["task", "align", "task", "align"]
    assert all("align_loss" in r for r in log if r["type"] == "align")


def test_train_nested_otmoe(tiny, tmp_path):
    out = str(tmp_path / "nested")
    nested = ["--align_data_dir", f"{tiny['data']}/processed_alignment", "--languages", *LANGS,
              "--probe_samples", "4", "--align_batch_size", "4", "--align_micro_batch_size", "2",
              "--max_records", "--refresh_every", "3", "--refresh_probe_samples", "3",
              "--prior", "diagonal", "--prior_rho", "0.5", "--eta_quantile", "0.8"]
    _train(["--config", f"{ROOT}/configs/train/nested_otmoe.yaml"] + _common_train(tiny, out) + nested)
    log = _lines(f"{out}/diagnostics/train_log.jsonl")
    align = [r for r in log if r["type"] == "align"]
    assert align and all(r["ot_loss"] > 0 and r["anchors_per_item"] >= 1 for r in align)
    mix = json.load(open(f"{out}/mixture/mixture.json"))
    assert sorted(mix["languages"]) == sorted(LANGS)
    assert any(f.startswith("mixture_step") for f in os.listdir(f"{out}/mixture"))  # refresh happened
    # routers stay frozen (lora_router: false), attention / experts of the band are adapted by the OT step
    from safetensors.torch import load_file

    weights = load_file(f"{out}/final/adapter_model.safetensors")
    assert not any("mlp.gate." in k for k in weights)
    assert any("self_attn" in k and "lora_B" in k and weights[k].abs().max() > 0 for k in weights)

    # pure alignment (no task step), anchors not detached
    out2 = str(tmp_path / "nested_align_only")
    _train(["--config", f"{ROOT}/configs/train/nested_otmoe.yaml"] + _common_train(tiny, out2) + nested + [
        "--tasks", "none", "--no-detach_anchor", "--refresh_every", "0"])
    assert {r["type"] for r in _lines(f"{out2}/diagnostics/train_log.jsonl")} == {"align"}

    # Stage 0/1 standalone, reusing the training YAML
    probe_out = str(tmp_path / "probe")
    subprocess.run([sys.executable, f"{ROOT}/scripts/probe.py", "--config", f"{ROOT}/configs/train/nested_otmoe.yaml",
                    "--model_name_or_path", tiny["model"], "--dtype", "float32", "--layers", "2-3",
                    "--align_data_dir", f"{tiny['data']}/processed_alignment", "--languages", *LANGS,
                    "--probe_samples", "4", "--output_dir", probe_out], check=True, cwd=ROOT)
    for f in ("mixture.json", "dissimilarity.csv", "competence.csv", "dissimilarity.png", "signatures.npz"):
        assert os.path.exists(f"{probe_out}/{f}")

    # evaluation: vanilla, router steering, trained adapter; then the results table
    d = tiny["data"]
    common = ["--model_name_or_path", tiny["model"], "--dtype", "float32", "--xnli_root", f"{d}/downstream/xnli",
              "--xquad_root", f"{d}/downstream/xquad", "--mmmlu_root", f"{d}/downstream/mmmlu",
              "--mt_root", f"{d}/mt_translation", "--mmlu_english_path", f"{d}/english_task/mmlu/test.json",
              "--steer_flores_dir", f"{d}/processed_alignment", "--max_new_tokens", "4"]
    res = tmp_path / "results"
    runs = {
        "vanilla": ["--benchmarks", "xnli", "xquad", "mmmlu", "mt", "--bleu_tokenize", "13a"],  # offline
        "router_steering": ["--config", f"{ROOT}/configs/eval/router_steering.yaml", "--steer_tau", "0.0",
                            "--steer_layers", "2", "4", "--steer_id_samples", "4"],
        "nested_otmoe": ["--adapter", f"{out}/final"],
    }
    for name, extra in runs.items():
        subprocess.run([sys.executable, f"{ROOT}/scripts/evaluate.py", *common, "--output_dir", str(res / name), *extra],
                       check=True, cwd=ROOT)
        run = json.load(open(res / name / "run.json"))
        assert run["signature"]["prompt_style"] == ("sft" if name == "nested_otmoe" else "base")
        assert os.path.exists(res / name / "xnli" / "summary.json")
    assert "selected_experts_1idx" in json.dumps(json.load(open(res / "router_steering" / "run.json")))

    # data-parallel evaluation: 2 shards + aggregation pass == single process
    sharded = res / "nested_sharded"
    for shard in ("0", "1"):
        subprocess.run([sys.executable, f"{ROOT}/scripts/evaluate.py", *common, "--output_dir", str(sharded),
                        "--adapter", f"{out}/final", "--num_shards", "2", "--shard_id", shard], check=True, cwd=ROOT)
    assert not os.path.exists(sharded / "run.json")  # shards never write summaries
    subprocess.run([sys.executable, f"{ROOT}/scripts/evaluate.py", *common, "--output_dir", str(sharded),
                    "--adapter", f"{out}/final", "--run_name", "nested_sharded"], check=True, cwd=ROOT)
    for bench in ("xnli", "xquad", "mmmlu"):
        a = json.load(open(res / "nested_otmoe" / bench / "summary.json"))["per_language"]
        b = json.load(open(sharded / bench / "summary.json"))["per_language"]
        assert a == b
    assert json.load(open(res / "vanilla" / "mt" / "summary.json"))["overall"]["spbleu"] is not None

    table = subprocess.run([sys.executable, f"{ROOT}/scripts/collect_results.py", str(res)], check=True,
                           capture_output=True, text=True, cwd=ROOT).stdout
    assert "XNLI" in table and "nested_otmoe" in table and "router_steering" in table
