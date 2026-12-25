# OT-MoE — Beyond Single-Anchor Transfer (Nested-OTMoE)

Cross-lingual transfer cho LLM Mixture-of-Experts: thay vì một anchor cố định (tiếng Anh), mỗi ngôn ngữ đích học từ
một **hỗn hợp anchor** được tìm trong chính không gian routing của mô hình bằng Optimal Transport.

> **Protocol hiện hành: [docs/CLEAN_PROTOCOL.md](docs/CLEAN_PROTOCOL.md)** (align task-free trên tập chung → biểu diễn →
> fine-tune XTREME tiếng Anh → zero-shot; 6 baseline prior work; bậc thang backbone 3B → 8B → 14–30B).
> Hướng dẫn chạy: **[docs/SMALL_SCALE.md](docs/SMALL_SCALE.md)** (`scripts/run_plan.py --plan configs/plans/small_granite3b.yaml`).
>
> | Stage | Script | Module |
> |---|---|---|
> | dữ liệu | `scripts/data/prepare_alignment_set.py`, `scripts/data/prepare_xtreme.py` | `otmoe/align/data.py`, `otmoe/xtreme/languages.py` |
> | 1. align | `scripts/align.py --method {cpt,afp,sara,hidden_ot,nested_otmoe}` | `otmoe/align/objectives.py`, `otmoe/methods/nested_otmoe/` |
> | 2. biểu diễn | `scripts/eval_represent.py` | `otmoe/represent/` |
> | 3. XTREME | `scripts/finetune_eval.py [--intervention router_steering\|incline]` | `otmoe/xtreme/`, `otmoe/interventions/` |
> | 4. zero-shot | `scripts/eval_zeroshot.py` | `otmoe/zeroshot/` |
> | điều phối | `scripts/run_plan.py`, `scripts/collect_and_analyze.py` | `otmoe/pipeline/` |
>
> Phần bên dưới mô tả protocol cũ (task step ⇄ align step), giữ lại để tái lập kết quả trong đồ án.

| Phương pháp | Loại | Anchor | Huấn luyện | Code |
|---|---|---|---|---|
| Vanilla | tham chiếu | – | không | `scripts/evaluate.py` |
| **Router Steering** (Bandarkar et al., 2026) | baseline | English cố định | không (inference-time) | `otmoe/methods/router_steering.py` |
| **MidAlign** (Liu & Niehues, 2025) | baseline | English cố định | LoRA: task step ⇄ contrastive step | `otmoe/methods/midalign.py` |
| English-Task-SFT | ablation | – | LoRA: chỉ task step | `--method sft` |
| **Nested-OTMoE** | phương pháp chính | hỗn hợp nhiều anchor, theo từng target | LoRA: task step ⇄ OT step | `otmoe/methods/nested_otmoe/` |

MidAlign, Nested-OTMoE và SFT dùng **chung một trainer** (cùng task step, thứ tự dữ liệu, LR schedule, ngân sách LoRA ở
middle band), chỉ khác align step ⇒ so sánh công bằng ("same middle-layer LoRA budget").

## Cấu trúc

```
configs/
  train/_base.yaml            cấu hình chung (task step, optimizer, LoRA)  ← mọi method kế thừa qua `base:`
  train/{sft,midalign,nested_otmoe}.yaml
  eval/{qwen15_moe,marco_nano}.yaml, eval/router_steering.yaml (overlay)
src/otmoe/
  config.py                   YAML → argparse defaults (CLI luôn ghi đè), lưu config.yaml đã resolve cạnh output
  utils/                      logging, IO, torch.distributed (all-reduce gradient thủ công, cache pickle rank-0)
  modeling/                   load model/tokenizer/adapter; MoE introspection (router, RouterTap); LoRA middle band
  data/
    prompts.py                MỌI prompt (train + eval), 2 style: "sft" (prompt lúc train) và "base" (zero-shot)
    tasks.py                  dữ liệu English task SFT (SNLI + SQuAD + MMLU)
    parallel.py               dữ liệu N-way (FLORES/NTREX/TED), chuẩn hoá mã ngôn ngữ (swa→swh, ara→arb, ...)
    sampler.py                batch plan xác định theo (seed, epoch) → resume giữa epoch chính xác
  training/
    trainer.py                vòng lặp chung: task step / align step xen kẽ, checkpoint, resume, log, Hub
    task_step.py              CE chỉ trên token đáp án + load balancing, xử lý OOM
    objective.py              interface AlignObjective (method mới chỉ cần implement lớp này)
  methods/
    midalign.py, router_steering.py
    nested_otmoe/
      probing.py              Stage 0: routing signature, entropy, PPL, competence; ma trận chi phí expert C^ℓ
      macro.py                Stage 1: D(a,b) (entropic Wasserstein), w_x(t), elig/flag, A(t), S(t)
      ot.py                   Sinkhorn log-domain, batched, có mask + KL prior
      objective.py            Stage 2: OT mức token trên router + N-way role rotation (align step)
  evaluation/
    benchmarks.py             XNLI, MMMLU (log-likelihood), XQuAD (generation, F1/EM), MT (spBLEU, chrF++, COMET)
    runner.py                 đánh giá 1 cấu hình (vanilla / steering / adapter), resume theo từng ngôn ngữ
scripts/
  train.py  probe.py  evaluate.py  collect_results.py
  data/      download_data.py, download_mt.py, process_data.py
  analysis/  routing_divergence.py (U-shape JS), language_coverage.py, eda_alignment_set.py, tsne_flores_ntrex.py
tests/       unit test OT/mixture + smoke test end-to-end với MoE tí hon trên CPU
```

## Cài đặt

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt && pip install -e .     # (scripts vẫn chạy được không cần `pip install -e .`)
printf 'HF_TOKEN=...\n' > .env                          # không commit .env
```

Docker: `docker build -t ot-moe . && docker run --rm -it --gpus all --ipc=host --env-file .env -v "$PWD:/app" ot-moe bash`

## Dữ liệu

```bash
python scripts/data/download_data.py     # FLORES-200, NTREX-128, TED2025, XNLI, XQuAD, MMMLU, SNLI/SQuAD/MMLU
python scripts/data/download_mt.py       # cặp MT
python scripts/data/process_data.py      # → data/processed_alignment/{flores,ntrex,ted}.json (định dạng N-way)
```

## Chạy thí nghiệm

> **Thí nghiệm chính dùng protocol sạch: xem [docs/SMALL_SCALE.md](docs/SMALL_SCALE.md)** (một lệnh `run_plan.py`
> chạy mọi arm, GPU 80GB). Phần dưới đây là pipeline cũ (`scripts/train.py`, `scripts/run_nested_otmoe.sh`),
> chỉ giữ để tái lập các kết quả trước protocol sạch.

```bash
# 1) Huấn luyện (1 GPU: python ...; nhiều GPU: torchrun --standalone --nproc_per_node=8 ...)
torchrun --standalone --nproc_per_node=8 scripts/train.py --config configs/train/midalign.yaml
torchrun --standalone --nproc_per_node=8 scripts/train.py --config configs/train/nested_otmoe.yaml
torchrun --standalone --nproc_per_node=8 scripts/train.py --config configs/train/sft.yaml          # ablation
#   ghi đè bất kỳ tham số nào: ... --lambda_ot 0.5 --layers 6-17 --output_dir checkpoints/qwen15_moe/nested_l6-17
#   resume: ... --resume_from_checkpoint auto
#   chỉ alignment, không task step: ... --tasks none

# 2) (tuỳ chọn) Stage 0+1 riêng của Nested-OTMoE — xem/tune mixture trước khi train, phân tích H1
python scripts/probe.py --config configs/train/nested_otmoe.yaml --output_dir results/qwen15_moe/probe
#   → mixture.json, dissimilarity.csv/.png, competence.csv; dùng lại khi train: --mixture_path .../mixture.json

# 3) Đánh giá
python scripts/evaluate.py --config configs/eval/qwen15_moe.yaml --output_dir results/qwen15_moe/vanilla
python scripts/evaluate.py --config configs/eval/qwen15_moe.yaml --config configs/eval/router_steering.yaml \
    --output_dir results/qwen15_moe/router_steering
python scripts/evaluate.py --config configs/eval/qwen15_moe.yaml --adapter checkpoints/qwen15_moe/midalign/final \
    --output_dir results/qwen15_moe/midalign            # adapter có thể là repo Hub, vd ducanhdinh/Qwen1.5-MoE-A2.7B-MidAlign
python scripts/evaluate.py --config configs/eval/qwen15_moe.yaml --adapter checkpoints/qwen15_moe/nested_otmoe/final \
    --output_dir results/qwen15_moe/nested_otmoe
#   thêm MT: --benchmarks xnli xquad mmmlu mt  (COMET: --comet_model Unbabel/wmt22-comet-da)

# 4) Bảng kết quả (markdown hoặc --latex), giá trị tốt nhất mỗi cột được in đậm
python scripts/collect_results.py results/qwen15_moe
```

Mỗi run train lưu `config.yaml` (tham số đã resolve), `diagnostics/train_log.jsonl` + `train_curves.png`,
`checkpoint-*/` (chỉ giữ bản mới nhất) và `final/` (adapter). Nested-OTMoE lưu thêm `mixture/mixture_*.json`.
Đẩy lên Hub: `--push_to_hub` (mặc định tắt; `hub_model_id` đã có trong config).

## Ký hiệu slide ↔ code (Nested-OTMoE)

| Slide | Code / tham số |
|---|---|
| middle band M | `--layers` (LoRA) và `--ot_layers` (mặc định = band LoRA); block đánh số từ 0, mặc định [L/3, 2L/3) |
| Λ | `--languages` (mã FLORES) |
| p_x^ℓ, H̄_x, PPL_x | `probing.probe_languages` (`--probe_samples`, `--ppl_unit token\|char`) |
| s_x = softmax(−αH̄_x − β log PPL_x) | `macro.competence` (`--alpha`, `--beta`) |
| C^ℓ = 1 − cos(μ_e, μ_e') | `probing.expert_cost` (`--expert_repr router\|centroid`) |
| W^ℓ(a,b), D(a,b) | `macro.pairwise_wasserstein`, `macro.normalized_dissimilarity` (`--macro_eps`, `--debias`) |
| η, elig(x), flag(t), A(t) | `macro.build_mixture` (`--eta_quantile`) |
| τ = τ0·IQR, w_x(t), S(t) | `macro.build_mixture` (`--tau0`, `--delta`, `--max_anchors`) |
| κ^ℓ = ½‖μ(q) − μ(q′)‖², γ* | `objective._micro_batch`, `ot.micro_plan` (`--micro_eps` × mean κ, `--micro_iters`, token sink bỏ khỏi marginal) |
| ρ KL(γ‖γ0) (FastAlign prior) | `--prior diagonal --prior_rho ρ --prior_tension` |
| L = L_LM + λ_LB L_LB + λ_OT Σ L_OT(t) | `--lambda_lm`, `--lambda_lb`, `--lambda_ot`; L_OT cộng theo ℓ ∈ M, trung bình theo item |
| stop-gradient, tính lại mỗi K bước | `--refresh_every K` |
| N-way role rotation | mỗi item = (tuple N-way, ngôn ngữ đích t); `--target_balance` cân bằng theo t |

## Lưu ý

- **Prompt style**: `evaluate.py` mặc định dùng `sft` khi có `--adapter` (đúng prompt lúc train) và `base` cho
  Vanilla/Router Steering — giống các script cũ. Ép bằng `--prompt_style`. Kết quả ghi rõ style trong `run.json`.
- **Đánh số layer**: mọi tham số layer là block 0-indexed, riêng `--steer_layers` giữ 1-indexed như paper Router Steering.
  `--align_layer` của MidAlign giờ là block 0-indexed (mặc định vẫn là block giữa band, vd 11 cho 8–15).
- **Tái lập**: MidAlign mới khớp **từng bit** với script cũ trên cùng seed (đã kiểm tra trên model tí hon); SFT khớp khi
  tắt dropout (trainer chung re-seed dropout theo rank như MidAlign). Pool bitext có thể khác nhẹ so với trước vì mã
  ngôn ngữ alias (swa_Latn/swh_Latn, ...) giờ được gộp.
- **Test**: `pytest` (≈30 s trên CPU).
