# Hướng dẫn chạy thí nghiệm small-scale (Granite-3B MoE)

Tài liệu cho người chạy thí nghiệm trên máy GPU. Một lệnh (`scripts/run_plan.py`) chạy toàn bộ protocol trong
[CLEAN_PROTOCOL.md](CLEAN_PROTOCOL.md) trên backbone `ibm-granite/granite-3.1-3b-a800m-base`:
7 arm có huấn luyện + 2 arm inference-time + arm không align, 6 task XTREME, 4 benchmark zero-shot, seed 42.
Lệnh tự chia job cho các GPU, tự resume khi chạy lại, và cuối cùng gom kết quả thành bảng.
Chạy xong thì gửi lại thư mục kết quả theo mục 9. Plan 8B và 14B chạy y hệt, chỉ đổi file plan (mục 8).

## 1. Yêu cầu

| Hạng mục | Yêu cầu |
|---|---|
| GPU | Bao nhiêu GPU NVIDIA **80 GB** (A100/H100) cũng được: 1, 2, 3, 4, 6, 8… Mọi job được cấu hình để vừa **một** GPU 80 GB (mục 4.1). Bộ chia việc tự xếp hàng theo số GPU có (mục 5.1); nhiều GPU hơn thì xong sớm hơn |
| Python | ≥ 3.10, PyTorch có CUDA; `transformers==4.56.0`, `peft>=0.20.0` (cần cho expert dạng fused của Granite) |
| Ổ đĩa | ~10 GB mô hình + ~10 GB dữ liệu + ~30 GB kết quả/checkpoint |
| Hugging Face | Token có quyền **write** (`.env`: `HF_TOKEN=...`). Adapter sau align được push lên repo model **private**; kết quả + hình lên một dataset repo riêng `<namespace>/otmoe-results` (private) |
| Font | Times New Roman cho hình: `sudo apt-get install -y ttf-mscorefonts-installer fonts-noto-cjk && rm -rf ~/.cache/matplotlib` (không có thì tự dùng Liberation Serif/STIX, vẫn kiểu Times; `fonts-noto-cjk` để token tiếng Trung/Nhật trong hình OT hiển thị đúng) |

## 2. Cài đặt

```bash
cd OT-MoE
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt            # gồm scikit-learn (t-SNE), scipy, matplotlib
printf 'HF_TOKEN=<token write của bạn>\n' > .env      # không commit file này
nvidia-smi -L
pytest -q tests/test_clean_protocol.py                  # ~2 phút trên CPU: kiểm tra toàn pipeline bằng mô hình tí hon
```

## 3. Chuẩn bị dữ liệu (chạy một lần, chỉ cần CPU)

```bash
# 3.1 Dữ liệu song song N-way: FLORES-200 (dev+devtest), NTREX-128, TED-2025 -> data/processed_alignment/
#     (data/alignment/ do nhóm cung cấp; nếu chưa có: python scripts/data/download_data.py)
python scripts/data/process_data.py

# 3.2 Tập alignment CHUNG cho mọi arm (39 ngôn ngữ XTREME, 2000 item/ngôn ngữ, có FLORES)
python scripts/data/prepare_alignment_set.py
#  -> data/alignment_set/xtreme40.json và xtreme40.json.manifest.json
#     Ghi lại dòng "sha256 ...", và kiểm tra "languages without any parallel data: none"

# 3.3 XTREME + XCOPA + XStoryCloze (tải từ Hugging Face) -> data/xtreme/<task>/<split>.<lang>.jsonl
python scripts/data/prepare_xtreme.py
```

MMMLU (`data/downstream/mmmlu/<XX_YY>/test.json`) và MMLU-en (`data/english_task/mmlu/test.json`) nằm sẵn trong
thư mục `data/` của nhóm.

Kiểm tra nhanh:
```bash
ls data/xtreme                     # bucc mlqa panx pawsx squad tatoeba tydiqa udpos xcopa xnli xquad xstorycloze
ls data/xtreme/xnli | head -3      # dev.ar.jsonl dev.bg.jsonl dev.de.jsonl ...
```

## 4. Cấu hình

Mở [configs/plans/small_granite3b.yaml](../configs/plans/small_granite3b.yaml) và sửa:

| Khoá | Ý nghĩa |
|---|---|
| `hub.namespace` | **bắt buộc**: user hoặc org Hugging Face. Adapter được push lên `<namespace>/otmoe-granite3b-<arm>-s42` (private) |
| `hub.results_repo` | `null` = `<namespace>/otmoe-results`: dataset repo **chỉ chứa kết quả và hình**, tạo tự động (private) |
| `gpus` | `null` = mọi GPU nhìn thấy (bất kể bao nhiêu), hoặc danh sách, ví dụ `[0,1,2]`. Ghi đè bằng `--gpus 0,1,4` |
| `variants` | Arm ablation thêm vào: một method align + cờ riêng (mục 5.2). Mặc định rỗng |
| `slots_per_gpu` | Số job fine-tune/đánh giá chạy song song trên một GPU (mặc định 2 với mô hình 3B trên 80 GB). Job align luôn chiếm trọn một GPU |
| `align_gpus` | Số GPU cho mỗi job align (mặc định 1; batch toàn cục luôn là 64 dù dùng bao nhiêu GPU) |
| `batch_scale` | Núm bộ nhớ: nhân micro-batch và batch đánh giá (mục 4.1). Mặc định 1.0 cho 3B, 0.5 cho 8B/14B |

**Không** sửa [configs/protocol/align.yaml](../configs/protocol/align.yaml) và
[configs/protocol/finetune.yaml](../configs/protocol/finetune.yaml): đây là ngân sách chung của protocol, giống
nhau cho mọi arm.

### 4.1 Batch size trên GPU 80 GB

Mỗi job (align, fine-tune, đánh giá) chạy trên **một** GPU 80 GB. Batch được chia làm hai loại:

- **Batch hiệu dụng** (thuộc protocol, không đổi): align 64 item/bước (micro-batch 32 = số negative trong batch);
  fine-tune 64 ví dụ/bước, LR LoRA 2e-4 (XTREME gốc dùng 32 với full fine-tune; LoRA với batch 64 và LR nhân
  tuyến tính giúp giảm một nửa số bước).
- **Micro-batch / batch đánh giá**: thứ `batch_scale` điều chỉnh. Với fine-tune và đánh giá, đây là núm bộ nhớ
  thuần: gradient tích luỹ có trọng số đúng bằng mẫu số của loss (số token có nhãn với POS/NER, số ví dụ với
  task khác), nên kết quả bằng đúng batch đầy đủ với mọi micro-batch. Riêng **align** không đổi theo
  `batch_scale`: micro-batch 32 là một phần của hàm mục tiêu (negative trong batch, trung bình theo từng
  micro-batch).

| Job | `batch_scale` = 1 (3B) | 0.5 (8B, 14B) |
|---|---|---|
| Fine-tune XNLI/PAWS-X/POS/NER (max 256 token) | micro 64 = cả batch, không tích luỹ gradient | micro 32 (2 lượt/bước) |
| Fine-tune SQuAD/TyDiQA (cửa sổ 384 token) | micro 32 | micro 16 |
| Đánh giá XTREME (test sắp xếp theo độ dài) | 256 (QA 128) | 128 (QA 64) |
| Zero-shot (XCOPA, XStoryCloze, MMMLU, MMLU) | 64 dòng, ≤ 64k token/batch | 32 dòng, ≤ 32k token |
| Representation (Tatoeba, BUCC) / diagnose | 128 / 64 | 64 / 32 |

Các cơ chế tiết kiệm thời gian đã bật sẵn:
- **Gom batch theo độ dài** (`group_by_length`, như HF Trainer): ít padding hơn nhiều so với batch ngẫu nhiên.
- **Early stopping** theo English dev (patience 2, POS/NER 3).
- **Zero-shot nhanh, điểm không đổi**: logits chỉ được tính ở vị trí của đáp án (`logits_to_keep`), không phải
  toàn bộ từ vựng × mọi vị trí. Câu hỏi có đáp án 1 token (MMLU/MMMLU: " A"…" D") chỉ cần 1 lượt forward thay vì
  4. Batch được gom theo ngân sách token. Test so khớp điểm với cách tính cũ (`tests/test_eval_speed.py`).
- **Đánh giá chạy batch dài nhất trước** (XTREME, zero-shot, representation): nếu một batch quá lớn thì nó bị
  chia nhỏ ngay từ đầu job, không phải sau vài giờ chạy.

### 4.2 Không OOM: mỗi job tự căn bộ nhớ trước khi train

Ba lớp bảo vệ, tất cả bật sẵn, không cần cấu hình:

1. **Trần bộ nhớ theo phần GPU được chia.** Bộ chia việc đặt `OTMOE_GPU_SHARE` cho mỗi job: 1.0 với job chiếm
   trọn GPU (align), `1/slots_per_gpu` (trừ 2% dự phòng) với job chia GPU. Mỗi script gọi
   `torch.cuda.set_per_process_memory_fraction` theo giá trị đó. Vì vậy hai job fine-tune trên cùng một GPU
   không thể lấn bộ nhớ của nhau: job nào vượt phần của mình thì OOM ở job đó (và được xử lý ở bước 3), job
   kia không bị ảnh hưởng.
2. **Dò bộ nhớ trước khi train** (`src/otmoe/utils/memory.py`). Trước bước đầu tiên, job chạy thử forward +
   backward với micro-batch **nặng nhất** (các mẫu dài nhất của tập train, cắt ở `max_length`; Nested-OTMoE tính
   cả câu anchor). Đỉnh bộ nhớ đo được cộng với trạng thái AdamW phải ≤ 90% phần GPU của job. Nếu không vừa:
   - **fine-tune**: giảm micro-batch một nửa (kết quả không đổi vì tích luỹ chính xác). Chỉ khi micro-batch đã
     xuống dưới 1/8 batch mới bật gradient checkpointing.
   - **align**: bật **gradient checkpointing trước**. Cách này chính xác (cùng loss, cùng gradient, thường chỉ chậm
     hơn ~30%), nên micro-batch 32 của hàm mục tiêu được giữ nguyên. Chỉ khi checkpointing vẫn không đủ mới giảm
     micro-batch, và đó là sai khác protocol (bước 3).
   - Nếu micro-batch 1 có checkpointing vẫn vượt ngân sách, log có cảnh báo `even micro-batch 1 exceeds the
     budget` và job vẫn chạy tiếp với bước 3. Cấu hình 3B/8B/14B không rơi vào trường hợp này.
   - Chạy nhiều GPU: mọi rank dùng chung micro-batch nhỏ nhất và cùng bật checkpointing nếu một rank cần.

   Kết quả dò được ghi vào `runs/.../align/<arm>/s42/diagnostics/memory_fit.json` (align) và
   `train_log.memory_fit` trong `results.json` (fine-tune): micro-batch chọn được, có checkpointing hay không,
   đỉnh bộ nhớ của từng lần thử, ngân sách GB.
3. **OOM giữa chừng chỉ tốn một bước** (phòng trường hợp batch thật nặng hơn batch dò, hoặc bộ nhớ bị phân
   mảnh): micro-batch bị OOM được giảm một nửa, bước đó làm lại, và kích thước mới **được giữ** đến hết job. Với
   fine-tune, kết quả không đổi. Với align, micro-batch nhỏ hơn làm **đổi hàm mục tiêu**. Điều này (dù xảy ra ở
   bước dò hay giữa chừng) được ghi vào `DONE.json` (`budget.protocol_deviation`, `gradient_checkpointing`,
   `probed_micro_batch_size`, `probe_peak_gb`) và đánh dấu trong bảng "Alignment budget actually used" của
   `report.md`. Với 3B/8B/14B trên 80 GB thì không nên xảy ra; nếu xảy ra, báo lại cho nhóm.

Thêm vào đó, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` được đặt sẵn cho mọi job, để tránh OOM giả do
phân mảnh bộ nhớ khi độ dài batch thay đổi.

Gradient checkpointing chính xác cho cả 6 arm có huấn luyện: `tests/test_memory_fit.py` so sánh adapter sau
khi train có và không có checkpointing (khớp nhau). Muốn luôn bật (ví dụ để chừa chỗ cho việc khác trên GPU), đặt
`gradient_checkpointing: true` trong `configs/protocol/align.yaml` hoặc thêm `--gradient_checkpointing`. Muốn bỏ
bước dò: `--no_memory_probe` (align) / `memory_probe: false` (fine-tune). Không khuyến khích.

Các giá trị trên là ước lượng theo kích thước mô hình, chưa đo trên máy thật. Sau job fine-tune đầu tiên
(`--only 'ft/none/xnli/*'`, mục 5), mở `runs/small_granite3b/ft/none/xnli/s42/results.json` và xem
`train_log`:

- `peak_mem_gb`: bộ nhớ đỉnh. Nếu dưới ~35 GB với `slots_per_gpu: 1` thì có thể tăng `batch_scale` lên 1.5–2
  để chạy nhanh hơn. Nếu trên ~35 GB với `slots_per_gpu: 2` thì nên giảm `slots_per_gpu` xuống 1.
- `memory_fit.micro` / `micro_batch_size_final` nhỏ hơn micro-batch cấu hình nghĩa là bước dò hoặc một OOM đã
  giảm micro-batch. Fine-tune vẫn đúng, nhưng nên giảm `batch_scale` để khỏi tốn bước dò ở mọi job.
- `train_seconds`: thời gian fine-tune, dùng để ước lượng toàn bộ plan.

Báo lại ba con số này cho nhóm.

## 5. Chạy

```bash
# xem đồ thị job (không chạy gì)
python scripts/run_plan.py --plan configs/plans/small_granite3b.yaml --dry_run

# (khuyến nghị) chạy thử một nhánh ngắn trước để kiểm tra môi trường: fine-tune XNLI của arm không align
python scripts/run_plan.py --plan configs/plans/small_granite3b.yaml --only 'ft/none/xnli/*'

# chạy toàn bộ (chạy nền, log ra file)
nohup python scripts/run_plan.py --plan configs/plans/small_granite3b.yaml > runs/small_granite3b.out 2>&1 &
tail -f runs/small_granite3b.out
```

Job chạy **theo từng stage**: stage sau chỉ bắt đầu khi mọi job GPU của stage trước đã kết thúc (xong, lỗi hoặc
bị bỏ qua). Trong một stage, các job được chia song song cho mọi GPU:

```
Stage 1  align/<arm>/s42                     7 job, mỗi job nguyên 1 GPU
Stage 2  represent/<arm>, diag/nested_otmoe  8 + 1 job; xong thì collect/represent push hình biểu diễn (chạy CPU,
                                              không giữ chân stage 3)
Stage 3  ft/<arm>/<task>                     8 arm x 6 task; ft/none/xnli -> select/{router_steering,incline}
                                              -> ftint/<inf>/<task>
Stage 4  zsselect/<inf> -> zeroshot/<arm>    XCOPA, XStoryCloze, MMMLU, MMLU-en
Stage 5  collect                             bảng + hình cuối, push lên repo kết quả (ghi đè <tag>/)
```

Log in `[stage] k: ...` mỗi khi sang stage mới. Các lệnh hay dùng:

```bash
python scripts/run_plan.py --plan configs/plans/small_granite3b.yaml --stages 1      # chỉ stage 1, xem kết quả
python scripts/run_plan.py --plan configs/plans/small_granite3b.yaml --stages 2,3    # tiếp stage 2 rồi 3
python scripts/run_plan.py --plan configs/plans/small_granite3b.yaml                 # mọi stage còn lại
python scripts/run_plan.py --plan ... --no_stage_barrier   # cho các stage chạy chồng lên nhau (theo phụ thuộc)
```

Với `--stages`, job cần kết quả của một stage chưa chạy sẽ bị bỏ qua (có in ra). Chạy lại đúng lệnh là resume.

Tổng khoảng 88 job cho mỗi seed. Ngân sách: align 3 epoch (≈ 3.65k bước, batch 64); fine-tune theo số epoch của
XTREME (XNLI/PAWS-X 5, POS/NER 10, QA 3), batch 64, có early stopping theo English dev. Ước lượng thô (chưa đo trên máy
thật): mỗi job align vài giờ đến nửa ngày trên một GPU 80 GB (Nested-OTMoE chậm nhất); toàn bộ seed 42 khoảng
2–4 ngày trên 8 GPU. Thời gian thật của từng job được in trong `runs/small_granite3b.out` (`[ok] ... (xx min)`).
Hãy báo lại thời gian của job align đầu tiên để nhóm ước lượng chính xác.

### 5.1 Bộ chia việc tự động (số GPU bất kỳ)

`run_plan.py` tự xếp hàng và tự chạy song song, không cần sửa gì khi số GPU thay đổi:

- Trong stage đang chạy, một job được chạy **ngay khi** các job nó phụ thuộc đã xong **và** có chỗ trống trên
  GPU. Job khác nằm trong hàng đợi.
- Mỗi job align chiếm **nguyên một GPU**. Job fine-tune và đánh giá chiếm `1/slots_per_gpu` GPU, ví dụ hai job
  3B chia nhau một GPU.
- Thứ tự ưu tiên: align trước (đường găng), sau đó fine-tune, rồi đến đánh giá.
- Trong lúc vẫn còn job align chờ, job nhỏ được xếp dồn vào GPU đang dùng dở, để chừa nguyên GPU cho align. Khi
  hết job align chờ, job nhỏ được rải sang GPU trống nhất, nên không GPU nào ngồi không.

Ví dụ với plan 3B (7 arm align, `slots_per_gpu: 2`):

| Số GPU | Diễn biến |
|---|---|
| 2 | Stage 1: 2 job align song song, 5 job chờ (4 lượt; lượt cuối chỉ 1 job). Stage 2–4: 4 job cùng lúc (2 GPU × 2 slot) |
| 3 | Stage 1: 3 job align song song (3 lượt). Stage 2–4: 6 job cùng lúc |
| 8 | Stage 1: 7 job align song song, GPU thứ 8 chờ. Stage 2–4: 16 job cùng lúc |

Rào chắn giữa các stage làm một ít GPU ngồi chờ ở cuối mỗi stage, ví dụ lượt align cuối với 2 GPU. Đổi lại, mỗi
stage xong là có kết quả hoàn chỉnh để kiểm tra trước khi tốn compute cho stage sau. Muốn tận dụng tối đa GPU thì
dùng `--no_stage_barrier`.

Chạy linh hoạt:

```bash
# chỉ dùng một số GPU (các GPU còn lại để việc khác)
python scripts/run_plan.py --plan configs/plans/small_granite3b.yaml --gpus 0,1,2

# thêm GPU khi đang chạy: mở thêm một lệnh CÙNG plan trên GPU mới; hai lệnh chia nhau hàng đợi,
# không chạy trùng job (job đang chạy ở lệnh này được lệnh kia chờ, job xong được bỏ qua)
python scripts/run_plan.py --plan configs/plans/small_granite3b.yaml --gpus 3,4

# chạy song song hai thí nghiệm trên cùng máy (ví dụ plan chính + plan ablation): lệnh sau chỉ dùng phần GPU
# còn trống, không vượt tải GPU của lệnh trước
python scripts/run_plan.py --plan configs/plans/small_granite3b_ablation.yaml

# một lát cắt của plan: vài arm, vài task, bỏ một nhóm job (kèm các job phụ thuộc)
python scripts/run_plan.py --plan ... --arms afp,nested_otmoe --tasks xnli,squad
python scripts/run_plan.py --plan ... --exclude 'zeroshot/*' 'zsselect/*'
python scripts/run_plan.py --plan ... --only 'align/*'                 # chỉ align (kèm phụ thuộc)
```

Các lệnh `run_plan.py` trên cùng một máy phối hợp với nhau qua file lock trong `$OTMOE_LOCK_DIR` (mặc định
`/tmp/otmoe_gpu_locks`). Lock của tiến trình đã chết tự bị bỏ qua. Mỗi job đang chạy có `RUNNING.json` trong thư
mục output của nó. Nếu nhiều máy dùng chung ổ đĩa thì mỗi máy chạy plan trên GPU của mình: job đang chạy ở máy khác
được nhận biết qua heartbeat của `RUNNING.json`, làm mới mỗi phút, quá 10 phút không làm mới thì coi là đã chết.
Riêng job `collect` luôn chạy lại ở mỗi lệnh, để bảng kết quả gồm mọi thứ đã xong (seed mới, arm mới, lát cắt khác).

### 5.2 Ablation: thêm biến thể vào plan

Thêm vào khoá `variants` của plan (hoặc của một bản sao plan, cùng `run_dir`):

```yaml
variants:
  nested_otmoe_lot05:  {method: nested_otmoe, align: {lambda_ot: 0.5}}     # cờ của scripts/align.py
  nested_otmoe_l8-23:  {method: nested_otmoe, align: {layers: 8-23}}
  afp_t01:             {method: afp, align: {afp_temperature: 0.1}}
```

- Mỗi biến thể có đủ các bước sau align như một arm thường (representation, zero-shot, 6 task XTREME). Adapter
  được push lên `<namespace>/otmoe-<tag>-<tên biến thể>-s42`.
- Bảng kết quả xếp biến thể vào nhóm ablation, không tính là baseline khi so sánh với Nested-OTMoE.
- Tên biến thể chỉ gồm chữ, số và `_ . -`.
- Chỉ chạy biến thể: `--arms nested_otmoe_lot05`. Arm `none` luôn có sẵn và đã xong thì được bỏ qua.

## 6. Theo dõi, resume, chạy lại

- Log từng job: `runs/small_granite3b/logs/<job>.log`. Trạng thái `[start] / [ok] / [retry] / [FAIL] / [skip]` nằm
  trong `runs/small_granite3b.out`.
- `[wait]` nghĩa là job đang chạy ở một lệnh `run_plan` khác (mục 5.1). Lệnh này sẽ chờ, không chạy trùng.
- Một job xong khi thư mục của nó có `DONE.json`. **Chạy lại đúng lệnh cũ là resume**: job đã xong được bỏ qua.
  Job align bị ngắt giữa chừng thì tiếp tục từ checkpoint gần nhất (lưu mỗi 600 bước;
  `resume_from_checkpoint: auto` trong `configs/protocol/align.yaml`).
- Muốn chạy lại một job: xoá thư mục output của nó (ví dụ `rm -r runs/small_granite3b/ft/afp/xnli/s42`) rồi chạy
  lại lệnh.
- Job align đang dở (có checkpoint) với ngân sách khác cấu hình hiện tại thì **không** được resume: trộn hai LR
  schedule và hai micro-batch trong một run. `align.py` báo lỗi `holds checkpoints trained with another budget`;
  `run_plan` liệt kê nó trong `[stale]` như job đã xong.
- `[stale] ...` rồi lệnh dừng: một job đã xong không còn khớp cấu hình hiện tại (ngân sách align, phiên bản
  phương pháp, phép đo Stage 2, cách gán nhãn UD-POS/PAN-X, lưới chọn của Router Steering/INCLINE), kèm các job
  xây trên nó. **Quy tắc thí nghiệm sạch: đã quyết định chạy lại thì xoá sổ hoàn toàn kết quả cũ.** Chạy lại lệnh
  với `--purge_stale`. Trước khi chạy lại, nó xoá: thư mục local của các job đó (và mọi bản `.stale-*` cũ còn
  sót); repo adapter HF của các job align đó (cả lịch sử); file raw của chúng và mọi bảng/hình tổng hợp của
  `granite3b/` trong `otmoe-results` (rồi squash lịch sử). Không giữ bản lưu nào. Thêm `--dry_run` để xem trước
  danh sách (không xoá gì). `--archive_stale` là tên cũ của cùng flag.
- **Cập nhật 25/12/2026 (lượt 2): chạy lại sạch Nested-OTMoE, Hidden-OT, AFP; SARA, Router-Align, CPT giữ
  nguyên.** Lý do (chi tiết ở `docs/CLEAN_PROTOCOL.md` §11 mục 1, 2, 15–17):
  - Hidden-OT và AFP cài đặt trước đây **sai so với code gốc**, nay viết lại theo đúng code công bố (có test so
    khớp loss và gradient với code Hidden-OT gốc).
  - Nested-OTMoE: plan micro OT gần như đều (ε tuyệt đối quá lớn so với κ); nay ε tương đối và bỏ token sink.
  - UD-POS/PAN-X: nhãn chuyển sang sub-token cuối. Mọi job ft/ftint của hai task này (mọi arm) chạy lại.
  - Router Steering/INCLINE: lưới chọn theo bài gốc (chưa chạy trên server; nếu đã có `select/`, `zsselect/`
    thì chúng là `[stale]`).

  Đã làm sẵn trên HF (từ máy local): xoá repo `<namespace>/otmoe-granite3b-{nested_otmoe,hidden_ot,afp}-s42`, xoá
  raw của 3 arm này và mọi bảng/hình tổng hợp của `granite3b/` trong `otmoe-results`, squash lịch sử. Raw của
  `none`, `cpt`, `sara`, `router_align` còn nguyên; bảng/hình sẽ được `collect/represent` dựng lại.

  Trên server:
  ```bash
  # 1. Dừng run_plan đang chạy (Ctrl-C trong tmux của nó) và chắc chắn không còn tiến trình align nào sống
  ps aux | grep "[s]cripts/align.py"          # còn dòng nào thì: kill <PID>
  # 2. Lấy code mới
  git pull
  # 3. Xem trước những gì sẽ bị xoá và chạy lại (không xoá gì)
  python scripts/run_plan.py --plan configs/plans/small_granite3b.yaml --stages 1,2 --purge_stale --dry_run
  # 4. Xoá sổ kết quả cũ và chạy Stage 1 + 2 từ đầu
  python scripts/run_plan.py --plan configs/plans/small_granite3b.yaml --stages 1,2 --purge_stale
  ```
  - Danh sách `[stale]` mong đợi: `align/{nested_otmoe,hidden_ot,afp}/s42` (lý do: `micro_eps_scale absolute !=
    relative`…, `hidden_ot_bos_eos False != True`, `hidden_ot_lambda_reg 0.0 != 50.0`…, `afp_change_prob 0.0 != 0.5, afp_pooling mean != last`),
    `represent/{nested_otmoe,hidden_ot,afp}/s42`, `diag/nested_otmoe/s42` (`built on align/...`), và nếu Stage 3
    đã chạy: mọi `ft/*/{udpos,panx}/s42` (`token-classification protocol v1-firstpiece != v2-lastpiece`) cùng
    `ft/{nested_otmoe,hidden_ot,afp}/*/s42`. **Không** được có `align/` hay `represent/` của `cpt`, `sara`,
    `router_align`, `none`. Thấy khác thì dừng và gửi output dry run về.
  - Stage 1 chỉ gồm 3 job align trên; Stage 2 gồm 3 job represent, `diag/nested_otmoe/s42` và `collect/represent`.
  - Kiểm tra sau khi chạy:
    - `align/hidden_ot/s42/config.yaml` có `hidden_ot_lm: 1.0`, `hidden_ot_lambda_ot: 10.0`,
      `hidden_ot_lambda_reg: 50.0`, `hidden_ot_eps: 0.1`, `hidden_ot_iters: 100`, `hidden_ot_bos_eos: true`. Log in `hidden_ot: layers [8, ..., 23]`
      (32 layer → [L/4, 3L/4) = [8, 24)) và có `layer_weight_max` trong `train_log.jsonl`.
    - `align/afp/s42/config.yaml` có `afp_pooling: last`, `afp_change_prob: 0.5`.
    - `align/nested_otmoe/s42/config.yaml` có `micro_eps_scale: relative`, `micro_skip_first: true`,
      `micro_iters: 50`. `diag/nested_otmoe/s42/diag.json`: entropy plan theo hàng ≈ 0,6–0,7 (không còn ≈ 0,99).
- `report.md` chỉ gồm các arm có trong pool của plan (`protocol.json`). Kết quả cũ của arm đã bỏ khỏi pool (ví
  dụ `midalign`) bị bỏ qua, log có dòng `[collect] ignoring arms outside the plan's pool`.
- OOM: trước khi train, job đã dò bộ nhớ và tự chọn micro-batch / gradient checkpointing (mục 4.2, dòng
  `memory probe: ...` trong log). Nếu vẫn OOM giữa chừng, micro-batch tự giảm một nửa và giữ nguyên kích thước mới
  đến hết job. Dòng `micro-batch lowered to ...` trong log cho biết điều này đã xảy ra. Fine-tune: kết quả
  không đổi. Align: bị đánh dấu là sai khác protocol trong `report.md`.
- Resume Nested-OTMoE: hỗn hợp anchor của lần chạy trước (`mixture/mixture_initial.json`) được dùng lại, không
  dò lại trên mô hình đã train dở. Vì vậy một run bị ngắt rồi resume vẫn tương đương một run liên tục.
- Push Hub lỗi: job align vẫn ghi `DONE.json` với `adapter_hub: null`, và các bước sau dùng adapter local
  `runs/.../align/<arm>/s42/final`. Hãy báo lại cho nhóm nếu gặp trường hợp này.
- Job lỗi → các job phụ thuộc bị `[skip]`. Gửi log lỗi về, hoặc sửa xong thì chạy lại lệnh.

## 7. Seed bổ sung (sau khi seed 42 ổn)

```bash
python scripts/run_plan.py --plan configs/plans/small_granite3b.yaml --seeds 43,44
```

Bước `collect` sẽ tự tính mean ± std theo seed.

## 8. Plan 8B và 14B (cùng cụm GPU 80 GB)

Các bước y hệt mục 4–7, chỉ đổi file plan (sửa `hub.namespace` trong từng file):

```bash
python scripts/run_plan.py --plan configs/plans/mid_marco8b.yaml        # Marco-Nano 8.2B, batch_scale 0.5, 1 job/GPU
python scripts/run_plan.py --plan configs/plans/large_qwen15moe.yaml    # Qwen1.5-MoE 14.3B, batch_scale 0.5, 1 job/GPU
```

- Kết quả nằm trong `runs/mid_marco8b/` và `runs/large_qwen15moe/`, được push lên cùng repo kết quả dưới tag
  `marco8b/` và `qwen15moe/`.
- Backbone 17B (`ATH-MaaS/Marco-Mini-Base`): đặt `batch_scale: 0.25`.
- Backbone 30B (`Qwen3-30B-A3B`, 61 GB bf16) **không vừa** một GPU 80 GB khi có LoRA trên mọi expert: riêng trọng
  số đã chiếm gần hết GPU, nên job hỏng ngay lúc nạp mô hình, bước dò không cứu được. Tăng `align_gpus` cũng
  không giúp, vì DDP nhân bản mô hình chứ không chia nhỏ mô hình.

## 9. Kết quả

**Trên Hugging Face** (tự động): `https://huggingface.co/datasets/<namespace>/otmoe-results`, thư mục
`granite3b/`.
- `README.md`: bảng kết quả và mọi hình.
- `figures/representation/`: không gian biểu diễn của từng baseline sau align, có ngay khi align + Stage 2 xong.
- `figures/nested_otmoe/`: hỗn hợp anchor, OT plan mẫu.
- `figures/main/`, `figures/training/`.
- `tables/`, `raw/`.

Nếu push lỗi (mạng/token), chạy lại thủ công:
```bash
python scripts/collect_and_analyze.py --run_dir runs/small_granite3b --push_repo <namespace>/otmoe-results \
    --push_tag granite3b
```

**Gửi thêm cho nhóm** (log, phòng khi cần debug):

```
runs/small_granite3b/
  analysis/            README.md, tables/, figures/{main,representation,training,nested_otmoe}/   ← quan trọng nhất
  analysis_represent/  bản phân tích sớm (sau align + Stage 2)
  diag/nested_otmoe/   diag.json + hình của Nested-OTMoE
  align/*/s*/          DONE.json (repo Hub + hash tập align), diagnostics/ (train_log.jsonl, train_curves.png), config.yaml
  represent/ zeroshot/ ft/ ftint/ select/ zsselect/    results.json, units.*.jsonl, selected.json
  logs/                log từng job
```

Đóng gói (bỏ checkpoint và mô hình fine-tune cho nhẹ):
```bash
tar --exclude='*/model' --exclude='*/checkpoint-*' --exclude='*/final' --exclude='*.safetensors' \
    -czf small_granite3b_results.tgz runs/small_granite3b runs/small_granite3b.out \
    data/alignment_set/xtreme40.json.manifest.json
```

Gửi kèm: tên GPU, số GPU, phiên bản `torch` / `transformers` / `peft` (`pip freeze | grep -E "torch|transformers|peft"`).
Adapter đã align nằm sẵn trên Hub ở các repo private `<namespace>/otmoe-granite3b-*`.

## 10. Tóm tắt file liên quan

| File | Vai trò |
|---|---|
| `scripts/align.py` | Stage 1: align một arm trên tập chung, push adapter |
| `scripts/eval_represent.py` | Stage 2: Tatoeba/BUCC retrieval, routing divergence |
| `scripts/finetune_eval.py` | Stage 3: fine-tune tiếng Anh + đánh giá zero-shot XTREME; `--intervention` cho Router Steering/INCLINE |
| `scripts/eval_zeroshot.py` | Stage 4: XCOPA, XStoryCloze, MMMLU, MMLU-en |
| `scripts/run_plan.py` | Đồ thị job + hàng đợi + chia GPU (số GPU bất kỳ, nhiều lệnh dùng chung GPU) + resume |
| `scripts/diagnose_nested.py` | Diagnostics + mẫu trực quan của Nested-OTMoE sau align |
| `scripts/collect_and_analyze.py` | Gom kết quả, bảng, kiểm định, hình; `--push_repo` đẩy lên repo kết quả |
| `src/otmoe/viz/` | Style hình chung (Times New Roman, cỡ chữ lớn, màu cố định theo arm) và các hàm vẽ |
| `configs/protocol/{align,finetune}.yaml` | Ngân sách chung (không sửa) |
| `configs/plans/*.yaml` | Backbone 3B / 8B / 14B, `batch_scale` cho GPU 80 GB |
| `docs/CLEAN_PROTOCOL.md` | Thiết kế protocol, lý do chọn ngân sách, độ lệch so với paper gốc |
