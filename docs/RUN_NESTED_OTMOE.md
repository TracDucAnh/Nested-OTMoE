# Hướng dẫn chạy Nested-OTMoE (huấn luyện + đánh giá)

Tài liệu dành cho người chạy thực nghiệm trên máy GPU. Một lệnh duy nhất (`scripts/run_nested_otmoe.sh`) sẽ
huấn luyện Nested-OTMoE trên Qwen1.5-MoE-A2.7B bằng nhiều GPU, đánh giá trên XNLI / XQuAD / MMMLU, rồi in bảng
kết quả. Sau khi chạy xong, gửi lại thư mục kết quả theo mục 6.

## 1. Yêu cầu

| Hạng mục | Yêu cầu |
|---|---|
| GPU | 1–8 GPU NVIDIA 80 GB (A100/H100). Mỗi GPU giữ một bản mô hình bf16 (~29 GB). |
| CUDA / Python | Python ≥ 3.10, PyTorch có CUDA |
| Thư viện | `pip install -r requirements.txt` (giữ đúng `transformers==4.56.0`) |
| Ổ đĩa | ~30 GB cho mô hình (cache Hugging Face) + ~7 GB dữ liệu + vài GB checkpoint |
| Mạng | Tải `Qwen/Qwen1.5-MoE-A2.7B` từ Hugging Face lần đầu (mô hình public) |

## 2. Cài đặt

```bash
cd OT-MoE
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
printf 'HF_TOKEN=<token của bạn>\n' > .env     # không bắt buộc, giúp tránh giới hạn tải của Hugging Face
nvidia-smi -L                                  # kiểm tra số GPU nhìn thấy được
```

## 3. Dữ liệu

Cách tốt nhất là chép nguyên thư mục `data/` do nhóm cung cấp vào gốc repo, để dữ liệu giống hệt bên nhóm.
Nếu phải tự tải:

```bash
python scripts/data/download_data.py
python scripts/data/process_data.py
```

Script cần các file sau (đường dẫn tính từ gốc repo):

```
data/processed_alignment/{flores,ntrex,ted}.json          dữ liệu song song N-way
data/english_task/snli/train.json
data/english_task/squad/train.json
data/english_task/mmlu/auxiliary_train.json              dữ liệu task tiếng Anh
data/downstream/xnli/<lang>/test.json                    15 ngôn ngữ
data/downstream/xquad/<lang>/validation.json             12 ngôn ngữ
data/downstream/mmmlu/<LANG>/test.json                   14 ngôn ngữ
```

## 4. Chạy thử nhanh (khuyến nghị, vài phút)

Chạy trên dữ liệu rất nhỏ để bắt lỗi môi trường trước khi chạy thật. Kết quả ghi vào thư mục riêng `smoke`,
không lẫn với kết quả thật.

```bash
NGPU=1 RUN_NAME=smoke CKPT_ROOT=checkpoints/smoke RESULTS_ROOT=results/smoke \
EVAL_EXTRA_ARGS="--max_examples 20" \
bash scripts/run_nested_otmoe.sh --num_train_epochs 1 --max_samples_per_task 200 --max_records ted=200 \
    --probe_samples 16 --save_steps 50
```

Nếu lệnh kết thúc và in bảng ở bước `[3/3]` thì môi trường đã ổn. Sau đó xoá `checkpoints/smoke` và `results/smoke`.

## 5. Chạy thật

```bash
bash scripts/run_nested_otmoe.sh            # dùng toàn bộ GPU nhìn thấy được
# hoặc chỉ định số GPU:
NGPU=8 bash scripts/run_nested_otmoe.sh
```

Script lần lượt làm ba bước:

1. **Huấn luyện** bằng `torchrun` trên `NGPU` GPU, cấu hình `configs/train/nested_otmoe.yaml`. LoRA chỉ gắn vào
   attention và các routed expert của dải layer giữa; router được giữ nguyên.
2. **Đánh giá** song song: mỗi GPU chạy một tiến trình và đảm nhận một phần các cặp (benchmark, ngôn ngữ). Sau đó
   một lượt tổng hợp gom kết quả (không chạy lại mô hình).
3. **In bảng kết quả** ra màn hình và vào file `table.md`.

Mỗi bước có log riêng trong `results/qwen15_moe/nested_otmoe/logs/`. Nên chạy trong `tmux` hoặc `screen` để không
bị ngắt khi mất kết nối SSH.

### Tham số qua biến môi trường

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `NGPU` | toàn bộ GPU | Số GPU dùng cho cả huấn luyện và đánh giá |
| `RUN_NAME` | `nested_otmoe` | Tên lần chạy (tên thư mục kết quả) |
| `CKPT_ROOT` / `RESULTS_ROOT` | `checkpoints/qwen15_moe` / `results/qwen15_moe` | Thư mục gốc lưu checkpoint / kết quả |
| `BENCHMARKS` | `xnli xquad mmmlu` | Benchmark cần đánh giá (thêm `mt` nếu cần dịch máy) |
| `EVAL_BATCH_SIZE` / `GEN_BATCH_SIZE` | `16` / `64` | Batch khi đánh giá (tự chia nhỏ nếu thiếu bộ nhớ) |
| `SKIP_TRAIN=1` | `0` | Bỏ qua huấn luyện, chỉ đánh giá adapter đã có |
| `SKIP_EVAL=1` | `0` | Chỉ huấn luyện |
| `MASTER_PORT` | `29500` | Đổi nếu cổng đang bị chiếm |
| `EVAL_EXTRA_ARGS` | rỗng | Cờ thêm cho `scripts/evaluate.py` |

Mọi đối số đặt sau tên script được chuyển thẳng cho `scripts/train.py`, ví dụ
`bash scripts/run_nested_otmoe.sh --lambda_ot 0.5`. Chỉ thay đổi khi nhóm yêu cầu, và khi đó đặt `RUN_NAME` khác.

### Khi bị ngắt giữa chừng

Chạy lại **đúng lệnh cũ**. Huấn luyện tiếp tục từ checkpoint mới nhất (lưu mỗi 200 bước). Đánh giá bỏ qua các
ngôn ngữ đã có kết quả.

**Không đổi `NGPU` khi tiếp tục huấn luyện.** Số bước mỗi epoch phụ thuộc vào số GPU; nếu đổi, script sẽ báo lỗi
`checkpoint has steps_per_epoch=...` thay vì chạy sai. Chỉ riêng bước đánh giá (`SKIP_TRAIN=1`) là có thể dùng số
GPU khác.

### Thiếu bộ nhớ GPU (OOM)

Không cần chỉnh tay. Khi thiếu bộ nhớ, log sẽ có cảnh báo `OOM ... retrying` hoặc `OOM ... redoing the step`. Đây
là hành vi bình thường:

- **Huấn luyện, bước task:** batch được chia đôi và chạy lại, gradient được cộng dồn nên kết quả vẫn chính xác.
- **Huấn luyện, bước căn chỉnh:** micro-batch được chia đôi và chạy lại cả bước, gradient cũng được cộng dồn.
- **Đánh giá:** batch bị lỗi được chia đôi liên tục. Một mẫu đơn lẻ vẫn tràn bộ nhớ thì bị bỏ qua và được đếm trong
  trường `num_skipped` của kết quả.

Chỉ báo lại cho nhóm nếu `num_skipped` > 0 hoặc log có dòng `skipped`.

## 6. Kết quả cần gửi lại

Sau khi chạy xong, các thư mục quan trọng là:

```
results/qwen15_moe/nested_otmoe/
├── table.md                         bảng kết quả (markdown)
├── run.json                         cấu hình đánh giá + điểm Overall
├── xnli/  xquad/  mmmlu/
│   ├── summary.json                 điểm từng ngôn ngữ + Overall
│   ├── <lang>.json                  điểm của một ngôn ngữ
│   └── <lang>.predictions.jsonl     dự đoán từng mẫu (để phân tích lỗi)
└── logs/                            train.log, eval_shard*.log, eval_summary.log

checkpoints/qwen15_moe/nested_otmoe/
├── config.yaml                      toàn bộ tham số huấn luyện đã dùng
├── diagnostics/                     train_log.jsonl (loss từng bước), train_curves.png
├── mixture/                         hỗn hợp neo theo từng ngôn ngữ đích (mixture_*.json)
├── final/                           adapter LoRA cuối cùng (vài trăm MB)
├── checkpoint-*/                    KHÔNG cần gửi (có trạng thái optimizer, rất nặng)
└── cache/                           KHÔNG cần gửi
```

Đóng gói bằng một lệnh, chạy từ gốc repo:

```bash
tar -czf nested_otmoe_results.tar.gz \
    results/qwen15_moe/nested_otmoe \
    checkpoints/qwen15_moe/nested_otmoe/config.yaml \
    checkpoints/qwen15_moe/nested_otmoe/diagnostics \
    checkpoints/qwen15_moe/nested_otmoe/mixture \
    checkpoints/qwen15_moe/nested_otmoe/final
```

Gửi lại file `nested_otmoe_results.tar.gz`. Nếu file quá lớn để gửi, có thể bỏ `final/` ra khỏi gói và đẩy adapter
lên Hugging Face Hub bằng cách chạy lại với `SKIP_EVAL=1` và thêm `--push_to_hub` (cần `HF_TOKEN` có quyền ghi vào
repo `hub_model_id` trong config).

### Kiểm tra trước khi gửi

- [ ] `table.md` có đủ điểm cho cả ba benchmark XNLI, XQuAD, MMMLU, không có ô `–`.
- [ ] `grep -rh '"num_skipped"' results/qwen15_moe/nested_otmoe/{xnli,xquad,mmmlu}/*.json | sort | uniq -c` chỉ ra
      giá trị `0`.
- [ ] `checkpoints/qwen15_moe/nested_otmoe/diagnostics/train_log.jsonl` có các dòng `"type": "align"` với
      `ot_loss` dương.
- [ ] Ghi chú lại loại GPU, số GPU và tổng thời gian chạy (để nhóm ghi vào báo cáo).

## 7. Lỗi thường gặp

| Triệu chứng | Cách xử lý |
|---|---|
| `no GPU found` | Đặt `NGPU` thủ công, kiểm tra `nvidia-smi` |
| `Address already in use` | Đổi `MASTER_PORT=29600` |
| `checkpoint has steps_per_epoch=...` | Đã đổi `NGPU` hoặc batch size giữa chừng; dùng lại giá trị cũ, hoặc đặt `RUN_NAME` mới để chạy từ đầu |
| `holds results of a different configuration` | Thư mục kết quả đã có kết quả của adapter/cấu hình khác; đổi `RUN_NAME` hoặc `RESULTS_ROOT` |
| NCCL timeout ở đầu huấn luyện | Lần đầu rank 0 phải đọc `ted.json` (2 GB) và dựng cache; thêm `--nccl_timeout_minutes 60` |
| Lỗi tải mô hình (429 / 401) | Thêm `HF_TOKEN` vào `.env` |
| `eval shard i failed` | Xem `results/qwen15_moe/nested_otmoe/logs/eval_shard<i>.log`; sửa xong chạy lại với `SKIP_TRAIN=1` |

Nếu gặp lỗi khác, gửi lại cho nhóm toàn bộ thư mục `results/qwen15_moe/nested_otmoe/logs/` cùng lệnh đã chạy.
