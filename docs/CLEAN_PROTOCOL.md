# Clean protocol — Nested-OTMoE và các baseline alignment đa ngữ trên MoE LLM

Tài liệu này mô tả protocol thực nghiệm mới thay cho protocol cũ của đồ án: những điểm yếu đã sửa, pipeline 4
stage, baseline pool (toàn prior work), ngân sách huấn luyện chung, benchmark, thống kê, và lộ trình backbone
3B → 8B → 14–30B. Cách chạy thí nghiệm small-scale nằm trong [SMALL_SCALE.md](SMALL_SCALE.md).

---

## 0. Tóm tắt thay đổi

| Hạng mục | Protocol cũ | Protocol mới |
|---|---|---|
| Thứ tự stage | Task SFT tiếng Anh và alignment **xen kẽ trong cùng một lần train** | Tách hẳn: **align (không dữ liệu task) → đo biểu diễn → fine-tune từng task → đánh giá** |
| Baseline | Nhiều biến thể của chính phương pháp (SFT, các ablation) | 6 prior work: AFP, SARA, Router-Align (Bandarkar et al.), Hidden-OT (Dinh et al.), Router Steering, INCLINE + 2 tham chiếu (no-align, CPT) |
| Benchmark | XNLI / XQuAD / MMMLU bằng prompting zero-shot ngay sau alignment | **XTREME** (fine-tune tiếng Anh → zero-shot cross-lingual), cộng XCOPA / XStoryCloze / MMMLU / MMLU-en cho LLM |
| FLORES | Vừa nằm trong dữ liệu align vừa có thể dùng để đánh giá | FLORES **chỉ** dùng để align; mọi benchmark dựng trên FLORES (Belebele, MT trên FLORES, MEXA-FLORES) bị bỏ |
| Dữ liệu align | Mỗi method một cách lấy mẫu | **Một file chung** (`xtreme40.json`, có sha256), cùng item, cùng thứ tự, cùng số bước |
| LoRA | Middle band; một số method có LoRA trên router | Attention + FFN/expert ở **mọi layer**, **không bao giờ** đặt LoRA lên router; dropout 0 cho mọi arm |
| Backbone | Một mô hình (Qwen1.5-MoE 14B) | Bậc thang 3B → 8B → 14–30B, có tiêu chí go/no-go giữa các bậc |
| Thống kê | 1 seed, không kiểm định | Seed 42 → thêm 43, 44; paired bootstrap; phân tích near/far theo khoảng cách routing |
| Checkpoint | Mỗi method tự lưu | Adapter sau align được push lên HF Hub (private) = điểm khởi đầu chung của fine-tune |

---

## 1. Điểm yếu của thực nghiệm cũ và cách sửa

1. **Alignment bị trộn với học task.** Ở protocol cũ, align step chạy xen với task step tiếng Anh (SNLI + SQuAD +
   MMLU), nên không tách được phần cải thiện do alignment với phần do học task. SFT-only lại thắng ở cả ba
   benchmark, điều này cho thấy tín hiệu đo được chủ yếu đến từ task step.
   → Alignment giờ là một stage riêng, **không có dữ liệu task**. Mọi arm đi qua đúng một quy trình fine-tune giống
   nhau, nên hiệu số giữa các arm chỉ còn là hiệu ứng của alignment.
2. **Đánh giá zero-shot ngay sau alignment là phép đo sai.** Một mô hình chỉ được align (không học task) thì làm
   XNLI/XQuAD bằng prompting dở với mọi method, nên không phân biệt được method tốt với method kém.
   → Theo đúng tinh thần XTREME: task nào có tập train tiếng Anh thì fine-tune trên tiếng Anh rồi đánh giá
   zero-shot trên các ngôn ngữ đích. Chỉ benchmark không có tập train mới đánh giá zero-shot.
3. **Baseline là biến thể của chính mình.** So với SFT hay các ablation không chứng minh được gì so với tài liệu.
   → Baseline pool gồm 6 prior work dùng chung được phần align (mục 4). Biến thể của phương pháp chính (nếu có,
   `variants` trong plan) được báo cáo riêng như ablation.
4. **Ngân sách không đều.** Số bước, dữ liệu và vị trí LoRA (có method có LoRA router) khác nhau giữa các method.
   → Một file cấu hình align chung ([configs/protocol/align.yaml](../configs/protocol/align.yaml)): cùng tập item,
   cùng thứ tự (`PLAN_STREAM_TAG=7`, seed cố định), cùng 3 epoch, cùng batch 64, cùng LR, cùng LoRA r=16 trên
   attention + FFN ở mọi layer, cùng số hạng load-balancing. Arm này khác arm kia **chỉ ở hàm mục tiêu**.
5. **Nhiễm dữ liệu FLORES.** FLORES-200 nằm trong dữ liệu align, nên Belebele (dựng từ câu FLORES) và MT trên
   FLORES không còn là phép đo sạch. Belebele cũng không thuộc XTREME.
   → Bỏ toàn bộ benchmark dựng trên FLORES.
6. **Một backbone, một seed, không kiểm định.**
   → Bậc thang backbone, 3 seed cho bảng cuối, paired bootstrap phân cấp trên mọi seed, báo cáo mean ± std và
   CI 95%; go/no-go dùng biên non-inferiority định trước.
7. **Chọn siêu tham số không minh bạch.** → Baseline dùng giá trị mặc định của bài gốc. Các phương pháp
   inference-time được chọn một lần trên dev (XNLI dev cho XTREME, XCOPA dev cho zero-shot) với lưới 4 cấu hình
   như nhau. Không có gì được chọn trên test.

---

## 2. Pipeline

```
backbone (base, không chỉnh)
  │
  ├─ Stage 1  ALIGN  (mỗi arm có huấn luyện; dữ liệu chung, ngân sách chung)  ── push adapter → HF Hub
  │             none | cpt | afp | sara | router_align | hidden_ot | nested_otmoe
  │
  ├─ Stage 2  REPRESENTATION  Tatoeba / BUCC retrieval, routing divergence  (trước khi fine-tune)
  │
  ├─ Stage 3  XTREME FINE-TUNE  (base + adapter align đã merge) + LoRA mới + head; train EN, chọn epoch trên EN dev
  │             → zero-shot trên mọi ngôn ngữ đích
  │             router_steering / incline: áp lên mô hình fine-tune của arm `none` (không huấn luyện thêm)
  │
  └─ Stage 4  ZERO-SHOT LLM  XCOPA, XStoryCloze, MMMLU (+ MMLU-en = giữ năng lực tiếng Anh)
                router_steering / incline: áp lên base model
```

Mọi stage sau đều nạp backbone bằng `load_backbone(base, init_adapter)`: lấy base model rồi merge adapter align
(repo HF hoặc thư mục local). Checkpoint fine-tune và kết quả đánh giá chỉ lưu local, không push.

---

## 3. Stage 1 — Alignment

### 3.1 Dữ liệu chung, không thiên vị

| | |
|---|---|
| Nguồn | FLORES-200 (dev + devtest), NTREX-128, TED-2025 (N-way); **có FLORES** |
| Ngôn ngữ đích | 39 ngôn ngữ XTREME (40 trừ English); mã được chuẩn hoá (`fas→pes`, `ara→arb`, `swa→swh`, `msa/zlm→zsm`, `fil→tgl`, …) |
| Pivot | Mỗi item = (bản ghi song song chứa English + ngôn ngữ đích t, t). jv chỉ có trong FLORES |
| Kích thước | ≤ 2000 item / ngôn ngữ (lấy mẫu có seed), tổng ≈ 78k item |
| Tạo một lần | `scripts/data/prepare_alignment_set.py` → `data/alignment_set/xtreme40.json` + `.manifest.json` (số lượng theo nguồn/ngôn ngữ, ngôn ngữ thiếu dữ liệu, `sha256_16`) |
| Đảm bảo | Mọi arm đọc đúng file này; `DONE.json` của mỗi lần align ghi lại hash để kiểm tra |

Các method dùng **cùng** item. Method nào chỉ cần câu đích (CPT, SARA) thì bỏ qua câu English. Method nào cần
cặp (AFP, Hidden-OT) thì dùng cặp (English, t). Nested-OTMoE dùng bản ghi N-way để chọn hỗn hợp anchor.

### 3.2 Ngân sách chung (mọi arm có huấn luyện)

| Tham số | Giá trị | Ghi chú |
|---|---|---|
| Epoch | **3** lượt qua tập chung | ≈ 1.22k bước/epoch, ≈ 3.65k bước, ≈ 234k lượt item |
| Batch toàn cục | 64 item; micro-batch 32. Phần contrastive của AFP luôn có 127 negative/anchor như bài gốc (31 in-batch + queue kiểu MoCo), không phụ thuộc micro-batch | Không đổi khi dùng nhiều GPU (`align_global_batch / align_gpus` mỗi rank) |
| Độ dài tối đa | 128 token | |
| Optimizer | AdamW, LR 2e-4, warmup 3%, linear decay, clip 1.0 | |
| LoRA | r=16, α=32, dropout 0, attention (q,k,v,o) + mọi FFN/expert (gồm expert dạng fused của Granite qua PEFT `target_parameters`, và shared expert), **mọi layer**, **không router** | |
| Load balancing | λ_LB = 0.01, tính trên mọi layer MoE, ở lượt forward của ngôn ngữ đích, **giống nhau cho mọi arm** | |
| Seed | 42 (vòng đầu) → 43, 44 (bảng cuối) | |
| Bộ nhớ (GPU 80 GB) | Dò micro-batch nặng nhất trước khi train; không vừa thì bật gradient checkpointing (chính xác) trước, chỉ giảm micro-batch khi vẫn không đủ. OOM giữa chừng: micro-batch giảm một nửa và giữ nguyên | Checkpointing không đổi kết quả (`tests/test_memory_fit.py`). Micro-batch < 32 đổi số in-batch negative, nên được ghi là sai khác (`DONE.json` `budget`, bảng budget trong `report.md`) |

Không arm nào được tăng giảm bước hay dữ liệu. Khác biệt duy nhất là hàm mục tiêu (mục 4).

**Vì sao 3 epoch.** Ngân sách align của các bài gốc:

| Bài | Ngân sách align | Batch | LR | Tham số train |
|---|---|---|---|---|
| AFP (NAACL'24, App. A) | **10k bước** (≈ 1.3M cặp, nhiều lượt qua ≈ 167k–1M cặp) | 128 | 1e-5 | full FT |
| SARA (§4.3) | **2 epoch** trên ≈ 14k mẫu/ngôn ngữ | 256 | 2e-5 | full FT |

Protocol chọn 3 epoch × 78k item (≈ 234k lượt), gần SARA (2 epoch) hơn AFP. Tập chung nhỏ (2000 item/ngôn
ngữ), nên các epoch sau dễ overfit chính tập này. Ở fine-tune XNLI của arm `none`, dev tiếng Anh cũng đạt đỉnh ở
epoch 3 rồi giảm ở epoch 4–5. Không thể early stop vì align không có dev của task. Mọi arm vì vậy dùng ngân sách
cố định, và checkpoint được lưu mỗi ≈ nửa epoch để vẽ động học huấn luyện.

Đổi ngân sách thì mọi arm phải train lại. `run_plan.py` so `config.yaml` của job align đã xong với cấu hình hiện
tại (số epoch, LR, batch, micro-batch, độ dài, LB, tập align, seed). Job lệch và mọi job xây trên adapter của nó bị
báo `[stale]`, và lệnh dừng lại. **Quy tắc thí nghiệm sạch: một khi đã quyết định chạy lại thì kết quả của lượt
cũ bị xoá sổ hoàn toàn, không lưu trữ.** `--purge_stale` (tên cũ `--archive_stale`) xoá ngay, trước khi chạy lại:
thư mục local của các job đó (và mọi bản `.stale-*` còn sót), repo adapter trên HF của các job align đó (cả lịch
sử), file raw của chúng cùng mọi bảng/hình tổng hợp của `<tag>/` trong repo kết quả, rồi squash lịch sử repo kết
quả. `collect` của stage sau dựng lại bảng/hình từ những gì còn lại. Run align mới (không resume) cũng xoá hẳn repo
adapter cũ trước khi push. Cùng cơ chế áp dụng cho một
phiên bản phương pháp khác (`METHOD_KEYS`, ví dụ cách chọn anchor của Nested-OTMoE) và cho phép đo Stage 2 khác
(`REPRESENT_PROTOCOL`).

### 3.3 Checkpoint khởi đầu trên Hugging Face

Khi align xong, `scripts/align.py` push adapter cuối cùng lên `<namespace>/otmoe-<tag>-<arm>-s<seed>` (private),
rồi kiểm tra lại rằng `adapter_config.json` đã có trên Hub (thử 3 lần). Sau đó nó ghi `DONE.json` gồm
`adapter_hub`, `adapter_local` và hash tập align. Fine-tune và đánh giá nạp từ repo Hub này. Nếu push thất bại,
pipeline vẫn chạy tiếp bằng adapter local và ghi cảnh báo vào log.

---

## 4. Baseline pool

Tiêu chí: là prior work có peer review hoặc preprint gần đây; can thiệp vào **biểu diễn hoặc routing đa ngữ**;
và tách được phần align task-free (hoặc là phương pháp inference-time). Ngoại lệ có chủ đích: CPT là tham chiếu
kiểm soát "chỉ cần thấy thêm văn bản đa ngữ".

| Arm | Bài gốc | Loại | Hàm mục tiêu trong protocol | Trung thành / khác biệt |
|---|---|---|---|---|
| `none` | — | tham chiếu | Không align | Mọi Δ được tính so với arm này |
| `cpt` | — | tham chiếu | LM trên câu đích của tập chung + λ_LB·LB | Kiểm soát hiệu ứng "thêm dữ liệu đa ngữ" |
| `afp` | Li et al. (NAACL 2024), *Align after Pre-train*; code `chongli17/CrossLingualAlignment` | train | MCL: InfoNCE một chiều English → đích ở layer đầu tiên sau embedding, câu = **token cuối** (`POOLER="last-1"` của script công bố), cosine, τ = 0.05, **127 negative/anchor** (in-batch + queue kiểu MoCo, detach, mask bản dịch cùng bản ghi); CIF: `"<câu nguồn> Answer in <ngôn ngữ>: <câu đáp>"` (định dạng CIF_NOIN của code), loss chỉ trên câu đáp, hướng đảo (nguồn = đích, đáp = English) với xác suất 0.5 (`change_probability`); L = L_MCL + 1.5·L_CIF (+ λ_LB·LB) | Không có dữ liệu instruction: "instruction" của CIF là chính câu song song, nên nhánh cùng ngôn ngữ (p_src) không dùng. LoRA + ngân sách chung (§11 mục 2) |
| `sara` | SARA (Findings ACL 2026) | train | Prior routing tiếng Anh = phân phối softmax dày, trung bình theo token, tính offline từ mô hình đông lạnh; JS(prior_en ‖ routing_t) trên middle band; L = LM + λ_LB·LB + λ_JS·JS | λ_JS = **1.5** (§4.3 của bài) |
| `router_align` | Bandarkar et al. (arXiv 2610.01921, 2026), *Cross-Lingual Alignment for Decoder-Only Models using MoE Routers*; code `lucasbandarkar/xl_moe_alignment` | train | L = LM(câu đích) + 200·α·mean_{l∈M} KL(p̄_en,l ‖ p̄_t,l); p̄ = trung bình theo token (bỏ padding) của softmax dày trên logit router, chuẩn hoá lại; gradient qua cả hai câu; + λ_LB·LB | Đúng hàm mục tiêu của code công bố (đường non-packed, `tests/test_router_align.py` so khớp loss và gradient). α = 0.1 và M = layer 7–19 (1-indexed) là cấu hình công bố cho Marco-Nano; backbone khác dùng dải tỉ lệ theo độ sâu (32 layer → 7–21, 0-indexed) |
| `hidden_ot` | Dinh et al. (EMNLP 2026); code `TracDucAnh/Multilingual-Optimal-Transport` (`optimal_transport/Llama3-8B-OT-eng-reg.py`) | train | L = L_LM(câu đích) + 10·L_OT + 50·L_Reg (+ λ_LB·LB cho MoE). Layer [L/4, 3L/4), gộp bằng trọng số softmax học được (LR ×10, không weight decay), dùng chung cho OT và Reg. 3 forward: English với adapter tắt (mỏ neo đông lạnh), English với adapter bật, đích với adapter bật. L_OT: chi phí clamp(1 − cos(h_đích, h_en đông lạnh), 0, 2), cặp padding chi phí 2, marginal đều trên độ dài có padding, Sinkhorn ε = 0.1, 100 vòng, **plan có gradient**, giá trị Σ C·T trên cặp hợp lệ, trung bình theo batch. L_Reg: Σ_chiều (h_en,LoRA − h_en,đông lạnh)², trung bình trên token hợp lệ. Mỗi câu được mã hoá `BOS + câu + EOS` như dataloader công bố (`_encode`), cắt ở phần thân câu, padding bên phải | Khớp code công bố (`tests/test_align_speed.py::test_hidden_ot_matches_the_released_code` so loss và gradient với các hàm chép nguyên văn). **Đảo thứ tự stage** (bài gốc fine-tune trước rồi align); LoRA và ngân sách chung (§11 mục 1) |
| `router_steering` | Bandarkar et al. (ICLR 2026), *Multilingual Routing in Mixture-of-Experts* (không công bố code) | inference | Δ = tần suất vào top-k trên prompt task tiếng Anh − trên câu English tổng quát của tập chung; expert có Δ > τ ở middle band được steer: soft z ← z + λ·std(z), hard z ← max(z) + ε | Không huấn luyện. Lưới đúng §4 của bài: τ ∈ {0.25, 0.3, 0.4, 0.5} × {soft λ = 0.5, hard} (8 cấu hình). Nếu không τ nào chọn được expert (Δ của backbone nhỏ), dùng cùng 4 τ tỉ lệ theo max Δ, có gắn cờ |
| `incline` | Wang et al. (ACL 2025), *INCLINE*; code `weixuan-wang123/INCLINE` | inference | W_l = lstsq thuần (không bias, không ridge; nghiệm chuẩn nhỏ nhất khi thiếu hạng) trên hidden state token cuối của 500 cặp song song/ngôn ngữ (lấy từ tập chung); h ← h + α·W_l h ở token cuối, mọi layer (biến thể hidden state, tốt nhất ở Bảng 3 của bài) | Không huấn luyện. Lưới α ∈ [−1, 1] bước 0,1 (21 giá trị, như code công bố; α = 0 = không can thiệp). Chỉ áp dụng cho task cấp câu (XNLI, PAWS-X) và zero-shot; với POS/NER/QA thì N/A |
| **`nested_otmoe`** | **phương pháp chính** | train | OT hai tầng: hỗn hợp anchor theo từng ngôn ngữ đích trong không gian routing (macro OT) + OT routing cấp token trên bản ghi N-way (micro OT) + LM + λ_LB·LB. **Chọn anchor**: competence = log-PPL của cùng nội dung FLORES tính theo nats trên mỗi token tiếng Anh (`ppl_unit: parallel`), không dùng entropy routing; 25% ngôn ngữ kém nhất không được dạy; thầy phải giỏi hơn trò; tối đa 4 anchor; τ(t) có sàn 0,1. Chi phí token: ½‖μ(q) − μ(q̄)‖², bằng 0 khi routing đích khớp routing anchor | Dùng tập chung, middle band mặc định. Lý do đổi: §11 mục 14 |

**Đã xem xét nhưng loại** (ghi trong phần Related Work):
- RA-MoE (2026): cần nhãn task trong lúc align, không tách được stage task-free.
- MidAlign (Liu & Niehues, ACL 2025): loss align được thiết kế để xen kẽ với bước task trong lúc fine-tune;
  chỉ giữ phần align là làm yếu phương pháp, còn bản xen kẽ thì khác pipeline của mọi arm khác.
- Layerwise steering kiểu Chen et al.: trùng vai trò với INCLINE và Router Steering.
- Alqahtani et al. (2021), LangRank / MAN-MoE: không áp dụng được cho decoder MoE LLM hiện đại.
- Translate-train: là tham chiếu "upper bound" dùng dữ liệu dịch; tuỳ chọn ở bậc lớn, không có trong small-scale.

Chọn siêu tham số: arm có huấn luyện dùng giá trị mặc định của bài gốc, không tinh chỉnh trên dữ liệu đánh giá.
Arm inference-time được chọn **một lần** trên dev của ngôn ngữ đích, vì bài gốc của chúng làm vậy. Đây là lợi
thế nhỏ dành cho baseline, nên kết luận về phương pháp chính chỉ thận trọng hơn. Mỗi arm dùng **đúng lưới của bài
gốc**, nên hai lưới không bằng nhau (8 và 21 cấu hình); quy tắc cũ "lưới bằng nhau" bị bỏ vì nó buộc phải dùng
giá trị không có trong bài. `selected.json` ghi `grid_version`; lựa chọn từ lưới khác bị `run_plan.py` đánh dấu
`[stale]` cùng mọi job dùng nó.

---

## 5. Stage 2 — Chất lượng biểu diễn (trước fine-tune)

| Phép đo | Dữ liệu | Cách tính |
|---|---|---|
| Retrieval | XTREME Tatoeba (36 ngôn ngữ, ≤1000 cặp) | **Protocol v2**: mean-pool hidden state trên các token không phải padding **trừ token đầu**, rồi **trừ vector trung bình theo từng ngôn ngữ và từng phía** (câu nguồn trừ trung bình các câu nguồn, câu English trừ trung bình các bản dịch English); cosine NN giữa các cặp vàng, trung bình hai chiều x→en và en→x. Số chính = layer L//2 (cố định trước, giống nhau mọi arm); vẫn lưu đường cong theo mọi layer, và số của v1 (mean-pool thô, cosine thô) dưới khoá `raw` để đối chiếu. Lý do: §11 mục 13 |
| Retrieval | BUCC-2018 (de, fr, ru, zh) | Bản HF chỉ có cặp vàng ⇒ retrieval giữa các cặp vàng như Tatoeba, **không phải** F1 khai phá có nhiễu của bài gốc (ghi rõ trong bài) |
| Routing divergence | Cặp Tatoeba | Phân phối routing softmax trung bình theo token; JS chuẩn hoá theo entropy (Bandarkar et al., Eq. 6–8), trung bình theo cặp, theo từng layer MoE |

Routing divergence của backbone chưa align còn dùng để chia ngôn ngữ thành **near/far** (mục 8).

---

## 6. Stage 3 — XTREME: fine-tune tiếng Anh → zero-shot cross-lingual

Mọi arm có cùng một công thức cho từng task ([configs/protocol/finetune.yaml](../configs/protocol/finetune.yaml)):
backbone đã merge adapter align, LoRA **mới** (r=16, attention + FFN, mọi layer, không router) và một head tuyến
tính. LR LoRA 2e-4, LR head 1e-3, warmup 10%, batch 64. Số epoch theo **script fine-tune chính thức của XTREME**
(`google-research/xtreme/scripts/train_*.sh`: XNLI/PAWS-X 5, POS/NER 10, QA 3). XTREME dùng batch 32 với full
fine-tune; ở đây batch 64 với LR LoRA nhân tuyến tính (1e-4 @ 32 → 2e-4 @ 64) để giảm một nửa số bước trên GPU
80 GB. Batch được gom theo độ dài (`group_by_length`). Micro-batch là núm bộ nhớ theo backbone (`batch_scale` của
plan) và không đổi batch hiệu dụng (xem [SMALL_SCALE.md](SMALL_SCALE.md) §4.1). Chọn epoch
tốt nhất **chỉ trên English dev**. Mọi arm cùng một luật early stopping: dừng khi English dev không tăng trong 2
epoch liên tiếp (3 với POS/NER). Tập con train được lấy mẫu theo seed nên giống hệt nhau giữa các arm.

| Task | Train (EN) | Test (zero-shot) | Metric | Ngân sách |
|---|---|---|---|---|
| XNLI | MNLI (100k mẫu con = 25%, vì compute) | 15 ngôn ngữ | accuracy | 5 epoch, len 256 |
| PAWS-X | PAWS (49k, đủ) | 7 | accuracy | 5 epoch |
| UD-POS | UD English (đủ) | 33 | accuracy | 10 epoch |
| PAN-X (WikiANN) | English (20k, đủ) | 40 | entity F1 | 10 epoch |
| XQuAD + MLQA | SQuAD v1.1 (88k, đủ) | 11 + 7 | F1 / EM | 3 epoch, len 384, stride 128 |
| TyDiQA-GoldP | English train (90%; 10% làm dev) | 9 | F1 / EM | 3 epoch |
| Tatoeba, BUCC | — | (Stage 2) | accuracy | không fine-tune |

Head: phân loại câu lấy hidden state token cuối; gán nhãn token dùng sub-token đầu của mỗi từ; QA dự đoán
span start/end, tìm n-best 20×20, độ dài đáp án tối đa 30 token. Riêng zh/ja tính F1 theo ký tự.

Arm inference-time: lấy mô hình fine-tune của `none` cho từng task. Cấu hình được chọn một lần trên XNLI dev
(trung bình các ngôn ngữ khác English), ghi vào `selected.json`, rồi áp nguyên cho mọi task.

---

## 7. Stage 4 — Benchmark LLM zero-shot (không có tập train)

Chấm điểm bằng log-likelihood chuẩn hoá theo độ dài của từng đáp án, zero-shot, không dùng chat template.

| Benchmark | Ngôn ngữ | Ghi chú |
|---|---|---|
| XCOPA | 11 | Test để báo cáo; dev (100/ngôn ngữ) chỉ dùng để chọn cấu hình cho arm inference-time |
| XStoryCloze | 11 (gồm en) | |
| MMMLU (OpenAI) | 14 | Mẫu con có seed 2000 câu/ngôn ngữ, cùng chỉ số cho mọi arm và mọi seed |
| MMLU-en | en | Đo mức **giữ năng lực tiếng Anh** sau align (2000 câu) |

**Đã bỏ:** Belebele (dựng trên FLORES, không thuộc XTREME); MT trên FLORES; MEXA trên FLORES. Lý do: FLORES nằm
trong dữ liệu align. Benchmark prompting XNLI/XQuAD của protocol cũ được thay bằng bản fine-tune của XTREME.

---

## 8. Báo cáo và thống kê

- Điểm mỗi bộ dữ liệu = trung bình không trọng số theo ngôn ngữ đích, **không tính English**. English được báo
  cáo riêng (EN dev, MMLU-en).
- **XTREME score** = trung bình của 4 nhóm (phân loại, cấu trúc, QA, retrieval), như leaderboard XTREME.
  **XTREME-FT** = trung bình 7 bộ có fine-tune; đây là tập mà mọi arm đều có.
- Seed: mean ± std (std chỉ có khi có từ 2 seed trở lên).
- Kiểm định: paired bootstrap phân cấp, 1000 lần, trên **mọi seed chung** của hai arm. Mỗi lần lấy mẫu lại:
  rút seed có hoàn lại (khi có từ 2 seed, để phương sai giữa các seed vào khoảng tin cậy), rồi rút lại câu test
  trong từng ngôn ngữ, cùng chỉ số câu cho cả hai arm (paired). Báo cáo Δ trung bình theo seed, CI 95%, p một
  phía và Δ của từng seed. So sánh: (i) mỗi arm với `none`; (ii) Nested-OTMoE với baseline tốt nhất của từng bộ
  dữ liệu; (iii) Nested-OTMoE với từng biến thể (`variants`), nếu có.
- Near/far: chia ngôn ngữ tại trung vị routing divergence của backbone chưa align. Báo cáo Δ so với `none` cho
  từng nhóm. Đây là kiểm định trực tiếp giả thuyết của phương pháp: nhiều anchor có lợi hơn với ngôn ngữ "xa".
- Script `scripts/collect_and_analyze.py` sinh `report.md`, `tables.tex` (booktabs), `summary.json`,
  `results_tidy.csv`, các hình và `README.md` (trang chỉ mục), rồi push lên repo kết quả (mục 8.2).

### 8.1 Hình và diagnostics

Mọi hình dùng một style chung ([src/otmoe/viz/__init__.py](../src/otmoe/viz/__init__.py)):
- **Font**: Times New Roman (fallback Liberation Serif / STIX), math kiểu STIX, cỡ chữ lớn (16 pt, nhãn 18 pt).
- **Màu cố định theo arm**: Nested-OTMoE luôn xanh; hai arm tham chiếu là màu xám.
- **Scatter** dùng tối đa 3 màu, cộng English màu xám.
- **Định dạng**: PNG 300 dpi + PDF vector.

| Nhóm | Hình | Câu hỏi trả lời |
|---|---|---|
| representation (sau align) | `tsne_<3 ngôn ngữ>`: t-SNE câu Tatoeba của **từng arm** | Không gian câu các ngôn ngữ có trộn vào English không |
| | `alignment_uniformity` (Wang & Isola, như AFP) | Align tốt hơn mà không sụp biểu diễn? |
| | `retrieval_by_layer`, `routing_divergence_by_layer` | Hiệu ứng nằm ở layer nào, U-shape routing có phẳng ra không |
| nested_otmoe | `macro_anchor_weights`, `macro_language_distance`, `macro_competence`, `macro_anchor_usage` | Hỗn hợp anchor tìm được có hợp lý về mặt ngôn ngữ học không |
| | `sample_ot_plan_<lang>` (token × token, trước/sau), `sample_routing_<lang>` | Mẫu trực quan: OT ghép token nào với token nào, routing dịch về phía anchor ra sao |
| | `micro_ot_per_language`, `micro_ot_per_layer` | Training có thật sự giảm OT cost, ở đâu |
| training | `align_curves_<arm>`, `align_lb_loss_all_arms`, `finetune_dev_curves` | Hội tụ, OOM (micro-batch), LB đồng đều giữa các arm, epoch tốt nhất |
| main | `xtreme_by_dataset`, `zeroshot_by_benchmark`, `gain_by_language_<task>`, `gain_vs_routing_divergence` | Kết quả chính, lợi ích theo ngôn ngữ near → far |

Các script cũng **in** chẩn đoán ra log: công thức anchor, bảng OT trước/sau theo ngôn ngữ, bảng kết quả.

### 8.2 Repo kết quả trên Hugging Face

Kết quả nằm trong một **dataset repo riêng** `<namespace>/otmoe-results` (private), chỉ chứa kết quả, không có
checkpoint:

```
README.md                    chỉ mục các run (granite3b, marco8b, ...)
<tag>/README.md              bảng + mọi hình hiển thị trực tiếp
<tag>/tables/                report.md, tables.tex, summary.json, results_tidy.csv
<tag>/figures/{representation,nested_otmoe,main,training}/
<tag>/raw/                   results.json mỗi job, selected.json, DONE.json/config.yaml/train_log của align, diag.json
```

Kết quả được push hai lần:
1. Ngay khi xong Stage 1–2 (job `collect/represent`): không gian biểu diễn của mọi baseline và diagnostics của
   Nested-OTMoE, lúc fine-tune vẫn đang chạy.
2. Khi xong toàn bộ (job `collect`): bản cuối ghi đè lên `<tag>/`.

---

## 9. Bậc thang backbone và tiêu chí go/no-go

| Bậc | Backbone | Cấu hình | Lý do |
|---|---|---|---|
| Small (~3B) | `ibm-granite/granite-3.1-3b-a800m-base` (3.3B tổng / 0.8B kích hoạt, 32 layer, 40 expert top-8, 12 ngôn ngữ) | [configs/plans/small_granite3b.yaml](../configs/plans/small_granite3b.yaml) | MoE đa ngữ nhỏ nhất có chất lượng tốt; expert dạng fused nên kiểm thử luôn được đường LoRA `target_parameters` |
| Mid (~8B) | `ATH-MaaS/Marco-Nano-Base` (8.2B, Qwen3-MoE, 28 layer, 232 expert top-8) | [configs/plans/mid_marco8b.yaml](../configs/plans/mid_marco8b.yaml) | MoE đa ngữ chuyên biệt, expert mịn |
| Large (14–17B) | `Qwen/Qwen1.5-MoE-A2.7B` (14.3B; nối được với kết quả cũ của đồ án), `ATH-MaaS/Marco-Mini-Base` (17.4B). `Qwen/Qwen3-30B-A3B-Base` (30.5B) chỉ chạy được nếu có GPU > 80 GB hoặc sharding (FSDP), hiện chưa hỗ trợ | [configs/plans/large_qwen15moe.yaml](../configs/plans/large_qwen15moe.yaml) | Mở rộng quy mô |

OLMoE-1B-7B không được chọn vì chủ yếu là tiếng Anh.

**Go/no-go sau small-scale** (định trước, trước khi xem số):
1. Nested-OTMoE > `none` trên XTREME-FT, p < 0.05 ở ít nhất một nửa số bộ dữ liệu.
2. Nested-OTMoE **không kém hơn** baseline tốt nhất (non-inferiority, biên δ = 0.5 điểm, cố định từ trước): cận
   dưới CI 95% của Δ(Nested − baseline tốt nhất) > −0.5 trên ít nhất 5/7 bộ XTREME-FT. "Không thua có ý nghĩa
   thống kê" chưa đủ, vì một CI rộng (ít seed, ít câu) luôn cho kết luận đó.
3. MMLU-en giảm không quá 1 điểm so với `none`.

Đạt cả 3 thì lên 8B. (Ablation anchor cố định = English, `nested_otmoe_en`, đã bị bỏ ngày 25/12/2026 theo quyết
định của nhóm; đóng góp riêng của "nhiều anchor" vì thế không được tách bằng thí nghiệm, chỉ được đọc gián tiếp
qua phân tích near/far và so với các baseline chỉ dùng English.) Không đạt thì phân tích theo near/far và routing divergence trước khi tốn compute.

---

## 10. Checklist công bằng

- [x] Một tập align, một hash, cùng thứ tự item, cùng số bước và batch cho mọi arm có huấn luyện
- [x] LoRA cùng vị trí và rank, không router, dropout 0
- [x] Cùng số hạng load-balancing
- [x] Cùng công thức fine-tune theo task; chọn epoch chỉ trên English dev
- [x] Tập con train/đánh giá lấy mẫu theo seed, giống hệt nhau giữa các arm
- [x] Siêu tham số baseline = mặc định của bài gốc; arm inference-time chọn trên dev với lưới có cùng kích thước
- [x] Không benchmark nào trùng nguồn với dữ liệu align (FLORES)
- [x] **Mọi arm chỉ đọc câu trong tập align chung**: Nested-OTMoE dò anchor (Step 0) trên chính các bản ghi
      FLORES của tập chung, không đọc `data/processed_alignment`; INCLINE và Router Steering lấy cặp song song và
      câu English tổng quát từ tập chung
- [x] Không phương pháp nào thấy câu test lúc chọn cấu hình: Router Steering lấy prompt task từ XStoryCloze
      **train** (en) + MMLU **validation** (zero-shot) và từ tập train tiếng Anh của task (XTREME); lưới chọn trên
      XCOPA dev / XNLI dev
- [x] Cùng ngôn ngữ cho mọi arm: điểm mỗi bộ = trung bình trên tập ngôn ngữ khai báo trước (ngôn ngữ test ∩ ngôn
      ngữ của tập align, không English). Arm nào thiếu một ngôn ngữ trong tập đó thì N/A. Phương pháp
      inference-time không áp dụng được ở một ngôn ngữ thì N/A ở ngôn ngữ đó, không lấy điểm backbone. Ngôn ngữ
      ngoài tập align (XCOPA ht, qu) báo cáo riêng
- [x] Resume không đổi thí nghiệm: Nested-OTMoE dùng lại hỗn hợp anchor đã lưu; lần dò đầu tiên chạy trên
      backbone (tắt adapter)
- [x] Ngân sách so sánh là **cùng item và cùng số bước**, không phải cùng FLOPs: số forward mỗi bước khác nhau
      giữa các method (contrastive 1 forward ghép, SARA/Hidden-OT thêm forward tham chiếu, Nested-OTMoE thêm
      forward anchor và lần dò Step 0). `report.md` in số bước, thời gian thật và sai khác do OOM của từng arm
- [x] Mọi sai khác so với bài gốc được liệt kê (mục 11)

## 11. Các sai khác so với bài gốc (ghi vào bài)

1. **Dinh et al. (Hidden-OT)**. Nguồn: code và README chính thức (`TracDucAnh/Multilingual-Optimal-Transport`,
   `optimal_transport/Llama3-8B-OT-eng-reg.py`); toàn văn bài chưa công khai (PDF ACL 2026.emnlp-main.933 là
   bài khác, CAROT). Hàm mục tiêu, layer, trọng số layer, Sinkhorn, padding và trọng số loss giữ đúng code.
   Khác:
   - đảo thứ tự stage (align → fine-tune thay vì fine-tune → align);
   - LoRA và ngân sách chung (code gốc: LoRA q, k, v, o của các layer được align, LR 2e-5, batch 128);
   - thêm λ_LB·LB chung của mọi arm, tránh sụp expert trên MoE.
   - Bản 25/12/2026 thiếu `BOS + câu + EOS` của dataloader gốc (chỉ dùng mặc định của tokenizer, Granite không
     thêm EOS); sửa ngày 26/12/2026 (`hidden_ot_bos_eos`), run thiếu khoá này là `[stale]`.
   - Bản cài đặt trước 25/12/2026 sai so với code gốc (không có L_LM, chỉ một layer giữa, plan không gradient, ε = 0,05 với 50 vòng, trọng số loss khác)
     và đã bị xoá cùng mọi kết quả.
2. **AFP**: CIF dựng từ tập song song chung. Không có dữ liệu instruction, nên nhánh cùng ngôn ngữ
   (`cross_probability`/p_src = 0.5 của code) không dùng; nhánh đảo hướng (`change_probability` = 0.5) giữ
   nguyên. LoRA + ngân sách chung thay vì full FT 10k bước, LR 1e-5.
   - Bản cài đặt trước 25/12/2026 sai so với script công bố (mean-pool, CIF một hướng, định dạng prompt khác) và
     đã bị xoá cùng mọi kết quả.
   - Negative của MCL: bài gốc dùng batch 128, và code (`chongli17/CrossLingualAlignment`, `cl_forward`)
     all-gather embedding qua 8 GPU, nên mỗi anchor có 127 negative. Micro-batch của protocol là 32, nên phần
     thiếu được lấy từ một queue FIFO kiểu MoCo chứa key câu đích của các micro-batch gần nhất (detach, cũ nhất
     ≈ 2 bước optimizer, nên không cần momentum encoder). Key trong batch vẫn có gradient như AFP. Key cùng bản
     ghi English (bản dịch của query sang ngôn ngữ khác) hoặc cùng câu đích bị mask. Micro-batch giảm do OOM thì
     queue dài ra, tổng vẫn 127. Khi OOM làm cả bước chạy lại, queue quay về trạng thái đầu bước (không có key
     trùng). Sau resume, queue rỗng trong vài micro-batch đầu. Với nhiều GPU, mỗi rank giữ queue riêng thay cho
     all-gather; số negative vẫn 127 (plan small-scale dùng 1 GPU cho align).
   - Pooling: token cuối, như script công bố (`POOLER="last-1"`; App. B.1 của bài: mean và last tốt như nhau).
3. **SARA**: λ_JS = 1.5 như bài gốc (§4.3). Khác ở chỗ: LoRA thay vì full FT, ngân sách chung (3 epoch) thay vì
   2 epoch, và dữ liệu song song chung thay vì MMLU-ProX/GSM8K dịch.
4. *(bỏ)* MidAlign không còn trong pool: bài gốc xen kẽ bước task và bước align trong lúc fine-tune, không tách
   được thành stage align không cần task như protocol này.
5. **Mọi arm**: LoRA dropout 0 (PEFT không hỗ trợ dropout trên tham số expert dạng fused); LB giống nhau.
6. **BUCC**: retrieval trên cặp vàng (bản HF không có tập câu nhiễu).
7. **jv**: chỉ có dữ liệu align từ FLORES.
8. **Router-Align** (Bandarkar et al.):
   - LoRA trên attention + expert, router đóng băng (quy tắc chung của protocol). Bài gốc full fine-tune cả router,
     LR ~1e-6, schedule warmup-stable-decay.
   - Một adapter cho cả 39 ngôn ngữ trên tập chung. Bài gốc train một mô hình riêng cho mỗi ngôn ngữ đích, trên
     ~200k cặp OPUS + hội thoại song song.
   - α cố định = 0.1 (cấu hình công bố cho Marco-Nano), không chỉnh theo từng ngôn ngữ.
   - Dải layer lấy từ cấu hình Marco-Nano, co giãn theo độ sâu cho Granite-3.1-3B và Qwen1.5-MoE.
   - Thêm số hạng λ_LB·LB chung của mọi arm; code gốc không có số hạng này.
9. **INCLINE / Router Steering**: dữ liệu song song và câu English tổng quát lấy từ tập align chung (không dùng
   tập riêng của bài gốc). Prompt task của Router Steering lấy từ split train/validation, không bao giờ từ test.
   - INCLINE theo **bài** (hidden state token cuối, Eq. 2–4). Code công bố dùng output MLP, fit trên trung bình
     theo token với nửa số câu ghép `src + ' ' + en`; biến thể đó không phải cấu hình chính của bài.
   - Lưới chọn đúng của từng bài (§4); bản trước 25/12/2026 dùng lưới tự đặt (τ {0,1; 0,2}, α {0,1…1}) và ridge.
10. **Nested-OTMoE**: 200 câu dò mỗi ngôn ngữ lấy từ các bản ghi FLORES **của tập align chung** (cấu hình cũ đọc
   thẳng FLORES trên đĩa, có thể ra ngoài tập chung).
11. **Bộ nhớ**: arm nào cần gradient checkpointing để vừa GPU 80 GB thì bật cho arm đó (ghi trong
   `diagnostics/memory_fit.json`). Kết quả không đổi, chỉ thời gian thật tăng. Bảng budget của `report.md` báo
   thời gian thật, kèm cột `Grad. checkpointing` và `Probe peak (GB)` của từng run.
12. **Granite `logits_scaling`**: Granite-3.1 chia logit của LM head cho `logits_scaling = 6`. Mọi loss LM tính từ
   hidden state (CPT, SARA, Router-Align, CIF của AFP, LM và NLL dò anchor của Nested-OTMoE) đi qua
   `get_lm_head`, hàm này áp dụng phép chia đó. Nhờ vậy loss bằng đúng causal-LM loss của mô hình (có test).
   Các run Granite trước bản sửa này dùng logit sắc gấp 6 lần và không so sánh được.
13. **Phép đo retrieval của Stage 2 (protocol v2, 25/12/2026)**. Bản v1 (mean-pool mọi token, cosine thô) bị suy
   biến. Từ block 4 trở đi, vị trí đầu câu mang một massive activation (Sun et al., 2024; attention sink của
   Xiao et al., 2024). Trên Granite-3.1-3B gốc, hidden state của token đầu có chuẩn ≈ 3.992, các token khác ≈ 5,3.
   Vì vậy 5 chiều chiếm 99,6% năng lượng của vector mean-pool, và hai câu ngẫu nhiên có cosine 0,9998. Truy hồi khi
   đó chỉ xếp hạng nhiễu và bị vài câu "hub" chi phối: Tatoeba L16 của mô hình gốc chỉ 8,1, x→en 12,9 so với
   en→x 3,9. Bỏ token đầu loại được outlier; trừ trung bình theo ngôn ngữ loại nốt hướng chung còn lại
   (Libovický et al., 2020). Kết quả: 46,2 ở L16, x→en và en→x cân bằng, de 97,8 / zh 87,7 / ka 1,7.
   Chẩn đoán: `modal_runs/diag_represent.py`; bản v1 tái hiện được số của server, lệch ≤ 4,2 điểm do bf16 và
   cách chia batch.
   - Tầng chính L//2 giữ nguyên như đã cố định trước; với v2, đỉnh của mô hình gốc ở L19 (46,9), gần L16.
   - Không ảnh hưởng: routing divergence (phân phối router chuẩn hoá theo từng token, không phụ thuộc độ lớn hidden
     state); AFP huấn luyện ở tầng 1, nơi chưa có massive activation (bỏ token đầu ở L1–L3 không đổi kết quả).
   - Kết quả represent đo theo v1 bị `run_plan.py` đánh dấu `[stale]` và chạy lại; `collect_and_analyze.py` bỏ
     qua retrieval, hình học và embedding của chúng (routing vẫn dùng).
14. **Nested-OTMoE: cách chọn anchor v2 (25/12/2026)**. Đây là thay đổi của phương pháp chính, ghi rõ trong bài.
   Quy tắc v1 (được làm anchor nếu entropy routing H_x ≤ q75; competence = softmax(−H − log PPL theo token))
   **đảo ngược** trên Granite-3.1-3B. Lý do:
   - H_x là entropy của phân phối routing **gộp cả ngôn ngữ**. Ngôn ngữ được mô hình hoá tốt dùng rải nhiều
     expert nên H cao nhất (en 3,633, fr, es, it, pt, de, nl, zh). Chữ viết bị tokenizer cắt thành byte dồn vào ít
     expert nên H thấp.
   - log PPL theo token thấp nhất ở chính các chữ viết bị cắt thành byte (my 0,94), vì token byte dễ đoán.
   - Hệ quả trong run 3 epoch đầu tiên: 10 ngôn ngữ mạnh nhất, gồm tiếng Anh, không bao giờ được làm anchor. Mỗi
     ngôn ngữ đích học từ khoảng 29 anchor yếu, trọng số gần đều (trọng số lớn nhất, trung vị, 0,09); afr lấy
     anchor từ rus/bul/ind/hin.

   Quy tắc v2:
   - competence = tổng NLL của 200 câu dò chia cho số token dự đoán của **bản dịch tiếng Anh cùng bản ghi**. Mọi
     ngôn ngữ mã hoá cùng một nội dung, nên đây là chi phí của nội dung đó tính theo nats trên mỗi token tiếng
     Anh, so sánh được giữa các chữ viết và cách tách token (tinh thần của Mielke et al., 2019). Với tiếng Anh, nó
     bằng log PPL thường.
   - Bỏ entropy routing khỏi competence (chỉ còn được đo và vẽ để tham khảo).
   - Được làm anchor: log PPL ≤ q75, tức 25% kém nhất không dạy.
   - A(t) chỉ gồm ngôn ngữ **giỏi hơn t**. Ngôn ngữ giỏi nhất (tiếng Anh) không có thầy, nên item tiếng Anh chỉ
     học LM.
   - Trọng số và S(t) giữ nguyên công thức. τ(t) có thêm sàn: τ(t) = max(τ0·IQR, τ_min), τ_min = 0,1 (D được
     chuẩn hoá về trung bình 1, nên sàn bằng 10% khoảng cách trung bình). Ngôn ngữ giỏi thứ hai (fr) chỉ có một
     ứng viên thầy, nên IQR = 0. Trên Granite có 5 ngôn ngữ có τ < 0,1 (zho 0,04, jpn 0,07…), làm trọng số dồn
     gần hết vào một thầy. Sàn 0,1 làm mềm 5 ngôn ngữ này mà vẫn giữ jpn ← zho; sàn 0,2 làm mất tín hiệu đó.

   Kiểm chứng trên Granite-3.1-3B gốc, chạy trên Modal (`modal_runs/diag_anchors.py`, 200 câu FLORES-200 dev):
   - Quy tắc v1 tái hiện đúng 10 ngôn ngữ bị loại của server.
   - Quy tắc mới xếp hạng eng 2,59 < fr < pt < de < it < nl < es < zh < ja < id, …, kém nhất ka 9,64. Ví dụ anchor:
     afr ← nld, deu, por, fra; jpn ← zho 0,41 (sau khi có sàn τ); fra ← eng; các ngôn ngữ yếu (hi, sw, yo, my, ka) ← eng, fra, por, deu.

   **Chi phí token của micro OT (cùng đợt).** v1 dùng κ = qᵀC q̄ (q: routing của token đích, q̄: của token anchor).
   κ tuyến tính theo q nên cực tiểu là routing one-hot chứ không phải q = q̄. Ví dụ: 2 expert cách nhau 1 và
   q̄ = (0,6; 0,4); chép đúng thầy cho κ = 0,48, dồn hết vào expert 1 cho κ = 0,40. Loss vì thế đẩy routing về
   one-hot thay vì khớp thầy. Chi phí mới trừ ½qᵀCq + ½q̄ᵀCq̄. Vì C = 1 − cos giữa các hàng router
   r_e, chi phí bằng ½‖μ(q) − μ(q̄)‖² với μ(q) = Σ_e q_e r_e/‖r_e‖. Chi phí này bằng 0 khi hai routing khớp nhau.
   Hai số hạng trừ đi chỉ phụ thuộc token đích hoặc token anchor, nên plan OT giữ nguyên; chỉ giá trị loss và
   gradient theo q thay đổi.

   **v1 đã bị xoá hoàn toàn (25/12/2026).** Code không còn quy tắc entropy, chi phí qᵀCq̄, tham số α hay anchor
   cố định. Checkpoint v1 của `nested_otmoe` và toàn bộ arm `nested_otmoe_en` đã bị xoá khỏi HF (repo adapter và
   file kết quả; lịch sử repo kết quả đã được squash). `run_plan.py` vẫn nhận ra một run `nested_otmoe` cũ còn sót
   (config thiếu `tau_min`, `METHOD_KEYS` trong `otmoe/config.py`): run đó và mọi job xây trên adapter của nó bị
   đánh dấu `[stale]` và chạy lại; trainer từ chối resume nó. Một run align mới (không resume) xoá file cũ trong
   repo adapter trên HF trước khi push.

15. **Kiểm tra lại mọi baseline với bài và code gốc (25/12/2026)**:
   - SARA (`iMoriton/sara`, `modeling_qwen3_moe_with_js.py`): prior theo English song song tính offline, JS trên
     dải layer thung lũng divergence (Granite: 10–20, khớp đồ thị D_HJS của mô hình gốc), loss = CE + LB + 1,5·JS.
     Đúng; giữ kết quả.
   - Router-Align: khớp `contrastive_loss_fn` của code công bố (test so loss và gradient). Đúng; giữ kết quả.
   - CPT: tham chiếu của protocol. Giữ.
   - Hidden-OT, AFP: sai, đã viết lại theo code gốc, chạy lại từ đầu (mục 1, 2).
   - Router Steering, INCLINE: cơ chế đúng, lưới và fit sửa theo bài (mục 9); chưa chạy trên server.
16. **Nested-OTMoE: micro OT có ε tương đối và bỏ token sink (25/12/2026)**. Với ε tuyệt đối 0,1 và κ có trung vị
   ≈ 0,02 (độ lệch theo hàng ≈ 0,01), ε lớn gấp ≈ 5 lần khoảng cách cần phân biệt, nên plan gần như đều: entropy
   theo hàng 0,994 (chuẩn hoá), KL so với a⊗b chỉ 0,022 (Granite-3.1-3B gốc, Modal `modal_runs/diag_micro.py`).
   Token đầu câu (attention sink) cũng giữ một phần khối lượng của marginal. Bản mới: ε_n = 0,1 × trung bình κ
   trên các cặp hợp lệ của từng mẫu, bỏ token đầu khỏi marginal, 50 vòng Sinkhorn. Kết quả: entropy 0,65, KL 1,31,
   sai số marginal 0,001 (ε tương đối 0,05: entropy 0,49; 0,2: 0,80). Run cũ bị xoá và chạy lại.
17. **UD-POS / PAN-X: nhãn ở sub-token cuối (`TOKCLS_PROTOCOL = v2-lastpiece`)**. Với causal attention, sub-token
   đầu của một từ chưa thấy phần còn lại của từ; PAN-X dev tiếng Anh của arm `none` chỉ đạt F1 50,9. Nhãn (và
   word id khi chấm) giờ đặt ở sub-token cuối. Mọi job ft/ftint của udpos/panx theo bản cũ là `[stale]` và chạy lại.

## 12. Tài liệu tham khảo

- Hu et al., 2020. XTREME. ICML. https://huggingface.co/datasets/google/xtreme ; script fine-tune: https://github.com/google-research/xtreme/tree/master/scripts
- Router-Align (Bandarkar et al., 2026): paper https://arxiv.org/abs/2610.01921 ; code https://github.com/lucasbandarkar/xl_moe_alignment (đọc ở commit 6ff4f66)
- MidAlign code: https://github.com/dannigt/mid-align ; paper: https://aclanthology.org/2025.acl-long.778/
- Wang & Isola, 2020. Alignment and uniformity on the hypersphere. ICML.
- Sun et al., 2024. Massive Activations in Large Language Models. COLM.
- Xiao et al., 2024. Efficient Streaming Language Models with Attention Sinks. ICLR.
- Libovický et al., 2020. On the Language Neutrality of Pre-trained Multilingual Representations. Findings of EMNLP.
- Mielke et al., 2019. What Kind of Language Is Hard to Language-Model? ACL.
- Dinh et al., 2026. Hidden-OT. EMNLP. Code https://github.com/TracDucAnh/Multilingual-Optimal-Transport
- Li et al., 2024. Align after Pre-train (AFP). NAACL. https://aclanthology.org/2024.naacl-long.445/ ; code https://github.com/chongli17/CrossLingualAlignment
- Wang et al., 2025. INCLINE. ACL. https://aclanthology.org/2025.acl-long.270/ ; code https://github.com/weixuan-wang123/INCLINE
- Liu & Niehues, 2025. MidAlign. ACL.
- Bandarkar et al., 2026. Multilingual Routing in Mixture-of-Experts. ICLR. https://arxiv.org/abs/2510.04694
- Bandarkar et al., 2026. Cross-Lingual Alignment for Decoder-Only Models using MoE Routers. arXiv 2610.01921.
- SARA, 2026. Findings of ACL. https://arxiv.org/abs/2606.25821 ; code https://github.com/iMoriton/sara
- RA-MoE, 2026 (loại). https://arxiv.org/abs/2605.28306
- Belebele (loại, dựng trên FLORES). https://aclanthology.org/2024.acl-long.44/
- MEXA (loại, dựng trên FLORES). https://aclanthology.org/2025.findings-acl.1385/
- Marco-MoE. https://arxiv.org/abs/2604.25578
- Ponti et al., 2020. XCOPA. EMNLP. Lin et al., 2022. XStoryCloze. OpenAI MMMLU.
