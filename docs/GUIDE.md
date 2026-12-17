# Hướng dẫn tổng quan: DASS-RC

Tài liệu cho người mới tiếp cận dự án: bài toán, phương pháp, thiết kế thực nghiệm, cách chạy và cách đọc kết quả.
Nguồn sự thật về phương pháp, mọi thay đổi và phân tích bổ sung (kèm ngày khai báo) là [METHOD_RC.md](METHOD_RC.md);
khi hai file khác nhau, METHOD_RC.md và code đúng. Bản tiếng Anh cho reviewer: [README](../README.md),
[REPRODUCIBILITY.md](REPRODUCIBILITY.md), [DATA.md](DATA.md). Tài liệu của pipeline cũ (DASS 2.0.0) nằm ở
[legacy/](legacy/).

## 1. Bài toán và câu hỏi nghiên cứu

Phân loại nhị phân ảnh y tế mất cân bằng (lớp 1 = bệnh, là lớp thiểu số). Ta có StyleGAN2-ADA có điều kiện sinh ảnh
cho từng lớp. Câu hỏi: **chọn ảnh sinh nào để thêm vào tập train**, và việc chọn có tốt hơn chọn ngẫu nhiên hay các
cách xử lý mất cân bằng thông thường không.

Mục tiêu chọn ảnh không phải "khác nhau nhất" mà "khác biệt có ích": đúng nhãn, đại diện cho dữ liệu thật, mang thêm
thông tin (METHOD_RC §0).

| Câu hỏi | So sánh | Họ kiểm định |
|---|---|---|
| RQ1: TMU (chọn theo margin mục tiêu) có giúp không? | A6 vs A1 | Holm |
| RQ2: mốc độ phủ là ảnh thật hay ảnh sinh? | A6 vs A3 | Holm |
| RQ3: margin mục tiêu hay margin lớn nhất? | A6 vs A4 | Holm |
| Có hơn chọn ngẫu nhiên / baseline không? | A6 vs A0, A00, B0, B2, BF, BL | Holm trong mỗi model |

**Trọng tâm bài báo hiện tại: A3 (TMU-PC), chọn hậu kiểm.** Bảng trên là thiết kế khai báo trước, lấy A6 làm luật
chính; code và các họ Holm vẫn giữ nguyên như vậy. Sau khi xem toàn bộ kết quả test, A3_tmu_poolcov (TMU + độ phủ
trên kho ảnh sinh đã lọc ℰ_c) có thứ hạng trung bình tốt nhất trong các biến thể có ảnh sinh (3,16; A6 3,66; A0 4,20),
nên bài báo `paper/build_paper_a3*.py` trình bày A3 làm phương pháp chính và nêu rõ đây là lựa chọn hậu kiểm
(METHOD_RC §5.4z). Giới hạn:
- A3 dùng lại tham số η, μ, σ, α đã dò cho A6.
- A3 vs A6 không có ý nghĩa ở 0/9 ô ΔAP.
- A3 vs A0 không thuộc họ kiểm định nào. Chỉ có CI mô tả (§5.4ab): A3 > A0 trên PCam ở 3/3 backbone, không có trên
  ISIC và RSNA.
- Tại ngưỡng 0,5, A3 hơn B0 và BF nhờ cân bằng lớp, không hơn B2 và BL (§5.4aa).
- Xếp hạng Recall@0,5 trong bài không tính BL (logit chưa điều chỉnh): A3 đứng 1/3/3 trên 10.
- Muốn xác nhận A3 cần nghiên cứu mới khai báo trước trên dữ liệu chưa xem test.

## 2. Dữ liệu

| Bộ | Ảnh | Train (âm : dương) | Tỉ lệ dương ở test | GAN |
|---|---|---|---|---|
| ISIC 2016 | soi da RGB | 618 : 148 | 0,198 | `isic_v6` |
| RSNA Pneumonia | X-quang 1 kênh (DICOM) | 7.522 : 1.059 | 0,123 | `rsna_v6` |
| PCam (6 : 1) | mô bệnh học H&E 128 px | 18.012 : 3.002 | 0,143 | `pcam6` |

Val / test 100 % ảnh thật. Val dùng để chọn epoch, chọn ngưỡng và dò tham số; test chỉ dự đoán một lần. Nguồn và
cách chuẩn bị: [DATA.md](DATA.md).

## 3. Phương pháp DASS-RC (cho mỗi lớp c)

Ngân sách K_c = N_c (số ảnh thật train của lớp c) → mỗi lớp nhận số ảnh sinh bằng số ảnh thật. Pool ⌈3·K_c⌉ ảnh sinh
cho **mọi lớp** (k = 3).

1. **NC (loại gần trùng)**: trên đặc trưng Inception-v3, ngưỡng τ = phân vị 1 % khoảng cách giữa các ảnh thật train.
   Trùng pixel với train → loại; gần train hơn τ → người dùng xác minh (`rc_nc_confirmed.json`); trùng trong pool →
   giữ một ảnh.
2. **Gate**: margin của E_d (classifier phụ train trên ảnh thật) m_c ≥ 0 — ảnh phải được E_d xếp đúng lớp.
3. **TMU (target-margin utility)**: ưu tiên ảnh có margin gần μ (margin "điển hình" của ảnh thật), không quá dễ,
   không quá khó.
4. **RDC (độ phủ ảnh thật)**: hàm facility location + 0,01·log trên embedding E_d, mốc là ảnh thật train → tập chọn
   phủ đều phân phối ảnh thật.
5. **Greedy**: tối đa F = α·TMU + (1 − α)·RDC (lazy greedy, bảo đảm 1 − 1/e).

Tham số η, μ, σ, α dò tuần tự trên **val** (`rc-search`, ConvNeXt-T, seed 2026) rồi khoá (`rc_params.json`).
Chi tiết công thức: METHOD_RC §2–§3. Code: [selection/rc.py](../src/dass/selection/rc.py),
[pipeline/stages/rc.py](../src/dass/pipeline/stages/rc.py).

## 4. Các phương pháp so sánh

| Mã | Nội dung | Ảnh sinh |
|---|---|---|
| B0_imbalanced | chỉ ảnh thật, giữ mất cân bằng | không |
| B2_ros | lặp ảnh thật lớp thiểu số tới 1 : 1 | không |
| BF_focal | focal loss, γ = 2 (§5.4l) | không |
| BL_logit_adj | logit-adjusted loss, τ = 1 (§5.4l) | không |
| A00_random_raw | ngẫu nhiên từ pool thô (không NC, không gate) | có |
| A0_random | ngẫu nhiên sau NC + gate | có |
| A1_tmu | top-K theo TMU | có |
| A2_rdc | chỉ RDC | có |
| A3_tmu_poolcov | **TMU-PC**: TMU + độ phủ với mốc là kho ảnh sinh ℰ_c (trọng tâm bài, chọn hậu kiểm) | có |
| A4_maxmargin_rdc | margin lớn nhất + RDC | có |
| **A6_dass_rc** | **TMU + RDC (DASS-RC)** | có |

Các nhánh có ảnh sinh dùng sampler lớp × nguồn: batch 16 = 4 thật âm + 4 sinh âm + 4 thật dương + 4 sinh dương.

## 5. Huấn luyện và đánh giá

| Mục | Thiết lập |
|---|---|
| Backbone | ResNet50 (BatchNorm cố định, `--tag bnfz`), ConvNeXt-Tiny, Swin-T; head GAP + dropout + Dense |
| Seed | 2026, 2027, 2028 |
| Số bước | `fixed_steps`: mọi phương pháp cùng số update |
| Lịch train | head 5 epoch, rồi fine-tune ≤ 30 epoch, dừng sớm patience 8 |
| Chọn epoch | `val_pr_auc` |
| Augmentation / class weight | không |
| Chỉ số chính | **AP** (average precision); thêm ROC-AUC, Sens@Spec90, Sens@Spec95 |
| Ngưỡng cho chỉ số theo ngưỡng | max-MCC trên val của từng lần chạy (METHOD_RC §4); ngưỡng 0,5 báo cáo phụ |
| Kiểm định | paired bootstrap ΔAP (2.000 lần) trên ensemble seed, Holm trong mỗi model |

## 6. Cách chạy

Toàn bộ quy trình cho một bộ dữ liệu, theo đúng thứ tự đã dùng:

```bash
bash scripts/reproduce_rc.sh isic   # hoặc rsna | pcam; thêm stage: upstream | prepare | search | train | tables
```

| Stage | Lệnh chính | Phần cứng |
|---|---|---|
| upstream | `dass prepare`, `gan-setup`, `gan` (split, E_d, StyleGAN2-ADA) | GPU, nhiều ngày |
| prepare | `dass rc-prepare` → `rc_cache.npz`; rồi xác minh `rc_nc_review/` thủ công | GPU |
| search | `dass rc-search` → `rc_params.json` | GPU |
| train | `dass rc-train --model <M> --seeds <s> --methods …` | GPU |
| tables | `scripts/verify_rc_selection.py`, `scripts/paper_tables.py` | CPU |

Config server: `configs/server/{isic2016,rsna_pneumonia,pcam}_rc.yaml`. Job bị ngắt sẽ train tiếp từ checkpoint;
lần chạy đã xong được bỏ qua. Trên server GPU chung, chạy qua `~/run_gpu.sh` (giới hạn 2 giờ, không chạy song song
với người khác). Cách chạy hằng ngày: [WORKFLOW.md](WORKFLOW.md).

## 7. Kết quả và phân tích bổ sung

- Bản chụp kết quả: `results/<ngày>_<commit>/` (`summary.csv`, `per_seed_metrics.csv`, `paired_bootstrap.csv`,
  `SNAPSHOT.txt`).
- File dự đoán: `results_<run>[_bnfz]/predictions/<model>__<method>_k3__s<seed>.npz` (xác suất val / test, nhãn, tên
  ảnh test, epoch tốt nhất, phiên bản code).

Kết luận hiện tại (chi tiết và số liệu: METHOD_RC §5): A6 không vượt A0 hay các baseline một cách nhất quán. A3 có thứ hạng trung bình tốt nhất và AP cao nhất trên ISIC (0,628), nhưng lợi thế này là hậu kiểm và không có ý nghĩa so với A6. Các phân
tích bổ sung, mỗi phân tích khai báo trước khi chạy:

| Mục | Câu hỏi | Kết quả |
|---|---|---|
| §5.4o | E_d có lệch so với classifier? | Không: tương quan margin ngang giữa các classifier |
| §5.4p | Pool có dư thừa? A6 phủ tốt hơn? | Pool dư thừa ~94 %; độ phủ tăng rất ít |
| §5.4q | GAN có điều kiện rò lớp? | Chỉ rõ ở PCam |
| §5.4r | RSNA: đường tắt tư thế AP / PA? | Không; GAN khuếch đại liên hệ tư thế – lớp nhưng không giải thích mức giảm AP |

## 8. Quy tắc làm việc

- Mọi phân tích hậu kiểm hoặc thay đổi phương pháp phải **khai báo trong METHOD_RC.md trước khi chạy**, ghi rõ ngày
  và đã / chưa xem kết quả test.
- Không xoá artefact (pool, `rc_cache.npz`, `rc_selections/`, `predictions/`); tách lần chạy bằng `--tag` hoặc
  `run_tag` mới.
- Kiến trúc code và quy tắc import: [ARCHITECTURE.md](ARCHITECTURE.md).
