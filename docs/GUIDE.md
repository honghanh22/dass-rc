# Hướng dẫn tổng quan: TMU-PC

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

| Câu hỏi | So sánh |
|---|---|
| Chọn theo TMU-PC có hơn chọn ngẫu nhiên từ cùng kho? | A3 vs A0 (CI mô tả, §5.4ab) |
| Thành phần độ phủ kho có ích khi đã có TMU? | A3 vs A1 (CI mô tả, §5.4ab) |
| Lọc ảnh có ích? | A0 vs A00 (Holm, họ hậu kiểm) |
| Có hơn baseline xử lý mất cân bằng tại ngưỡng 0,5? | A3 vs B0, B2, BF, BL (Holm, §5.4aa) |

**TMU-PC (A3) được chọn làm trọng tâm sau khi đã xem kết quả test.** Giao thức khai báo trước một biến thể khác; biến
thể đó, các họ kiểm định khai báo trước và mọi quyết định hậu kiểm được ghi trong METHOD_RC (§5.4z–§5.4ac). Giới hạn:
- A3 dùng lại tham số η, μ, σ, α đã khoá, không dò riêng cho A3.
- A3 vs A0 chỉ có CI mô tả: A3 > A0 trên PCam ở 3/3 backbone, không có trên ISIC và RSNA.
- Tại ngưỡng 0,5, A3 hơn B0 và BF nhờ cân bằng lớp, không hơn B2 và BL (§5.4aa).
- Xếp hạng Recall@0,5 trong bài không tính BL (logit chưa điều chỉnh): A3 đứng 1/3/2 trên 9.
- Muốn xác nhận A3 cần nghiên cứu mới khai báo trước trên dữ liệu chưa xem test.

## 2. Dữ liệu

| Bộ | Ảnh | Train (âm : dương) | Tỉ lệ dương ở test | GAN |
|---|---|---|---|---|
| ISIC 2016 | soi da RGB | 618 : 148 | 0,198 | `isic_v6` |
| RSNA Pneumonia | X-quang 1 kênh (DICOM) | 7.522 : 1.059 | 0,123 | `rsna_v6` |
| PCam (6 : 1) | mô bệnh học H&E 128 px | 18.012 : 3.002 | 0,143 | `pcam6` |

Val / test 100 % ảnh thật. Val dùng để chọn epoch, chọn ngưỡng và dò tham số; test chỉ dự đoán một lần. Nguồn và
cách chuẩn bị: [DATA.md](DATA.md).

## 3. Phương pháp TMU-PC (cho mỗi lớp c)

Ngân sách K_c = N_c (số ảnh thật train của lớp c) → mỗi lớp nhận số ảnh sinh bằng số ảnh thật. Pool ⌈3·K_c⌉ ảnh sinh
cho **mọi lớp** (k = 3). Lọc diễn ra ở ba mức: bộ sinh (chọn snapshot), từng ảnh (NC, gate), tập ảnh (TMU + PC).

0. **Lọc bộ sinh (chọn snapshot GAN)**: StyleGAN2-ADA có điều kiện, chỉ train trên ảnh thật train (paper256, batch 16,
   R1 γ = 1, ADA target 0,6; RSNA tắt lật ngang). Mỗi 100 kimg sinh 1.000 ảnh / lớp (PCam 3.000), tính KID (50 tập con)
   với ảnh thật train cùng lớp trên đặc trưng E_d; điểm = KID lớp kém nhất (max), làm mượt EMA α = 0,5; dừng sớm khi
   không giảm ≥ 2 % trong 5 snapshot (tối thiểu 400 kimg); giữ snapshot tốt nhất. Không dùng val / test. Sinh pool với
   ψ = 1, seed cố định.

   | Bộ | Đã train (kimg) | Chọn (kimg) | KID âm | KID dương | Lý do dừng |
   |---|---|---|---|---|---|
   | ISIC 2016 | 3.000 | 2.600 | 0,118 | 0,115 | chạm trần 3.000 |
   | RSNA | 3.800 | 3.300 | 0,025 | 0,027 | dừng sớm (trần nâng 3.000 → 4.500) |
   | PCam | 1.300 | 800 | 1,474 | 0,058 | dừng sớm (luật đổi FID → KID-E_d trước mọi kết quả classifier) |

   KID không so sánh được giữa các bộ (E_d khác nhau).

1. **NC (loại gần trùng)**: trên đặc trưng Inception-v3, ngưỡng τ = phân vị 1 % khoảng cách giữa các ảnh thật train.
   Trùng pixel với train → loại; gần train hơn τ → người dùng xác minh (`rc_nc_confirmed.json`); trùng trong pool →
   giữ một ảnh.
2. **Gate**: margin của E_d (classifier phụ train trên ảnh thật) m_c ≥ 0 — ảnh phải được E_d xếp đúng lớp.
3. **TMU (target-margin utility)**: ưu tiên ảnh có margin gần μ (margin "điển hình" của ảnh thật), không quá dễ,
   không quá khó.
4. **PC (độ phủ kho ảnh sinh)**: hàm facility location + 0,01·log trên embedding E_d, mốc là chính kho đã lọc ℰ_c
   (trọng số 1/|ℰ_c|, mỗi ứng viên tự phủ chính nó; h vẫn tính từ ảnh thật) → tập chọn trải đều trên sự đa dạng của
   bộ sinh. Các ablation A2, A4 dùng RDC (cùng hàm, mốc là ảnh thật train).
5. **Greedy**: tối đa F = α·TMU + (1 − α)·PC (lazy greedy, bảo đảm 1 − 1/e).

Số ảnh qua từng bước lọc (`scripts/rc_funnel.py` → `paper_tmu_pc/funnel.csv`; tỉ lệ qua gate tính trên
số ảnh sau NC):

| Bộ / lớp | K_c | Pool | Trùng trong pool | Nghi vấn gần train (xác nhận bản sao) | Sau NC | Qua gate (ℰ_c) | Qua gate |
|---|---|---|---|---|---|---|---|
| ISIC lành | 618 | 1.854 | 368 | 8 (0) | 1.486 | 1.297 | 87 % |
| ISIC ác | 148 | 444 | 18 | 2 (0) | 426 | 217 | 51 % |
| RSNA âm | 7.522 | 22.566 | 1.256 | 181 (2) | 21.310 | 17.881 | 84 % |
| RSNA dương | 1.059 | 3.177 | 6 | 2 (0) | 3.171 | 2.375 | 75 % |
| PCam âm | 18.012 | 54.036 | 21.069 | 759 (0) | 32.967 | 28.618 | 87 % |
| PCam dương | 3.002 | 9.006 | 267 | 14 (0) | 8.739 | 6.242 | 71 % |

Không ảnh nào trùng pixel với train; mọi lớp đủ ứng viên (ℰ_c ≥ K_c). Lớp bệnh qua gate ít hơn (51–75 % so với
84–87 %): GAN có điều kiện rò lớp. Ảnh thật lớp bệnh cũng có 14–36 % margin âm, nên gate cắt cả phần "khó" thật.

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
| **A3_tmu_poolcov** | **TMU-PC**: TMU + độ phủ với mốc là kho ảnh sinh ℰ_c (trọng tâm bài, chọn hậu kiểm) | có |
| A4_maxmargin_rdc | margin lớn nhất + RDC | có |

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

AP trên test (trung bình 3 backbone × 3 seed; `results/2026-12-17_cdbdb5b/paper_tmu_pc/summary.csv`):

| Mã | ISIC | RSNA | PCam |
|---|---|---|---|
| B0 | 0,594 | 0,449 | 0,884 |
| B2 | 0,583 | 0,431 | 0,880 |
| BF | 0,564 | 0,450 | **0,887** |
| BL | 0,582 | **0,454** | 0,886 |
| A00 | 0,594 | 0,426 | 0,872 |
| A0 | 0,615 | 0,440 | 0,873 |
| A1 | 0,606 | 0,439 | 0,885 |
| A2 | 0,605 | 0,436 | 0,878 |
| **A3 TMU-PC** | **0,628** | 0,435 | 0,883 |
| A4 | 0,601 | 0,439 | 0,882 |

Recall / Specificity (%) tại ngưỡng 0,5:

| Mã | ISIC | RSNA | PCam |
|---|---|---|---|
| B0 | 39,1 / 95,1 | 24,8 / 96,7 | 77,4 / 98,1 |
| B2 | 52,3 / 87,5 | 71,5 / 81,2 | 83,7 / 95,7 |
| BF | 35,7 / 94,6 | 26,2 / 96,9 | 79,4 / 97,9 |
| BL (không xếp hạng) | 61,9 / 81,0 | 70,9 / 82,9 | 87,6 / 93,6 |
| A0 | 51,6 / 90,7 | 62,9 / 86,7 | 82,3 / 96,1 |
| **A3 TMU-PC** | 57,2 / 88,3 | 63,7 / 86,7 | 84,0 / 96,0 |

- Thứ hạng trung bình (6 chỉ số × 9 ô, 6 biến thể có ảnh sinh): A3 2,75; A4 3,20; A2 3,33; A1 3,47; A0 3,59; A00 4,65.
- ΔAP A3 − A0 (CI 95 %, mô tả): CI loại 0 chỉ ở PCam, cả 3 backbone (+0,005 đến +0,010). A3 − A1: loại 0 hai lần,
  ngược dấu (ISIC ConvNeXt-T +0,028; PCam ConvNeXt-T −0,005).
- Tại 0,5 (Holm): A3 có Recall cao hơn B0 ở 9/9 ô và BF ở 8/9 ô; không hơn nhất quán B2, BL (1/9).
- Khoá Specificity 90 % trên val: Recall A3 − A0 = +2,4 / −0,1 / +0,9 điểm (ISIC / RSNA / PCam).
- Recall ở Specificity 90 %, A3 − đối chứng, gộp 3 backbone (random-effects, CI 95 %, điểm %; §5.4ae; mô tả):

  | | ISIC | RSNA | PCam |
  |---|---|---|---|
  | A3 − B2 | +3,5 [−5,3; +12,2] | **+2,8 [+0,8; +4,7]** | +0,4 [−0,3; +1,2] |
  | A3 − A00 | +0,2 [−5,3; +5,6] | **+3,5 [+1,5; +5,5]** | **+0,9 [+0,1; +1,7]** |
  | A3 − A0 | +2,2 [−5,6; +10,1] | −0,1 [−3,3; +3,0] | **+0,8 [+0,3; +1,4]** |

  ISIC không đủ cỡ mẫu để phân biệt: 75 ca dương trong test và 25 trong val, sai số chuẩn Recall khoảng 6 điểm, Δ đổi
  dấu giữa backbone (I² 66–89 %). Kết quả cho từng ô: `paper_tmu_pc/spec90_ci.csv`, gộp: `spec90_meta.csv`.
- Khoảng cách TV phân bố margin lớp dương (tập chọn so với ảnh thật): A3 0,405 / 0,556 / 0,232; A0 0,351 / 0,130 / 0,228.

Kết luận hiện tại (chi tiết và số liệu: METHOD_RC §5): A3 có thứ hạng trung bình tốt nhất trong các biến thể có ảnh sinh và AP cao nhất trên ISIC (0,628); lợi thế so với chọn ngẫu nhiên nhỏ và là kết quả hậu kiểm. Các phân
tích bổ sung, mỗi phân tích khai báo trước khi chạy:

| Mục | Câu hỏi | Kết quả |
|---|---|---|
| §5.4o | E_d có lệch so với classifier? | Không: tương quan margin ngang giữa các classifier |
| §5.4p | Pool có dư thừa? Chọn có phủ tốt hơn? | Pool dư thừa ~94 %; độ phủ tăng rất ít |
| §5.4q | GAN có điều kiện rò lớp? | Chỉ rõ ở PCam |
| §5.4r | RSNA: đường tắt tư thế AP / PA? | Không; GAN khuếch đại liên hệ tư thế – lớp nhưng không giải thích mức giảm AP |

## 8. Quy tắc làm việc

- Mọi phân tích hậu kiểm hoặc thay đổi phương pháp phải **khai báo trong METHOD_RC.md trước khi chạy**, ghi rõ ngày
  và đã / chưa xem kết quả test.
- Không xoá artefact (pool, `rc_cache.npz`, `rc_selections/`, `predictions/`); tách lần chạy bằng `--tag` hoặc
  `run_tag` mới.
- Kiến trúc code và quy tắc import: [ARCHITECTURE.md](ARCHITECTURE.md).
