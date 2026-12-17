# DASS-RC: chọn ảnh sinh theo margin mục tiêu và độ phủ ảnh thật

Thiết kế theo thuyết minh đề tài ngày 13/11/2026. Code: [selection/rc.py](../src/dass/selection/rc.py),
[pipeline/stages/rc.py](../src/dass/pipeline/stages/rc.py). Config: [configs/_base_/rc.yaml](../configs/_base_/rc.yaml),
[configs/server/isic2016_rc.yaml](../configs/server/isic2016_rc.yaml).

## 0. Mục tiêu chọn ảnh

Mục tiêu KHÔNG phải chọn các ảnh sinh khác nhau nhất, mà chọn ảnh **khác biệt có ích**: ảnh mang thêm thông tin, đại
diện cho dữ liệu thật, đồng thời đúng nhãn và phù hợp về mặt bệnh học. Ba tiêu chí và thành phần đang đảm nhận:

| Tiêu chí | Thành phần hiện tại | Mức đáp ứng (audit §5.2) |
|---|---|---|
| Đúng nhãn, phù hợp bệnh học | NC (loại bản sao) + gate E_d (m_c ≥ 0) | Một phần: "đúng" theo E_d, mà E_d có đường tắt (viền tròn đen của ống soi da, ISIC); chưa có xác minh độc lập hay của bác sĩ |
| Đại diện cho dữ liệu thật | RDC, mốc là ảnh thật train | Một phần: phủ tốt hơn max-margin nhưng chỉ ngang chọn ngẫu nhiên (đo trên Inception-v3) |
| Có thêm thông tin | TMU (gián tiếp); A7 (§5.3) | Gián tiếp, chưa đo trực tiếp: TMU loại ảnh quá dễ, nhưng tâm μ là margin "điển hình" của ảnh thật chứ không phải chỗ classifier còn yếu; RDC coi mọi ảnh thật như nhau. A6 bỏ gần hết vùng margin thấp. A7 thêm tín hiệu độ khó |

## 1. Phương pháp so sánh (8 cấu hình)

| Mã | Cấu hình | Bảng |
|---|---|---|
| `B0_imbalanced` | Chỉ ảnh thật, giữ mất cân bằng, xáo trộn thường, không class weight | chính |
| `B2_ros` | Lặp ảnh thật lớp thiểu số đến 1 : 1 | chính |
| `A0_random` | Ngẫu nhiên trong ℰ_c (qua NC + gate) | chính, ablation |
| `A1_tmu` | Top-K theo TMU | ablation (RQ1) |
| `A2_rdc` | Greedy chỉ RDC (α = 0) | ablation |
| `A3_tmu_poolcov` | TMU + coverage với mốc là chính ℰ_c (ảnh sinh) | ablation (RQ2) |
| `A4_maxmargin_rdc` | Rank margin + RDC | ablation (RQ3) |
| `A6_dass_rc` | TMU + RDC (DASS-RC) | chính, ablation |

## 2. Quy trình cho mỗi lớp c

K_c = N_c (số ảnh thật train), pool ⌈3·K_c⌉ ảnh sinh cho MỌI lớp, latent seed `gen_seed + 7919·chỉ số lớp`.

1. **NC** (Inception-v3 của StyleGAN2-ADA, độc lập với bộ chọn): d_i = khoảng cách từ ảnh thật train i tới ảnh train
   gần nhất (bỏ chính nó), τ = Q_0.01({d_i}). Ảnh sinh trùng pixel với train -> loại. Ảnh sinh có khoảng cách tới
   train (cả hai lớp) < τ -> nghi vấn, xuất cặp ảnh vào `results_<run>/rc_nc_review/`, chỉ loại khi người dùng ghi
   vào `rc_nc_confirmed.json`. Trùng trong pool (< τ hoặc trùng pixel): giữ ID nhỏ hơn. τ = 1 % là lựa chọn vận
   hành, không phải tỷ lệ loại nhầm.
   Trùng trong pool dùng CÙNG τ và bị loại tự động (không qua xác minh): bản lặp của chính kho sinh chỉ thêm ảnh
   dư thừa; ISIC: các cặp bị loại gần như giống hệt nhau khi xem bằng mắt (368 / 1.854 benign, 18 / 444 malignant).
   Xem lại nếu bước này làm thiếu ứng viên. Chưa làm: perceptual hash, đối sánh có lật / resize / nén (§6.2).
2. **Gate**: margin E_d m_c ≥ 0 (sigmoid: m_1 = z, m_0 = −z; z = logit từ đặc trưng E_d chưa chuẩn hoá).
3. **TMU**: m̄ = (m − a_c) / max(b_c, ε), a_c, b_c theo ảnh thật train lớp c; T = exp(−(m̄ − μ)² / 2σ²), μ = phân vị
   của m̄ trên ảnh thật có m > 0.
4. **RDC**: embedding E_d chuẩn hoá L2; κ = exp(−d² / 2h²), h = η · median khoảng cách (≤ 10.000 cặp ảnh thật cùng
   lớp, seed cố định);
   **C(U) = (1/N_c) Σ_x [max_{q∈U} κ(x, q) + λ · log(1 + Σ_{q∈U} κ(x, q))]**, λ = 0,01 cố định (người dùng chọn
   13/11/2026). Facility location (phủ đều) quyết định phần đầu; khi nó bão hoà (K = N_c: sau ~60 % ngân sách ISIC
   lợi ích = 0, tập chọn không đổi theo η) thì phần log định hướng phần còn lại. Tổng hai hàm submodular đơn điệu nên
   vẫn có bảo đảm (1 − 1/e). So sánh trên ISIC (RDC-only, η = 1, coverage k = 5 của ảnh thật lớp benign): facility
   0,731 | độ phủ log 0,639 | kết hợp λ = 0,01: 0,731 | ngẫu nhiên 0,587. Độ phủ xác suất Σ [1 − Π(1 − κ)] bị bỏ vì
   lợi ích ≈ 0 sau 13–29 ảnh. Hệ quả cần nêu: η gần như không đổi phần facility (ảnh gần nhất không phụ thuộc h).
5. **Greedy**: F(U) = (α/K)·Σ u(q) + (1 − α)·C(U), lazy greedy chính xác (bằng greedy đầy đủ, có test), hoà -> chỉ số
   nhỏ hơn; log phần tăng utility / coverage mỗi lượt.
6. **Thiếu ứng viên** (|ℰ_c| < K_c): sinh thêm tới `max_pool_mult` = 5K_c; vẫn thiếu thì không nới gate / NC, mọi
   cách chọn dùng chung ngân sách khả thi, ghi số thiếu trong `meta` của file lựa chọn.

## 3. Dò siêu tham số (`rc-search`, chỉ VAL)

Tuần tự, khoá từng giai đoạn, ConvNeXt-Tiny + seed 2026, tiêu chí AP trên val (hoà -> giá trị đứng trước trong lưới):
η ∈ {0,5; 1; 2} bằng RDC-only -> μ ∈ {P25, P50, P75} bằng TMU-only -> (σ ∈ {0,5; 1; 2}) × (α ∈ {0,25; 0,5; 0,75})
bằng DASS-RC (σ không đổi thứ tự của TMU-only nên chỉ dò được khi ghép với RDC). Không dự đoán test; kết quả ở `results_<run>/rc_search_predictions/`, tham số khoá ở
`checkpoints_<run>/data/rc_params.json`. Đây là tìm kiếm tiết kiệm, không bảo đảm tổ hợp tối ưu; cấu hình được chọn
trên đúng backbone + seed của kết quả đầu tiên nên kết quả đó có thể hơi lạc quan.

## 4. Huấn luyện và đánh giá

- `classifier.fixed_steps: true`: mọi cấu hình cùng số update, epoch = ⌈ảnh thật train / batch⌉ bước, dữ liệu lặp.
- Sampler lớp × nguồn (6 cấu hình có GAN): batch 16 = 4 thật âm + 4 GAN âm + 4 thật dương + 4 GAN dương; mỗi nhóm
  xáo lại sau mỗi lượt, lặp khi cạn. BCE, không class weight, không augmentation.
- Chọn epoch theo `val_pr_auc`. Chỉ số chính: AP (sklearn `average_precision_score`). Ngưỡng: tối đa MCC trên val của
  từng lần chạy (hoà -> sensitivity cao hơn -> ngưỡng lớn hơn), khoá trước test.
- Ngưỡng cố định 0,5 (khai báo 16/12/2026, SAU khi đã xem kết quả test ở cả hai ngưỡng; người dùng quyết định): bảng
  kết quả báo cáo Sens, Spec, Precision, F1, BAcc, MCC ở CẢ ngưỡng max-MCC trên val (như trên) và ngưỡng 0,5, ghi rõ
  nhãn từng ngưỡng. AP / AUC không phụ thuộc ngưỡng nên không đổi; kiểm định (bootstrap ΔAP + Holm) không đổi. Ngưỡng
  0,5 nhạy với hiệu chỉnh xác suất (ví dụ RSNA B0 / BF sens khoảng 0,25), nên không dùng để xếp hạng phương pháp.
- Paired bootstrap ΔAP (2.000 lần, phân tầng theo lớp, lấy mẫu theo ẢNH — chưa theo bệnh nhân / WSI), Holm riêng cho
  RQ1–RQ3.

## 5. Kết quả giai đoạn 1 và audit (ConvNeXt-T, seed 2026)

### 5.1 Test AP

| | B0 | B2 | A0 | A1 | A2 | A3 | A4 | A6 |
|---|---|---|---|---|---|---|---|---|
| ISIC (148 ảnh dương train) | 0,542 | 0,543 | 0,516 | 0,520 | 0,469 | 0,551 | 0,486 | **0,553** |
| RSNA (1.059) | 0,414 | 0,403 | 0,411 | 0,415 | **0,425** | 0,423 | 0,418 | 0,416 |
| PCam (3.002) | **0,882** | 0,881 | 0,868 | 0,873 | 0,879 | 0,875 | **0,882** | 0,880 |

ΔAP của A6 (p sau Holm cho RQ1–RQ3): ISIC vs A4 +0,067 (p = 0,003), vs A1 +0,033 (0,076); PCam vs A0 +0,012 (khám
phá, 0,020); còn lại không có ý nghĩa. Tham số khoá: ISIC η 2, μ P50, σ 2, α 0,25; RSNA η 0,5, μ P50, σ 1, α 0,5;
PCam η 0,5, μ P75, σ 1, α 0,5. Lợi ích của ảnh sinh giảm khi lớp thiểu số có nhiều ảnh thật hơn.

### 5.2 Audit tập chọn (lớp dương, A0 / A4 / A6 trên cùng ℰ_c; làm SAU khi xem kết quả test)

- **Phân bố margin** (ba vùng chia đều theo phân vị margin của ℰ_c): A4 gần như không lấy vùng thấp (ISIC 2 %,
  RSNA 0,5 %); A6 dồn vào vùng giữa (RSNA 75 %, vùng thấp 4 %), trong khi 54 % (ISIC) và 41 % (RSNA) ảnh dương thật
  nằm ở vùng thấp. Gate còn loại mọi ảnh sinh có m < 0, trong khi khoảng 20–30 % ảnh dương thật có m < 0.
- **Đường tắt viền tròn đen (ISIC)**: ảnh thật malignant 8 %, benign 3 %; ứng viên GAN vùng margin cao 27 % (vùng
  thấp, giữa 6 %); A4 chọn 16 %, A6 9 %, A0 11 %. E_d gán margin cao cho viền đen; max-margin khuếch đại tín hiệu này.
- **Độ phủ ảnh thật k = 5, đo độc lập trên Inception-v3** (mốc: 200 lần chọn ngẫu nhiên K ảnh từ ℰ_c, khoảng
  2,5–97,5 %): ISIC ngẫu nhiên 0,860 [0,797; 0,912], A4 0,777, A6 0,872; RSNA ngẫu nhiên 0,801 [0,779; 0,820],
  A4 0,755, A6 0,780. Thứ tự giống trên E_d, nên không có thiên vị lớn do đo trên chính E_d.
- **Chất lượng ảnh sinh lớp dương**: probe thật-vs-GAN trên E_d AUC 0,96–0,99; margin trung vị thật / GAN: ISIC
  0,40 / −0,01, RSNA 1,64 / 1,27, PCam 5,00 / 1,99. GAN ISIC kém nhất nhưng là bộ duy nhất ảnh sinh có lợi.

Script: [scripts/audit_inception_coverage.py](../scripts/audit_inception_coverage.py); số liệu ở
`/data/honghanh/results/rc_audit/`.

### 5.3 A7: DASS-RC + trọng số độ khó (khai báo 09/12/2026, TRƯỚC khi chạy A7)

A7 được đặt ra SAU khi xem kết quả test của A0–A6 và audit §5.2, để nhắm trực tiếp tiêu chí "có thêm thông tin".

- **Khác A6 đúng một chỗ**: trọng số ảnh thật trong RDC, w(x) = (1 − ρ)/N_c + ρ · d̃(x) / Σ d̃ (tính riêng từng lớp),
  d̃ = min(d, P95(d)). Giữ nguyên NC, gate, TMU, η, μ, σ, α, λ đã khoá của A6. ρ = 0 cho đúng tập chọn của A6 (có test).
  Ký hiệu ρ (không dùng β, vì β = 1 − α).
- **Độ khó** d(x) = −log p(đúng lớp) của B0 (ConvNeXt-T, seed 2026, cùng giao thức B0) dự đoán chéo 5-fold phân tầng
  CHỈ trên ảnh thật train; val chỉ để chọn epoch của từng fold, không dự đoán test. Các mô hình fold là mô hình phụ,
  không phải B0 trong bảng kết quả.
- **Dò ρ** ∈ {0,25; 0,5; 0,75} trên VAL (ConvNeXt-T, seed 2026); hoà -> ρ nhỏ hơn. Khoá ở `data/rc_hard.json`.
- **Chỉ A7 dùng độ khó để chọn ảnh**; A0–A6 không đổi, không chạy lại (độ khó chỉ dùng để audit chúng).
- **Giả thuyết**: A7 có AP cao hơn A6; theo Sorscher và cộng sự (2022), hiệu ứng rõ hơn khi dữ liệu thật nhiều
  (RSNA, PCam) so với ISIC.
- **Kiểm định**: ΔAP A7 vs A6, bootstrap ghép cặp; khám phá, KHÔNG thuộc họ Holm RQ1–RQ3.
- **Không chỉnh A7 sau khi xem test** (ρ, cách đo độ khó, ngưỡng cắt P95).
- **Thứ tự chạy** (người dùng chốt): ISIC, ConvNeXt-T, seed 2026 trước; quyết định chạy RSNA / PCam được đưa ra SAU
  khi xem kết quả ISIC và phải nêu điều này khi báo cáo.
- Chi phí thêm so với A6: 5 lần train B0 theo fold + 3 lần dò ρ.

Lệnh: `dass -c configs/server/isic2016_rc.yaml rc-hard --model ConvNeXtTiny --seeds 2026`, rồi `evaluate`.

### 5.4 A00: ngẫu nhiên từ pool thô (khai báo 09/12/2026, SAU kết quả thiết kế 1, TRƯỚC khi chạy A00)

- `A00_random_raw`: mỗi lớp lấy ngẫu nhiên K_c = N_c ảnh từ TOÀN BỘ pool ⌈3·K_c⌉ của thiết kế 1, KHÔNG lọc (không
  NC, không gate) và KHÔNG chọn; cùng ngân sách, sampler lớp × nguồn, giao thức train như A0–A6. Seed (cfg.seed, chỉ
  số lớp). Không đổi tập chọn của A0–A6.
- So sánh: A0 vs A00 (tác dụng của LỌC), A6 vs A00 (lọc + chọn so với pool thô). Mọi so sánh có A00 ở họ Holm riêng
  `post_hoc` -> p_holm đã báo cáo không đổi.
- Chạy cho mọi (backbone, seed, bộ dữ liệu) của lưới thiết kế 1, kể cả chạy bù ConvNeXt-T và Swin-T seed 2026.

### 5.4b ResNet50: dò ft_lr (khai báo 10/12/2026, SAU khi xem kết quả ISIC 2 seed, TRƯỚC khi chạy)

- Lý do (từ log train, không từ test): với ft_lr = 1e-5 dùng chung, ResNet50 đạt val AP cao nhất ở epoch fine-tune
  1–2 trong 17/18 lần chạy ISIC (train loss giảm < 0,15 sau 5 epoch, val AP giảm liên tục) -> overfit ngay khi mở
  backbone; ConvNeXt-T / Swin-T học 3–24 epoch. BatchNorm (backbone luôn `training=False`) và đường tắt ảnh GAN
  (shortcut probe thiết kế 1: không có) đã được loại trừ.
- Quy trình: chỉ ResNet50, mỗi bộ dữ liệu (ISIC, RSNA) dò ft_lr ∈ {1e-5 (gốc), 3e-6, 1e-6} bằng B0, seed 2026, chọn
  theo **val AP** (hoà -> lr lớn hơn). Không nhìn test khi chọn. Nếu lr khác 1e-5 thắng: train lại cả 9 phương pháp ×
  seed 2026, 2027, 2028 với lr đó, thư mục riêng (`--tag rlr3e6` / `rlr1e6`, `--set classifier.ft_lr=…`). Mọi tham
  số khác giữ nguyên.
- ResNet50 với lr gốc KHÔNG chạy tiếp (người dùng chốt 10/12): ISIC giữ seed 2026, 2027 đã có; RSNA chỉ chạy B0
  seed 2026 với 1e-5 để dò. Lưới ResNet50 (2026–2028) dùng lr đã chọn. Kết quả lr gốc ISIC giữ nguyên và báo cáo. Đây là thay đổi sau khi xem kết
  quả, phải nêu trong bài. PCam: chưa áp dụng.

### 5.4c ResNet50: BatchNorm khi fine-tune (khai báo 10/12/2026, SAU kết quả ISIC, TRƯỚC khi chạy)

- Kiểm tra code (Keras 3.15): `base(inputs, training=False)` KHÔNG giữ BatchNorm ở chế độ inference khi `model.fit`;
  mọi kết quả ResNet50 đã chạy đều fine-tune với BatchNorm CẬP NHẬT thống kê theo batch (batch 16; thiết kế 1: nửa
  batch là ảnh sinh). ConvNeXt-T / Swin-T dùng LayerNorm, không bị ảnh hưởng.
- Thử: `classifier.bn_freeze: true` (BatchNorm cố định, thống kê ImageNet), ResNet50, B0, seed 2026, chọn epoch theo
  val AP như cũ; so đường val AP theo epoch với cấu hình gốc. Chỉ để chẩn đoán; kết quả chính không đổi.
- Kết quả thử (ISIC, 9 phương pháp × seed 2026, 2027): BatchNorm cố định cho val AP cao hơn ở 8/9 phương pháp;
  epoch tốt nhất 2–16 (thay vì 1–2). (Test, xem SAU khi chọn theo val: các nhánh ảnh sinh +0,05–0,07 AP, B0 không đổi.)
- **Chốt (người dùng, 10/12/2026, SAU khi xem test ISIC):** cấu hình ResNet50 chính = `bn_freeze: true`, ft_lr 1e-5,
  mọi thứ khác giữ nguyên, thư mục `--tag bnfz`. Chạy: RSNA seed 2026, 2027 -> seed 2028 (ISIC, RSNA) -> PCam.
  ResNet50 BatchNorm cập nhật (ISIC seed 2026, 2027) giữ làm đối chứng; dò ft_lr (5.4b) dừng, báo cáo là không giúp.
  Phải nêu trong bài là thay đổi sau khi xem kết quả.
- Người dùng chốt (10/12/2026): mọi bảng / so sánh ResNet50 CHỈ dùng BatchNorm cố định (`results_<run>_bnfz`); ResNet50
  BatchNorm cập nhật không đưa vào so sánh (artefact giữ nguyên, chỉ nhắc trong phần phương pháp như lý do đổi).

### 5.4d Ngưỡng theo recall mục tiêu (khai báo 10/12/2026, SAU khi xem kết quả test, TRƯỚC khi tính)

- Lý do: ngưỡng MCC (§4) cho recall test thấp (ISIC 0,34–0,54, RSNA 0,60–0,61; val ISIC chỉ 25 ảnh dương). Người
  dùng yêu cầu thêm ngưỡng theo recall mục tiêu, góc nhìn sàng lọc.
- Định nghĩa: với mỗi lần chạy, ngưỡng t = giá trị LỚN NHẤT trên VAL sao cho recall val ≥ r*; r* ∈ {0,80; 0,90}
  (r* = 0,80 là chính, 0,90 phụ). Khoá trên val rồi áp lên test; không dùng test để chọn.
- Báo cáo trên test: recall, specificity, precision, F1, số dương tính giả; trung bình theo seed.
- Là PHÂN TÍCH BỔ SUNG: kết quả chính vẫn là AP; ngưỡng MCC không bị thay; không thêm vào họ Holm. Không train lại.

### 5.4e Gate AUM (khai báo 10/12/2026, SAU khi xem kết quả test A0–A6, TRƯỚC khi chạy)

- Lý do: gate m ≥ 0 (§2) loại cả ảnh sinh "khó nhưng đúng lớp" (ISIC: 36 % ảnh ác tính THẬT có m < 0; ảnh sinh bị
  chặn có 13 % láng giềng là ca ác tính khó). Cần gate phân biệt "khó" với "sai nhãn".
- Theo đúng Pleiss et al. (NeurIPS 2020, arXiv 2001.10528, §3; tự cài đặt, đã đối chiếu bài và mã `asappresearch/aum`):
  - Biên M = z_y − max_{i≠y} z_i (logit trước softmax, Eq. 1); AUM = trung bình M theo epoch (Eq. 2).
  - Mẫu ngưỡng: N/(c+1) mẫu ngẫu nhiên trên TOÀN BỘ dữ liệu, gán vào LỚP GIẢ c+1 (head softmax c+1 = 3 đầu ra), không
    đổi nhãn sang lớp có sẵn.
  - Hai lần train với hai bộ mẫu ngưỡng không giao nhau; mỗi mẫu được chấm ở lần nó không là mẫu ngưỡng.
  - Một ngưỡng CHUNG α = phân vị 99 % AUM của mẫu ngưỡng (theo từng lần); AUM < α -> coi là sai nhãn, bị loại.
  - Có augmentation (profile hình học của bộ dữ liệu), lấy mẫu đều, một epoch = một lượt toàn bộ dữ liệu.
- Điều chỉnh (khác bài gốc, nêu trong bài):
  - Dữ liệu = ảnh thật train + pool đã qua NC (cả hai lớp, KHÔNG gate m). Bài toán nhị phân (c = 2); bài gốc không
    bàn trường hợp nhị phân.
  - Bài gốc train tới lần giảm learning rate đầu tiên; pipeline không có lịch giảm learning rate -> số epoch CỐ ĐỊNH
    head_epochs + ft_epochs, không dừng sớm, không dùng val.
  - Logit lấy bằng dự đoán cả tập sau mỗi epoch (đúng Eq. 2), mã gốc cộng dồn trên minibatch khi train.
  - Train tiếp sau khi bị ngắt (giới hạn GPU): nạp lại trọng số + lịch sử logit, optimizer khởi tạo lại.
  - Model ConvNeXt-T (`rc.search_model`), seed `rc.search_seed` (+1 cho lần 2).
  - Bài gốc train TỪ ĐẦU và dừng ở lần giảm learning rate đầu để mạng chưa kịp học thuộc; ở đây fine-tune từ ImageNet
    trên tập nhỏ nên mạng học thuộc nhanh hơn (cả mẫu ngưỡng). Theo dõi: AUM mẫu ngưỡng có tăng dần theo epoch không.
- Giới hạn bài gốc nêu (§4.5): với nhiễu nhãn CÓ HỆ THỐNG (luôn sai sang một lớp cố định), ngưỡng 99 % có thể quá thấp
  -> bỏ sót ảnh sai nhãn. Nhị phân luôn là trường hợp này (chỉ có một lớp "kia"), nên gate AUM có thể lỏng; phải báo
  cáo số ảnh bị loại và so với gate m ≥ 0.
- Dùng trong chọn ảnh: ảnh sinh lớp c đủ điều kiện nếu NC giữ và AUM ≥ α (thay cho m ≥ 0). Các bước sau (TMU dùng m
  của E_d, RDC, greedy, η μ σ α đã khoá) giữ nguyên.
- Kiểm tra chỉ trên train (không val / test): tỉ lệ ảnh thật bị đánh dấu; tỉ lệ ảnh thật lớp dương khó (m < 0) được
  giữ; số ảnh sinh qua AUM so với qua m ≥ 0 và phần chung.
- Biến thể mới (mã mới, không đổi mã cũ): A0-AUM, A6-AUM. Phân tích khám phá SAU kết quả; không vào họ Holm chính;
  kết quả A0–A6 đã có không đổi. Chỉ chạy GPU sau khi chuỗi PCam xong.

#### 5.4e-2 AUM-bin (khai báo 10/12/2026, SAU khi AUM chuẩn thất bại trên TRAIN ISIC, TRƯỚC khi chạy AUM-bin)

- Kết quả AUM chuẩn, ISIC, lần train 1 (35 epoch, α = 1,42; chỉ train, chưa xem val / test của biến thể nào): bị đánh
  dấu sai nhãn 82 % mẫu không ngưỡng — lành thật 75 %, lành sinh 85 %, **ác thật 87 %**, ác sinh 81 %. AUM mẫu ngưỡng
  tăng dần (P99: 0,67 ở epoch 10 -> 1,42 ở epoch 35), tức mạng học thuộc dần lớp giả; lớp ác (14 % dữ liệu, lớp giả
  33 %) chưa được học (AUM trung vị ảnh ác thật −0,22). Kết luận: AUM chuẩn KHÔNG dùng được; báo cáo như kết quả âm.
- Điều chỉnh (mỗi điểm lệch bài gốc, nêu trong bài):
  - D1 Mẫu ngưỡng = ảnh THẬT đổi nhãn sang lớp kia, ⌊N_c^thật / 3⌋ mỗi lớp (`rc.aum_bin_frac`). Căn cứ: bài gốc §4.5
    gợi ý dựng mẫu ngưỡng riêng cho nhiễu có hệ thống; nhị phân luôn là nhiễu có hệ thống. Rủi ro bài gốc nêu (đổi
    nhãn có thể "sửa" nhãn sai) nhỏ vì nhãn thật có xác nhận lâm sàng.
  - D2 τ theo lớp: τ_c = phân vị 99 % AUM của mẫu ngưỡng mang nhãn (đã đổi) c; ảnh sinh lớp c giữ nếu AUM > τ_c.
  - D3 Head sigmoid một đầu ra (như classifier), AUM = trung bình theo epoch của biên ±z; sampler lớp × nguồn (như §4,
    ảnh đổi nhãn vào nhóm ảnh thật của nhãn mới) + augmentation; số bước mỗi epoch = ⌈N_thật / batch⌉.
  - D4 Số epoch cố định 5 head + 5 fine-tune (`rc.aum_bin_*_epochs`). Chọn từ lịch sử train của AUM chuẩn (học thuộc
    tăng sau epoch 10); không dùng val / test.
  - D5 Một lần train (ảnh sinh không bao giờ là mẫu ngưỡng). Model ConvNeXt-T, seed `rc.search_seed`.
- Tiêu chí dùng được (đặt TRƯỚC khi chạy, chỉ trên train): (i) chia mẫu ngưỡng mỗi lớp làm hai nửa, τ từ nửa này áp lên
  nửa kia, tỉ lệ bị loại trung bình hai chiều ≥ 80 %; (ii) ảnh thật đúng nhãn (không đổi nhãn) bị loại ≤ 20 % ở MỖI
  lớp. Không đạt -> dừng, báo kết quả âm cho cả AUM chuẩn và AUM-bin, không train classifier.
- Đạt -> biến thể A0_random_aumb, A6_dass_rc_aumb (ConvNeXt-T, seed 2026 trước); khám phá, ngoài họ Holm.
- Lệnh: `dass rc-aum --bin`, `dass rc-aum-train --bin --model … --seeds …`.

- **Kết quả AUM-bin, ISIC (10/12/2026): KHÔNG ĐẠT.** τ₀ = 1,36, τ₁ = 1,68; mẫu ngưỡng giữ ngoài bị loại 97,6 % nhưng
  ảnh thật đúng nhãn bị loại 93,2 % (lành) và 99,0 % (ác); chỉ 122 / 1.486 ảnh lành sinh và 43 / 426 ảnh ác sinh qua gate.
  AUM chuẩn (đủ 2 lần train): α = 1,42 / 1,18; giữ 32 % ảnh lành thật, 18 % ảnh ác thật. Theo khai báo: dừng hướng AUM,
  không train A0 / A6 với gate AUM; báo cáo như kết quả âm.

#### 5.4e-3 Kiểm tra cài đặt AUM trên CIFAR-10 (khai báo 10/12/2026, TRƯỚC khi chạy)

- Mục đích: loại khả năng thất bại ở 5.4e / 5.4e-2 là do lỗi cài đặt. `scripts/aum_sanity_cifar10.py` tái lập Pleiss et
  al. §4.1: CIFAR-10 45.000 ảnh, nhiễu đều 20 %, ResNet-32 từ đầu, SGD lr 0,1 không giảm, batch 64, lật + cắt, 150
  epoch, N/(c+1) mẫu ngưỡng lớp giả, α = phân vị 99 %; AUM tính bằng CHÍNH `dass.selection.aum`. Một lần train.
- Tiêu chí đặt trước: precision ≥ 0,8 và recall ≥ 0,9 khi phát hiện mẫu sai nhãn (bài gốc Hình 4: ≈ 0,9 / ≈ 1,0).
  Đạt -> cài đặt đúng, thất bại trên ISIC do bối cảnh (dữ liệu nhỏ, fine-tune pretrained, nhị phân, bài toán khó).
- **Kết quả (10/12/2026): ĐẠT.** 150 epoch: precision 0,896, recall 0,950 (α = −0,97; 19,2 % bị đánh dấu, thực tế 18,1 %
  sai nhãn); đạt tiêu chí từ epoch 40. Trên ISIC, α > 0 (1,2–1,7) thay vì âm như ở đây: mẫu ngưỡng bị học thuộc.
  Kết quả: `/data/honghanh/results/aum_sanity_cifar10/`.

#### 5.4e-4 AUM trên đặc trưng đóng băng (khai báo 10/12/2026, SAU 5.4e-2 / 5.4e-3, TRƯỚC khi chạy; lần thử CUỐI)

- Lý do: 5.4e-3 cho thấy cài đặt đúng; thất bại trên ISIC do học thuộc (ConvNeXt-T fine-tune ≈ 10.000 tham số / ảnh,
  α > 0). AUC xếp hạng ảnh đổi nhãn của AUM-bin chỉ 0,71–0,73 (10 epoch). Giảm sức chứa để đưa về chế độ giống bài gốc.
- Đặc trưng: ConvNeXt-T ImageNet ĐÓNG BĂNG (không fine-tune, KHÔNG dùng E_d vì E_d đã học nhãn thật của ảnh train),
  pooling trung bình 768 chiều, một lần, không augmentation (lệch bài gốc: không có biến thiên augmentation), chuẩn
  hoá z theo toàn bộ tập. Cùng tập ảnh với 5.4e (ảnh thật train + pool qua NC).
- Bộ chấm: hồi quy logistic tuyến tính (≈ 0,3 tham số / ảnh), SGD lr 0,1, momentum 0,9, weight decay 1e-4, batch 64,
  30 epoch cố định, mỗi epoch ⌈N / 64⌉ bước. Hai cấu hình, cùng đặc trưng:
  - CHÍNH = cách dựng AUM-bin (5.4e-2: đổi nhãn 1/3 ảnh thật mỗi lớp, cùng seed; τ theo lớp, phân vị 99 %; sampler
    lớp × nguồn), tiêu chí như 5.4e-2: mẫu ngưỡng giữ ngoài bị loại ≥ 80 % VÀ ảnh thật đúng nhãn bị loại ≤ 20 % mỗi lớp.
  - Phụ = AUM chuẩn (lớp giả, N/3 mẫu, lấy mẫu đều, softmax 3 lớp, α chung 99 %), báo cáo, không dùng để quyết định.
  - Báo thêm AUC xếp hạng ảnh đổi nhãn vs đúng nhãn.
- Đạt -> nối vào chọn ảnh (A0 / A6 với gate này), khai báo riêng trước khi train. Không đạt -> ĐÓNG hướng AUM, không thử
  thêm; AUM trên PCam (dữ liệu lớn) chỉ là phân tích bổ sung sau chuỗi PCam.
- Script: `scripts/aum_frozen_features.py`.
- **Kết quả (10/12/2026): KHÔNG ĐẠT -> ĐÓNG hướng AUM.** τ₀ = 16,3, τ₁ = 16,3; mẫu ngưỡng giữ ngoài bị loại 95,7 % nhưng
  ảnh thật đúng nhãn bị loại 95,6 % (lành) / 92,9 % (ác); AUC xếp hạng đổi nhãn vs đúng nhãn 0,69 (lành) / 0,61 (ác),
  thấp hơn AUM-bin fine-tune. AUM chuẩn trên cùng đặc trưng: α = 20,4, đánh dấu 94,9 %. Head tuyến tính trên 768 chiều
  với 2.678 ảnh vẫn khớp được nhãn của từng ảnh (logit rất lớn), nên mẫu ngưỡng vẫn bị học thuộc.

### 5.4f Gate hiệu chỉnh theo ảnh thật (khai báo 10/12/2026, SAU kết quả A0–A6 và §5.4e, TRƯỚC khi chạy; lần thử CUỐI)

- Lý do: gate m ≥ 0 (§2) tự mâu thuẫn: 36 % ảnh ác THẬT (ISIC) có m < 0, tức chính ca thật khó không qua được gate.
  Hướng AUM (§5.4e) đã đóng.
- Định nghĩa: với lớp c, τ_c = phân vị ε của m (E_d) trên ảnh THẬT train lớp c (cùng m trong rc_cache.npz, cũng là
  phân phối dùng cho TMU); ảnh sinh lớp c đủ điều kiện nếu NC giữ và m ≥ τ_c. **ε = 0,10 cố định, không dò.**
  Diễn giải: ảnh sinh được giữ nếu ít nhất cũng "đúng lớp" như 10 % ca thật khó nhất của lớp đó. Tài liệu: real-
  calibrated margin (arXiv 2605.09699), conformal filtering (arXiv 2509.21479).
- Giới hạn: m của ảnh thật train là trong mẫu (E_d đã học chính các ảnh này), nên τ_c có thể cao hơn ngưỡng tính trên
  dữ liệu chưa thấy; nêu trong bài.
- Phần chọn giữ nguyên (TMU, RDC, greedy, η μ σ α đã khoá). Biến thể mới: A0_random_cal, A6_dass_rc_cal; ConvNeXt-T
  seed 2026 trước, rồi đủ 3 seed × 3 backbone nếu người dùng quyết định. Khám phá, ngoài họ Holm; kết quả A0–A6 không đổi.
- Báo cáo: số ảnh đủ điều kiện so với gate m ≥ 0 và ảnh thêm vào; AP / AUROC so với A0 / A6 cùng seed.
- Lệnh: `dass rc-cal-train --model … --seeds …` (`rc.cal_eps`).
- **Kết quả ISIC, ConvNeXt-T seed 2026 (10/12/2026):** τ lành −0,35, τ ác −1,19; đủ điều kiện (sau NC) lành 1.383 (+86),
  ác 364 (+147). Test AP: A0_random_cal 0,445 (A0 0,516), A6_dass_rc_cal 0,486 (A6 0,553); AUROC 0,732 / 0,762 (A0 0,770,
  A6 0,781). Val AP không giảm (0,515 / 0,531 so với 0,511 / 0,549). Nới gate làm giảm AP test ở cả hai cách chọn.

### 5.4g Cỡ pool (khai báo 10/12/2026, SAU kết quả A0–A6 và §5.4f, TRƯỚC khi chạy)

- Lý do: với k = 3, lớp ác ISIC chỉ có 217 ứng viên qua gate cho K_c = 148 (chọn 68 %), nên các cách chọn khó khác nhau.
  §5.4f cho thấy nới gate làm hại -> giữ gate m ≥ 0, tăng số ứng viên bằng pool lớn hơn.
- Thiết kế: k ∈ {10, 20} (pool lớp c = ⌈k · K_c⌉), mọi thứ khác GIỮ NGUYÊN: GAN, seed sinh (pool k lớn chứa pool nhỏ làm
  phần đầu), NC (τ_NC chung), E_d (`v14_srv`), gate m ≥ 0, η μ σ α đã khoá ở k = 3 (không dò lại; nêu là giới hạn).
  Lần chạy riêng `--tag k10` / `--tag k20`.
- Phương pháp: A0_random, A6_dass_rc (cộng A3_tmu_poolcov nếu A6 khác A0). ConvNeXt-T seed 2026 trước, k = 10 trước;
  mở rộng (k = 20, 3 seed, 3 backbone, RSNA / PCam) theo quyết định của người dùng sau khi xem.
- Câu hỏi: khoảng cách A6 − A0 có tăng theo k không. Báo cáo cả số ứng viên qua gate và tỉ lệ chọn K_c / ứng viên.
- Ảnh nghi gần trùng với train trong pool mới: người dùng xác minh như §2 trước khi chọn.
- **Kết quả k = 10, ISIC, ConvNeXt-T seed 2026 (10/12/2026):** 28 ảnh nghi trùng với train, người dùng xác minh không
  phải bản sao; trùng trong pool lớp lành 2.105 / 6.180 (34 %, GAN lặp mẫu). Qua gate: lành 3.460, ác 694 (chọn 18 % /
  21 %). Test AP: A0 0,544 (k = 3: 0,516), A6 0,527 (k = 3: 0,553); A6 − A0 = −0,017 (k = 3: +0,037). Một seed, chênh
  lệch trong mức dao động giữa seed.

### 5.4h Dùng lại kết quả chọn ảnh khi job khởi động lại (10/12/2026, thay đổi kỹ thuật, không đổi phương pháp)

`rc-select` / `rc-train` ghi vào `meta.fingerprint` của `rc_selections/<tên>.json` sha1 của mọi đầu vào quyết định kết
quả chọn ảnh: tham số đã khoá, danh sách cách chọn, ngân sách K_c, seed, `rc_nc_confirmed.json`, `rc_cache.npz`
(kích thước + mtime) và nội dung `selection/rc.py`. Lần sau, nếu dấu vân tay trùng thì đọc lại file thay vì chọn lại
(chọn ảnh là tất định nên kết quả giống hệt); khác ở bất kỳ đầu vào nào thì chọn lại. Không áp dụng cho A7 (độ khó)
và gate hiệu chỉnh (§5.4f). Lý do: mỗi job bị ngắt bởi giới hạn 2 giờ GPU mất ~20 phút CPU để chọn lại (PCam).
Train classifier đã train tiếp được theo epoch (`resume_dir`) từ trước, không đổi.

### 5.4i Meta-analysis gộp 9 cặp bộ dữ liệu × model (khai báo 12/12/2026, SAU khi có đủ kết quả test 3 bộ dữ liệu, TRƯỚC khi chạy)

Phân tích bổ sung, hậu kiểm (đã xem kết quả từng ô). Với mỗi ô (ISIC / RSNA / PCam × ConvNeXt-T / Swin-T / ResNet50
bnfz): Δ = metric(arm a) − metric(arm b) trên **dự đoán trung bình 3 seed** của tập test; SE = độ lệch chuẩn của Δ qua
2.000 mẫu paired bootstrap (seed 0). Gộp 9 ô bằng **random-effects DerSimonian–Laird** (báo Δ gộp, CI 95 %, p, τ², I²),
kèm fixed-effect và số ô Δ > 0. Metric chính AUPRC, phụ AUROC. So sánh (khai báo trước, Holm trên 7 so sánh trong mỗi
metric): **A6 vs A00, A0 vs A00, A6 vs A0, A6 vs B0, A6 vs B2, A1 vs B2, A3 vs B2**. Gộp thêm theo từng bộ dữ liệu (3 ô)
để mô tả, không kiểm định. Giới hạn phải nêu: 3 ô cùng bộ dữ liệu dùng chung tập test nên không độc lập (SE gộp có thể
bị đánh giá thấp); A1, A3 được đưa vào sau khi đã thấy chúng xếp hạng tốt.

**Kết quả** (12/12/2026; `results/rc_audit/meta_pooled.csv`, `meta_by_dataset.csv`, `meta_cells.csv`). ΔAUPRC gộp
random-effects [CI 95 %], số ô Δ > 0 / 9, p_holm: A6 vs A00 +0,0086 [0,0044; 0,0128], 8/9, **p_holm 0,0004** (AUROC
+0,0035, p_holm 0,010; I² = 0); A0 vs A00 +0,0050 [−0,0015; 0,0116], 7/9, 0,80; A6 vs A0 +0,0028, 5/9, 1,0; A6 vs B0
−0,0023, 3/9, 1,0; A6 vs B2 +0,0038, 7/9, 1,0; A1 vs B2 +0,0045, 7/9, 1,0; A3 vs B2 +0,0068, 6/9, 1,0. Chỉ A6 vs A00 có
ý nghĩa; I² 40–73 % ở các so sánh còn lại (khác biệt giữa ô thật sự lớn).

### 5.4j A0 / A6 với số bước ×2 (khai báo 13/12/2026, SAU kết quả 3 bộ dữ liệu và §5.4i, TRƯỚC khi chạy)

Vấn đề: với `fixed_steps` (⌈N_thật / 16⌉ bước mỗi epoch) và sampler lớp × nguồn (nửa batch là ảnh sinh), arm A chỉ
thấy ~50 % số lượt ảnh thật của B0 / B2 (PCam: mỗi ảnh negative thật 0,29 lần / epoch so với 1,0 ở B0). Thêm
**A0_random_x2** và **A6_dass_rc_x2**: CÙNG lựa chọn ảnh với A0 / A6 (`rc_selections/final.json`), CÙNG mọi thiết lập,
chỉ khác số bước mỗi epoch ×2 (cả giai đoạn head lẫn fine-tune; tối đa 30 epoch, patience 8 tính theo epoch ×2) -> số
lượt thấy ảnh thật mỗi epoch bằng B0, đổi lại gấp đôi số update. `.npz` ghi `steps_mult`.
Bước 1 (thử): **PCam, seed 2026, cả 3 model** (ResNet50 bnfz). So sánh mô tả (1 seed, không kiểm định): A6_x2 vs A6,
A0_x2 vs A0, A6_x2 vs B0 / B2. Nếu A6_x2 ≥ B0 / B2 rõ rệt thì đề xuất chạy đủ 3 seed × 3 bộ dữ liệu (quyết định sau,
báo cáo mọi cấu hình đã chạy).

**Kết quả bước 1** (13/12/2026, test AUPRC, 1 seed, mô tả):

| Model | B0 | B2 | A0 | A0_x2 | A6 | A6_x2 |
|---|---|---|---|---|---|---|
| ResNet50 bnfz | 0,880 | 0,859 | 0,855 | 0,880 | 0,881 | 0,888 |
| ConvNeXt-T | 0,882 | 0,881 | 0,868 | 0,872 | 0,880 | 0,875 |
| Swin-T | 0,895 | 0,904 | 0,890 | 0,877 | 0,897 | 0,883 |

×2 chỉ có lợi với ResNet50; ConvNeXt-T, Swin-T không lợi hoặc kém đi (epoch tốt nhất dời về 1–3). -> Đề xuất (chờ người dùng quyết định) KHÔNG mở rộng ×2
ra 3 seed × 3 bộ dữ liệu; báo cáo là phân tích bổ sung.

### 5.4k Ít dữ liệu thật: PCam 10 % / 25 % (BẢN NHÁP 13/12/2026, SAU kết quả 3 bộ dữ liệu, §5.4i, §5.4j; CHƯA chạy)

Câu hỏi: ảnh sinh đã lọc + chọn có lợi hơn baseline chỉ dùng ảnh thật khi ảnh thật ít không (ở 100 %, A6 ≈ B0 / B2
với ConvNeXt-T / Swin-T)? Khác với lý do "không làm" ở §6: ở đây **train lại GAN và E_d chỉ trên tập con** -> không
rò rỉ ảnh thật mà classifier không thấy.

- **Tập con**: lấy từ train PCam (18.012 âm / 3.002 dương), phân tầng theo lớp, seed cố định 2026, **lồng nhau**
  (10 % ⊂ 25 %): 10 % = 1.801 / 300, 25 % = 4.503 / 751. Giữ tỉ lệ 6 : 1. Val / test GIỮ NGUYÊN 100 % (cùng file
  `pcam_imb6_split.csv`, chỉ bỏ bớt dòng `train`). File chia mới `pcam_imb6_f{10,25}_split.csv`, ghi sha1.
- **Tag riêng, không ghi đè**: `gan_tag: pcam6_f10` / `pcam6_f25`, `run_tag: pcam6_f10_v1` / `pcam6_f25_v1`
  (`data.name` riêng -> ổ tạm riêng; `gan_state.json` ghi `split_sha1` của tập con).
- **E_d**: DenseNet121, cùng siêu tham số (§ selection.yaml), train trên tập con (`e_d_from_run: ""`). Cùng E_d để
  chọn snapshot GAN và cho M_d, như lần chạy 100 %.
- **GAN**: StyleGAN2-ADA, CÙNG cấu hình và luật chọn snapshot / dừng sớm như `pcam6` (kid_ed, mọi lớp, max, EMA 0,5,
  min 400 kimg, patience 5, giảm ≥ 2 %, trần 3.000 kimg). Ảnh thật tham chiếu = train của tập con. Không chỉnh luật
  sau khi thấy kết quả GAN.
- **Chọn ảnh**: pipeline RC giữ nguyên, tham số đã khoá (k = 3, NC τ, gate m ≥ 0, η, μ, σ, α, λ không dò lại); K_c = N_c
  của tập con.
- **Classifier**: giao thức như §5 (fixed_steps theo N_thật của tập con, class_source sampler, val_pr_auc, patience 8).
  Arm: B0, B2, A00, A0, A6 (có thể thêm A1, A3).
- **Bước 1 (thử khả thi)**: 10 %, ResNet50 bnfz, seed 2026. Báo cáo KID-E_d của GAN + ảnh mẫu + số lượng lọc / chọn
  trước khi train classifier. Nếu GAN hỏng (ảnh vô nghĩa / gần như sao chép train), dừng và báo cáo, không đổi luật.
- **Bước 2 (nếu bước 1 khả thi)**: 10 % và 25 %, 3 model × 3 seed. So sánh chính (khai báo trước, Holm trong mỗi mức dữ
  liệu × model): A6 vs B0, A6 vs B2, A6 vs A00. Kèm đường hiệu quả theo lượng dữ liệu 10 % -> 25 % -> 100 % (100 % lấy
  kết quả đã có). Báo cáo mọi cấu hình đã chạy, kể cả nếu ảnh sinh không có lợi.
- **Giới hạn phải nêu**: thí nghiệm đặt ra SAU khi thấy kết quả 100 %; chỉ một bộ dữ liệu; GAN ít ảnh dễ nhớ ảnh train
  (NC xử lý trùng gần, phải báo cáo số ảnh nghi vấn).

### 5.4l Baseline mất cân bằng bằng hàm mất mát (BẢN NHÁP 14/12/2026, SAU kết quả 3 bộ dữ liệu, §5.4i, §5.4j; CHƯA chạy)

Lý do: B0 / B2 chỉ là baseline lấy mẫu; thiếu baseline xử lý mất cân bằng bằng loss mà tài liệu hay dùng. Thêm hai arm,
**chỉ ảnh thật** như B0 (xáo trộn thường, không sampler, không augmentation, không class weight), cùng mọi thiết lập
còn lại (`fixed_steps`, head 5 epoch + fine-tune ≤ 30, val_pr_auc, patience 8, ngưỡng max-MCC trên val như §4; sửa chữ 16/12/2026, trước ghi nhầm "ngưỡng test 0,5"):

- **BF_focal**: focal loss (Lin et al., 2017), γ = 2, không trọng số α (α tương đương class weight).
- **BL_logit_adj**: logit-adjusted loss (Menon et al., 2021), τ = 1, π = tỉ lệ dương của tập train; dự đoán dùng logit
  gốc. Head vẫn là Dense(1, sigmoid): logit lấy lại bằng log(p / (1 − p)) (kẹp 1e-7).
  Đối chiếu code chính thức (google-research/logit_adjustment, `utils.build_loss_fn`, chế độ `loss`): logits + log(π^τ)
  rồi softmax CE, test dùng logit gốc, τ mặc định 1. Với 2 lớp softmax tương đương sigmoid trên z + τ·log(π / (1 − π))
  -> trùng cách cài đặt ở đây.

Tham số lấy theo bài gốc, **không dò trên val**. `.npz` ghi `loss`. Code: `engine/losses.py`.
Chạy: cả 3 bộ dữ liệu × 3 model (ResNet50 bnfz) × 3 seed. So sánh (thêm vào cùng họ Holm trong mỗi model, và vào
meta-analysis §5.4i): A6 vs BF_focal, A6 vs BL_logit_adj; mô tả thêm BF / BL vs B0 / B2. Báo cáo dù kết quả ra sao.

**Đổi phần cứng (khai báo 16/12/2026, TRƯỚC khi chạy):** GPU server bị người dùng khác chiếm liên tục (> 19 giờ), nên
5 job PCam còn lại (ConvNeXt-T, Swin-T seed 2027; ResNet50 bnfz, ConvNeXt-T, Swin-T seed 2028) chạy trên **Google
Colab GPU** với cùng commit `c5fd30f`, cùng config (`configs/server/pcam_rc.yaml` + file chỉ ghi đè đường dẫn), cùng
seed, cùng dữ liệu (`pcam_imb6.h5`, split, `rc_cache.npz`, tham số đã khoá được chép nguyên từ server). Phiên bản
TensorFlow / Keras và loại GPU khác server (ghi trong log từng job) -> kết quả không trùng từng bit; 4 job PCam đã chạy
trên server giữ nguyên. Bảng kết quả ghi rõ job nào chạy trên Colab; không chạy lại job nào đã có.
- Thực hiện (16/12/2026): 5 job chạy xong trên Colab, cả 5 trên A100-SXM4-80GB (theo `job*.log`; sửa 17/12/2026,
  trước ghi nhầm "job 1–2 GPU T4"). Colab cài sẵn
  keras-hub mới không có preset Swin-T nên cố định `keras-hub==0.32.0` (như server); TF 2.21 / Keras 3.15. 10 file
  `.npz` (BF_focal, BL_logit_adj) đều ghi `code_version` c5fd30f, `test_files` / `y_test` / `y_val` trùng B0 cùng model
  và seed; chép vào `results_pcam_rc1[_bnfz]/predictions/`, log ở `/data/honghanh/colab_results_in/`. Bảng đầy đủ:
  `results/2026-12-16_22aebf0/`.

### 5.4m Điểm vận hành theo recall (khai báo 14/12/2026, SAU khi xem kết quả test, TRƯỚC khi tính đầy đủ)

- Lý do: recall ở ngưỡng 0,5 phụ thuộc độ lệch ngưỡng (ví dụ PCam ResNet50 seed 2026: A6 recall 0,866 nhưng
  specificity 0,952 so với B0 0,733 / 0,988), không so sánh công bằng được.
- Chỉ số (mọi arm, 3 bộ dữ liệu × 3 model × 3 seed, trên test):
  - Sens @ Spec 90 % và 95 %: recall lớn nhất trên đường ROC test với FPR ≤ 0,10 / 0,05.
  - Ngưỡng khoá trên val theo §5.4d (r* = 0,80 chính, 0,90 phụ): recall, specificity, PPV, số dương tính giả trên test.
  - Kèm recall / specificity ở ngưỡng 0,5 để tham khảo.
- Thống kê: trung bình ± SD theo seed; paired bootstrap (2.000 lần, cùng chỉ số mẫu cho mọi arm) trên ensemble 3 seed
  cho Sens @ Spec 90 % / 95 %: A6 vs B0, B2, A0, A00, BF_focal, BL_logit_adj (nếu có), Holm trong mỗi bộ dữ liệu × model.
- PHÂN TÍCH BỔ SUNG: chỉ số chính vẫn là AUPRC; không đổi họ Holm chính.

### 5.4n Mức trùng giữa các tập chọn (14/12/2026, mô tả, không cần GPU)

`scripts/rc_selection_overlap.py` (đọc `rc_selections/final.json`). Tỉ lệ trùng |X ∩ Y| / K:

| Bộ dữ liệu, lớp | K | A6 ∩ A0 (Jaccard) | A6 ∩ A1 | A6 ∩ A3 |
|---|---|---|---|---|
| ISIC lành / ác | 618 / 148 | 0,49 (0,32) / 0,68 (0,51) | 0,92 / 0,93 | 0,86 / 0,87 |
| RSNA âm / dương | 7.522 / 1.059 | 0,43 (0,27) / 0,45 (0,29) | 0,96 / 0,96 | 0,92 / 0,93 |
| PCam âm / dương | 18.012 / 3.002 | 0,63 (0,46) / 0,48 (0,32) | 0,97 / 0,98 | 0,93 / 0,95 |

A6 ∩ A0 ≈ tỉ lệ chọn (mức hai lần chọn ngẫu nhiên độc lập): A6 khác A0 khoảng một nửa số ảnh nhưng kết quả classifier
không khác (§5.4i) -> ảnh sinh sau lọc gần như hoán đổi được. RDC chỉ đổi 2–8 % lựa chọn của TMU (A6 ∩ A1).

### 5.4o Margin E_d có khớp margin classifier không (khai báo 14/12/2026, SAU kết quả §5.4i / §5.4n, TRƯỚC khi chạy)

- Câu hỏi: tiêu chí chọn (TMU, RDC) tính trên E_d; giả thuyết là margin của E_d không phản ánh margin của classifier,
  nên chọn theo E_d không giúp classifier (A6 ≈ A0 dù khác ~50 % ảnh, §5.4n).
- Cách đo (`scripts/rc_margin_agreement.py`, chỉ dự đoán, không train, không dùng val / test): classifier B0 (chỉ ảnh
  thật, seed 2026; ResNet50 bnfz) của 3 bộ dữ liệu × 3 model chấm pool ảnh sinh đã qua NC (bỏ trùng pixel với train và
  trùng trong pool), mọi lớp; margin m = ±logit như E_d. Báo cáo theo lớp: Spearman ρ(E_d, classifier), ρ giữa các
  classifier (mốc trần), tỉ lệ đồng ý gate m ≥ 0, mức trùng 25 % margin thấp nhất.
- Tiêu chí đặt trước, theo trung vị ρ(E_d, classifier) qua 9 ô × 2 lớp:
  - ρ < 0,5 -> giả thuyết được ủng hộ (E_d và classifier xếp hạng ảnh sinh khác nhau).
  - ρ ≥ 0,8 -> bác bỏ: E_d xếp hạng gần như classifier, lý do A6 ≈ A0 nằm ở chỗ khác (ảnh hoán đổi được / ít thông tin).
  - 0,5–0,8 -> một phần; so với ρ giữa các classifier: nếu ρ(E_d, clf) thấp hơn rõ (≥ 0,1) thì E_d lệch hơn mức các
    classifier lệch nhau.
- Giới hạn: B0 không thấy ảnh sinh khi train (đúng với "classifier chưa có ảnh sinh"), nhưng classifier của A6 thì có;
  chỉ một seed. Phân tích mô tả, không vào họ Holm.
- Chạy SAU chuỗi §5.4l (không song song GPU).
- Thực tế: chạy trên CPU ngày 15/12/2026 (người dùng yêu cầu, GPU bị chiếm), chỉ dự đoán nên không đổi phương pháp;
  `rc_audit/rc_margin_agreement_cpu.csv`.
- Kết quả: trung vị ρ(E_d, classifier) = **0,74** (18 dòng), ρ giữa các classifier = 0,71. Vùng 0,5–0,8 và E_d KHÔNG
  thấp hơn mốc (cao hơn 0,03) -> **giả thuyết không được ủng hộ**: E_d xếp hạng ảnh sinh giống classifier ít nhất bằng
  mức các classifier giống nhau. Theo ô (E_d–clf / clf–clf): ISIC 0,67 / 0,63 và 0,63 / 0,57; RSNA 0,79 / 0,76 và
  0,85 / 0,88; PCam 0,65 / 0,63 và 0,77 / 0,77.
- Phụ: gate lớp thiểu số khác nhiều — tỉ lệ qua gate E_d / trung bình classifier: ISIC ác 0,51 / 0,42, RSNA dương
  0,75 / 0,34, PCam dương 0,71 / 0,38 (lớp đa số 0,84–0,87 / 0,93–0,98): classifier B0 đoán phần lớn ảnh sinh lớp
  thiểu số là lớp đa số (khớp §5.4q).

### 5.4p Độ dư thừa và độ phủ của tập chọn (khai báo 15/12/2026, SAU khi xem bootstrap đầy đủ: A6 > A0 có ý nghĩa ở PCam R / C, không ở ISIC / RSNA; TRƯỚC khi tính)

- Câu hỏi: vì sao A6 hơn A0 nhất quán ở PCam mà không ở ISIC / RSNA. Giả thuyết: pool PCam dư thừa hơn (NC loại 39 %),
  chọn ngẫu nhiên lấy nhiều ảnh gần nhau, còn RDC rải đều nên phủ ảnh thật tốt hơn.
- Cách đo (`scripts/rc_redundancy.py`, chỉ đọc `rc_cache.npz` + `rc_nc_confirmed.json` + `final.json`, CPU, không dùng
  val / test): đặc trưng E_d chuẩn hoá L2, khoảng cách d = 1 − cos. Ngưỡng r_c = trung vị khoảng cách láng giềng gần nhất
  thật–thật của lớp c. Theo lớp, cho tập hợp lệ ℰ_c và cho A0, A6:
  - dư thừa: tỉ lệ ảnh trong tập có láng giềng gần nhất (trong chính tập) < r_c; trung vị khoảng cách đó;
  - độ phủ: tỉ lệ ảnh thật có ảnh chọn gần nhất < r_c; trung bình khoảng cách thật → ảnh chọn gần nhất.
- Tiêu chí đặt trước: giả thuyết được ủng hộ nếu (i) dư thừa của ℰ_c ở PCam cao nhất cả hai lớp, VÀ (ii) mức A6 − A0 về
  dư thừa (giảm) và độ phủ (tăng) ở PCam lớn hơn ISIC và RSNA. Thiếu (i) hoặc (ii) -> không ủng hộ.
- Giới hạn: đo trên E_d (không phải classifier, xem §5.4o); một seed chọn; mô tả, không vào họ Holm.
- Kết quả (15/12/2026, `rc_audit/redundancy.csv`): **không ủng hộ**.
  - (i) sai: dư thừa của ℰ_c — ISIC 0,943 / 0,940; RSNA 0,935 / 0,907; PCam 0,941 / 0,869 (lớp dương PCam thấp nhất).
  - (ii) sai một nửa: A6 **dư thừa hơn** A0 ở mọi lớp (+0,02 đến +0,14; TMU dồn ảnh quanh μ), không giảm. Độ phủ A6 − A0
    tăng ít ở mọi lớp: ISIC +0,011 / +0,020, RSNA +0,005 / +0,016, PCam +0,009 / +0,035 (lớn nhất ở PCam dương).
  - Độ phủ tuyệt đối thấp: ảnh chọn phủ 14–50 % ảnh thật ở bán kính r_c (PCam dương chỉ 14–18 %).

### 5.4q Rò lớp của GAN có điều kiện (khai báo 15/12/2026, SAU khi thấy tỉ lệ qua gate của ảnh sinh lớp thiểu số thấp hơn ảnh thật 11–25 điểm ở cả 3 bộ, TRƯỚC khi tính)

- Câu hỏi: ảnh sinh lớp thiểu số có "trôi" về lớp đa số không (rò lớp do một GAN có điều kiện học cả hai lớp).
- Cách đo (`scripts/rc_class_leakage.py`, chỉ đọc `rc_cache.npz`, CPU, không dùng val / test): đặc trưng E_d chuẩn hoá L2,
  d = 1 − cos. Với mỗi ảnh (pool toàn bộ, chưa qua NC / gate) của lớp c: d_same = khoảng cách tới ảnh thật train gần
  nhất cùng lớp, d_other = tới ảnh thật gần nhất lớp kia. Chỉ số: tỉ lệ rò = P(d_other < d_same); tỉ số trung vị
  d_same / d_other. Mốc: cùng chỉ số cho chính ảnh thật train (bỏ chính nó khi tính d_same).
- Tiêu chí đặt trước: ủng hộ rò lớp nếu ở cả 3 bộ, (tỉ lệ rò ảnh sinh − tỉ lệ rò ảnh thật) của lớp thiểu số lớn hơn của
  lớp đa số ít nhất 0,05. Không thoả ở bộ nào thì báo cáo theo bộ; không thoả ở cả 3 -> không ủng hộ.
- Giới hạn: E_d học để tách hai lớp trên chính ảnh thật này nên mốc ảnh thật lạc quan (rò thấp); số ảnh thật lớp thiểu
  số nhỏ (ISIC 148) làm láng giềng gần nhất nhiễu. Không thay được thí nghiệm GAN riêng từng lớp; mô tả, không vào Holm.
- Kết quả (15/12/2026, `rc_audit/class_leakage.csv`; tỉ lệ rò thật → sinh, thiểu số | đa số; hiệu Δ thiểu − Δ đa):
  ISIC 0,655 → 0,565 | 0,129 → 0,147, hiệu −0,11; RSNA 0,615 → 0,645 | 0,074 → 0,062, hiệu +0,04; PCam 0,106 → 0,418 |
  0,029 → 0,054, hiệu **+0,29**. Không thoả ở cả 3 bộ -> **không ủng hộ chung**; theo bộ: chỉ PCam ủng hộ rõ (ảnh sinh
  dương gần ảnh thật âm hơn ảnh thật dương ở 42 % so với 11 % của ảnh thật).
- Ghi chú: ở ISIC / RSNA chính ảnh thật thiểu số đã "rò" 0,62–0,66 (lớp đa số đông gấp 4–7 lần nên láng giềng gần
  hơn), nên chỉ số láng giềng gần nhất kém nhạy ở hai bộ này.

### 5.4r Tư thế chụp AP / PA ở RSNA (khai báo 16/12/2026, SAU khi thấy RSNA ResNet50 bnfz: mọi arm có GAN kém B0 / BF / BL về AP nhưng AUC ngang, TRƯỚC khi tính)

- Căn cứ: phân tích nhóm con theo `ViewPosition` đã đăng ký trước cho RSNA (`evaluation.subgroup_columns`); ở đây áp
  cho lần chạy DASS-RC (`rsna_rc1`, ResNet50 bnfz, ConvNeXt-T, Swin-T). Chỉ ĐO trên file dự đoán và `rc_cache.npz` đã
  có, không train. CPU.
- Giả thuyết H_view: ảnh sinh lớp dương khuếch đại đường tắt "AP -> viêm phổi", nên ảnh âm chụp AP bị đẩy lên đầu
  bảng xếp hạng -> AP giảm dù AUC ít đổi.
- Thuộc tính: `ViewPosition` đọc từ header DICOM (zip gốc), khoá = StudyInstanceUID = tên PNG.
- Đo (mỗi bộ dữ liệu RSNA × model × arm, trung bình 3 seed): (a) AUC và AP trong nhóm AP và trong nhóm PA; (b) mốc chỉ
  dùng tư thế (AUC của "AP = dương" trên test); (c) trong top-K ảnh điểm cao nhất (K = số ảnh dương của test), tỉ lệ
  ảnh âm và tỉ lệ ảnh âm chụp AP; (d) probe logistic (chuẩn hoá + L2, CV 5 fold trên ảnh thật train) dự đoán AP từ
  đặc trưng E_d, áp lên ảnh sinh dương / âm mà A0 và A6 chọn: tỉ lệ "trông giống AP" so với ảnh thật cùng lớp.
- Tiêu chí ủng hộ H_view (đặt trước): ở ResNet50, trung bình các arm có GAN so với trung bình B0 / BF / BL có (c) tỉ lệ
  ảnh âm-AP trong top-K cao hơn ≥ 0,03 VÀ AUC trong nhóm (a) giảm ít hơn AP toàn bộ; và (d) tỉ lệ "giống AP" của ảnh
  sinh dương > ảnh thật dương. Không thoả -> không ủng hộ. ConvNeXt-T / Swin-T làm đối chiếu.
- Mô tả, không vào Holm; không đổi kết quả chính. Script: `scripts/rc_view_subgroup.py`.
- **Kết quả (16/12/2026, `rc_audit/rsna_view_subgroup_per_seed.csv`, `rsna_view_probe.csv`): KHÔNG ủng hộ H_view.**
  Tỉ lệ dương test AP 0,268 / PA 0,075; mốc chỉ dùng tư thế AUC 0,666. ResNet50, arm GAN − B0/BF/BL: top-K ảnh âm-AP
  **−0,064** (ngược hướng), tỉ lệ AP trong top-K −0,096; AP giảm đều ở cả hai nhóm (AP −0,024, PA −0,020) trong khi AUC
  trong nhóm gần như không đổi (−0,001). Cùng chiều ở ConvNeXt-T (−0,042) và Swin-T (−0,019). (d) probe E_d (CV AUC
  0,998): ảnh sinh dương "giống AP" 0,69 (A0) / 0,72 (A6) so với 0,585 ảnh thật dương; ảnh sinh âm 0,16 / 0,13 so với
  0,233 -> GAN KHUẾCH ĐẠI liên hệ tư thế–lớp (A6 hơn A0), nhưng classifier lại xếp ít ảnh AP lên đầu hơn, nên đây không
  phải cơ chế làm giảm AP. Mức giảm AP của ResNet50 nằm trong từng nhóm tư thế, chưa giải thích được; còn lại giả
  thuyết BatchNorm cố định (§5.4c) — cần thí nghiệm BN cập nhật nếu muốn tách.

### 5.4s Audit code và thực nghiệm (17/12/2026, hai agent chỉ đọc, commit 23bbc3b; sửa lỗi tính, KHÔNG train lại)

- **Sens@Spec90/95** (`paper_tables.py`): so sánh `fpr ≤ 1 − spec` trên float loại mất điểm FPR đúng bằng 0,1
  (1 − 0,9 = 0,0999…), làm Sens@Spec90 RSNA thấp hơn thật ở 25/99 ô (tối đa −0,018). Sửa: so bằng số đếm FP
  (`evaluation.classification.sens_at_spec`, có test). Sens@Spec đọc từ ROC của test (không phụ thuộc ngưỡng,
  KHÔNG phải điểm vận hành khoá từ val); điểm vận hành khoá từ val xem §5.4d / §5.4m.
- **Họ Holm**: bảng 16/12/2026 gộp 7 so sánh vào một họ (trộn A00) và thiếu RQ1–RQ3. Sửa cho khớp khai báo (Holm
  riêng trong mỗi bộ dữ liệu × model × metric × họ):
  - `primary_rq` (RQ1–RQ3, §4): A6 vs A1, A6 vs A3, A6 vs A4;
  - `baselines`: A6 vs A0, B0, B2 và BF, BL (§5.4l "thêm vào cùng họ");
  - `post_hoc_a00` (§5.4): A6 vs A00, A0 vs A00.
  Họ thiếu arm thì báo lỗi, không tự co. Đây là sửa cách tính cho đúng khai báo, không phải phân tích mới. p = 0 trong
  bảng nghĩa là p < 1/2.000 (báo "p < 0,0005").
- **Các điểm phải nêu trong bài** (thiết kế, không đổi kết quả):
  - NC trùng trong pool so với MỌI ảnh có ID nhỏ hơn, kể cả ảnh đã bị loại -> loại dây chuyền (ảnh có "gốc" cũng bị
    loại: PCam âm 17.473 / 21.069, RSNA âm 556 / 1.256, ISIC lành 164 / 368); NC chạy trước gate (mất cả cặp khi gốc
    trượt gate: ISIC ác 12, PCam dương 198). Ảnh hưởng kích thước ℰ_c và cách hiểu A0 vs A00; KHÔNG lệch A0 vs A6 (dùng
    chung ℰ_c).
  - A0 và A00 rút ngẫu nhiên MỘT lần (seed 2026) cho cả 3 seed classifier -> SD giữa seed không chứa biến thiên của
    lần rút.
  - Dò tham số: A6 dò 9 cấu hình (σ, α), A3 / A4 dùng lại α, σ của A6; dò trên cùng val chọn epoch; ConvNeXt-T seed
    2026 vừa dò vừa nằm trong kết quả -> so sánh RQ hơi thiên về A6.
  - A3 khác A6 ngoài tập tham chiếu: trọng số 1/|ℰ_c|, ứng viên tự phủ chính nó (κ = 1), h vẫn tính từ ảnh thật.
  - Margin ảnh thật là in-sample với E_d, margin pool là out-of-sample (ảnh hưởng a_c, b_c, μ của TMU).
  - ISIC 2016 có sẵn 3 cặp ảnh trùng pixel train↔test, 1 cặp train↔val (dữ liệu gốc).
  - Bootstrap lấy mẫu theo ẢNH; PCam test có 4.508 patch từ 94 WSI nên p của PCam có thể quá lạc quan (bootstrap
    theo WSI: chưa khai báo, chưa đưa vào kết quả).
- Đã xác minh đúng: nhãn, split (RSNA theo bệnh nhân, PCam theo WSI), GAN chỉ thấy train, NC / gate / TMU / RDC /
  greedy tái lập trùng `final.json`, A0 và A6 cùng ℰ_c / ngân sách / sampler, batch 4/4/4/4, ngưỡng max-MCC chọn trên
  val, 297 lượt chạy tính lại khớp.

- Sửa kỹ thuật tiếp theo (17/12/2026, không đổi kết quả, xem CHANGELOG): `.npz` ghi `bn_freeze`, hash tập chọn và
  `rc_params`, `k` đúng; file `.json` provenance cạnh mỗi `.npz`; `rc.artefacts_from=base` cho ResNet50 bnfz (lệnh tái
  lập chạy được từ đầu); `paper_tables` kiểm tra đầu vào và ghi `inputs.csv`. Các lượt chạy đã có giữ nguyên (không
  ghi các trường mới).

### 5.4t Phân tích độ nhạy: bootstrap theo WSI (PCam) và bỏ ảnh test trùng (ISIC) (khai báo 17/12/2026, SAU audit §5.4s và SAU khi đã xem bảng 2026-12-17; TRƯỚC khi tính)

- Lý do: §5.4s — PCam test 4.508 patch từ 94 WSI (bootstrap theo ảnh bỏ qua tương quan trong WSI); ISIC 2016 có
  ảnh test trùng pixel với ảnh train.
- **(a) PCam, bootstrap theo cụm WSI**: dự đoán trung bình 3 seed như `paper_tables`; mỗi lần lấy mẫu có hoàn lại
  các WSI của test (lấy toàn bộ patch của WSI được chọn), bỏ lần lấy mẫu thiếu một lớp (ghi số lần bỏ); 2.000 lần,
  seed 2026; ΔAP và ΔAUROC, CI 95 % phân vị, p hai phía như §4. Cùng 3 họ Holm của §5.4s, trong mỗi model × metric.
  WSI lấy từ trường `wsi` của `pcam_imb6.h5` (khớp ảnh qua `src_split` + `src_index`).
- **(b) ISIC, bỏ ảnh test trùng**: tìm ảnh test trùng pixel (sha1 của mảng ảnh đã tiền xử lý) với bất kỳ ảnh train hoặc
  val nào; bỏ các ảnh đó khỏi test rồi tính lại AP / AUROC từng seed và bootstrap (theo ảnh, như §4) cho 3 họ Holm.
- Cách đọc: là PHÂN TÍCH ĐỘ NHẠY, kết quả chính vẫn là bảng §4 / §5.4s. Một so sánh được coi là "vững" nếu kết luận
  (có / không có ý nghĩa ở p_holm < 0,05, và dấu của Δ) không đổi giữa bảng chính và phân tích độ nhạy; nếu đổi, bài báo
  báo cả hai và dùng kết quả bảo thủ hơn (theo WSI với PCam) khi diễn giải. Không train lại.
- Script: `scripts/rc_sensitivity.py`; kết quả ghi vào thư mục snapshot tương ứng.
- Kết quả (17/12/2026, `results/2026-12-17_cdbdb5b/sensitivity_*.csv`), ΔAP:
  - **(a) PCam theo WSI** (94 WSI, không lần nào bị bỏ): 26/30 so sánh vững. Vững và có ý nghĩa: **A6 vs A0 ResNet50**
    (+0,009, CI [0,003; 0,016], p_holm 0,010). MẤT ý nghĩa: A6 vs B2 ResNet50 (+0,012, p_holm 0,015 -> 0,116), A6 vs A0
    ConvNeXt-T (+0,008, 0,036 -> 0,296), A6 vs BF ConvNeXt-T (−0,012, 0,015 -> 0,085), A6 vs A00 Swin-T (+0,011,
    0,022 -> 0,086). Diễn giải theo bản WSI (bảo thủ hơn).
  - **(b) ISIC bỏ 3 ảnh test trùng** (benign ISIC_0001484, ISIC_0001685; malignant ISIC_0000279): AP từng lượt giảm
    0,004–0,018; 28/30 so sánh vững, Δ đổi tối đa 0,006. Không vững: A0 vs A00 ConvNeXt-T (+0,046, p_holm 0,036 ->
    0,052); A6 vs A4 ConvNeXt-T đổi dấu quanh 0 (+0,001 -> −0,000, không có ý nghĩa ở cả hai).

### 5.4u Tính lại bootstrap Sens@Spec90/95 của §5.4m (khai báo 17/12/2026, SAU §5.4s / §5.4t, TRƯỚC khi tính)

- Lý do: `rc_audit/recall_bootstrap_A6.csv` (14/12/2026) tính khi PCam chưa đủ BF / BL và trước khi sửa Sens@Spec
  (§5.4s). Tính lại ĐÚNG thiết kế §5.4m: ensemble 3 seed, paired bootstrap 2.000 lần (phân tầng theo lớp, seed 2026),
  so sánh A6 vs B0, B2, A0, A00, BF_focal, BL_logit_adj cho Sens@Spec90 và Sens@Spec95, Holm trong mỗi bộ dữ liệu ×
  model (12 so sánh / họ), hàm `sens_at_spec` đã sửa.
- Thêm cho PCam bản bootstrap theo cụm WSI (như §5.4t a); diễn giải theo bản WSI. Không thêm so sánh nào khác (A0 vs
  B0 / B2 chưa khai báo nên không tính). Phân tích bổ sung, chỉ số chính vẫn là AP.
- Script: `scripts/rc_recall_bootstrap.py`; kết quả vào thư mục snapshot 2026-12-17.
- Kết quả (17/12/2026, `results/2026-12-17_cdbdb5b/recall_bootstrap.csv`): 1 / 108 so sánh (theo ảnh) có ý nghĩa —
  PCam Swin-T Sens@Spec95 A6 vs A00 +0,025 (p_holm 0,012; theo WSI 0,036, vững). Mọi so sánh A6 vs B0, B2, A0, BF, BL
  đều không có ý nghĩa (p_holm nhỏ nhất ISIC 0,74, RSNA 0,59). Trùng kết luận của bản 14/12/2026.

### 5.4v Chẩn đoán phân bố margin của tập chọn (khai báo 17/12/2026, SAU kết quả RQ1–RQ3 §5.4s, TRƯỚC khi tính; chỉ CPU, mô tả)

- Giả thuyết (nguyên nhân 1): TMU dồn tập chọn vào quanh μ, bỏ vùng margin thấp mà ảnh thật có nhiều -> A6 không hơn
  A0 / A1 / A3, kém ở Sens@Spec90.
- Đo (mỗi bộ dữ liệu, mỗi lớp, margin E_d m_c như §2): chia margin ảnh thật train lớp c thành 5 bin theo phân vị
  (Q20, Q40, Q60, Q80; bin 1 = thấp nhất; ảnh thật có m < 0 nằm trong bin thấp). Báo tỉ lệ theo bin của: ảnh thật,
  pool thô, ℰ_c (sau NC + gate), A00, A0, A1, A3, A4, A6. Thêm khoảng cách tổng biến phân TV(tập chọn, ảnh thật).
- Khả thi của "khớp phân bố margin" (arm A8 dự kiến, CHƯA khai báo chạy): hạn mức bin b = round(K_c · tỉ lệ ảnh thật
  bin b); so với số ứng viên ℰ_c trong bin; báo số thiếu.
- Mô tả, không kiểm định, không vào Holm, không train. Quyết định có khai báo A8 hay không sẽ dựa trên: (i) A6 lệch
  khỏi phân bố thật rõ hơn A0 (TV lớn hơn ≥ 0,1) và (ii) ℰ_c đủ ứng viên ở bin thấp (thiếu ≤ 10 % K_c) ở ít nhất 2 / 3
  bộ dữ liệu. Script: `scripts/rc_margin_bins.py`.
- Kết quả (17/12/2026, `results/2026-12-17_cdbdb5b/margin_bins.csv`, `margin_match_feasibility.csv`):
  - A1 / A3 / A6 gần như KHÔNG có ảnh ở bin thấp nhất (≤ 2,6 %) và rất ít ở bin cao nhất (ISIC / RSNA ≤ 2 %), dồn vào
    bin 3–4 (ISIC lành 90 %, RSNA 97–98 %): TMU cắt CẢ HAI đuôi. TV tới phân bố thật: A6 0,24–0,58, A0 0,10–0,35.
  - Bin thấp bị cắt chủ yếu bởi GATE (trước TMU): ảnh thật có m < 0 chiếm 14–36 % (ISIC ác 36 %), ℰ_c bin 1 = 0 ở
    ISIC ác và RSNA âm; A0 cũng thiếu bin 1 ở ISIC / RSNA.
  - Tiêu chí (i) A6 lệch hơn A0 ≥ 0,1: đạt ở ISIC lành, RSNA (2 lớp), PCam âm; không đạt ở ISIC ác (0,08), PCam
    dương (0,01). Tiêu chí (ii) thiếu ≤ 10 % K_c: chỉ PCam (2,1 / 4,2 %) và RSNA dương (2,3 %); ISIC lành 13 %, ISIC ác
    32 %, RSNA âm 20 %. -> (ii) KHÔNG đạt ở 2 / 3 bộ dữ liệu: A8 "khớp phân bố margin thật" như mô tả KHÔNG khả thi khi
    giữ gate m ≥ 0; chưa khai báo A8.
  - **Quyết định (người dùng, 17/12/2026): KHÔNG thêm arm A8 / A8'**. Kết quả chẩn đoán đưa vào phần Discussion như cơ
    chế giải thích: gate cắt đuôi margin thấp, TMU cắt thêm cả hai đuôi -> tập A6 hẹp hơn phân bố thật; A0 giữ phân bố
    rộng hơn của ℰ_c nên không thua A6. Lý do không thêm arm: đặt ra SAU khi xem kết quả (tăng rủi ro chọn lọc kết
    quả), lợi ích kỳ vọng thấp (A0 vốn đã gần phân bố ℰ_c).

### 5.4w Recall tại độ đặc hiệu khoá trên val (khai báo 17/12/2026, SAU khi xem Recall@0,5 và §5.4u / §5.4v, TRƯỚC khi tính; chỉ CPU)

- Lý do: Recall@0,5 trộn khả năng phân biệt với mức dịch ngưỡng do cách cân bằng lớp (A6 có Specificity cao hơn B0 /
  B2). Sens@Spec ở §5.4u đọc điểm vận hành từ ROC của chính tập test. Phân tích này khoá ngưỡng trên VAL rồi áp lên
  test một lần, nên so Recall ở cùng mục tiêu độ đặc hiệu mà không dùng test để chọn ngưỡng.
- Ngưỡng: mỗi lần chạy (dataset × model × phương pháp × seed), t = ngưỡng thấp nhất trên p_val sao cho Specificity
  trên val ≥ mục tiêu (dự đoán dương khi p ≥ t), mục tiêu ∈ {0,90; 0,95}. Báo cáo Recall và Specificity trên test.
  ISIC val chỉ có 109 ảnh âm / 25 ảnh dương nên ngưỡng nhiễu (mục tiêu 0,95 tương ứng ≤ 5 FP trên val), phải nêu.
- Tổng hợp mô tả: cả 11 phương pháp, trung bình 3 seed rồi 3 backbone; W-T-L theo 9 cặp (backbone, seed).
- Kiểm định: A6 vs B0, B2, A0, A00, BF_focal, BL_logit_adj (như §5.4u), cho từng mục tiêu; Δ = trung bình 3 seed của
  Recall(A6) − Recall(đối chứng) với ngưỡng đã khoá; paired bootstrap 2.000 lần phân tầng theo lớp, seed 2026; Holm
  trong mỗi dataset × model (12 so sánh / họ). PCam thêm bản bootstrap theo cụm WSI và diễn giải theo bản WSI.
  Không thêm so sánh khác. Phân tích bổ sung, chỉ số chính vẫn là AP.
- Script: `scripts/rc_spec_locked.py`; kết quả vào `results/2026-12-17_cdbdb5b/spec_locked_{runs,summary,bootstrap}.csv`.
- Kết quả (17/12/2026): Specificity trên test của mọi phương pháp gần mục tiêu (ISIC 91–93 % / 95–97 %, RSNA ≈ 90 / 95 %,
  PCam ≈ 89–90 / 94–95 %). Hạng Recall của A6 trong 10 phương pháp (không BL), mục tiêu 0,90 | 0,95: ISIC 4 | 5, RSNA
  5 | 7, PCam 2 | 1. Khoảng cách giữa các phương pháp còn 1–4 đpt (Recall@0,5: tới 35 đpt). A6 − A0 (đpt, W-T-L):
  ISIC +1,2 (6-0-3) | +1,3; RSNA −1,9 (1-1-7) | −0,2; PCam +1,0 (8-0-1) | +1,1 (7-1-1). Bootstrap (PCam theo WSI): 6 / 108
  so sánh có ý nghĩa sau Holm, 5 nghiêng về A6 — ISIC Swin-T 0,95 A6 > B2 (+9,3) và A6 > BF (+11,6); RSNA ConvNeXt-T
  0,90 A6 > BF (+5,3); PCam ResNet50 0,95 A6 > B2 (+2,8); PCam ConvNeXt-T 0,95 A6 > A00 (+1,7); ngược lại ISIC
  ResNet50 0,95 A6 < B0 (−10,2). PCam theo ảnh còn A6 > A0 ở ResNet50 0,95 và ConvNeXt-T 0,90, mất ý nghĩa theo WSI.
  Diễn giải: khi khoá cùng độ đặc hiệu, khoảng cách Recall@0,5 giữa A6 và B0 / B2 gần như biến mất; không có lợi thế
  nhất quán của A6 so với A0.

### 5.4x A6 với TMU rộng hơn (σ lớn) (khai báo 17/12/2026, SAU khi xem mọi kết quả test và chẩn đoán §5.4v, TRƯỚC khi chạy; người dùng yêu cầu)

- Lý do: §5.4v cho thấy TMU dồn tập chọn của A6 vào ngũ phân vị margin Q3–Q4 (RSNA lớp dương TV 0,58 so với A0
  0,13), trong khi cổng gần như không đổi phân bố ở RSNA. Giả thuyết: σ lớn hơn làm TMU phẳng hơn, giữ đa dạng margin
  gần với A0 nhưng vẫn giữ phần độ phủ RDC.
- Biến thể mới `A6_dass_rc__sigw` (tên nội bộ "A6w"): như A6, giữ η, μ, α, λ, NC, gate, E_d, pool, ngân sách đã khoá;
  chỉ đổi σ.
- Chọn σ trên VAL (ConvNeXt-T, seed 2026, như §3): ứng viên σ ∈ {3; 4}, so với cấu hình đã khoá (val AP đã có từ
  `rc-search`). Chọn val AP lớn nhất; hoà -> giữ cấu hình đã khoá, rồi σ nhỏ hơn. Không nhìn test. Nếu cấu hình đã
  khoá thắng ở một bộ dữ liệu thì KHÔNG train test cho bộ đó và báo cáo "σ khoá vẫn tốt nhất trên val".
- Bộ dữ liệu có σ mới: train A6w 3 backbone × seed 2026–2028 (ResNet50 bnfz dùng chung tập chọn như A6), dự đoán test
  một lần, vào thư mục riêng `results_<run>/predictions_sigw/` (không trộn với bảng chính).
- Báo cáo (dù kết quả ra sao): (a) AP, AUROC; Recall, Spec, F1, MCC tại 0,5; (b) paired bootstrap ΔAP A6w vs A6 và
  A6w vs A0 (2.000 lần, seed 2026, ensemble 3 seed), Holm trong mỗi bộ dữ liệu × backbone (2 so sánh / họ), PCam thêm
  bản theo WSI; (c) phân bố margin theo ngũ phân vị và TV tới ảnh thật như §5.4v. Phân tích khám phá, sau khi đã xem
  test; không thay A6 trong bảng chính và không đổi kết luận RQ1–RQ3 dù kết quả ra sao.
- Lệnh: `dass -c <cfg> rc-sigw-search`, rồi `dass -c <cfg> [bnfz] rc-sigw-train --model <m> --seeds <s>`.
- **HUỶ (17/12/2026, người dùng quyết định, CHƯA chạy lần nào, chưa có val / test của A6w).** Lý do: lưới dò §3 đã
  có σ = 2; val AP (ConvNeXt-T, seed 2026) RSNA σ 0,5 / 1 / 2 (tốt nhất theo α) = .447 / .448 / .445, σ = 2 ở mọi α
  ≤ σ = 1 ở α 0,5; ISIC .541 / .534 / .550; PCam .891 / .899 / .894 -> xu hướng trên val không ủng hộ σ lớn hơn và
  chênh lệch toàn lưới ≈ .02 (cỡ nhiễu một lần chạy). Báo cáo trong bài: bảng σ × α trên val như bằng chứng đã thử
  nới σ; nêu giới hạn là val AP có thể không nhạy với lợi ích đa dạng margin. Code `rc-sigw-*` giữ lại (không dùng);
  gói Colab chuẩn bị sẵn ở `/data/honghanh/colab_rsna_sigw/` (không chạy).

### 5.4z Trình bày A3 làm phương pháp chính trong bài (quyết định 17/12/2026, SAU mọi kết quả test; người dùng quyết định)

- Bài báo bản "core" (bỏ B2, BF, BL) trình bày A3_tmu_poolcov làm luật được đề xuất. Đây là lựa chọn HẬU KIỂM dựa
  trên thứ hạng trung bình trên test (6 metric × 9 ô: A3 3,16; A6 3,66; A0 4,20), KHÔNG phải giả thuyết khai báo trước.
- Không đổi phân tích: không dò lại tham số cho A3 (dùng η, μ, σ, α của A6), không thêm kiểm định A3 vs A0, không đổi
  họ Holm; kiểm định duy nhất liên quan là A6 vs A3 (primary_rq, 0/9 ΔAP có ý nghĩa).
- Bài phải nêu rõ: A6 là luật khai báo trước, A3 được chọn sau khi xem test, khác biệt không có ý nghĩa. Muốn xác nhận
  A3 cần nghiên cứu mới khai báo trước trên dữ liệu chưa xem test (ví dụ §5.4k).
- **Cập nhật 17/12/2026 (người dùng quyết định, sau audit; chỉ đổi cách trình bày, không chạy gì thêm):**
  - Bài A3 hiện hành là `TMU-PC_bai_bao_A3_chinh_EN/VI` (`paper/build_paper_a3*.py`), gồm đủ 11 cách xây dựng
    (có B2, BF, BL), cộng kiểm định §5.4aa. Câu "bản core bỏ B2, BF, BL" ở trên đã lỗi thời.
  - Xếp hạng Recall@0,5 trong bài KHÔNG tính BL (dự đoán bằng logit chưa điều chỉnh, §5.4l): A3 đứng 1/3/3 trên 10
    (ISIC/RSNA/PCam). BL vẫn được in trong bảng, đánh dấu † và không xếp hạng.
  - Chỉ số chính vẫn là AP; Recall@0,5 và Specificity là khám phá.
  - Hình 3 (phân bố margin) vẽ thêm A3 bên cạnh ảnh thật, A0 và A6.
  - Giới hạn phải nêu: tham số của A3 là tham số dò cho A6; chưa có kiểm định A3 vs A0.

### 5.4aa A3 so với baseline tại ngưỡng 0,5 (khai báo 17/12/2026, SAU khi xem mọi kết quả test và bảng mô tả A3 vs B0 / B2 / BF / BL; TRƯỚC khi tính; người dùng yêu cầu; chỉ CPU)

- Câu hỏi: tại ngưỡng cố định 0,5, A3_tmu_poolcov có khác B0, B2_ros, BF_focal, BL_logit_adj về Recall, F1, MCC không
  (bảng mô tả: A3 hơn B0 / BF về Recall 9/9 ô, hơn B2 / BL về F1 7–8/9 ô, MCC 8/9 ô).
- Dự đoán đã có, không train. Mỗi seed: dự đoán dương khi p_test ≥ 0,5; Δ = trung bình 3 seed của metric(A3) −
  trung bình 3 seed của metric(baseline) (khớp bảng mô tả theo seed).
- Paired bootstrap 2.000 lần, seed 2026, lấy mẫu theo ảnh phân tầng theo lớp (cùng chỉ số ảnh cho cả hai phương pháp
  và cả 3 seed); PCam thêm bản theo cụm WSI và diễn giải theo bản WSI. p hai phía; Holm trong mỗi bộ dữ liệu × model
  × kiểu bootstrap (12 so sánh = 3 metric × 4 baseline).
- BL dự đoán bằng logit CHƯA điều chỉnh (§5.4l) nên ngưỡng 0,5 của BL không tương đương với các phương pháp khác: báo
  cáo nhưng ghi rõ giới hạn này.
- Hậu kiểm, chọn sau khi đã thấy A3 xếp hạng tốt và thấy bảng mô tả; không vào họ Holm chính, không đổi kết luận RQ.
  Báo cáo mọi kết quả dù ra sao. Script `scripts/rc_a3_t05_bootstrap.py`; kết quả vào snapshot 2026-12-17
  (`a3_t05_bootstrap.csv`).
- Kết quả (17/12/2026; ISIC / RSNA theo ảnh, PCam theo WSI; 108 so sánh, 51 có p_Holm < 0,05). Số ô có ý nghĩa
  (A3 hơn / A3 kém) trên 9 ô:

  | | B0 | B2 (ROS) | BF | BL |
  |---|---|---|---|---|
  | Recall | 9 / 0 | 1 / 2 | 8 / 0 | 1 / 6 |
  | F1 | 4 / 0 | 1 / 0 | 4 / 1 | 2 / 0 |
  | MCC | 3 / 0 | 1 / 0 | 4 / 2 | 2 / 0 |

  A3 hơn B0 / BF chủ yếu ở Recall (lệch ngưỡng của hai arm không cân bằng); so với B2 / BL (cũng cân bằng lớp) gần
  như không khác về F1 / MCC (1–2 / 9 ô) và Recall thấp hơn BL ở 6 / 9 ô. A3 kém BF về MCC ở PCam (ResNet50,
  ConvNeXt-T). Diễn giải: lợi thế của A3 ở ngưỡng 0,5 đến từ việc cân bằng lớp, không phân biệt được với ROS / BL.

### 5.5 Còn để ngỏ

- Xác minh "phù hợp bệnh học" bằng một bộ kiểm tra độc lập với E_d và một mẫu ảnh chọn cho bác sĩ xem.
- Gate vẫn loại mọi ảnh sinh có m < 0, nên A7 chỉ phủ được vùng SÁT ca khó nhất.

## 6. Thiết kế 2: cân bằng bằng ảnh sinh lớp thiểu số (khai báo 09/12/2026, TRƯỚC khi chạy)

Đặt ra SAU khi xem kết quả thiết kế 1 (§1–§5), vì thiết kế 1 không dùng ảnh sinh để cân bằng tập dữ liệu (tỉ lệ giữ
4–7 : 1, cân bằng nhờ sampler) và không vượt baseline. A7 tạm dừng. Thiết kế 1 giữ nguyên, báo cáo là phân tích bổ sung.

- **Ngân sách**: chỉ lớp thiểu số nhận ảnh sinh, g = N_đa số − N_thiểu số -> tập train 1 : 1 theo số ảnh. Lớp đa số
  không có ảnh sinh.
- **Pool**: ⌈3g⌉ ảnh thô (cùng quy tắc k = 3 của thiết kế 1), GAN và latent seed như thiết kế 1, thư mục riêng
  `pool_<lớp>_bal`. Ứng viên hợp lệ < g -> sinh lại với ⌈5g⌉; vẫn thiếu -> chọn hết ứng viên, phần thiếu bù bằng ROS
  (nhân bản ảnh thật lớp thiểu số), ghi số lượng.
- **NC** (Inception-v3, τ = Q_0.01 như thiết kế 1): trùng pixel với train và trùng trong pool -> loại. Ảnh nghi vấn
  (< τ) -> loại TỰ ĐỘNG nếu SSIM (ảnh xám, luminance PIL) với ảnh train gần nhất > P99 SSIM của các cặp ảnh thật
  train với láng giềng gần nhất của nó (Inception-v3); còn lại giữ. Không chờ xác minh; danh sách + hình cặp ảnh xuất
  ra `results_<run>/rc_bal_nc_review/` để xem lại và báo cáo, không thay đổi lần chạy đã khoá.
- **Gate** m ≥ 0 (E_d như thiết kế 1).
- **Chọn g ảnh**, dùng lại η, μ, σ, α, λ đã khoá ở thiết kế 1 (không dò lại). Từ cùng tập ứng viên sau NC + gate:
  `C1_tmu_bal` (top-g TMU), `C4_maxmargin_rdc_bal` (max-margin + RDC), `C6_dass_rc_bal` (TMU + RDC, mốc ảnh thật lớp
  thiểu số). Từ POOL THÔ: `C00_random_raw_bal` (ngẫu nhiên, chỉ loại ảnh trùng pixel với train; không NC trong
  pool, không SSIM, không gate). Cùng tập ứng viên sau lọc còn `C0_random_bal` (ngẫu nhiên). Người dùng chốt
  09/12/2026, TRƯỚC khi xem kết quả thiết kế 2: thêm C00; C0 bị bỏ rồi đưa lại (vẫn trước khi xem kết quả) để tách tác
  dụng của LỌC (E3: C0 vs C00) và của CHỌN (E4: C6 vs C0). Đã thử độ phủ "nhiều lần" Σ_x min(Σ_q κ, r) để C6 khác C1
  (chỉ đo tập chọn, không xem kết quả): không cải thiện (C6 ∩ C1 = 98–100 % với η ∈ {0,5; 1; 2}) vì trong không gian E_d
  của ISIC kernel hoặc bão hoà (η lớn) hoặc triệt tiêu (η nhỏ) -> KHÔNG áp dụng; giữ RDC như thiết kế 1. Khi g lớn hơn nhiều N_thiểu số, facility location bão hoà
  sớm nên C6 gần C1: đặc điểm của thiết kế, phải nêu.
- **Train**: xáo trộn thường (không sampler), `fixed_steps`, BCE, không class weight, không augmentation, chọn epoch
  theo val AP. B0, B2 dùng lại kết quả thiết kế 1 (cùng giao thức).
- **Giả thuyết (Holm riêng họ `design2_primary`)**: H1 C6 vs B2, H2 C6 vs C00 (lọc + chọn so với GAN thô), H3 C6
  vs B0. Ablation C6 vs C1, C6 vs C4
  (họ `design2_exploratory`). Mọi so sánh có phương pháp thiết kế 2 nằm trong họ riêng -> p_holm thiết kế 1 không đổi.
- **Đường tắt (bắt buộc)**: classifier đã train chấm ảnh SINH lớp đa số (pool lớp đa số của thiết kế 1, không nhánh
  nào của thiết kế 2 train trên nó) và ảnh thật lớp đa số của VAL; đường tắt -> p(lớp thiểu số) của ảnh sinh đa số
  cao hơn hẳn ảnh thật đa số, so với B0, B2. Kèm sensitivity trên ảnh dương thật của test và audit margin / độ phủ.
- **Không làm** thí nghiệm theo kích thước dữ liệu (GAN đã train trên toàn bộ ảnh thật -> giảm ảnh thật sẽ rò rỉ).
- **Thứ tự** (người dùng chốt): ISIC, ConvNeXt-T, seed 2026 trước; phân tích rồi mới quyết định RSNA, PCam (phải
  nêu khi báo cáo). Không chỉnh thiết kế 2 sau khi xem test.

Lệnh: `dass -c configs/server/isic2016_rc.yaml rc-bal --model ConvNeXtTiny --seeds 2026` (pool, NC, gate, chọn,
train), `rc-bal-probe --model ConvNeXtTiny`, rồi `evaluate --skip-generative`.

## 7. Lệnh

```bash
dass -c configs/server/isic2016_rc.yaml rc-prepare      # GPU: pool, NC, E_d -> rc_cache.npz
# xác minh rc_nc_review/ -> ghi rc_nc_confirmed.json (nếu có ảnh nghi vấn)
dass -c configs/server/isic2016_rc.yaml rc-search       # GPU: 15 lần train ConvNeXt-T trên val
dass -c configs/server/isic2016_rc.yaml rc-train --model ConvNeXtTiny --seeds 2026
dass -c configs/server/isic2016_rc.yaml evaluate --skip-generative
```

### 5.4ab CI mô tả ΔAP lấy A3 làm trục cho Hình 2 bài TMU-PC (khai báo 17/12/2026, SAU khi xem mọi kết quả test, TRƯỚC khi tính; người dùng yêu cầu; chỉ CPU)

- Mục đích: chỉ để vẽ lại Hình 2 với A3 làm trục. Đây KHÔNG phải kiểm định mới.
- ΔAP = AP(A3_tmu_poolcov) − AP(đối chứng), với đối chứng là A0_random, A1_tmu và A6_dass_rc. Tính cho 3 bộ dữ liệu × 3 backbone.
- Cách tính giống `scripts/paper_tables.py`: dự đoán trung bình qua 3 seed, `paired_bootstrap_auc` phân tầng theo lớp,
  2000 lần, seed 2026, cắt ảnh theo ảnh (không cụm WSI).
- Chỉ báo cáo Δ và CI 95 %. Không dùng p, không Holm, không tuyên bố "có ý nghĩa". Không đổi họ kiểm định đã có.
- Kiểm tra tính đúng: A3 − A6 phải bằng −(A6 − A3) trong `paired_bootstrap.csv`.
- Output: `results/2026-12-17_cdbdb5b/a3_axis_ci.csv` (script `scripts/rc_a3_axis_ci.py`).
- **Kết quả (17/12/2026, mô tả, không hiệu chỉnh):** kiểm tra tính đúng đạt (A3 − A6 = −(A6 − A3), sai khác 0).
  - CI loại 0: A3 > A0 trên PCam ở cả 3 backbone (+0,010 / +0,005 / +0,007); A3 > A1 ở ISIC ConvNeXt-T (+0,028);
    A3 < A1 ở PCam ConvNeXt-T (−0,005). Các ô còn lại CI chứa 0; ISIC và RSNA không có ô A3 vs A0 loại 0.
  - Dùng cho Hình 2 bài TMU-PC (`paper/figures/fig2_forest_a3_{en,vi}.png`); các bài DASS-RC giữ Hình 2 trục A6.

### 5.4ac Bỏ A6 khỏi bài TMU-PC (quyết định 17/12/2026, người dùng; chỉ đổi cách trình bày, không chạy gì thêm)

- Bài TMU-PC (`paper/build_paper_a3*.py`) không còn báo cáo A6: không có trong bảng, hình hay so sánh nào; bỏ Phụ lục A
  (các họ Holm lấy A6 làm trục). Bài còn 10 cách xây dựng, 270 lần huấn luyện; thứ hạng trung bình tính trên 6 biến
  thể có ảnh sinh (A3 2,75; A0 3,59); xếp hạng Recall@0,5 bỏ BL: A3 đứng 1/3/2 trên 9.
- Hình 2 chỉ còn A3 − A0 và A3 − A1 (§5.4ab); Hình 3 chỉ còn ảnh thật, A0, A3.
- Bài vẫn giữ một câu công bố ở mục 4.3: giao thức khai báo trước một biến thể khác (mốc phủ là ảnh thật), biến thể
  đó cho kết quả tương đương, kết quả có trong kho mã; TMU-PC được chọn hậu kiểm; tham số dò cho biến thể đó.
- Không xoá dữ liệu, code hay nhật ký của A6; các họ Holm trong `scripts/paper_tables.py` giữ nguyên.
- **Bổ sung (17/12/2026, người dùng):** README, GUIDE, REPRODUCIBILITY và paper/README không còn mô tả A6; mỗi file giữ
  một câu trỏ tới mục này. Bộ kết quả của bài xuất riêng bằng `scripts/rc_tmu_pc_export.py` vào
  `results/2026-12-17_cdbdb5b/paper_tmu_pc/` (bỏ các dòng A6). Snapshot gốc, METHOD_RC và CHANGELOG giữ nguyên; code
  vẫn chạy A6 (`scripts/reproduce_rc.sh`).

### 5.4ad Nghiên cứu xác nhận TMU-PC: RQ1–RQ5 (khai báo 17/12/2026, TRƯỚC khi viết code, train hay xem bất kỳ kết quả nào của các thí nghiệm dưới đây; người dùng yêu cầu)

Mục đích: trả lời 5 câu hỏi của thuyết minh TMU-PC (H1–H5). Phần A6 không thuộc nghiên cứu này. Mọi thứ dưới đây
khoá tại ngày khai báo; mọi thay đổi sau đó phải ghi thành mục mới kèm ngày và lý do.

**Biến thể mới A5_poolcov (chỉ PC, cho RQ3).** Giống A3_tmu_poolcov nhưng α = 0: lazy greedy chỉ tối đa hoá độ phủ kho
(facility location + λ·log trên ℰ_c, trọng số 1/|ℰ_c|, κ = 1, cùng h). Cùng ℰ_c, cùng ngân sách K_c với A0, A1, A3.

**Thí nghiệm C (xác nhận RQ1–RQ4) — bộ dữ liệu mới ISIC 2020.**
- Nguồn: ISIC 2020 Challenge Training (melanoma = 1, còn lại = 0). Chưa từng dùng trong dự án.
- Tạo tập: giữ mọi ảnh melanoma; lấy ngẫu nhiên ảnh âm sao cho âm : dương = 4 : 1 (gần ISIC 2016), seed 2026. Chia
  theo bệnh nhân (`patient_id`) 70 / 15 / 15 train / val / test, phân tầng theo lớp, seed 2026. Bỏ ảnh trùng theo danh
  sách trùng chính thức của ISIC 2020 (nếu có) và theo NC (Inception-v3, τ = Q0,01) giữa test và train trước khi khoá.
  Ảnh 256 px, cắt viền đen như ISIC 2016. Script tạo tập ghi SHA1 của danh sách file; test được khoá trước khi train GAN.
- GAN và E_d: train mới trên train ISIC 2020, cùng luật với ISIC 2016 (KID-E_d, mọi lớp, max, EMA 0,5, giữ snapshot).
- Tham số TMU-PC: dùng nguyên bộ đã khoá của ISIC 2016 (η = 2, μ = P50, σ = 2, α = 0,25). KHÔNG dò lại.
- Arm: B0, B2, BF, BL, A00, A0, A1, A3, A5; ResNet50 (BN cố định), ConvNeXt-T, Swin-T × seed 2026–2028; cùng batch
  4/4/4/4, cùng số bước, chọn epoch `val_pr_auc`. Test dự đoán đúng một lần sau khi mọi run xong.
- Chỉ số chính: AP lớp 1 trên test. Kiểm định: paired bootstrap ΔAP (2.000 lần, phân tầng, seed 2026) trên dự đoán
  trung bình 3 seed. Họ Holm trong mỗi backbone gồm 7 so sánh: H1 A3 − A0; H2 A3 − A1; H3 A3 − A5; H4 A3 − {B0, B2,
  BF, BL}.
- Luật kết luận (khoá trước): một giả thuyết được ủng hộ nếu Δ > 0 và p_Holm < 0,05 ở ít nhất 2 / 3 backbone; ngược
  lại báo "không được ủng hộ". Báo cáo đầy đủ mọi Δ, CI, kể cả kết quả âm. Phụ: AUROC, Recall / Specificity tại
  ngưỡng max-MCC trên val và tại 0,5 (mô tả, không Holm).

**Thí nghiệm R3 (mô tả RQ3 trên dữ liệu cũ).** Chạy A5 trên ISIC 2016, RSNA, PCam với pool, ℰ_c, tham số và lịch train
hiện có. Test đã bị xem nên chỉ báo cáo ΔAP(A3 − A5) với CI 95 %, không p, không Holm.

**Thí nghiệm R5 (khám phá RQ5) — ISIC 2016, 10 % và 25 % train.**
- Tập con phân tầng của train hiện tại (sau khi tách val), seed 2026, lồng nhau (10 % ⊂ 25 %). Val và test giữ nguyên.
- Train lại GAN và E_d trên đúng tập con (cùng luật), rồi pool, NC, gate, chọn với tham số ISIC 2016 đã khoá.
- Arm: B0, A0, A3; 3 backbone × 3 seed; cùng lịch train. Mức 100 % lấy từ kết quả hiện có.
- Báo cáo ΔAP(A3 − A0) và ΔAP(A3 − B0) với CI 95 % ở 10 %, 25 %, 100 %; không Holm. Test ISIC 2016 đã bị xem ở mức
  100 % nên toàn bộ R5 là khám phá. Nếu GAN ở mức 10 % không hội tụ (KID không giảm trong 3 lần đánh giá liên tiếp đầu)
  thì vẫn chạy và báo cáo, ghi rõ.

**Thứ tự chạy:** R3 (rẻ, chỉ train classifier) → C → R5. Không chạy song song với người dùng khác trên GPU.

### 5.4ae CI và gộp backbone cho Recall ở Specificity 90 %: TMU-PC vs B2, A00 (khai báo 17/12/2026, SAU khi xem Recall mô tả ở Specificity khoá của mọi arm, TRƯỚC khi tính CI; người dùng yêu cầu; chỉ CPU)

- Mục đích: định lượng độ bất định của Recall khi khoá Specificity 90 % trên val, để báo cáo đúng rằng ISIC không đủ cỡ
  mẫu để phân biệt các phương pháp. KHÔNG phải kiểm định mới: không p, không Holm, không tuyên bố "có ý nghĩa".
- Ngưỡng mỗi lần chạy: như §5.4w (`val_threshold`, Specificity val ≥ 0,90), áp một lần lên test.
- So sánh: A3_tmu_poolcov − B2_ros, A3_tmu_poolcov − A00_random_raw; thêm A3 − A0 và A3 − B0 để đối chiếu.
- (a) CI theo ô (bộ dữ liệu × backbone): paired bootstrap trên ảnh test, phân tầng theo lớp, 2.000 lần, seed 2026;
  Δ = trung bình 3 seed của recall(A3) − recall(đối chứng). PCam báo thêm bootstrap theo WSI.
- (b) CI có tính nhiễu của ngưỡng: bootstrap đồng thời ảnh val (chọn lại ngưỡng mỗi lần, phân tầng) và ảnh test;
  cùng chỉ số mẫu val / test cho hai phương pháp so sánh. 1.000 lần, seed 2026.
- (c) Gộp 3 backbone trong mỗi bộ dữ liệu: random-effects DerSimonian–Laird trên Δ và SE từ (a); báo Δ gộp, CI 95 %, τ², I².
  Giới hạn: 3 backbone dùng chung test nên không độc lập (SE gộp có thể bị đánh giá thấp).
- (d) Sai số chuẩn nhị thức lý thuyết của Recall: √(p(1−p)/n₊) với n₊ = số ca dương của test.
- Output: `results/2026-12-17_cdbdb5b/paper_tmu_pc/spec90_ci.csv`, `spec90_meta.csv`
  (script `scripts/rc_spec90_ci.py`). Kết quả dùng cho câu giới hạn về cỡ mẫu ISIC trong bài và tài liệu.
- **Kết quả (17/12/2026, mô tả, không hiệu chỉnh; điểm %):**
  - Sai số chuẩn nhị thức của Recall: ISIC 5,6–5,8 (75 ca dương), RSNA 3,3 (226), PCam 1,0–1,2 (644).
  - ISIC: CI theo ô rộng khoảng ±5–6 điểm (chỉ test) và ±10–15 điểm khi tính cả nhiễu ngưỡng val; Δ đổi dấu giữa
    backbone (A3 − B2: −0,4 / −1,3 / +12,0). Gộp random-effects: A3 − B2 +3,5 [−5,3; +12,2], A3 − A00 +0,2 [−5,3; +5,6],
    A3 − A0 +2,2 [−5,6; +10,1]; I² 66–89 %. Kết luận: ISIC không đủ cỡ mẫu để phân biệt các phương pháp ở chỉ số này.
  - RSNA: A3 − B2 +2,8 [+0,8; +4,7], A3 − A00 +3,5 [+1,5; +5,5] (I² = 0, cả 3 backbone Δ > 0); A3 − A0 −0,1
    [−3,3; +3,0]; A3 − B0 +1,5 [−0,5; +3,6].
  - PCam: A3 − A00 +0,9 [+0,1; +1,7], A3 − A0 +0,8 [+0,3; +1,4]; A3 − B2 +0,4 [−0,3; +1,2]; A3 − B0 +0,3 [−0,3; +0,9].
    Bootstrap theo WSI cho CI tương tự.
  - Giới hạn: SE gộp có thể bị đánh giá thấp (3 backbone chung test); hậu kiểm; RSNA: lợi thế so với B2 / A00 không
    đến từ cách chọn (A3 ≈ A0) mà từ việc thêm ảnh sinh đã lọc.

### 5.4af Metric ưu tiên không bỏ sót bệnh (khai báo 17/12/2026, SAU khi xem mọi kết quả test, TRƯỚC khi tính; người dùng yêu cầu; chỉ CPU)

- Mục đích: mô tả 10 cách xây dựng ở điểm làm việc độ nhạy cao (sàng lọc). Mô tả, hậu kiểm; không p, không Holm.
- Ngưỡng mỗi lần chạy chọn trên VAL: ngưỡng lớn nhất sao cho độ nhạy val ≥ mục tiêu (0,90 và 0,95), áp một lần lên test.
  Báo trên test: độ nhạy đạt được, độ đặc hiệu, số ca dương bỏ sót (FN) / tổng, FNR, NPV, PPV, F2
  (F_β, β = 2). Trung bình 3 seed rồi 3 backbone.
- Thêm Spec@Sens90 / Spec@Sens95 tính trực tiếp trên test (đường ROC, không qua val), để tách nhiễu chuyển ngưỡng.
- Paired bootstrap (test, phân tầng, 2.000 lần, seed 2026) cho Δ độ đặc hiệu tại độ nhạy val ≥ 0,90 giữa A3 và
  {A0, B0, B2, BF, BL}; chỉ CI. Script `scripts/rc_high_sens.py`; output `paper_tmu_pc/high_sens_{runs,summary,ci}.csv`.
- **Kết quả (17/12/2026, mô tả):** ngưỡng chọn trên val cho độ nhạy ≥ 0,90 đạt độ nhạy test 0,89–0,95 ở mọi cách.
  - Spec@Sens90 trên test (đường ROC): A3 cao nhất ở ISIC (0,491) và PCam (0,917); RSNA A00 0,655, A3 0,652 (dải
    0,623–0,655). Spec@Sens95: A3 cao nhất ở ISIC (0,369) và PCam (0,808); RSNA BF / A4 0,498, A3 0,478.
  - Độ đặc hiệu tại ngưỡng val (độ nhạy ≥ 0,90): không cách nào trội nhất quán; chênh giữa các cách ≤ 0,08. Δ spec
    A3 − đối chứng (CI loại 0) đổi dấu theo backbone; một phần do độ nhạy đạt được khác nhau giữa các cách.
  - Số ca bỏ sót trung bình (ngưỡng val, độ nhạy ≥ 0,90): ISIC 3,4–5,8 / 75; RSNA 21–25 / 226; PCam 49–59 / 644
    (A3 49,6; B0 56,1; BF 59,3; A0 48,8). NPV ≥ 0,95 ở mọi cách.
