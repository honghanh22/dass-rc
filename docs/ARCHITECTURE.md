# Kiến trúc

## Các tầng và chiều phụ thuộc

```
                 cli.py ──► pipeline/stages/*  (điều phối, mỗi stage một tiến trình)
                                   │
         ┌──────────────┬──────────┼──────────────┬───────────────┬──────────────┐
         ▼              ▼          ▼              ▼               ▼              ▼
      data/          models/   selection/    evaluation/      analysis/      engine/
  (DATA LOADER)  (BACKBONE)  (SELECTION)    (METRICS)      (chẩn đoán)   (train classifier)
         │              │          │              │               │              │
         └──────────────┴──────────┴──── config/ (schema, loader, Layout) ── utils.py
```

- Tầng dưới **không** import tầng trên. `selection/` và `evaluation/` là numpy thuần, không TF / torch.
- TensorFlow chỉ có trong `data/loaders.py`, `models/encoders`, `engine/`, `analysis/fingerprint.py`
  (import trong hàm). PyTorch chỉ có trong `models/generator/*` và chỉ import trong hàm hoặc ở tiến trình con.
- `config/paths.py` (`Layout`) là nơi duy nhất định nghĩa đường dẫn artefact.

## Ba điểm khác biệt giữa các bộ dữ liệu — đều nằm trong `data/`

| Điểm | Module | Lựa chọn |
|---|---|---|
| Đọc nguồn | `data/sources/` | `csv` (thư mục phẳng + CSV nhãn), `folders` (thư mục theo lớp, `class_dirs` ánh xạ tên), `dicom_csv` (RSNA), `hdf5` (PCam) |
| Tiền xử lý | `data/transforms.py` | `crop_dark_border`, `resize: stretch | pad_square` |
| Chia | `data/splits/` | `holdout_val` (có test riêng), `stratified` (tách test, `group_regex`), `file` |

Mọi thứ khác (GAN, chọn ảnh TMU-PC, classifier, metric) dùng chung 100 %, cùng công thức.

## Số kênh ảnh

`data/image_io.py` là nơi duy nhất đọc / ghi ảnh:

```
ảnh gốc ──detect_channels──► channels (1 | 3)
   │
   ├─ preprocess ─► PNG "L" (1 kênh) | "RGB" (3 kênh)          ← lưu trên đĩa: đúng số kênh gốc
   ├─ GAN dataset (zip) ─► StyleGAN2-ADA train generator 1 | 3 kênh
   ├─ sample ─► ảnh sinh lưu đúng số kênh; GAN 3 kênh + dữ liệu 1 kênh: gộp CHỈ KHI 3 kênh giống hệt (ngược lại dừng)
   └─ mạng pretrain ImageNet / Inception-v3: nhân bản 1 → 3 kênh trên bộ nhớ, ngay trước mạng
```

Không còn bước nào biến đổi ảnh theo từng kênh (nguồn gốc lỗi "ảnh xám có màu" của spectral mitigation, đã loại bỏ).

## Luồng dữ liệu của một thực nghiệm TMU-PC

```
prepare     nguồn ─► raw/ ─► pp{size}_png/ ─► split ─► dataset_card.json
gan         pp train ─► StyleGAN2-ADA (chọn snapshot theo KID trên đặc trưng E_d) ─► best.pkl; E_d ─► Ed_*.weights.h5
rc-prepare  best.pkl ─► pool ⌈3·K_c⌉ cho MỌI lớp ─► NC (Inception-v3) + đặc trưng / logit E_d ─► rc_cache.npz,
            rc_nc_review/ (xác minh thủ công ─► rc_nc_confirmed.json)
rc-search   rc_cache.npz ─► train trên VAL (ConvNeXt-T, seed cố định) ─► rc_params.json (η, μ, σ, α đã khoá)
rc-select   rc_cache.npz + rc_params.json ─► gate m ≥ 0 ─► ℰ_c ─► TMU + độ phủ kho (PC), lazy greedy
            ─► rc_selections/final.json (A3 TMU-PC và các đối chứng A0, A1, A00 cùng ℰ_c, cùng ngân sách K_c)
rc-train    final.json + ảnh thật ─► variants (sampler lớp × nguồn, fixed_steps)
            ─► results_<run>[_bnfz]/predictions/<model>__<method>_k3__s<seed>.npz
bảng        scripts/verify_rc_selection.py (tái lập lựa chọn) + scripts/paper_tables.py (AP, AUC, ngưỡng max-MCC,
            bootstrap + Holm) ─► results/<ngày>_<commit>/
```

Code của TMU-PC: `selection/rc.py` (`tmu`, `greedy_select` với mốc phủ là chính ℰ_c, mã `A3_tmu_poolcov`)
và `pipeline/stages/rc.py`. `rc-poolcov` chạy đối chứng A5 (chỉ độ phủ kho, α = 0; METHOD_RC §5.4ad). Tên lệnh và
thư mục `rc_*` giữ nguyên để không phá artefact đã có.

`rc-train` tự gọi `rc-select` (dùng lại `final.json` nếu dấu vân tay đầu vào trùng). Luồng của pipeline cũ
(`sample` / `select` / `train` / `evaluate` / `report`, DASS 2.0.0) vẫn có trong code; mô tả ở
[legacy/GUIDE.md](legacy/GUIDE.md).

## Mở rộng

| Muốn | Làm |
|---|---|
| Bộ dữ liệu mới (nhị phân) | `configs/datasets/<tên>.yaml` (từ `_template.yaml`) + `configs/experiments/<tên>_dass.yaml` |
| Nguồn dữ liệu kiểu mới | lớp con `DatasetSource` trong `data/sources/` + nhánh trong `build_source` |
| Cách chia mới (k-fold, …) | hàm trong `data/splits/` + nhánh trong `build_split` + loại trong `SPLIT_TYPES` |
| Backbone mới | builder trong `models/classifiers/__init__.py` (`MODEL_BUILDERS`) |
| Cách chọn ảnh mới | hàm trong `selection/rc.py` + tên trong `RC_SELECTION_METHODS` + test; khai báo trong METHOD_RC.md trước khi chạy |
| Baseline theo hàm mất mát | `engine/losses.py` + `RC_LOSS_METHODS` trong `pipeline/stages/rc.py` |
| Phép so sánh bổ sung | thêm cặp vào `scripts/paper_tables.py` (không cần train lại); khai báo trước trong METHOD_RC.md |
| Tham số mới | dataclass trong `config/schema.py` **và** `configs/_base_/*.yaml` (test đối chiếu hai nơi) |
| Stage mới | `pipeline/stages/<tên>.py` + lệnh trong `cli.py` |
