# Hướng dẫn làm việc: chạy, đồng bộ code, thêm bộ dữ liệu, tổ chức code

## 1. Nơi chạy và vai trò

| Nơi | Vai trò |
|---|---|
| **Server** (`dsserver`, `~/isic-dass`, env `honghanh`) | Nơi chạy chính của DASS-RC: dữ liệu ở `/data/honghanh/datasets/`, kết quả ở `/data/honghanh/results/<bộ>/`. GPU dùng chung một RTX 3090 Ti |
| **GitHub** (`honghanh22/dass-rc`) | Bản code chính thức; Colab lấy code từ đây |
| **Google Colab** (khi GPU server bận) | Chạy job lẻ bằng notebook riêng; dữ liệu đưa lên qua Google Drive, kết quả chép về server để kiểm tra rồi mới vào `predictions/` |

- Code chỉ sửa ở `src/dass/` và `configs/`; notebook không chứa logic, chỉ gọi lệnh `dass`.
- Mỗi job chạy ở nơi khác server phải ghi vào METHOD_RC.md (phần cứng, phiên bản thư viện), trước khi chạy.

Cấu trúc code và cách mở rộng: [ARCHITECTURE.md](ARCHITECTURE.md). Phương pháp và các lần chạy: [GUIDE.md](GUIDE.md),
[METHOD_RC.md](METHOD_RC.md).

## 2. Cấu hình

```
configs/_base_/        siêu tham số dùng chung — MỘT công thức cho mọi bộ dữ liệu
configs/datasets/      chỉ phần phụ thuộc dữ liệu: paths, nguồn, số kênh, tiền xử lý, cách chia
configs/experiments/   thực nghiệm = _base_ + dataset (+ ghi đè); smoke.yaml ghép được với mọi thực nghiệm
```

| Muốn | Cách |
|---|---|
| Đổi một tham số cho một lần chạy | `--set classifier.bn_freeze=true` |
| Tách thư mục kết quả cho ablation | `--tag bnfz` (thêm hậu tố vào `run_tag`) |
| Chạy thử nhanh | thêm `-c configs/experiments/smoke.yaml` |
| Thực nghiệm cố định trong bài | file mới trong `configs/experiments/` với `_base_` trỏ tới thực nghiệm gốc |
## 3. Chạy trên server

```bash
cd ~/isic-dass && conda activate honghanh
bash ~/run_gpu.sh <tên-job> dass -c configs/server/pcam_rc.yaml rc-train --model ConvNeXtTiny --seeds 2026
```

- `run_gpu.sh` chạy job trong tmux, giới hạn 2 giờ và hỏi trước nếu GPU đang có người dùng. Không chạy song song với
  người khác; job dài thì chuỗi lại (job bị dừng sẽ train tiếp từ checkpoint, job đã xong được bỏ qua).
- ResNet50 luôn chạy với `--set classifier.bn_freeze=true --set rc.artefacts_from=base --tag bnfz`.
- Toàn bộ một bộ dữ liệu theo đúng thứ tự: `bash scripts/reproduce_rc.sh isic|rsna|pcam [stage]`.

## 4. Chạy job lẻ trên Colab (khi GPU server bận)

1. Đóng gói dữ liệu cần cho job (file dữ liệu, `checkpoints_<run>/data/` trừ pool nếu job không dùng ảnh sinh, file
   ghi đè đường dẫn) rồi đưa lên Google Drive.
2. Notebook: mount Drive → giải nén vào `/content` → `git clone` repo ở **đúng commit** → `pip install -e .` cùng
   phiên bản thư viện như server (ví dụ `keras-hub==0.32.0`) → `dass -c <config server> -c <file ghi đè> rc-train …`.
3. Sau mỗi job, chép `.npz` và log về Drive (máy ảo Colab mất dữ liệu khi bị ngắt).
4. Đưa file về `/data/honghanh/colab_results_in/` trên server; kiểm tra model / seed / commit / tập test trước khi chép
   vào `results_<run>[_bnfz]/predictions/`.

Trong VS Code: cần extension Jupyter và Google Colab ở phía server; chọn **Select Kernel → Colab → New Colab
Server**. Lưu notebook (Ctrl+S) để output được ghi vào file `.ipynb`.

## 5. Thêm một bộ dữ liệu (nhị phân)

1. Đặt dữ liệu lên Drive theo một trong hai dạng: thư mục theo lớp (`<root>/<lớp>/*`) hoặc thư mục ảnh phẳng + CSV
   nhãn (cột 1 image_id, cột 2 tên lớp hoặc 0/1).
2. Copy `configs/datasets/_template.yaml` → `configs/datasets/<tên>.yaml`, sửa nguồn, lớp, tiền xử lý, cách chia:

   | Cách chia | Cấu hình | Khi nào |
   |---|---|---|
   | `holdout_val` | `val: 0.15` | có tập test riêng |
   | `stratified` | `test: 0.15, val: 0.176` (+ `group_regex`) | một nguồn ảnh, tự tách test (theo bệnh nhân nếu có mã) |
   | `file` | `file: my_split.csv` (`image_id,split`) | cách chia cố định cho trước |

3. Tạo `configs/experiments/<tên>_dass.yaml` (copy `rsna_pneumonia_dass.yaml`, đổi dòng dataset cuối).
4. `dass -c configs/experiments/<tên>_dass.yaml run`. Bộ dữ liệu mới cần GAN mới (`gan_tag` mới).

**Bắt buộc đổi khi copy config của bộ dữ liệu khác** (code tự chặn nếu quên):

| Khoá | Vì sao | Nếu quên |
|---|---|---|
| `data.name` | tên thư mục ổ tạm `/content/local_data/<name>` | `Context` dừng: "data.name đang được dùng cho NGUỒN KHÁC" (không trộn ảnh) |
| `paths.gan_tag` | GAN của bộ dữ liệu khác | dừng: "GAN này được train với data_name / split_sha1 …" (GAN train từ 1.10.1 ghi lại dữ liệu + split) |
| `paths.drive_root`, `paths.run_tag` | thư mục kết quả trên Drive | split đã lưu khác -> dừng ("Cách chia hiện tại khác split đã lưu") |
| `data.split.expected` | split của GAN bộ dữ liệu khác | dừng ("Split khác split tham chiếu") -> xoá dòng này cho bộ dữ liệu mới |

**Nên kiểm tra:**
- `data.classes`: lớp bệnh (thiểu số) = **1**. Sensitivity, precision, PR-AUC, F1 tính cho lớp 1; nếu lớp thiểu số là 0,
  `prepare` in cảnh báo.
- Giao thức classifier (không augmentation, không class weight, chọn epoch theo `val_pr_auc`, `fixed_steps`) không
  ghi đè trong `configs/datasets/`, để mọi bộ dữ liệu cùng giao thức (có test).
- Thêm tên file experiment vào `EXPERIMENTS` trong `tests/unit/test_config.py`, rồi `pytest`.
- `rc.pool_mult` (k = 3) và mọi tham số DASS-RC / E_d **không** được ghi đè trong `configs/datasets/`. Mỗi lớp c có
  pool ⌈3·K_c⌉ ảnh sinh, K_c = số ảnh thật train của lớp.
- Thêm `configs/server/<tên>_rc.yaml` (dataset + `rc_common.yaml`).

**Giới hạn hiện tại:**
- Nguồn hỗ trợ: `folders`, `csv`, `dicom_csv` (nhãn CSV kiểu Kaggle hoặc JSON MD.ai). Định dạng khác (NIfTI, `.npz` kiểu
  MedMNIST, ảnh 3D) cần viết thêm một lớp nguồn trong `data/sources/`.
- `dicom_csv` + `one_per_patient` lấy mã bệnh nhân từ mapping NIH (tên `<8 chữ số>_<số>.png`), tức dành cho dữ liệu gốc
  NIH như RSNA. Bộ DICOM khác cần thêm cách lấy mã bệnh nhân (ví dụ thẻ `PatientID`), nếu không thì không lọc được theo
  bệnh nhân. Với `folders` / `csv`: chia theo bệnh nhân bằng `split.group_regex` nếu tên file có mã bệnh nhân.
- Phân tích nhóm con (`evaluation.subgroup_columns`) cần CSV metadata, hiện chỉ nguồn DICOM ghi ra (`dicom_metadata.csv`).

`data.channels: auto` tự nhận diện ảnh xám / màu; ảnh xám được giữ 1 kênh xuyên suốt.
Đổi cách chia / seed mà giữ `run_tag` → lệnh báo lỗi (kết quả cũ gắn với split cũ). Pipeline chỉ hỗ trợ 2 lớp.

## 6. Khi có một notebook / ý tưởng mới

| Trường hợp | Cách tổ chức |
|---|---|
| Cùng pipeline, khác dữ liệu / cách chia | chỉ thêm YAML (mục 5) |
| Ý tưởng mới trên cùng pipeline | thêm vào đúng tầng (`selection/`, `models/classifiers/`, …) + tham số + test |
| Dự án khác hẳn | repo riêng, dùng lại cấu trúc này |

Notebook cũ: đặt vào `notebooks/archive/`, nhờ Claude chuyển thành module (như đã làm với ISIC v5).

## 7. Đồng bộ code giữa server và Colab

| Cách | Làm thế nào | Ưu / nhược |
|---|---|---|
| **GitHub** (mặc định) | commit + push từ server → notebook `git clone` đúng commit | có lịch sử phiên bản; máy ảo mới vẫn chạy ngay |
| **Upload to Colab** | đặt `REPO_URL = ""`, chuột phải `src` → Upload to Colab | thử nhanh thay đổi chưa push; phải làm lại mỗi server mới |
| **Google Drive for Desktop** | dự án trong thư mục Drive → Colab chạy từ `/content/drive/MyDrive/dass` | tự đồng bộ; Claude đọc được kết quả trên Drive |

Repo: `https://github.com/honghanh22/dass-rc` (public). Chỉ commit / push khi người dùng yêu cầu.

## 8. Đặt tên lần chạy

- `paths.gan_tag`: phiên bản GAN — chỉ đổi khi train GAN mới.
- `paths.run_tag` (+ `--tag`): phiên bản thí nghiệm (split, lựa chọn, classifier).
- Không bao giờ xoá artefact trên Drive; so sánh các lần chạy bằng các `results_<run_tag>/`.

## 9. Lỗi thường gặp

| Lỗi | Nguyên nhân / xử lý |
|---|---|
| `No module named 'google.colab'` | kernel là Python trên máy bạn → Select Kernel → Colab |
| `dass: command not found` / `No module named 'dass'` | chưa chạy cell cài đặt, hoặc upload `src/dass` thay vì `src` → chạy lại cell đó |
| `Lỗi cấu hình: …` | khoá sai / giá trị không hợp lệ — thông báo chỉ rõ khoá nào |
| `Cách chia hiện tại khác split đã lưu` | đổi `data.*` / `seed` mà giữ `run_tag` → dùng `--tag` hoặc `run_tag` mới |
| `Split khác split tham chiếu` | split không trùng split GAN đã train → giữ cấu hình chia, hoặc train GAN mới và bỏ `split.expected` |
| `ChannelMismatchError` khi `sample` | GAN 3 kênh sinh ảnh có màu cho bộ dữ liệu ảnh xám → train GAN 1 kênh (`gan_tag` mới, `dass gan`) |
| `Chưa có rc_cache.npz` / `Chưa khoá tham số` | chạy `rc-prepare` / `rc-search` trước |
| `Unknown preset identifier` (Swin-T) trên Colab | `keras-hub` khác phiên bản server → `pip install "keras-hub==0.32.0"` |
| Hết bộ nhớ GPU | giảm `classifier.batch_size` / `generator.batch`, hoặc GPU lớn hơn |
