# Bản thảo bài báo TMU-PC (A3)

Sinh bản thảo bài báo (Word) và hình từ snapshot kết quả `results/2026-12-17_cdbdb5b/`.

| File | Nội dung |
|---|---|
| `figs.py` | Vẽ 3 hình (quy trình, forest plot ΔAP của RQ, phân bố margin) cho `en` hoặc `vi` vào `figures/` |
| `build_paper_a3.py` / `build_paper_a3_vi.py` | **Bài hiện hành: TMU-PC (A3) làm trọng tâm**, chọn hậu kiểm (METHOD_RC §5.4z); 11 cách xây dựng, Bảng 9 (§5.4aa), Hình 2 trục A3 (§5.4ab) |
| `archive/` | Builder cũ lấy A6 làm chính (`build_paper*.py`, `build_paper_core*.py`), chỉ để tái lập các bản đã lưu trữ |
| `figures/` | Hình PNG 300 dpi đã sinh (`fig2_forest_a3_*` cho bài TMU-PC, `fig2_forest_*` trục A6 cho các bài DASS-RC) |

```bash
python paper/figs.py en && python paper/figs.py vi
python paper/build_paper_a3.py  paper/build/TMU-PC_bai_bao_A3_chinh_EN.docx
python paper/build_paper_a3_vi.py paper/build/TMU-PC_bai_bao_A3_chinh_VI.docx
```

Cần `python-docx` (cài vào môi trường, hoặc `pip install --target paper/pylib python-docx`). `paper/build/` và
`paper/pylib/` không đưa vào git. Một số con số trong phần chữ (kiểm định, chẩn đoán margin, phân tích cùng độ đặc
hiệu) được ghi tay từ METHOD_RC §5.4s–§5.4w; đổi snapshot thì phải đối chiếu lại.
