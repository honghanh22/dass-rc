import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / 'pylib'))  # python-docx, nếu cài bằng pip --target
import pandas as pd
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

HERE = Path(__file__).resolve().parent.parent  # paper/ (file nằm trong paper/archive/)
FIG = HERE / 'figures'
SNAP = str(HERE.parent / 'results' / '2026-12-17_cdbdb5b')
OUT = sys.argv[1] if len(sys.argv) > 1 else str(HERE / 'build' / 'DASS-RC_bai_bao_hoi_nghi_ban_tieng_Viet.docx')
(HERE / 'build').mkdir(exist_ok=True)
s = pd.read_csv(f'{SNAP}/summary.csv'); s['m'] = s.method.str.split('_').str[0]
assert s.groupby(['dataset', 'm']).size().eq(3).all()
G = s.groupby(['dataset', 'm']).mean(numeric_only=True)
DS = ['ISIC', 'RSNA', 'PCam']
ORDER = ['B0', 'B2', 'BF', 'BL', 'A00', 'A0', 'A1', 'A2', 'A3', 'A4', 'A6']
f3 = lambda v: f'{v:.3f}'
f1 = lambda v: f'{v*100:.1f}'

F = 'Times New Roman'
doc = Document()
for sec in doc.sections:
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(2.2); sec.left_margin = sec.right_margin = Cm(2.2)
def setfont(style, size, bold=None, italic=None):
    st = doc.styles[style]; st.font.name = F; st.font.size = Pt(size); st.font.color.rgb = RGBColor(0, 0, 0)
    if bold is not None: st.font.bold = bold
    if italic is not None: st.font.italic = italic
    rpr = st.element.get_or_add_rPr(); rf = rpr.find(qn('w:rFonts'))
    if rf is None: rf = OxmlElement('w:rFonts'); rpr.append(rf)
    for a in ('w:ascii', 'w:hAnsi', 'w:cs', 'w:eastAsia'): rf.set(qn(a), F)
    for a in ('w:asciiTheme', 'w:hAnsiTheme', 'w:cstheme', 'w:eastAsiaTheme'):
        if rf.get(qn(a)) is not None: del rf.attrib[qn(a)]
setfont('Normal', 11); setfont('Title', 16, True); setfont('Heading 1', 12.5, True, False)
setfont('Heading 2', 11, True, True); setfont('List Bullet', 11); setfont('Caption', 9.5, False, False)
for h, (b, a) in {'Heading 1': (12, 4), 'Heading 2': (8, 3)}.items():
    pf = doc.styles[h].paragraph_format; pf.space_before = Pt(b); pf.space_after = Pt(a); pf.keep_with_next = True
pf = doc.styles['Normal'].paragraph_format; pf.space_after = Pt(4); pf.line_spacing = 1.08

def para(text, size=None, italic=False, bold=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, style=None):
    p = doc.add_paragraph(style=style)
    for t, b in (text if isinstance(text, list) else [(text, bold)]):
        r = p.add_run(t); r.bold = b; r.italic = italic
        if size: r.font.size = Pt(size)
    p.alignment = align
    return p
def eq(t):
    para(t, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
bullet = lambda t: para(t if isinstance(t, list) else [(t, False)], style='List Bullet', align=WD_ALIGN_PARAGRAPH.LEFT)
H = doc.add_heading
NT = [0]; NF = [0]
def caption(kind, text, before=True):
    c = NT if kind == 'Table' else NF; c[0] += 1
    p = doc.add_paragraph(style='Caption'); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r = p.add_run(f'{kind} {c[0]}. '); r.bold = True; p.add_run(text)
    if kind == 'Table': p.paragraph_format.keep_with_next = True
def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement('w:shd')
    sh.set(qn('w:val'), 'clear'); sh.set(qn('w:color'), 'auto'); sh.set(qn('w:fill'), fill); tcPr.append(sh)
def table(cap, head, rows, widths, bold=set(), hl_rows=set(), size=9, left_cols=(0,)):
    caption('Table', cap)
    t = doc.add_table(rows=1 + len(rows), cols=len(head)); t.style = 'Table Grid'
    t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    for j, gc in enumerate(t._tbl.tblGrid.findall(qn('w:gridCol'))): gc.set(qn('w:w'), str(int(widths[j] * 567)))
    for i, row in enumerate([head] + rows):
        trPr = t.rows[i]._tr.get_or_add_trPr(); trPr.append(OxmlElement('w:cantSplit'))
        if i == 0: trPr.append(OxmlElement('w:tblHeader'))
        for j, v in enumerate(row):
            c = t.cell(i, j); c.width = Cm(widths[j]); c.text = ''
            p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (j in left_cols) else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(v)); r.font.size = Pt(size); r.bold = (i == 0) or ((i - 1, j) in bold)
            if i == 0: shade(c, 'E7ECF4')
            elif (i - 1) in hl_rows: shade(c, 'FFF5D6')
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
def figure(path, width, cap):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(path, width=Cm(width)); caption('Figure', cap)

f3 = lambda v: f'{v:.3f}'.replace('.', ',')
f1 = lambda v: f'{v*100:.1f}'.replace('.', ',')
def caption(kind, text, before=True):
    c = NT if kind == 'Bảng' else NF; c[0] += 1
    p = doc.add_paragraph(style='Caption'); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r = p.add_run(f'{kind} {c[0]}. '); r.bold = True; p.add_run(text)
    if kind == 'Bảng': p.paragraph_format.keep_with_next = True
def table(cap, head, rows, widths, bold=set(), hl_rows=set(), size=9, left_cols=(0,)):
    caption('Bảng', cap)
    t = doc.add_table(rows=1 + len(rows), cols=len(head)); t.style = 'Table Grid'
    t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    for j, gc in enumerate(t._tbl.tblGrid.findall(qn('w:gridCol'))): gc.set(qn('w:w'), str(int(widths[j] * 567)))
    for i, row in enumerate([head] + rows):
        trPr = t.rows[i]._tr.get_or_add_trPr(); trPr.append(OxmlElement('w:cantSplit'))
        if i == 0: trPr.append(OxmlElement('w:tblHeader'))
        for j, v in enumerate(row):
            c = t.cell(i, j); c.width = Cm(widths[j]); c.text = ''
            p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (j in left_cols) else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(v)); r.font.size = Pt(size); r.bold = (i == 0) or ((i - 1, j) in bold)
            if i == 0: shade(c, 'E7ECF4')
            elif (i - 1) in hl_rows: shade(c, 'FFF5D6')
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
def figure(path, width, cap):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(path, width=Cm(width)); caption('Hình', cap)

# ---------------- tiêu đề ----------------
t = doc.add_paragraph(style='Title'); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
t.add_run('Chọn lọc có chủ đích ảnh sinh từ GAN có giúp phân loại ảnh y tế mất cân bằng? '
          'Một so sánh có kiểm soát trên ba bộ dữ liệu')
para('[Tên tác giả và đơn vị — cần bổ sung]', italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
para([('Tóm tắt. ', True), (
    'GAN có điều kiện thường được dùng để bổ sung ảnh cho lớp thiểu số trong phân loại ảnh y tế, và nhiều nghiên cứu '
    'lọc hoặc chọn ảnh sinh trước khi huấn luyện. Tuy nhiên, câu hỏi liệu một luật chọn có chủ đích có tốt hơn việc lấy '
    'ngẫu nhiên các ảnh sinh đã qua lọc hay không hiếm khi được kiểm tra trong điều kiện có kiểm soát. Chúng tôi so sánh '
    'mười một cách xây dựng tập huấn luyện trên ba bài toán nhị phân mất cân bằng (soi da ISIC 2016, X-quang ngực RSNA '
    'Pneumonia và tập con 6 : 1 của PatchCamelyon mô bệnh học), với ba backbone (ResNet50, ConvNeXt-T, Swin-T) và ba '
    'seed (297 lần huấn luyện). Mọi biến thể có ảnh sinh dùng chung bộ sinh (snapshot chọn theo KID từng lớp so với ảnh '
    'thật của tập train), pool ứng viên, bộ lọc gần trùng, cổng margin, bộ lấy mẫu và số bước cập nhật; chúng chỉ khác '
    'nhau ở luật chọn: ngẫu nhiên, tiện ích theo margin mục tiêu (TMU), độ phủ ảnh thật (RDC), kết hợp hai thành phần '
    '(DASS-RC), độ phủ đo trên chính pool ảnh sinh, hoặc margin lớn nhất. Với chỉ số chính khai báo trước là average '
    'precision (AP), không có so sánh nào trong 27 so sánh giữa DASS-RC và các biến thể ablation có ý nghĩa sau hiệu '
    'chỉnh Holm, và DASS-RC không vượt ổn định việc chọn ngẫu nhiên từ cùng tập ứng viên đã lọc. Phân tích margin cho '
    'thấy cổng và TMU dồn ảnh được chọn vào một dải margin hẹp, trong khi chọn ngẫu nhiên giữ được phân bố rộng hơn của '
    'ảnh thật. Tại ngưỡng mặc định 0,5, mọi cách cân bằng lớp đều đổi độ đặc hiệu lấy độ nhạy; khi cố định độ đặc hiệu '
    'trên tập val, chênh lệch độ nhạy giữa các phương pháp chỉ còn 1–4 điểm phần trăm.', False)])
para([('Từ khoá: ', True), ('dữ liệu tổng hợp, GAN, chọn lọc dữ liệu, mất cân bằng lớp, phân loại ảnh y tế', False)],
     align=WD_ALIGN_PARAGRAPH.LEFT)

# ---------------- 1 ----------------
H('1  Giới thiệu', 1)
para('Dữ liệu phân loại ảnh y tế thường mất cân bằng: các phát hiện dương tính như u hắc tố, viêm phổi hay mô di căn '
     'hiếm hơn nhiều so với ca âm tính. GAN có điều kiện như StyleGAN2-ADA [1] có thể sinh thêm ảnh cho từng lớp, và '
     'tăng cường bằng ảnh sinh đã được báo cáo là cải thiện classifier trong một số thiết lập [3] nhưng không cải thiện '
     'trong các thiết lập khác [4, 9]. Vì chất lượng ảnh sinh không đồng đều, một hướng nghiên cứu lọc hoặc chọn ảnh '
     'trước khi huấn luyện, dựa trên độ tin cậy của classifier, khoảng cách đặc trưng tới dữ liệu thật, học tăng cường '
     'hoặc độ tương đồng với lớp đối lập [5–8].')
para('Hai câu hỏi ít khi được tách bạch trong các nghiên cứu này. Thứ nhất, lợi ích đến từ việc loại bỏ ảnh kém bao '
     'nhiêu, và từ việc chọn trong số ảnh tốt còn lại bao nhiêu? Thứ hai, một luật chọn được thiết kế theo độ khó và độ '
     'phủ có tốt hơn việc rút ngẫu nhiên từ cùng tập ứng viên đã lọc hay không, khi mọi yếu tố khác, kể cả số bước cập '
     'nhật, được giữ cố định? Chúng tôi trả lời hai câu hỏi này bằng một so sánh có kiểm soát, trong đó mọi biến thể có '
     'ảnh sinh dùng chung bộ sinh, pool ứng viên, bộ lọc, ngân sách, bộ lấy mẫu và lịch tối ưu.')
para('Chúng tôi nghiên cứu DASS-RC, một luật chọn kết hợp tiện ích theo margin mục tiêu (TMU), ưu tiên ảnh có margin '
     'điển hình thay vì cực trị, với độ phủ ảnh thật (RDC), một hàm mục tiêu facility location thưởng cho việc phủ mọi '
     'ảnh thật của lớp. Chúng tôi so sánh DASS-RC với chọn ngẫu nhiên, các biến thể ablation và các baseline dựa trên '
     'hàm mất mát hoặc lấy mẫu lại. Đóng góp của bài báo gồm:')
bullet('Một benchmark có kiểm soát gồm mười một cách xây dựng tập huấn luyện trên ba bài toán ảnh y tế mất cân bằng, '
       'ba backbone và ba seed, với chỉ số chính khai báo trước, kiểm định paired bootstrap hiệu chỉnh Holm và lấy mẫu '
       'lại theo cụm (lam kính) cho mô bệnh học.')
bullet('Một cách tách tác dụng của ảnh sinh thành phần lọc (bộ sinh, ảnh gần trùng, cổng margin) và phần chọn, cho thấy '
       'chọn có chủ đích không vượt ổn định chọn ngẫu nhiên sau khi đã lọc.')
bullet('Một chẩn đoán phân bố margin giải thích kết quả trên, và một phân tích cho thấy chênh lệch độ nhạy ở ngưỡng '
       '0,5 chủ yếu phản ánh sự dịch ngưỡng do cân bằng lớp.')

# ---------------- 2 ----------------
H('2  Nghiên cứu liên quan', 1)
para([('Tăng cường dữ liệu mất cân bằng bằng GAN. ', True), (
    'BAGAN [2] khởi tạo GAN bằng autoencoder và điều kiện hoá không gian ẩn theo lớp để sinh ảnh lớp thiểu số. Trong '
    'ảnh y tế, Frid-Adar và cộng sự [3] thêm tổn thương gan sinh bằng GAN vào một tập CT nhỏ và báo cáo độ nhạy, độ '
    'đặc hiệu cao hơn so với chỉ dùng augmentation cổ điển. Bissoto và cộng sự [4] tổng quan tăng cường bằng GAN cho '
    'tổn thương da và nhận thấy lợi ích không ổn định khi thiết kế thí nghiệm cẩn thận. Xing và cộng sự [9] cho thấy '
    'ảnh sinh trung thực hoặc đẹp mắt hơn không nhất thiết hữu ích hơn cho huấn luyện. StyleGAN2-ADA [1] cho phép huấn '
    'luyện GAN với ít dữ liệu và là bộ sinh dùng trong nghiên cứu này.', False)])
para([('Chọn lọc ảnh sinh. ', True), (
    'Xue và cộng sự [5] và HistoGAN [6] lọc ảnh sinh mô bệnh học theo độ tin cậy của classifier và khoảng cách đặc trưng '
    'tới tâm lớp của ảnh thật. Ye và cộng sự [7] học chính sách chọn ảnh bằng học tăng cường. CosSIF [8] lọc ảnh sinh '
    'theo độ tương đồng cosine với lớp đối lập khi các lớp khó phân biệt. Cổng margin và TMU của chúng tôi gần với lọc '
    'theo độ tin cậy; RDC thay khoảng cách tới tâm lớp bằng độ phủ từng ảnh thật.', False)])
para([('Phát hiện ngoại lai và độ phủ. ', True), (
    'One-Class SVM [10] ước lượng miền hỗ trợ của phân bố và có thể loại mẫu nằm ngoài phân bố. Facility location là hàm '
    'submodular đơn điệu, nên thuật toán tham lam đạt tỉ lệ xấp xỉ (1 − 1/e) [11]; các hàm này được dùng rộng rãi để chọn '
    'tập con dữ liệu [12].', False)])
para([('Cân bằng ở mức hàm mất mát. ', True), (
    'Focal loss [13] giảm trọng số mẫu dễ và logit adjustment [14] dịch logit theo tần suất lớp; cả hai được dùng làm '
    'baseline.', False)])

# ---------------- 3 ----------------
H('3  Phương pháp', 1)
figure(str(FIG / 'fig1_pipeline_vi.png'), 15.5, 'Quy trình chung của mọi biến thể có ảnh sinh. Màu thể hiện ba tầng lọc: bộ sinh '
       '(chọn snapshot), từng ảnh (lọc gần trùng và cổng margin) và tập con (luật chọn). Các biến thể chỉ khác nhau ở '
       'luật chọn.')
H('3.1  Sinh ảnh và lọc', 2)
para('Với mỗi lớp c có N_c ảnh thật trong tập train, đặt ngân sách K_c = N_c và sinh pool ⌈3K_c⌉ ảnh bằng '
     'StyleGAN2-ADA có điều kiện. Ảnh sinh được thêm vào cả hai lớp, nên tỉ lệ lớp của tập huấn luyện không đổi trong '
     'khi số ảnh tăng gấp đôi; bộ lấy mẫu lớp × nguồn (mục 4.2) cân bằng lớp trong từng batch. Như vậy việc lọc diễn ra '
     'ở ba tầng: bộ sinh (chọn snapshot, mục 4.2), từng ảnh (NC và cổng) và tập con được chọn (luật chọn).')
para([('Lọc gần trùng (NC). ', True), (
    'Dùng đặc trưng Inception-v3 của mạng đo StyleGAN2-ADA, gọi d_i là khoảng cách từ ảnh thật i tới ảnh thật gần nhất '
    'khác nó và τ = Q_0,01({d_i}). Ảnh sinh trùng pixel với ảnh train bị loại; ảnh cách ảnh train dưới τ được đánh dấu '
    'để kiểm tra thủ công; trong pool, giữa các ảnh cách nhau dưới τ chỉ giữ ảnh có chỉ số nhỏ hơn.', False)])
para([('Cổng margin. ', True), (
    'Bộ mã hoá E_d (DenseNet121 huấn luyện trên ảnh thật của tập train) cho logit z. Margin theo lớp là m_1 = z với lớp '
    'dương và m_0 = −z với lớp âm. Chỉ giữ ảnh có m_c ≥ 0, tức ảnh mà E_d xếp vào đúng lớp được yêu cầu khi sinh. Tập '
    'còn lại là tập ứng viên ℰ_c.', False)])
H('3.2  Các luật chọn', 2)
para([('Tiện ích theo margin mục tiêu (TMU). ', True), (
    'Margin được chuẩn hoá theo thống kê của ảnh thật lớp c trong tập train, m̄ = (m − a_c)/max(b_c, ε), và chấm '
    'điểm bởi', False)])
eq('T(m̄) = exp(−(m̄ − μ)² / 2σ²),')
para('trong đó μ là một phân vị của m̄ trên các ảnh thật có m > 0. TMU ưu tiên ảnh có margin điển hình và giảm điểm '
     'cả ảnh quá dễ lẫn ảnh sát biên quyết định.')
para([('Độ phủ ảnh thật (RDC). ', True), (
    'Với embedding E_d chuẩn hoá L2 và nhân Gauss κ(x, q) = exp(−‖x − q‖² / 2h²), trong đó h bằng η nhân trung vị '
    'khoảng cách giữa các cặp ảnh thật cùng lớp, độ phủ của tập chọn U là', False)])
eq('C(U) = (1/N_c) Σ_x [ max_{q∈U} κ(x, q) + λ log(1 + Σ_{q∈U} κ(x, q)) ],  λ = 0,01,')
para('với x chạy trên các ảnh thật lớp c của tập train. Số hạng facility location thưởng cho việc mỗi ảnh thật có ít '
     'nhất một ảnh chọn ở gần; số hạng logarit định hướng việc chọn khi số hạng đầu đã bão hoà.')
para([('DASS-RC. ', True), ('Hàm mục tiêu kết hợp', False)])
eq('F(U) = (α/K) Σ_{q∈U} T(q) + (1 − α) C(U)')
para('là tổng các hàm submodular đơn điệu và được tối đa hoá bằng lazy greedy chính xác với ngân sách K_c. Các siêu '
     'tham số (η, μ, σ, α) được dò tuần tự trên tập val với ConvNeXt-T và một seed, rồi khoá cho từng bộ dữ liệu '
     '(Bảng 2).')
table('Các cách xây dựng tập huấn luyện. Mọi biến thể A dùng cùng tập ứng viên đã lọc ℰ_c (trừ A00) và cùng ngân sách '
      'K_c = N_c mỗi lớp.', ['Mã', 'Cách xây dựng', 'Vai trò'],
      [['B0', 'Chỉ ảnh thật, giữ mất cân bằng', 'mốc tham chiếu'],
       ['B2', 'Lặp ngẫu nhiên lớp thiểu số đến 1 : 1', 'baseline lấy mẫu lại'],
       ['BF', 'Focal loss, γ = 2', 'baseline hàm mất mát'], ['BL', 'Logit adjustment, τ = 1', 'baseline hàm mất mát'],
       ['A00', 'Ngẫu nhiên từ pool thô (không NC, không cổng)', 'tác dụng của lọc'],
       ['A0', 'Ngẫu nhiên từ ℰ_c', 'mốc chọn ngẫu nhiên'],
       ['A1', 'Top-K theo TMU', 'ablation: bỏ RDC'], ['A2', 'Chỉ RDC (α = 0)', 'ablation: bỏ TMU'],
       ['A3', 'TMU + độ phủ đo trên ℰ_c thay vì ảnh thật', 'ablation: mốc độ phủ'],
       ['A4', 'Margin lớn nhất + RDC', 'ablation: margin mục tiêu'],
       ['A6', 'DASS-RC: TMU + RDC', 'luật được nghiên cứu']], [1.3, 9.0, 5.3], hl_rows={10})
table('Siêu tham số DASS-RC đã khoá (chọn trên tập val).', ['Bộ dữ liệu', 'η', 'μ (phân vị)', 'σ', 'α'],
      [['ISIC 2016', '2', '50', '2', '0,25'], ['RSNA', '0,5', '50', '1', '0,5'], ['PCam', '0,5', '75', '1', '0,5']],
      [3.0, 2.0, 3.0, 2.0, 2.0])

# ---------------- 4 ----------------
H('4  Thiết lập thí nghiệm', 1)
H('4.1  Bộ dữ liệu', 2)
table('Bộ dữ liệu và kích thước các tập (âm / dương).', ['Bộ dữ liệu', 'Loại ảnh', 'Cỡ (px)', 'Train', 'Val', 'Test',
                                                         'Đơn vị'],
      [['ISIC 2016 [15]', 'Soi da, RGB', '256', '618 / 148', '109 / 25', '304 / 75', 'ảnh'],
       ['RSNA Pneumonia [16]', 'X-quang ngực, 1 kênh', '256', '7.522 / 1.059', '1.606 / 226', '1.610 / 226',
        'bệnh nhân'],
       ['PCam, tập con 6 : 1 [17]', 'Mô bệnh học H&E', '128', '18.012 / 3.002', '3.864 / 644', '3.864 / 644',
        'lam kính (WSI)']], [3.2, 3.0, 1.5, 2.4, 2.1, 2.1, 1.6])
para('ISIC 2016 dùng tập test chính thức của cuộc thi (379 ảnh); tập val được tách từ dữ liệu train chính thức. RSNA có '
     'một ảnh cho mỗi bệnh nhân. Với PCam, chúng tôi gộp các split chính thức, bỏ ảnh trùng và ảnh nền, chia theo lam '
     'kính (WSI) theo tỉ lệ 70 / 15 / 15 % và giảm số ảnh âm về tỉ lệ 6 : 1; tập test gồm patch từ 94 WSI. Tập val và '
     'test chỉ gồm ảnh thật.')
H('4.2  Bộ sinh, bộ mã hoá và classifier', 2)
para([('Huấn luyện bộ sinh và chọn snapshot. ', True), (
    'Mỗi bộ dữ liệu huấn luyện một StyleGAN2-ADA có điều kiện [1], chỉ trên ảnh thật của tập train (cấu hình paper256, '
    'batch 16, trọng số R1 γ = 1, mục tiêu augmentation thích nghi 0,6; tắt lật ngang với X-quang ngực vì giải phẫu '
    'không đối xứng trái – phải). Thay vì lấy checkpoint cuối, chúng tôi lọc chính bộ sinh bằng cách chọn snapshot giống '
    'dữ liệu thật nhất. Cứ mỗi 100 kimg, sinh 1.000 ảnh mỗi lớp (3.000 với PCam) và tính kernel inception distance '
    '(KID; 50 tập con) giữa ảnh sinh và ảnh thật của tập train cùng lớp, trong không gian đặc trưng của bộ mã hoá E_d '
    '(mục 3.1), theo cách dùng đặc trưng chuyên miền của HistoGAN [6]. KID được dùng thay FID vì không chệch khi ít mẫu '
    '(ISIC chỉ có 148 ảnh ác tính). Điểm của snapshot là KID của lớp kém nhất (lấy max theo lớp), vì cả hai lớp đều được '
    'thêm ảnh sinh nên đều phải được mô hình hoá tốt; điểm được làm mượt bằng trung bình trượt mũ (α = 0,5). Huấn luyện '
    'dừng sớm khi điểm đã làm mượt không giảm được ít nhất 2 % trong 5 snapshot liên tiếp, sau tối thiểu 400 kimg, và '
    'giữ snapshot tốt nhất. Tập val và test không bao giờ được dùng để chọn snapshot.', False)])
table('Snapshot bộ sinh được chọn (KID trên đặc trưng E_d so với ảnh thật tập train; càng thấp càng tốt).',
      ['Bộ dữ liệu', 'Đã train (kimg)', 'Chọn (kimg)', 'KID lớp âm', 'KID lớp dương', 'Lý do dừng'],
      [['ISIC 2016', '3.000', '2.600', '0,118', '0,115', 'chạm trần 3.000 kimg'],
       ['RSNA', '3.800', '3.300', '0,025', '0,027', 'dừng sớm (trần nâng 3.000 → 4.500)'],
       ['PCam', '1.300', '800', '1,474', '0,058', 'dừng sớm']], [2.4, 2.2, 2.2, 2.1, 2.1, 5.0])
para('Với RSNA, snapshot tốt nhất trùng đúng trần ban đầu 3.000 kimg, nên trần được nâng lên 4.500 kimg với luật chọn '
     'giữ nguyên; sau đó huấn luyện dừng sớm. Với PCam, luật được đổi từ FID sang KID trên không gian E_d sau khi huấn '
     'luyện GAN nhưng trước mọi kết quả classifier, vì FID dao động mạnh giữa các snapshot gần như giống nhau; mọi '
     'snapshot được chấm lại. Giá trị KID không so sánh được giữa các bộ dữ liệu vì E_d khác nhau. Ảnh ứng viên được '
     'sinh từ snapshot đã chọn với truncation ψ = 1 (không cắt) và seed cố định.')
para('Classifier là ResNet50 [18] (cố định thống kê batch normalisation), ConvNeXt-T [19] và Swin-T [20] tiền huấn '
     'luyện trên ImageNet, mỗi mạng có head gồm global average pooling, dropout 0,3 và lớp dense. Huấn luyện gồm 5 epoch '
     'cho head (learning rate 1e-3) rồi tối đa 30 epoch fine-tune (1e-5), batch 16, dừng sớm với patience 8, và chọn '
     'checkpoint theo AP trên tập val. Mọi cách xây dựng dùng cùng số bước cập nhật mỗi epoch (⌈số ảnh thật train / 16⌉), '
     'không augmentation và không trọng số lớp. Các biến thể có ảnh sinh dùng bộ lấy mẫu lớp × nguồn: mỗi batch gồm 4 '
     'ảnh thật âm, 4 ảnh sinh âm, 4 ảnh thật dương và 4 ảnh sinh dương. Mỗi cấu hình huấn luyện với seed 2026, 2027 và '
     '2028.')
H('4.3  Đánh giá và thống kê', 2)
para('Chỉ số chính khai báo trước là AP của lớp dương trên tập test, tập này chỉ được dự đoán một lần. Chúng tôi cũng '
     'báo cáo diện tích dưới đường ROC (AUROC) và, tại ngưỡng mặc định 0,5, độ nhạy (recall), độ đặc hiệu, F1 và hệ số '
     'tương quan Matthews (MCC). Chênh lệch AP được kiểm định bằng paired bootstrap phân tầng theo lớp (2.000 lần lấy '
     'mẫu) trên dự đoán trung bình 3 seed, riêng cho từng bộ dữ liệu × backbone, với hiệu chỉnh Holm trong ba họ khai báo '
     'trước: câu hỏi nghiên cứu (A6 so với A1, A3, A4), baseline (A6 so với A0, B0, B2, BF, BL) và một họ hậu kiểm có '
     'A00. Với PCam, chúng tôi lấy mẫu lại thêm theo lam kính. Việc báo cáo chỉ số tại ngưỡng 0,5 và phân tích ở cùng '
     'độ đặc hiệu được bổ sung sau khi đã xem kết quả chính và mang tính khám phá.')

# ---------------- 5 ----------------
H('5  Kết quả', 1)
H('5.1  Chỉ số chính', 2)
rows = []; bold = set(); hl = set()
best = {ds: G.loc[ds].ap_mean.idxmax() for ds in DS}; besta = {ds: G.loc[ds].roc_auc_mean.idxmax() for ds in DS}
for i, m in enumerate(ORDER):
    r = [m]
    for j, ds in enumerate(DS):
        r += [f3(G.loc[(ds, m), 'ap_mean']), f3(G.loc[(ds, m), 'roc_auc_mean'])]
        if best[ds] == m: bold.add((i, 1 + 2 * j))
        if besta[ds] == m: bold.add((i, 2 + 2 * j))
    rows.append(r)
    if m == 'A6': hl.add(i)
table('AP và AUROC trên tập test, trung bình 3 backbone × 3 seed. In đậm: giá trị tốt nhất mỗi cột.',
      ['Mã', 'ISIC AP', 'ISIC AUROC', 'RSNA AP', 'RSNA AUROC', 'PCam AP', 'PCam AUROC'], rows,
      [1.4, 2.4, 2.4, 2.4, 2.4, 2.4, 2.4], bold=bold, hl_rows=hl)
para('Bảng 5 cho thấy chênh lệch giữa các cách xây dựng nhỏ so với chênh lệch giữa các bộ dữ liệu. Trên ISIC, mọi biến '
     'thể có ảnh sinh đã lọc đều vượt B0 về AP (0,601–0,628 so với 0,594), trong khi biến thể pool thô A00 ngang B0. Trên '
     'RSNA và PCam, hai baseline hàm mất mát BF và BL đạt AP cao nhất và không biến thể ảnh sinh nào vượt B0 quá 0,001 '
     'tính trung bình. Để tham khảo, AP cao nhất trên bảng xếp hạng chính thức ISIC 2016 là 0,640 [15]; các mô hình của '
     'chúng tôi được huấn luyện trên 766 ảnh và không dùng augmentation.')
table('Kiểm định paired bootstrap AP có hiệu chỉnh Holm (theo ảnh; 9 ô bộ dữ liệu × backbone).',
      ['Họ', 'Số so sánh', 'Có ý nghĩa (p_Holm < 0,05)'],
      [['Câu hỏi nghiên cứu: A6 so với A1, A3, A4', '27', '0 (p_Holm nhỏ nhất = 0,26)'],
       ['Baseline: A6 so với A0, B0, B2, BF, BL', '45', '7: A6 < B0, BF, BL (RSNA, ResNet50); A6 > A0, A6 > B2 '
        '(PCam, ResNet50); A6 > A0, A6 < BF (PCam, ConvNeXt-T)'],
       ['Hậu kiểm: A6 so với A00, A0 so với A00', '18', '2: A0 > A00 (ISIC, ConvNeXt-T); A6 > A00 (PCam, Swin-T)']],
      [5.5, 2.4, 8.2])
figure(str(FIG / 'fig2_forest_vi.png'), 16, 'Chênh lệch AP trên tập test giữa DASS-RC (A6) và ba biến thể ablation theo từng bộ dữ '
       'liệu và backbone (paired bootstrap, CI 95 %, dự đoán trung bình 3 seed). Mọi khoảng tin cậy đều chứa 0.')
para('Không so sánh nào trong 27 so sánh của câu hỏi nghiên cứu có ý nghĩa (Bảng 6, Hình 2): thêm độ phủ vào TMU (A6 so '
     'với A1), đo độ phủ trên ảnh thật thay vì ảnh sinh (A6 so với A3) và nhắm margin điển hình thay vì margin lớn nhất '
     '(A6 so với A4) đều không tạo thay đổi AP phát hiện được. Trong các so sánh với baseline, các khác biệt có ý nghĩa '
     'không cùng chiều giữa các bộ dữ liệu. Khi lấy mẫu lại PCam theo lam kính, chỉ còn A6 > A0 ở ResNet50 có ý nghĩa '
     '(p_Holm = 0,010). Loại ba ảnh test ISIC trùng pixel với ảnh train giữ nguyên 28/30 kết luận trên ISIC.')
H('5.2  Độ nhạy tại ngưỡng mặc định', 2)
R = s.groupby(['dataset', 'm'])[['sensitivity_t05_mean', 'specificity_t05_mean', 'f1_t05_mean', 'mcc_t05_mean']].mean()
rows = []; hl = set()
for i, m in enumerate(ORDER):
    rows.append([m] + [f'{f1(R.loc[(ds, m), "sensitivity_t05_mean"])} / {f1(R.loc[(ds, m), "specificity_t05_mean"])}'
                       for ds in DS])
    if m == 'A6': hl.add(i)
table('Độ nhạy / độ đặc hiệu (%) tại ngưỡng 0,5, trung bình theo backbone và seed (khám phá).',
      ['Mã', 'ISIC', 'RSNA', 'PCam'], rows, [1.6, 4.0, 4.0, 4.0], hl_rows=hl)
para('Tại ngưỡng 0,5 (Bảng 7), mọi cách cân bằng lớp đều tăng độ nhạy so với B0 nhưng giảm độ đặc hiệu. DASS-RC xếp '
     'thứ 3, 8 và 2 trong mười phương pháp về độ nhạy trên ISIC, RSNA và PCam (không xếp BL vì BL dự đoán bằng logit '
     'chưa điều chỉnh). Trên RSNA, lặp mẫu (B2) đạt độ nhạy 71,5 % so với 59,5 % của A6, nhưng độ đặc hiệu là 81,2 % '
     'so với 87,5 %. Để tách khả năng phân biệt khỏi việc dịch ngưỡng, chúng tôi khoá ngưỡng trên tập val sao cho độ đặc '
     'hiệu đạt 90 % hoặc 95 % rồi áp lên tập test một lần. Theo cách này, chênh lệch độ nhạy giữa các phương pháp chỉ '
     'còn 1–4 điểm phần trăm; A6 so với A0 là +1,2, −1,9 và +1,0 điểm ở độ đặc hiệu 90 % trên ISIC, RSNA và PCam, và 6 '
     'trong 108 so sánh hiệu chỉnh Holm có ý nghĩa (năm so sánh nghiêng về A6 so với B2, BF hoặc A00 ở từng ô bộ dữ liệu '
     '× backbone riêng lẻ, không so sánh nào với A0 còn ý nghĩa khi lấy mẫu lại theo lam kính).')

# ---------------- 6 ----------------
H('6  Vì sao chọn có chủ đích không vượt chọn ngẫu nhiên', 1)
figure(str(FIG / 'fig3_margin_vi.png'), 16, 'Phân bố margin E_d của ảnh sinh lớp dương theo ngũ phân vị margin của ảnh thật lớp '
       'dương trong tập train (ảnh thật: 20 % mỗi khoảng theo định nghĩa). TV: khoảng cách total variation tới phân bố '
       'của ảnh thật.')
para('Chúng tôi chia margin E_d của ảnh thật lớp dương thành năm khoảng theo ngũ phân vị và đo cách mỗi tập ảnh chọn phân '
     'bố trên các khoảng này (Hình 3). Cổng loại toàn bộ đuôi margin thấp, dù 14–36 % ảnh thật có margin âm. TMU cắt thêm '
     'cả hai đuôi: trên ISIC và RSNA, 90–98 % ảnh do A6 chọn rơi vào khoảng thứ ba và thứ tư. Do đó, các luật dùng TMU '
     '(A1, A3, A6) hoặc margin lớn nhất (A4) lệch khỏi phân bố margin thật nhiều hơn chọn ngẫu nhiên từ cùng tập ứng '
     'viên (A0). Trên RSNA, khoảng cách tăng từ 0,13 với A0 lên 0,58 với A6. Chọn ngẫu nhiên thừa hưởng phân bố rộng hơn '
     'của ℰ_c nên đại diện tốt hơn cho sự đa dạng của ảnh thật. Trên PCam, nơi mọi tập chọn lệch tương tự nhau, các luật '
     'chọn cho kết quả gần như nhau.')
para('Bản thân bước lọc có tác dụng không đồng nhất. Trên ISIC, cổng loại 49 % ứng viên lớp dương và làm khoảng cách tới '
     'phân bố margin thật tăng gấp đôi, nhưng A0 vẫn tốt hơn A00 về AP và độ nhạy, cho thấy các ảnh bị loại thực sự kém. '
     'Một cổng được nới bằng hiệu chỉnh làm giảm AP trên ISIC trong một lần chạy thử một seed. Trên RSNA, cổng ít làm '
     'thay đổi phân bố, và sai lệch chính đến từ TMU.')

# ---------------- 7 ----------------
H('7  Thảo luận và giới hạn', 1)
para('Kết quả của chúng tôi phù hợp với các báo cáo rằng tăng cường bằng ảnh sinh không cải thiện classifier một cách ổn '
     'định khi thí nghiệm được kiểm soát [4, 9]. Với ngân sách huấn luyện cố định, lợi ích của ảnh sinh so với baseline '
     'mất cân bằng nhỏ và phụ thuộc bộ dữ liệu, và việc dùng ảnh đã lọc nào ít quan trọng hơn việc có lọc hay không. Các '
     'hàm mục tiêu chọn tập trung vào một dải margin điển hình làm giảm đa dạng; một luật chọn muốn có ích có lẽ cần khớp, '
     'thay vì thu hẹp, phân bố margin của ảnh thật.')
para('Nghiên cứu có một số giới hạn. (i) Siêu tham số chỉ được dò cho DASS-RC, trên một backbone và một seed, nên có lợi '
     'cho A6. (ii) A0 và A00 chỉ dùng một lần rút ngẫu nhiên. (iii) Cùng một bộ mã hoá E_d được dùng để chọn snapshot '
     'GAN, cho cổng và cho các luật chọn, và luật chọn snapshot của PCam đã được đổi sau khi huấn luyện GAN. (iv) Mỗi bộ '
     'dữ liệu dùng một bộ sinh và một pool, nên kết quả có thể phụ thuộc chất lượng bộ sinh; hiện tượng lẫn lớp của GAN '
     'có điều kiện làm tỉ lệ qua cổng của ảnh sinh lớp dương thấp hơn ảnh thật 11–25 điểm. (v) Một số quyết định thiết '
     'kế — cố định batch normalisation cho ResNet50, báo cáo ngưỡng 0,5 và biến thể A00 — được đưa ra sau khi đã xem '
     'một phần kết quả test; tất cả được ghi kèm ngày trong giao thức công bố. (vi) Tập test ISIC nhỏ (75 ảnh dương).')

# ---------------- 8 ----------------
H('8  Kết luận', 1)
para('Trong một so sánh có kiểm soát trên ba bài toán ảnh y tế mất cân bằng, chọn ảnh sinh từ GAN theo margin mục tiêu '
     'và độ phủ ảnh thật không vượt việc chọn ngẫu nhiên từ cùng tập ứng viên đã lọc, và không thành phần nào của nó tạo '
     'ra cải thiện AP phát hiện được. Mức tăng độ nhạy tại ngưỡng mặc định chủ yếu phản ánh sự dịch ngưỡng. Chẩn đoán '
     'margin cho thấy chọn có chủ đích làm hẹp phân bố ảnh sinh so với ảnh thật. Các luật chọn trong tương lai nên được '
     'đánh giá so với rút ngẫu nhiên từ cùng pool đã lọc, ở cùng độ đặc hiệu và với thống kê có tính đến cụm.')
para([('Dữ liệu và mã nguồn. ', True), ('[Cần bổ sung: đường dẫn repo và giấy phép; artefact sẽ công bố khi nộp bài.]',
      False)])

# ---------------- tài liệu ----------------
H('Tài liệu tham khảo', 1)
refs = [
    'Karras, T., Aittala, M., Hellsten, J., Laine, S., Lehtinen, J., Aila, T.: Training generative adversarial '
    'networks with limited data. In: NeurIPS (2020)',
    'Mariani, G., Scheidegger, F., Istrate, R., Bekas, C., Malossi, C.: BAGAN: Data augmentation with balancing GAN. '
    'arXiv:1803.09655 (2018)',
    'Frid-Adar, M., Diamant, I., Klang, E., Amitai, M., Goldberger, J., Greenspan, H.: GAN-based synthetic medical '
    'image augmentation for increased CNN performance in liver lesion classification. arXiv:1803.01229 (2018)',
    'Bissoto, A., Valle, E., Avila, S.: GAN-based data augmentation and anonymization for skin-lesion analysis: A '
    'critical review. In: CVPR Workshops (2021). arXiv:2104.10603',
    'Xue, Y., Zhou, Q., Ye, J., Long, L.R., et al.: Synthetic augmentation and feature-based filtering for improved '
    'cervical histopathology image classification. In: MICCAI (2019). doi:10.1007/978-3-030-32239-7_43',
    'Xue, Y., Ye, J., Zhou, Q., Long, L.R., et al.: Selective synthetic augmentation with HistoGAN for improved '
    'histopathology image classification. Medical Image Analysis (2021). doi:10.1016/j.media.2020.101816',
    'Ye, J., Xue, Y., Long, L.R., Antani, S., et al.: Synthetic sample selection via reinforcement learning. In: '
    'MICCAI (2020). doi:10.1007/978-3-030-59710-8_6',
    'Islam, M., Zunair, H., Mohammed, N.: CosSIF: Cosine similarity-based image filtering to overcome low '
    'inter-class variation in synthetic medical image datasets. Computers in Biology and Medicine (2024). '
    'doi:10.1016/j.compbiomed.2024.108317',
    'Xing, X., et al.: The beauty or the beast: Which aspect of synthetic medical images deserves our focus? '
    'arXiv:2305.09789 (2023) [author list to be verified]',
    'Schölkopf, B., Platt, J.C., Shawe-Taylor, J., Smola, A.J., Williamson, R.C.: Estimating the support of a '
    'high-dimensional distribution. Neural Computation 13(7), 1443–1471 (2001). doi:10.1162/089976601750264965',
    'Nemhauser, G.L., Wolsey, L.A., Fisher, M.L.: An analysis of approximations for maximizing submodular set '
    'functions—I. Mathematical Programming 14, 265–294 (1978)',
    'Kaushal, V., Ramakrishnan, G., Iyer, R.: Submodlib: A submodular optimization library. arXiv:2202.10680 (2022)',
    'Lin, T.Y., Goyal, P., Girshick, R., He, K., Dollár, P.: Focal loss for dense object detection. In: ICCV (2017)',
    'Menon, A.K., Jayasumana, S., Rawat, A.S., et al.: Long-tail learning via logit adjustment. In: ICLR (2021)',
    'Gutman, D., Codella, N.C.F., Celebi, E., et al.: Skin lesion analysis toward melanoma detection: A challenge at '
    'ISBI 2016, hosted by the International Skin Imaging Collaboration (ISIC). arXiv:1605.01397 (2016)',
    'Shih, G., Wu, C.C., Halabi, S.S., et al.: Augmenting the National Institutes of Health chest radiograph dataset '
    'with expert annotations of possible pneumonia. Radiology: Artificial Intelligence (2019)',
    'Veeling, B.S., Linmans, J., Winkens, J., Cohen, T., Welling, M.: Rotation equivariant CNNs for digital '
    'pathology. In: MICCAI (2018). arXiv:1806.03962',
    'He, K., Zhang, X., Ren, S., Sun, J.: Deep residual learning for image recognition. In: CVPR (2016)',
    'Liu, Z., Mao, H., Wu, C.Y., Feichtenhofer, C., Darrell, T., Xie, S.: A ConvNet for the 2020s. In: CVPR (2022)',
    'Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., Lin, S., Guo, B.: Swin Transformer: Hierarchical vision '
    'transformer using shifted windows. In: ICCV (2021)']
for i, r in enumerate(refs, 1):
    p = para(f'{i}. {r}', size=9.5, align=WD_ALIGN_PARAGRAPH.LEFT)
    p.paragraph_format.left_indent = Cm(0.6); p.paragraph_format.first_line_indent = Cm(-0.6)
    p.paragraph_format.space_after = Pt(1)

for sec in doc.sections:
    p = sec.footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for tag, txt in [('begin', None), (None, 'PAGE'), ('end', None)]:
        r = p.add_run()
        if tag: e = OxmlElement('w:fldChar'); e.set(qn('w:fldCharType'), tag)
        else: e = OxmlElement('w:instrText'); e.set(qn('xml:space'), 'preserve'); e.text = txt
        r._r.append(e)
doc.save(OUT); print('saved', NT[0], NF[0])
