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

HERE = Path(__file__).resolve().parent
FIG = HERE / 'figures'
SNAP = str(HERE.parent / 'results' / '2026-12-17_cdbdb5b')
OUT = sys.argv[1] if len(sys.argv) > 1 else str(HERE / 'build' / 'TMU-PC_bai_bao_tieng_Viet.docx')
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
t.add_run('Chọn ảnh sinh từ GAN theo margin mục tiêu và độ phủ pool ảnh sinh cho phân loại ảnh y tế mất cân bằng: '
          'một so sánh có kiểm soát trên ba bộ dữ liệu')
para('[Tên tác giả và đơn vị — cần bổ sung]', italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)

p = para([('Tóm tắt. ', True), (
    'GAN có điều kiện thường được dùng để bổ sung ảnh cho lớp thiểu số trong phân loại ảnh y tế, và nhiều nghiên cứu '
    'lọc hoặc chọn ảnh sinh trước khi huấn luyện. Chúng tôi nghiên cứu luật chọn TMU-PC, kết hợp tiện ích theo margin '
    'mục tiêu (TMU), ưu tiên ảnh sinh có margin điển hình theo bộ mã hoá, với số hạng độ phủ facility location đo trên '
    'chính pool ảnh sinh đã lọc (PC), và so sánh nó trong điều kiện có kiểm soát với chọn ngẫu nhiên, với độ phủ ảnh '
    'thật của tập train (DASS-RC), lặp mẫu, focal loss, logit adjustment và các biến thể ablation khác. Mười một cách xây dựng tập huấn luyện được đánh giá trên ba '
    'bài toán nhị phân mất cân bằng (soi da ISIC 2016, X-quang ngực RSNA Pneumonia và tập con 6 : 1 của PatchCamelyon '
    'mô bệnh học), với ba backbone (ResNet50, ConvNeXt-T, Swin-T) và ba seed (297 lần huấn luyện). Mọi biến thể có ảnh '
    'sinh dùng chung bộ sinh, pool ứng viên, bộ lọc gần trùng, cổng margin, bộ lấy mẫu và số bước cập nhật; chúng chỉ '
    'khác nhau ở luật chọn. TMU-PC có thứ hạng trung bình tốt nhất trong bảy biến thể có ảnh sinh trên sáu chỉ số và '
    'chín ô bộ dữ liệu × backbone (3,16, so với 3,66 của DASS-RC và 4,20 của chọn ngẫu nhiên), average precision (AP) '
    'cao nhất trong mười một cách xây dựng trên ISIC 2016 (0,628). Tại ngưỡng mặc định 0,5, TMU-PC có độ nhạy cao hơn '
    'có ý nghĩa so với baseline mất cân bằng và focal loss ở 9 và 8 trong chín ô bộ dữ liệu × backbone, nhưng không '
    'khác nhất quán với các baseline có cân bằng lớp (lặp mẫu và logit adjustment). Chênh lệch AP là nhỏ: không có so '
    'sánh nào trong chín so sánh AP giữa TMU-PC và DASS-RC có ý nghĩa sau hiệu chỉnh Holm, và trên RSNA và PCam focal '
    'loss và logit adjustment đạt AP cao hơn TMU-PC 0,004–0,019. TMU-PC được xác '
    'định là luật xếp hạng tốt nhất sau khi đã xem kết quả test; luật khai báo trước là DASS-RC. Vì vậy chúng tôi trình '
    'bày TMU-PC như một ứng viên cần đánh giá xác nhận, chưa phải một cải tiến đã được chứng minh.', False)])
para([('Từ khoá: ', True), ('dữ liệu tổng hợp, GAN, chọn lọc dữ liệu, đa dạng, mất cân bằng lớp, phân loại ảnh y tế',
                           False)], align=WD_ALIGN_PARAGRAPH.LEFT)

# ---------------- 1 ----------------
H('1  Giới thiệu', 1)
para('Các bộ dữ liệu phân loại ảnh y tế thường mất cân bằng: dấu hiệu dương tính như ung thư hắc tố, viêm phổi hay mô '
     'di căn hiếm hơn ca âm tính. GAN có điều kiện như StyleGAN2-ADA [1] có thể sinh thêm ảnh cho từng lớp, và tăng '
     'cường bằng ảnh sinh đã được báo cáo là cải thiện classifier trong một số trường hợp [3] nhưng không phải mọi '
     'trường hợp [4, 9]. Vì chất lượng ảnh sinh không đồng đều, nhiều nghiên cứu lọc hoặc chọn ảnh trước khi huấn '
     'luyện, dựa trên độ tin cậy của classifier, khoảng cách đặc trưng tới dữ liệu thật, học tăng cường hoặc độ tương '
     'đồng với lớp đối lập [5–8]. Các nghiên cứu gần đây với ảnh sinh từ mô hình khuếch tán chọn tập con vừa đúng nhãn '
     'vừa đa dạng ngay trong tập ảnh sinh [19, 20].')
para('Hai câu hỏi hiếm khi được tách riêng. Thứ nhất, bao nhiêu lợi ích đến từ việc lọc bỏ ảnh kém, và bao nhiêu đến '
     'từ việc chọn trong số ảnh tốt còn lại? Thứ hai, tập ảnh sinh được chọn nên phủ các ảnh thật của tập train, hay '
     'phủ sự đa dạng mà chính bộ sinh tạo ra? Chúng tôi trả lời hai câu hỏi này bằng một so sánh có kiểm soát, trong '
     'đó mọi biến thể có ảnh sinh dùng chung bộ sinh, pool ứng viên, bộ lọc, ngân sách, bộ lấy mẫu và lịch tối ưu.')
para('Chúng tôi tập trung vào TMU-PC, một luật chọn kết hợp tiện ích theo margin mục tiêu (TMU), ưu tiên ảnh có margin '
     'điển hình thay vì cực trị, với số hạng độ phủ facility location có tập mốc là chính pool ảnh sinh đã lọc. Chúng '
     'tôi so sánh nó với cùng tiện ích kết hợp độ phủ ảnh thật (DASS-RC, luật được khai báo trước trong giao thức), với '
     'chọn ngẫu nhiên từ cùng tập ứng viên và với các biến thể ablation khác. Đóng góp của bài báo gồm:')
bullet('Một benchmark có kiểm soát gồm mười một cách xây dựng tập huấn luyện trên ba bài toán ảnh y tế mất cân bằng, ba '
       'backbone và ba seed, với chỉ số chính khai báo trước, kiểm định paired bootstrap hiệu chỉnh Holm và lấy mẫu '
       'lại theo cụm (lam kính) cho mô bệnh học.')
bullet('TMU-PC, luật chọn có thứ hạng trung bình tốt nhất trên các chỉ số trong bảy biến thể có ảnh sinh, kèm theo '
       'trình bày minh bạch rằng luật này được xác định sau khi đã xem kết quả test và ưu thế của nó không có ý nghĩa '
       'thống kê.')
bullet('Một cách tách tác dụng của ảnh sinh thành phần lọc và phần chọn, một chẩn đoán phân bố margin, và một phân '
       'tích cho thấy chênh lệch độ nhạy ở ngưỡng 0,5 phần lớn phản ánh sự dịch ngưỡng.')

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
    'theo độ tin cậy; RDC thay khoảng cách tới tâm lớp bằng độ phủ từng ảnh thật. Hen và cộng sự [19] chọn tham lam ảnh '
    'sinh từ mô hình khuếch tán theo tích của điểm đúng nhãn do mô hình thị giác–ngôn ngữ chấm và độ đa dạng của tập '
    'chọn, và báo cáo rằng riêng từng thành phần không vượt chọn ngẫu nhiên. Kumarasinghe và cộng sự [20] so sánh mười '
    'sáu tiêu chí chọn ảnh tổn thương da tổng hợp và thấy phần lớn tiêu chí đơn lẻ, kể cả đa dạng trong tập ảnh sinh, '
    'thấp hơn lấy mẫu ngẫu nhiên. TMU-PC gần nhất với các mục tiêu đa dạng trong tập ảnh sinh này, nhưng dùng margin '
    'của bộ mã hoá thay cho bộ chấm thị giác–ngôn ngữ.', False)])
para([('Cân bằng ở mức lấy mẫu và hàm mất mát. ', True), (
    'Lặp mẫu ngẫu nhiên lặp lại ảnh thật lớp thiểu số; focal loss [21] giảm trọng số mẫu dễ; logit adjustment [22] '
    'dịch logit theo tần suất lớp. Cả ba được dùng làm baseline cân bằng lớp không cần ảnh sinh.', False)])
para([('Phát hiện ngoại lai và độ phủ. ', True), (
    'One-Class SVM [10] ước lượng miền hỗ trợ của phân bố và có thể loại mẫu nằm ngoài phân bố. Facility location là hàm '
    'submodular đơn điệu, nên thuật toán tham lam đạt tỉ lệ xấp xỉ (1 − 1/e) [11]; các hàm này được dùng rộng rãi để chọn '
    'tập con dữ liệu [12].', False)])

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
para([('DASS-RC và TMU-PC. ', True), ('Cả hai luật tối đa hoá', False)])
eq('F(U) = (α/K) Σ_{q∈U} T(q) + (1 − α) C(U)')
para('bằng lazy greedy chính xác với ngân sách K_c; F là tổng các hàm submodular đơn điệu. Ở DASS-RC, tập mốc của độ '
     'phủ là ảnh thật lớp c của tập train như trên. Ở TMU-PC, tập mốc là chính tập ứng viên ảnh sinh đã lọc ℰ_c: mỗi '
     'ứng viên x ∈ ℰ_c có trọng số 1/|ℰ_c|, mỗi ứng viên tự phủ chính nó (κ = 1), và độ rộng kernel h vẫn tính từ ảnh '
     'thật. Như vậy TMU-PC trải tập chọn trên sự đa dạng mà bộ sinh tạo ra, còn DASS-RC neo tập chọn vào dữ liệu thật. '
     'Hai luật dùng chung mọi thành phần và siêu tham số khác. Các siêu tham số (η, μ, σ, α) được dò tuần tự trên tập '
     'val cho DASS-RC với ConvNeXt-T và một seed, rồi khoá cho từng bộ dữ liệu (Bảng 2) và dùng nguyên cho TMU-PC và '
     'các biến thể ablation khác.')
table('Các cách xây dựng tập huấn luyện. Mọi biến thể A dùng cùng tập ứng viên đã lọc ℰ_c (trừ A00) và cùng ngân sách '
      'K_c = N_c mỗi lớp.', ['Mã', 'Cách xây dựng', 'Vai trò'],
      [['B0', 'Chỉ ảnh thật, giữ mất cân bằng', 'mốc tham chiếu'],
       ['B2', 'Lặp ngẫu nhiên lớp thiểu số đến 1 : 1', 'baseline lấy mẫu lại'],
       ['BF', 'Focal loss, γ = 2', 'baseline hàm mất mát'], ['BL', 'Logit adjustment, τ = 1', 'baseline hàm mất mát'],
       ['A00', 'Ngẫu nhiên từ pool thô (không NC, không cổng)', 'tác dụng của lọc'],
       ['A0', 'Ngẫu nhiên từ ℰ_c', 'mốc chọn ngẫu nhiên'],
       ['A1', 'Top-K theo TMU', 'ablation: bỏ độ phủ'], ['A2', 'Chỉ RDC (α = 0)', 'ablation: bỏ TMU'],
       ['A3', 'TMU-PC: TMU + độ phủ pool ảnh sinh ℰ_c', 'trọng tâm của bài (xác định hậu kiểm)'],
       ['A4', 'Margin lớn nhất + RDC', 'ablation: margin mục tiêu'],
       ['A6', 'DASS-RC: TMU + độ phủ ảnh thật', 'luật khai báo trước']], [1.3, 8.4, 5.9], hl_rows={8})
table('Siêu tham số đã khoá, dò cho DASS-RC trên tập val và dùng chung cho mọi biến thể A.', ['Bộ dữ liệu', 'η', 'μ (phân vị)', 'σ', 'α'],
      [['ISIC 2016', '2', '50', '2', '0,25'], ['RSNA', '0,5', '50', '1', '0,5'], ['PCam', '0,5', '75', '1', '0,5']],
      [3.0, 2.0, 3.0, 2.0, 2.0])

# ---------------- 4 ----------------
H('4  Thiết lập thí nghiệm', 1)
H('4.1  Bộ dữ liệu', 2)
table('Bộ dữ liệu và kích thước các tập (âm / dương).', ['Bộ dữ liệu', 'Loại ảnh', 'Cỡ (px)', 'Train', 'Val', 'Test',
                                                         'Đơn vị'],
      [['ISIC 2016 [13]', 'Soi da, RGB', '256', '618 / 148', '109 / 25', '304 / 75', 'ảnh'],
       ['RSNA Pneumonia [14]', 'X-quang ngực, 1 kênh', '256', '7.522 / 1.059', '1.606 / 226', '1.610 / 226',
        'bệnh nhân'],
       ['PCam, tập con 6 : 1 [15]', 'Mô bệnh học H&E', '128', '18.012 / 3.002', '3.864 / 644', '3.864 / 644',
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
para('Classifier là ResNet50 [16] (cố định thống kê batch normalisation), ConvNeXt-T [17] và Swin-T [18] tiền huấn '
     'luyện trên ImageNet, mỗi mạng có head gồm global average pooling, dropout 0,3 và lớp dense. Huấn luyện gồm 5 epoch '
     'cho head (learning rate 1e-3) rồi tối đa 30 epoch fine-tune (1e-5), batch 16, dừng sớm với patience 8, và chọn '
     'checkpoint theo AP trên tập val. Mọi cách xây dựng dùng cùng số bước cập nhật mỗi epoch (⌈số ảnh thật train / 16⌉), '
     'không augmentation và không trọng số lớp. Các biến thể có ảnh sinh dùng bộ lấy mẫu lớp × nguồn: mỗi batch gồm 4 '
     'ảnh thật âm, 4 ảnh sinh âm, 4 ảnh thật dương và 4 ảnh sinh dương. Mỗi cấu hình huấn luyện với seed 2026, 2027 và '
     '2028.')
H('4.3  Đánh giá và thống kê', 2)
para('Chỉ số chính khai báo trước là AP của lớp dương trên tập test, tập test chỉ được dự đoán một lần. Chúng tôi báo '
     'cáo thêm diện tích dưới đường ROC (AUROC) và, tại ngưỡng mặc định 0,5, độ nhạy (recall), độ đặc hiệu, F1, độ '
     'chính xác cân bằng và hệ số tương quan Matthews (MCC). Chênh lệch AP được kiểm định bằng paired bootstrap phân '
     'tầng theo lớp (2.000 lần lấy mẫu) trên dự đoán trung bình 3 seed, riêng cho từng bộ dữ liệu × backbone, với hiệu '
     'chỉnh Holm trong ba họ khai báo trước: câu hỏi nghiên cứu (A6 so với A1, A3, A4), baseline (A6 so với A0, B0, B2, '
     'BF, BL) và một họ hậu kiểm có A00. Một họ hậu kiểm khác so sánh TMU-PC với B0, B2, BF và BL tại ngưỡng 0,5 (độ '
     'nhạy, F1, MCC; hiệu của trung bình 3 seed, Holm trên 12 so sánh mỗi ô). Với PCam, chúng tôi lấy mẫu lại thêm theo lam kính.')
para([('Phần khai báo trước và phần hậu kiểm. ', True), (
    'Giao thức nghiên cứu, khai báo trước khi dự đoán tập test, xác định DASS-RC (A6) là luật được nghiên cứu và '
    'TMU-PC (A3) là một biến thể ablation. TMU-PC được trình bày làm trọng tâm của bài này vì có thứ hạng trung bình '
    'tốt nhất trên các chỉ số ở tập test (mục 5.1); lựa chọn này là hậu kiểm. Không siêu tham số nào được dò lại cho '
    'TMU-PC. So sánh suy luận khai báo trước duy nhất liên quan tới TMU-PC là A6 với A3; so sánh TMU-PC với các '
    'baseline cân bằng lớp tại ngưỡng 0,5 được ghi vào giao thức sau khi đã thấy kết quả và trước khi tính. Bảng thứ hạng trung bình, báo cáo tại ngưỡng 0,5 và phân tích ở cùng độ đặc '
    'hiệu mang tính mô tả hoặc khám phá.', False)])

# ---------------- 5 ----------------
H('5  Kết quả', 1)
H('5.1  Thứ hạng tổng thể và chỉ số chính', 2)
MET = [('ap_mean', 'AP'), ('roc_auc_mean', 'AUROC'), ('sensitivity_t05_mean', 'Độ nhạy'), ('f1_t05_mean', 'F1'),
       ('balanced_accuracy_t05_mean', 'BA'), ('mcc_t05_mean', 'MCC')]
sa = s[s.m.str.startswith('A')]
rk = {lab: sa.groupby(['dataset', 'model'])[col].rank(ascending=False).groupby(sa.m).mean() for col, lab in MET}
rk = pd.DataFrame(rk); rk['TB'] = rk.mean(axis=1); rk = rk.sort_values('TB')
NAMES = {'A3': 'A3 TMU-PC', 'A6': 'A6 DASS-RC', 'A0': 'A0 ngẫu nhiên', 'A00': 'A00 pool thô', 'A1': 'A1 chỉ TMU',
         'A2': 'A2 chỉ RDC', 'A4': 'A4 margin lớn nhất + RDC'}
rows = []; bold = set(); hl = set()
for i, m in enumerate(rk.index):
    rows.append([NAMES[m]] + [f'{rk.loc[m, c]:.2f}'.replace('.', ',') for c in rk.columns])
    if m == 'A3': hl.add(i)
for j, c in enumerate(rk.columns):
    bold.add((list(rk.index).index(rk[c].idxmin()), j + 1))
table('Thứ hạng trung bình của bảy biến thể có ảnh sinh trên chín ô bộ dữ liệu × backbone (1 = tốt nhất; các chỉ '
      'số phụ thuộc ngưỡng tính tại 0,5). Mô tả; tính sau khi đã có kết quả test.',
      ['Biến thể'] + list(rk.columns), rows, [3.8, 1.6, 1.7, 1.7, 1.6, 1.6, 1.6, 1.6], bold=bold, hl_rows=hl)
para('Trên sáu chỉ số và chín ô, TMU-PC có thứ hạng trung bình tốt nhất (Bảng 5): đứng đầu về AUROC, F1, độ chính xác '
     'cân bằng và MCC, thứ hai về độ nhạy và thứ ba về AP. DASS-RC đứng thứ hai tổng thể, chọn ngẫu nhiên từ pool đã '
     'lọc (A0) thứ sáu; chọn ngẫu nhiên từ pool chưa lọc (A00) đứng cuối ở mọi chỉ số. Khoảng cách thứ hạng trung bình '
     'giữa biến thể thứ hai và thứ sáu chỉ là 0,54, nên thứ tự giữa các biến thể đã lọc không phải bằng chứng vững '
     'chắc về ưu thế.')
rows = []; bold = set(); hl = set()
best = {ds: G.loc[ds].ap_mean.idxmax() for ds in DS}; besta = {ds: G.loc[ds].roc_auc_mean.idxmax() for ds in DS}
for i, m in enumerate(ORDER):
    r = [m]
    for j, ds in enumerate(DS):
        r += [f3(G.loc[(ds, m), 'ap_mean']), f3(G.loc[(ds, m), 'roc_auc_mean'])]
        if best[ds] == m: bold.add((i, 1 + 2 * j))
        if besta[ds] == m: bold.add((i, 2 + 2 * j))
    rows.append(r)
    if m == 'A3': hl.add(i)
table('AP và AUROC trên tập test, trung bình 3 backbone × 3 seed. In đậm: giá trị tốt nhất mỗi cột.',
      ['Mã', 'ISIC AP', 'ISIC AUROC', 'RSNA AP', 'RSNA AUROC', 'PCam AP', 'PCam AUROC'], rows,
      [1.4, 2.4, 2.4, 2.4, 2.4, 2.4, 2.4], bold=bold, hl_rows=hl)
para('Trên ISIC, TMU-PC đạt AP và AUROC cao nhất trong mọi cách xây dựng (0,628 và 0,826, so với 0,612 và 0,820 của '
     'DASS-RC, 0,615 và 0,822 của A0, 0,594 và 0,815 của B0; Bảng 6). Trên RSNA và PCam, chênh lệch nhỏ: trên RSNA, '
     'logit adjustment có AP cao nhất (0,454; focal loss 0,450, B0 0,449, TMU-PC 0,435), và trên PCam focal loss có AP '
     'cao nhất (0,887), TMU-PC (0,883) thấp hơn 0,004. Trên ISIC, mọi baseline cân bằng lớp đều có AP thấp hơn B0 '
     '(0,564–0,583). Để tham khảo, AP cao nhất trên bảng xếp '
     'hạng chính thức ISIC 2016 là 0,640 [13]; các mô hình của chúng tôi được huấn luyện trên 766 ảnh và không dùng '
     'augmentation.')
figure(str(FIG / 'fig2_forest_a3_vi.png'), 16, 'Chênh lệch AP trên tập test giữa TMU-PC (A3) và chọn ngẫu nhiên (A0), '
       'chỉ TMU (A1) và DASS-RC (A6), theo từng bộ dữ liệu và backbone (paired bootstrap 2.000 lần, CI 95 %, dự đoán '
       'trung bình 3 seed). Giá trị dương nghiêng về TMU-PC. Khoảng tin cậy mô tả, tính hậu kiểm, không hiệu chỉnh đa '
       'so sánh; khoảng A3 − A6 là đối xứng của kiểm định A6 so với A3 đã khai báo trước.')
para('TMU-PC vượt DASS-RC về AP ở cả ba ô ISIC (0,006, 0,015 và 0,022 với ResNet50, ConvNeXt-T và Swin-T), nhưng không '
     'chênh lệch nào có ý nghĩa (p_Holm nhỏ nhất = 0,26; Bảng 9 ở Phụ lục A, Hình 2). Trên RSNA và PCam, dấu của hiệu A6 − A3 '
     'thay đổi theo backbone, độ lớn tối đa 0,006; so sánh duy nhất có ý nghĩa giữa hai luật trên mọi chỉ số là AUROC '
     'của DASS-RC cao hơn trên PCam với ConvNeXt-T (+0,002, p_Holm = 0,039). Lọc ảnh quan trọng hơn việc chọn giữa các '
     'biến thể đã lọc: A0 vượt A00 có ý nghĩa trên ISIC với ConvNeXt-T, và A00 đứng cuối ở mọi chỉ số. Theo các khoảng tin cậy mô tả '
     'ở Hình 2, TMU-PC cao hơn chọn ngẫu nhiên trên PCam với cả ba backbone (+0,005 đến +0,010, khoảng không chứa 0), '
     'nhưng không như vậy trên ISIC và RSNA; so với chỉ TMU, khoảng tin cậy loại 0 một lần theo mỗi chiều (ISIC, '
     'ConvNeXt-T, +0,028; PCam, ConvNeXt-T, −0,005). Các khoảng này chưa hiệu chỉnh và được tính sau khi xem kết quả '
     'test, nên không phải kiểm định xác nhận cho TMU-PC.')
H('5.2  Độ nhạy tại ngưỡng mặc định', 2)
R = s.groupby(['dataset', 'm'])[['sensitivity_t05_mean', 'specificity_t05_mean', 'f1_t05_mean', 'mcc_t05_mean']].mean()
rows = []; hl = set()
for i, m in enumerate(ORDER):
    rows.append([m + ('†' if m == 'BL' else '')] + [f'{f1(R.loc[(ds, m), "sensitivity_t05_mean"])} / {f1(R.loc[(ds, m), "specificity_t05_mean"])}'
                       for ds in DS])
    if m == 'A3': hl.add(i)
table('Độ nhạy / độ đặc hiệu (%) tại ngưỡng 0,5, trung bình theo backbone và seed (khám phá). †BL được báo cáo nhưng không xếp hạng vì dự đoán bằng logit chưa điều chỉnh.',
      ['Mã', 'ISIC', 'RSNA', 'PCam'], rows, [1.6, 4.0, 4.0, 4.0], hl_rows=hl)
para('Tại ngưỡng 0,5 (Bảng 7), mọi biến thể có ảnh sinh đều tăng độ nhạy so với B0 nhưng giảm độ đặc hiệu. Không tính BL (dự đoán bằng logit chưa điều chỉnh nên điểm làm việc tại 0,5 không so sánh được), TMU-PC xếp '
     'thứ 1, 3 và 3 trong mười cách xây dựng về độ nhạy trên ISIC, RSNA và PCam (57,2 %, 63,7 % và 84,0 %, so với '
     '54,8 %, 59,5 % và 84,6 % của DASS-RC và 39,1 %, 24,8 % và 77,4 % của B0); độ đặc hiệu thấp hơn DASS-RC 1,8 và '
     '0,8 điểm trên ISIC và RSNA, cao hơn 0,3 điểm trên PCam. Để tách khả năng phân biệt khỏi việc dịch ngưỡng, chúng '
     'tôi khoá ngưỡng trên tập val sao cho độ đặc hiệu đạt 90 % rồi áp lên tập test một lần. Theo cách này, chênh lệch '
     'độ nhạy chỉ còn vài điểm: TMU-PC so với A0 là +2,4, −0,2 và +0,9 điểm trên ISIC, RSNA và PCam (50,5, 56,1 và '
     '91,2 %), và TMU-PC so với DASS-RC là +1,2, +1,7 và −0,1 điểm. Các so sánh này không thuộc các họ được kiểm định. '
     'Với DASS-RC, 5 trong 72 so sánh hiệu chỉnh Holm với A0, A00 và B0 có ý nghĩa (bốn nghiêng về A6 trên PCam, một '
     'nghiêng về B0 trên ISIC), và không so sánh nào với A0 còn ý nghĩa khi lấy mẫu lại theo lam kính.')
H('5.3  TMU-PC so với các baseline cân bằng lớp tại ngưỡng mặc định', 2)
T = pd.read_csv(f'{SNAP}/a3_t05_bootstrap.csv')
T = T[(T.dataset != 'PCam') | (T.bootstrap == 'wsi')]
T['b'] = T.comparison.str.split(' vs ').str[1].str.split('_').str[0]
rows = []
for met, lab in [('recall', 'Độ nhạy'), ('f1', 'F1'), ('mcc', 'MCC')]:
    r = [lab]
    for b in ['B0', 'B2', 'BF', 'BL']:
        t = T[(T.metric == met) & (T.b == b)]; sg = t.p_holm < 0.05
        r.append(f'{int((sg & (t.delta > 0)).sum())} / {int((sg & (t.delta < 0)).sum())}')
    rows.append(r)
table('TMU-PC so với các baseline tại ngưỡng 0,5: số ô bộ dữ liệu × backbone (trên chín) có khác biệt ý nghĩa, '
      'TMU-PC cao hơn / TMU-PC thấp hơn (paired bootstrap của chỉ số trung bình 3 seed, 2.000 lần lấy mẫu, Holm trên '
      '12 so sánh mỗi ô; PCam lấy mẫu theo lam kính; hậu kiểm).',
      ['Chỉ số', 'so với B0', 'so với B2 (lặp mẫu)', 'so với BF (focal)', 'so với BL† (logit adj.)'], rows,
      [2.4, 2.6, 3.0, 2.9, 3.1])
para('TMU-PC có độ nhạy cao hơn có ý nghĩa so với baseline mất cân bằng ở cả chín ô và so với focal loss ở tám ô '
     '(Bảng 8), ví dụ +0,49 so với focal loss trên RSNA với ResNet50, và F1 cao hơn có ý nghĩa so với cả hai ở bốn ô. '
     'So với hai baseline có cân bằng lớp thì khác: F1 và MCC khác có ý nghĩa so với lặp mẫu ở một ô và so với logit '
     'adjustment ở hai ô, đều nghiêng về TMU-PC, trong khi logit adjustment có độ nhạy cao hơn có ý nghĩa ở sáu ô. '
     'Trên PCam, focal loss có MCC cao hơn có ý nghĩa so với TMU-PC với ResNet50 và ConvNeXt-T. Như vậy ưu thế của '
     'TMU-PC tại ngưỡng mặc định phản ánh việc cân bằng lớp, điều mà lặp mẫu và logit adjustment cũng có. Trong cài '
     'đặt của chúng tôi, logit adjustment dự đoán bằng logit chưa điều chỉnh, nên điểm vận hành tại 0,5 của nó không '
     'hoàn toàn tương đương.')

# ---------------- 6 ----------------
H('6  Phân bố margin và tập mốc của độ phủ', 1)
figure(str(FIG / 'fig3_margin_vi.png'), 16, 'Phân bố margin E_d của ảnh sinh lớp dương theo ngũ phân vị margin của ảnh '
       'thật lớp dương trong tập train (ảnh thật: 20 % mỗi bin theo cách dựng). TV: khoảng cách tổng biến phân tới '
       'phân bố thật.')
para('Chúng tôi chia margin E_d của ảnh thật lớp dương thành năm ngũ phân vị và đo cách mỗi tập chọn phân bố trên các '
     'bin này (Hình 3). Cổng loại hoàn toàn đuôi margin thấp, dù 14–36 % ảnh thật có margin âm, và TMU cắt thêm cả hai '
     'đuôi. Vì vậy cả hai luật dựa trên TMU đều xa phân bố margin thật hơn chọn ngẫu nhiên từ cùng tập ứng viên: khoảng '
     'cách tổng biến phân của lớp dương là 0,405, 0,556 và 0,232 với TMU-PC trên ISIC, RSNA và PCam, so với 0,432, '
     '0,577 và 0,238 của DASS-RC và 0,351, 0,130 và 0,228 của A0.')
para('TMU-PC và DASS-RC chọn chung 86–95 % ảnh; chúng chỉ khác ở 5–14 % ảnh do số hạng độ phủ quyết định. Phủ pool '
     'ảnh sinh thay vì ảnh thật ưu tiên ứng viên ở vùng mà ảnh thật phủ thưa, tức thêm những ảnh mới so với tập train. '
     'Điều này phù hợp với việc TMU-PC khác DASS-RC nhiều nhất trên ISIC, nơi lớp dương chỉ có 148 ảnh thật làm mốc độ '
     'phủ, và ít nhất trên PCam, nơi có 3.002 ảnh. Tuy vậy, nó không khôi phục phân bố margin, vốn do cổng và TMU quyết '
     'định là chính.')

# ---------------- 7 ----------------
H('7  Thảo luận và giới hạn', 1)
para('Đo độ phủ trên pool ảnh sinh thay vì trên ảnh thật cho thứ hạng mô tả ổn định nhất trong benchmark của chúng '
     'tôi, với ưu thế rõ nhất ở bộ dữ liệu có ít ảnh thật lớp dương nhất. Điều này phù hợp với Hen và cộng sự [19], '
     'những người thấy rằng số hạng đa dạng trong tập chọn có ích khi kết hợp với một điểm đúng nhãn mạnh, và việc chọn '
     'có ích hơn khi dữ liệu thật càng ít. Cùng nghiên cứu đó cũng báo cáo rằng chỉ dùng đa dạng, hoặc đa dạng kết hợp '
     'với một bộ chấm yếu như classifier huấn luyện trên vài ảnh thật, không vượt chọn ngẫu nhiên; Kumarasinghe và cộng '
     'sự [20] báo cáo rằng riêng đa dạng trong tập ảnh sinh thấp hơn lấy mẫu ngẫu nhiên với ảnh tổn thương da tổng hợp. '
     'Trong nghiên cứu này, tín hiệu đúng nhãn là margin của bộ mã hoá, và lợi ích của TMU-PC so với chọn ngẫu nhiên '
     'nhỏ, không có ý nghĩa trên RSNA và PCam, nơi ảnh thật dồi dào. Có thể cần một bộ chấm đúng nhãn mạnh hơn để độ '
     'phủ trong tập ảnh sinh mang lại lợi ích ổn định.')
para('Nghiên cứu có một số giới hạn. (i) TMU-PC được xác định là luật xếp hạng tốt nhất sau khi đã xem kết quả test; '
     'luật khai báo trước là DASS-RC, và không chênh lệch AP nào giữa hai luật có ý nghĩa. Cần một nghiên cứu xác nhận '
     'khai báo trước TMU-PC, trên dữ liệu chưa xem kết quả test, trước khi có thể khuyến nghị TMU-PC. (ii) Siêu tham số '
     'được dò cho DASS-RC trên một backbone và một seed rồi dùng lại cho TMU-PC, có thể chưa tối ưu cho nó. (iii) A0 và '
     'A00 chỉ dùng một lần rút ngẫu nhiên. (iv) Cùng một bộ mã hoá E_d được dùng để chọn snapshot GAN, cho cổng và cho '
     'các luật chọn. (v) Mỗi bộ dữ liệu dùng một bộ sinh và một pool; rò rỉ lớp trong GAN có điều kiện làm tỉ lệ qua '
     'cổng của ảnh dương thấp hơn ảnh thật 11–25 điểm. (vi) Với số bước cập nhật cố định và bộ lấy mẫu lớp × nguồn, '
     'các biến thể có ảnh sinh chỉ thấy mỗi ảnh âm thật khoảng 0,3 lần mỗi epoch, so với một lần ở B0. (vii) Cố định '
     'batch normalisation cho ResNet50, báo cáo tại ngưỡng 0,5 và biến thể A00 được quyết định sau khi đã xem một phần '
     'kết quả test; mọi quyết định được ghi kèm ngày trong giao thức. So sánh với các baseline cân bằng lớp tại ngưỡng 0,5 cũng là hậu kiểm. '
     '(viii) Tập test ISIC nhỏ (75 ảnh dương).')

# ---------------- 8 ----------------
H('8  Kết luận', 1)
para('Trong một so sánh có kiểm soát trên ba bài toán ảnh y tế mất cân bằng, chọn ảnh sinh từ GAN theo margin mục tiêu '
     'kết hợp độ phủ pool ảnh sinh đã lọc (TMU-PC) đạt thứ hạng tổng thể tốt nhất trong bảy biến thể có ảnh sinh và AP '
     'cao nhất trên ISIC 2016, bộ dữ liệu có ít ảnh thật lớp dương nhất. Ưu thế của nó so với độ phủ ảnh thật và so với '
     'chọn ngẫu nhiên là nhỏ và không có ý nghĩa thống kê, và nó được xác định sau khi đã xem kết quả test. Tại ngưỡng '
     'mặc định, nó vượt baseline mất cân bằng và focal loss nhưng không vượt lặp mẫu hay logit adjustment, nên ưu thế '
     'ở đó phản ánh việc cân bằng lớp. Việc lọc '
     'pool quan trọng hơn việc chọn luật, và mức tăng độ nhạy tại ngưỡng mặc định chủ yếu phản ánh sự dịch ngưỡng. '
     'TMU-PC là ứng viên cho một đánh giá xác nhận có khai báo trước, nên thực hiện trong bối cảnh ít ảnh thật và với '
     'một bộ chấm đúng nhãn mạnh hơn.')
para([('Dữ liệu và mã nguồn. ', True), ('[Cần bổ sung: địa chỉ kho mã và giấy phép; artefact sẽ được công bố khi nộp '
      'bài.]', False)], italic=False)

# ---------------- tài liệu ----------------
H('Phụ lục A  Các họ kiểm định khai báo trước', 1)
para('Các họ Holm khai báo trước trong protocol đặt DASS-RC (A6), luật khai báo trước, ở vế trái của mọi so sánh. Chúng được báo cáo ở đây cho đầy đủ (Bảng 9); so sánh liên quan đến TMU-PC là A6 so với A3.')
table('Kiểm định paired bootstrap AP có hiệu chỉnh Holm (theo ảnh; 9 ô bộ dữ liệu × backbone).',
      ['Họ', 'Số so sánh', 'Có ý nghĩa (p_Holm < 0,05)'],
      [['Câu hỏi nghiên cứu: A6 so với A1, A3, A4', '27', '0 (p_Holm nhỏ nhất = 0,26)'],
       ['Baseline: A6 so với A0, B0, B2, BF, BL', '45', '7: A6 < B0, BF, BL (RSNA, ResNet50); A6 > A0, A6 > B2 '
        '(PCam, ResNet50); A6 > A0, A6 < BF (PCam, ConvNeXt-T)'],
       ['Hậu kiểm: A6 so với A00, A0 so với A00', '18', '2: A0 > A00 (ISIC, ConvNeXt-T); A6 > A00 (PCam, Swin-T)']],
      [5.5, 2.4, 8.2])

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
    'Gutman, D., Codella, N.C.F., Celebi, E., et al.: Skin lesion analysis toward melanoma detection: A challenge at '
    'ISBI 2016, hosted by the International Skin Imaging Collaboration (ISIC). arXiv:1605.01397 (2016)',
    'Shih, G., Wu, C.C., Halabi, S.S., et al.: Augmenting the National Institutes of Health chest radiograph dataset '
    'with expert annotations of possible pneumonia. Radiology: Artificial Intelligence (2019)',
    'Veeling, B.S., Linmans, J., Winkens, J., Cohen, T., Welling, M.: Rotation equivariant CNNs for digital '
    'pathology. In: MICCAI (2018). arXiv:1806.03962',
    'He, K., Zhang, X., Ren, S., Sun, J.: Deep residual learning for image recognition. In: CVPR (2016)',
    'Liu, Z., Mao, H., Wu, C.Y., Feichtenhofer, C., Darrell, T., Xie, S.: A ConvNet for the 2020s. In: CVPR (2022)',
    'Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., Lin, S., Guo, B.: Swin Transformer: Hierarchical vision '
    'transformer using shifted windows. In: ICCV (2021)',
    'Hen, L., Sela, O., Ben-Cohen, A., Karmon, K., Zvik, Y., Benaim, S., Huberman-Spiegelglas, I.: Judge before you '
    'train: Selecting label-correct synthetic data with a VLM. arXiv:2612.09655 (2026)',
    'Kumarasinghe, A., Bui, V., Ghanbarzadeh, R.: Evaluating synthetic skin lesion images for classifier training: '
    'A safety-aware algorithm. arXiv:2611.02437 (2026)',
    'Lin, T.Y., Goyal, P., Girshick, R., He, K., Dollár, P.: Focal loss for dense object detection. In: ICCV (2017)',
    'Menon, A.K., Jayasumana, S., Rawat, A.S., et al.: Long-tail learning via logit adjustment. In: ICLR (2021)']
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
