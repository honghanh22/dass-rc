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
OUT = sys.argv[1] if len(sys.argv) > 1 else str(HERE / 'build' / 'TMU-PC_conference_paper.docx')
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

# ---------------- title ----------------
t = doc.add_paragraph(style='Title'); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
t.add_run('Target-Margin Selection with Synthetic-Pool Coverage for GAN Augmentation in Imbalanced Medical Image '
          'Classification: A Controlled Comparison on Three Datasets')
para('[Author names and affiliations — to be completed]', italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)

p = para([('Abstract. ', True), (
    'Class-conditional generative adversarial networks (GANs) are often used to enlarge the minority class in medical '
    'image classification, and several works filter or select the generated images before training. We study a '
    'selection rule, TMU-PC, that combines a target-margin utility (TMU), favouring synthetic images of typical '
    'encoder margin, with a facility-location coverage term measured over the filtered synthetic pool itself (PC), '
    'and compare it under controlled conditions with random selection, coverage of the real training images '
    '(DASS-RC), random oversampling, focal loss, logit adjustment and further ablations. Eleven training-set constructions are evaluated on three imbalanced binary '
    'tasks (ISIC 2016 dermoscopy, RSNA Pneumonia chest radiographs and a 6:1 subset of PatchCamelyon histopathology) '
    'with three backbones (ResNet50, ConvNeXt-T, Swin-T) and three seeds each (297 training runs). All synthetic-image '
    'variants share the generator, candidate pool, near-copy filter, margin gate, sampler and number of updates, and '
    'differ only in the selection rule. TMU-PC obtained the best mean rank among the seven synthetic-image variants '
    'over six metrics and nine dataset × backbone cells (3.16, versus 3.66 for DASS-RC and 4.20 for random selection), '
    'and the highest average precision (AP) of all eleven constructions on ISIC 2016 (0.628). At the default 0.5 '
    'threshold it achieved significantly higher recall than the imbalanced baseline and focal loss in 9 and 8 of nine '
    'dataset × backbone cells, but did not differ consistently from the class-balanced baselines (oversampling and '
    'logit adjustment). The differences in AP were small: none of the nine AP comparisons between TMU-PC and DASS-RC '
    'was significant after Holm correction, and on RSNA and PCam focal loss and logit adjustment reached 0.004–0.019 '
    'higher AP than TMU-PC. TMU-PC was identified as the best-ranked rule after the test results were '
    'seen; the pre-specified rule was DASS-RC. We therefore report TMU-PC as a candidate for confirmatory '
    'evaluation rather than as an established improvement.', False)])
para([('Keywords: ', True), ('synthetic data, GAN, data selection, diversity, class imbalance, medical image '
                             'classification', False)], align=WD_ALIGN_PARAGRAPH.LEFT)

# ---------------- 1 ----------------
H('1  Introduction', 1)
para('Medical image classification datasets are frequently imbalanced: positive findings such as melanoma, pneumonia '
     'or metastatic tissue are rarer than negative cases. Conditional GANs such as StyleGAN2-ADA [1] can generate '
     'additional images for each class, and synthetic augmentation has been reported to improve classifiers in some '
     'settings [3] but not in others [4, 9]. Because generated images vary in quality, a line of work filters or '
     'selects them before training, using classifier confidence, feature distance to real data, reinforcement '
     'learning or similarity to the opposite class [5–8]. Recent work on diffusion-generated data selects subsets '
     'that are both label-correct and diverse within the synthetic set [19, 20].')
para('Two questions are rarely separated in this literature. First, how much of the benefit comes from filtering out '
     'poor images, and how much from choosing among the remaining good ones? Second, should a selected synthetic set '
     'cover the real training images, or the variety that the generator itself produces? We address these questions '
     'with a controlled comparison in which all synthetic-image variants share the generator, candidate pool, '
     'filters, budget, sampler and optimisation schedule.')
para('We focus on TMU-PC, a selection rule that combines a target-margin utility (TMU), which favours images of '
     'typical rather than extreme encoder margin, with a facility-location coverage term whose reference set is the '
     'filtered synthetic pool. We compare it with the same utility combined with coverage of the real training '
     'images (DASS-RC, the rule pre-specified in our protocol), with random selection from the same candidates and '
     'with further ablations. Our contributions are:')
bullet('A controlled benchmark of eleven training-set constructions on three imbalanced medical imaging tasks, three '
       'backbones and three seeds, with a pre-specified primary metric, Holm-corrected paired bootstrap tests and '
       'cluster-level (whole-slide) resampling for histopathology.')
bullet('TMU-PC, a selection rule with the best mean rank across metrics among seven synthetic-image variants, '
       'together with a transparent account that this rule was identified after the test results were seen and '
       'that its advantage over the alternatives was not statistically significant.')
bullet('A decomposition of the effect of synthetic data into filtering and selection, a margin-distribution '
       'diagnostic, and an analysis showing that recall differences at the 0.5 threshold largely reflect threshold '
       'shifts.')

# ---------------- 2 ----------------
H('2  Related Work', 1)
para([('GAN-based augmentation for imbalanced data. ', True), (
    'BAGAN [2] initialises a GAN with an autoencoder and conditions the latent space on the class to generate minority '
    'images. In medical imaging, Frid-Adar et al. [3] added GAN-generated liver lesions to a small CT dataset and '
    'reported higher sensitivity and specificity than classical augmentation alone. Bissoto et al. [4] reviewed GAN '
    'augmentation for skin lesions and found that gains were not reliable under careful experimental design. Xing et '
    'al. [9] reported that high-fidelity or visually appealing synthetic images are not necessarily more useful for '
    'training. StyleGAN2-ADA [1] enables GAN training on limited data and is the generator used here.', False)])
para([('Selection of synthetic images. ', True), (
    'Xue et al. [5] and HistoGAN [6] filter synthetic histopathology images by classifier confidence and feature '
    'distance to class centroids of real data. Ye et al. [7] learn a selection policy with reinforcement learning. '
    'CosSIF [8] filters synthetic images by cosine similarity to the opposite class when inter-class variation is low. '
    'Our margin gate and TMU are related to confidence-based filtering; RDC replaces the distance to a centroid by '
    'coverage of every real image. Hen et al. [19] greedily select diffusion-generated images by a vision–language '
    'model judgement of label correctness multiplied by the diversity of the selected set, and report that neither '
    'term alone beats random selection. Kumarasinghe et al. [20] compare sixteen selection metrics for synthetic skin '
    'lesion images and find that most single metrics, including within-set diversity, fall below random sampling. '
    'TMU-PC is closest to these within-set diversity objectives, with an encoder margin instead of a '
    'vision–language judge.', False)])
para([('Loss- and sampling-level rebalancing. ', True), (
    'Random oversampling repeats real minority images; focal loss [21] down-weights easy examples; logit adjustment '
    '[22] shifts logits by class priors. We include all three as baselines that rebalance without synthetic images.', False)])
para([('Outlier detection and coverage. ', True), (
    'One-class SVMs [10] estimate the support of a distribution and can discard out-of-distribution samples. '
    'Facility location is a monotone submodular function for which greedy maximisation achieves a (1 − 1/e) '
    'approximation [11]; such functions are widely used for data subset selection [12].', False)])

# ---------------- 3 ----------------
H('3  Methods', 1)
figure(str(FIG / 'fig1_pipeline_en.png'), 15.5, 'Pipeline shared by all synthetic-image variants. Colours mark the three '
       'levels of filtering: the generator (snapshot selection), individual images (near-copy filter and margin gate) '
       'and the selected subset (selection rule). Variants differ only in the selection rule.')
H('3.1  Generation and filtering', 2)
para('For each class c with N_c real training images we set the budget K_c = N_c and generate a pool of ⌈3K_c⌉ '
     'images with a class-conditional StyleGAN2-ADA. Synthetic images are added to both classes, so the class '
     'ratio of the training set is unchanged while the number of images doubles; the class × source sampler '
     '(Section 4.2) then balances classes within each batch. Filtering thus acts at three levels: the generator '
     '(snapshot selection, Section 4.2), individual images (NC and gate) and the selected subset (selection rule).')
para([('Near-copy filter (NC). ', True), (
    'Using Inception-v3 features of the StyleGAN2-ADA metric network, let d_i be the distance from real image i to '
    'its nearest other real image and τ = Q_0.01({d_i}). Synthetic images identical to a training image are '
    'removed; images closer than τ to a training image are flagged for manual review; within the pool, among images '
    'closer than τ the one with the smaller index is kept.', False)])
para([('Margin gate. ', True), (
    'An encoder E_d (DenseNet121 trained on the real training data) yields a logit z. The class margin is m_1 = z '
    'for the positive class and m_0 = −z for the negative class. Only images with m_c ≥ 0 are kept, i.e. images that '
    'E_d assigns to the class they were generated for. The remaining set is the candidate set ℰ_c.', False)])
H('3.2  Selection rules', 2)
para([('Target-margin utility (TMU). ', True), (
    'Margins are normalised with statistics of the real training images of class c, m̄ = (m − a_c)/max(b_c, ε), '
    'and scored by', False)])
eq('T(m̄) = exp(−(m̄ − μ)² / 2σ²),')
para('where μ is a percentile of m̄ over real images with m > 0. TMU favours images of typical margin and penalises '
     'both very easy and borderline images.')
para([('Real-data coverage (RDC). ', True), (
    'With L2-normalised E_d embeddings and a Gaussian kernel κ(x, q) = exp(−‖x − q‖² / 2h²), where h is η times the '
    'median pairwise distance between real images of the class, the coverage of a selected set U is', False)])
eq('C(U) = (1/N_c) Σ_x [ max_{q∈U} κ(x, q) + λ log(1 + Σ_{q∈U} κ(x, q)) ],  λ = 0.01,')
para('where x ranges over the real training images of class c. The facility-location term rewards having at least '
     'one selected image near every real image; the logarithmic term guides selection after the first term '
     'saturates.')
para([('DASS-RC and TMU-PC. ', True), ('Both rules maximise', False)])
eq('F(U) = (α/K) Σ_{q∈U} T(q) + (1 − α) C(U)')
para('with exact lazy greedy under the budget K_c; F is a sum of monotone submodular functions. In DASS-RC the coverage '
     'reference set is the real training images of class c, as above. In TMU-PC the reference set is the filtered '
     'synthetic candidate set ℰ_c itself: each candidate x ∈ ℰ_c receives weight 1/|ℰ_c|, a candidate covers itself '
     '(κ = 1), and the kernel bandwidth h is still computed from real images. TMU-PC therefore spreads the selection '
     'over the variety that the generator produced, whereas DASS-RC anchors it to the real data. The two rules share '
     'all other components and hyperparameters. Hyperparameters (η, μ, σ, α) were tuned sequentially on validation '
     'data for DASS-RC with ConvNeXt-T and one seed, then locked for each dataset (Table 2) and reused unchanged by '
     'TMU-PC and the other ablations.')
table('Training-set constructions. All A-variants use the same filtered candidate set ℰ_c (except A00) and the same '
      'budget K_c = N_c per class.', ['Code', 'Construction', 'Role'],
      [['B0', 'Real images only, imbalanced', 'reference'],
       ['B2', 'Random oversampling of the minority class to 1:1', 'resampling baseline'],
       ['BF', 'Focal loss, γ = 2', 'loss baseline'], ['BL', 'Logit adjustment, τ = 1', 'loss baseline'],
       ['A00', 'Random from the raw pool (no NC, no gate)', 'effect of filtering'],
       ['A0', 'Random from ℰ_c', 'selection reference'],
       ['A1', 'Top-K by TMU', 'ablation: no coverage'], ['A2', 'Greedy RDC only (α = 0)', 'ablation: no TMU'],
       ['A3', 'TMU-PC: TMU + coverage of the synthetic pool ℰ_c', 'focus of this paper (identified post hoc)'],
       ['A4', 'Maximum margin + RDC', 'ablation: margin target'],
       ['A6', 'DASS-RC: TMU + coverage of real images', 'pre-specified rule']], [1.3, 8.6, 5.7], hl_rows={8})
table('Locked hyperparameters, tuned for DASS-RC on validation data and shared by all A-variants.', ['Dataset', 'η', 'μ (percentile)', 'σ', 'α'],
      [['ISIC 2016', '2', '50', '2', '0.25'], ['RSNA', '0.5', '50', '1', '0.5'], ['PCam', '0.5', '75', '1', '0.5']],
      [3.0, 2.0, 3.0, 2.0, 2.0])

# ---------------- 4 ----------------
H('4  Experimental Setup', 1)
H('4.1  Datasets', 2)
table('Datasets and split sizes (negative / positive).', ['Dataset', 'Modality', 'Size (px)', 'Train', 'Validation',
                                                         'Test', 'Unit'],
      [['ISIC 2016 [13]', 'Dermoscopy, RGB', '256', '618 / 148', '109 / 25', '304 / 75', 'image'],
       ['RSNA Pneumonia [14]', 'Chest X-ray, 1 channel', '256', '7,522 / 1,059', '1,606 / 226', '1,610 / 226',
        'patient'],
       ['PCam, 6:1 subset [15]', 'H&E histopathology', '128', '18,012 / 3,002', '3,864 / 644', '3,864 / 644',
        'slide (WSI)']], [3.2, 3.0, 1.5, 2.4, 2.1, 2.1, 1.6])
para('ISIC 2016 uses the official test set of the challenge (379 images); a validation set was held out from the '
     'official training data. RSNA contains one image per patient. For PCam we merged the official splits, removed '
     'duplicates and background patches, split by whole-slide image (WSI) into 70 / 15 / 15 % and subsampled '
     'negatives to a 6:1 ratio; the test set contains patches from 94 WSIs. Validation and test sets contain real '
     'images only.')
H('4.2  Generator, encoder and classifiers', 2)
para([('Generator training and snapshot selection. ', True), (
    'One class-conditional StyleGAN2-ADA [1] was trained per dataset on the real training images only (configuration '
    'paper256, batch 16, R1 weight γ = 1, adaptive augmentation target 0.6; horizontal flips disabled for chest '
    'X-rays because the anatomy is not left–right symmetric). Rather than taking the last checkpoint, we filtered '
    'the generator itself by selecting the snapshot that best matches the real data. Every 100 kimg, 1,000 images '
    'per class (3,000 for PCam) were generated and the kernel inception distance (KID; 50 subsets) was computed '
    'between generated and real training images of the same class, in the feature space of the encoder E_d '
    '(Section 3.1), following the domain-specific feature choice of HistoGAN [6]. KID was used instead of FID '
    'because it is unbiased for small sample sizes (148 malignant ISIC images). The snapshot score is the KID of '
    'the worst class (maximum over classes), so that both classes, which both receive synthetic images, must be '
    'well modelled; scores were smoothed with an exponential moving average (α = 0.5). Training stopped early when '
    'the smoothed score had not improved by at least 2 % for 5 consecutive snapshots after a minimum of 400 kimg, '
    'and the best snapshot was kept. Validation and test images were never used for snapshot selection.', False)])
table('Selected generator snapshots (KID in E_d feature space against real training images; lower is better).',
      ['Dataset', 'Trained (kimg)', 'Selected (kimg)', 'KID negative', 'KID positive', 'Stop reason'],
      [['ISIC 2016', '3,000', '2,600', '0.118', '0.115', 'cap of 3,000 kimg'],
       ['RSNA', '3,800', '3,300', '0.025', '0.027', 'early stopping (cap raised 3,000 → 4,500)'],
       ['PCam', '1,300', '800', '1.474', '0.058', 'early stopping']], [2.4, 2.2, 2.2, 2.1, 2.1, 5.0])
para('For RSNA the best snapshot coincided with the initial cap of 3,000 kimg, so the cap was raised to 4,500 kimg '
     'with the selection rule unchanged; training then stopped early. For PCam the rule was switched from FID to '
     'KID in E_d space after GAN training but before any classifier result, because FID fluctuated strongly between '
     'nearly identical snapshots; all snapshots were re-scored. KID values are not comparable across datasets '
     'because E_d differs. Candidate images were sampled from the selected snapshot with truncation ψ = 1 '
     '(no truncation) and fixed seeds.')
para('Classifiers were ImageNet-pretrained ResNet50 [16] (with frozen batch-normalisation statistics), ConvNeXt-T [17] '
     'and Swin-T [18], each with a global-average-pooling, dropout (0.3) and dense head. Training used a 5-epoch '
     'head phase (learning rate 1e-3) followed by up to 30 fine-tuning epochs (1e-5), batch size 16, early stopping '
     'with patience 8, and checkpoint selection by validation AP. Every construction used the same number of '
     'updates per epoch (⌈real training images / 16⌉), no data augmentation and no class weights. Variants with '
     'synthetic images used a class × source sampler: each batch contains 4 real negative, 4 synthetic negative, '
     '4 real positive and 4 synthetic positive images. Each configuration was trained with seeds 2026, 2027 and 2028.')
H('4.3  Evaluation and statistics', 2)
para('The pre-specified primary metric is AP of the positive class on the test set, which is predicted once. We also '
     'report the area under the ROC curve (AUROC) and, at the default threshold of 0.5, recall (sensitivity), '
     'specificity, F1, balanced accuracy and the Matthews correlation coefficient (MCC). Differences in AP were tested '
     'with a paired, class-stratified bootstrap (2,000 resamples) on the seed-averaged predictions, separately for '
     'each dataset × backbone, with Holm correction within three pre-specified families: research questions (A6 vs '
     'A1, A3, A4), baselines (A6 vs A0, B0, B2, BF, BL) and a post-hoc family involving A00. A post-hoc family compares '
     'TMU-PC with B0, B2, BF and BL at the 0.5 threshold (recall, F1, MCC; difference of seed-mean metrics, Holm over '
     '12 tests per cell). For PCam we additionally resampled whole slides.')
para([('Pre-specified versus post-hoc elements. ', True), (
    'The study protocol, registered before the test set was predicted, designated DASS-RC (A6) as the studied rule '
    'and TMU-PC (A3) as an ablation. TMU-PC is presented as the focus of this paper because it obtained the best mean '
    'rank across metrics on the test set (Section 5.1); this choice is post hoc. No hyperparameter was re-tuned for '
    'TMU-PC. The only pre-specified inferential comparison involving TMU-PC is the A6 vs A3 contrast; the comparison '
    'of TMU-PC with the rebalancing baselines at the 0.5 threshold was declared in the protocol after the results '
    'had been seen and before it was computed. The mean-rank summary, the 0.5-threshold report and the locked-specificity '
    'analysis are descriptive or exploratory.', False)])

# ---------------- 5 ----------------
H('5  Results', 1)
H('5.1  Overall ranking and primary metric', 2)
MET = [('ap_mean', 'AP'), ('roc_auc_mean', 'AUROC'), ('sensitivity_t05_mean', 'Recall'), ('f1_t05_mean', 'F1'),
       ('balanced_accuracy_t05_mean', 'BA'), ('mcc_t05_mean', 'MCC')]
sa = s[s.m.str.startswith('A')]
rk = {lab: sa.groupby(['dataset', 'model'])[col].rank(ascending=False).groupby(sa.m).mean() for col, lab in MET}
rk = pd.DataFrame(rk); rk['Mean'] = rk.mean(axis=1); rk = rk.sort_values('Mean')
NAMES = {'A3': 'A3 TMU-PC', 'A6': 'A6 DASS-RC', 'A0': 'A0 random', 'A00': 'A00 raw pool', 'A1': 'A1 TMU only',
         'A2': 'A2 RDC only', 'A4': 'A4 max margin + RDC'}
rows = []; bold = set(); hl = set()
for i, m in enumerate(rk.index):
    rows.append([NAMES[m]] + [f'{rk.loc[m, c]:.2f}' for c in rk.columns])
    if m == 'A3': hl.add(i)
for j, c in enumerate(rk.columns):
    bold.add((list(rk.index).index(rk[c].idxmin()), j + 1))
table('Mean rank of the seven synthetic-image variants over the nine dataset × backbone cells (1 = best; '
      'threshold-dependent metrics at 0.5). Descriptive; computed after the test results were available.',
      ['Variant'] + list(rk.columns), rows, [3.6, 1.7, 1.7, 1.7, 1.7, 1.7, 1.7, 1.7], bold=bold, hl_rows=hl)
para('Across six metrics and nine cells, TMU-PC had the best mean rank (Table 5), ranking first for AUROC, F1, '
     'balanced accuracy and MCC, second for recall and third for AP. DASS-RC ranked second overall and random selection from '
     'the filtered pool (A0) sixth; random selection from the unfiltered pool (A00) ranked last on every metric. '
     'The spread of mean ranks between the second and sixth variant was only 0.54, so the ordering among the filtered '
     'variants is not stable evidence of superiority.')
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
table('Test AP and AUROC, averaged over three backbones × three seeds. Best value per column in bold.',
      ['Code', 'ISIC AP', 'ISIC AUROC', 'RSNA AP', 'RSNA AUROC', 'PCam AP', 'PCam AUROC'], rows,
      [1.4, 2.4, 2.4, 2.4, 2.4, 2.4, 2.4], bold=bold, hl_rows=hl)
para('On ISIC, TMU-PC obtained the highest AP and AUROC of all constructions (0.628 and 0.826, versus 0.612 and 0.820 '
     'for DASS-RC, 0.615 and 0.822 for A0 and 0.594 and 0.815 for B0; Table 6). On RSNA and PCam the differences '
     'were small: on RSNA logit adjustment had the highest AP (0.454; focal loss 0.450, B0 0.449, TMU-PC 0.435), '
     'and on PCam focal loss had the highest AP (0.887) and TMU-PC (0.883) was 0.004 lower. On ISIC every rebalancing '
     'baseline was below B0 in AP (0.564–0.583). For reference, the best AP on '
     'the official ISIC 2016 leaderboard is 0.640 [13]; our models were trained on 766 images without augmentation.')
figure(str(FIG / 'fig2_forest_a3_en.png'), 16, 'Paired-bootstrap differences in test AP between TMU-PC (A3) and random '
       'selection (A0), TMU alone (A1) and DASS-RC (A6), for each dataset and backbone (95 % CI, seed-averaged '
       'predictions, 2,000 resamples). A positive value favours TMU-PC. Descriptive intervals computed post hoc, '
       'without multiplicity correction; the A3 − A6 interval is the mirror of the pre-specified A6 vs A3 test.')
para('TMU-PC exceeded DASS-RC in AP in all three ISIC cells (by 0.006, 0.015 and 0.022 for ResNet50, ConvNeXt-T and '
     'Swin-T), but none of these differences was significant (smallest p_Holm = 0.26; Table 9 in Appendix A, Figure 2). On RSNA '
     'and PCam the sign of the A6 − A3 difference varied by backbone, with magnitudes of at most 0.006; the only '
     'significant contrast between the two rules on any metric was a higher AUROC for DASS-RC on PCam with ConvNeXt-T '
     '(+0.002, p_Holm = 0.039). Filtering mattered more than the choice among filtered variants: A0 exceeded A00 '
     'significantly on ISIC with ConvNeXt-T, and A00 ranked last on every metric. In the descriptive intervals of '
     'Figure 2, TMU-PC exceeded random selection on PCam with all three backbones (+0.005 to +0.010, intervals '
     'excluding zero), but not on ISIC or RSNA; against TMU alone the interval excluded zero once in each direction '
     '(ISIC, ConvNeXt-T, +0.028; PCam, ConvNeXt-T, −0.005). These intervals are uncorrected and were computed after '
     'the test results were seen, so they do not constitute a confirmatory test of TMU-PC.')
H('5.2  Recall at the default threshold', 2)
R = s.groupby(['dataset', 'm'])[['sensitivity_t05_mean', 'specificity_t05_mean', 'f1_t05_mean', 'mcc_t05_mean']].mean()
rows = []; hl = set()
for i, m in enumerate(ORDER):
    rows.append([m + ('†' if m == 'BL' else '')] + [f'{f1(R.loc[(ds, m), "sensitivity_t05_mean"])} / {f1(R.loc[(ds, m), "specificity_t05_mean"])}'
                       for ds in DS])
    if m == 'A3': hl.add(i)
table('Recall / specificity (%) at threshold 0.5, averaged over backbones and seeds (exploratory). †BL is reported but not ranked: it predicts with unadjusted logits.',
      ['Code', 'ISIC', 'RSNA', 'PCam'], rows, [1.6, 4.0, 4.0, 4.0], hl_rows=hl)
para('At threshold 0.5 (Table 7), every synthetic-image variant increased recall over B0 at the cost of specificity. '
     'Excluding logit adjustment (BL), whose 0.5 operating point is not comparable because it predicts with unadjusted logits, TMU-PC ranked 1st, 3rd and 3rd of ten constructions in recall on ISIC, RSNA and PCam (57.2 %, 63.7 % and '
     '84.0 %, versus 54.8 %, 59.5 % and 84.6 % for DASS-RC and 39.1 %, 24.8 % and 77.4 % for B0), with specificity '
     '1.8 and 0.8 points lower than DASS-RC on ISIC and RSNA and 0.3 points higher on PCam. To separate discrimination from threshold shift, we fixed the '
     'decision threshold on validation data to reach 90 % specificity and applied it once to the test set. Under '
     'this protocol recall differences shrank to a few points: TMU-PC versus A0 was +2.4, −0.2 and +0.9 points on '
     'ISIC, RSNA and PCam (50.5, 56.1 and 91.2 %), and TMU-PC versus DASS-RC +1.2, +1.7 and −0.1 points. These '
     'contrasts were not part of the tested families. For DASS-RC, 5 of 72 Holm-corrected comparisons with A0, A00 '
     'and B0 were significant (four favouring A6 on PCam, one favouring B0 on ISIC), and none against A0 survived '
     'slide-level resampling.')
H('5.3  TMU-PC versus rebalancing baselines at the default threshold', 2)
T = pd.read_csv(f'{SNAP}/a3_t05_bootstrap.csv')
T = T[(T.dataset != 'PCam') | (T.bootstrap == 'wsi')]
T['b'] = T.comparison.str.split(' vs ').str[1].str.split('_').str[0]
rows = []
for met, lab in [('recall', 'Recall'), ('f1', 'F1'), ('mcc', 'MCC')]:
    r = [lab]
    for b in ['B0', 'B2', 'BF', 'BL']:
        t = T[(T.metric == met) & (T.b == b)]; sg = t.p_holm < 0.05
        r.append(f'{int((sg & (t.delta > 0)).sum())} / {int((sg & (t.delta < 0)).sum())}')
    rows.append(r)
table('TMU-PC versus the rebalancing baselines at threshold 0.5: number of dataset × backbone cells (of nine) with a '
      'significant difference, TMU-PC higher / TMU-PC lower (paired bootstrap of seed-mean metrics, 2,000 resamples, '
      'Holm over 12 tests per cell; PCam resampled by slide; post hoc).',
      ['Metric', 'vs B0', 'vs B2 (ROS)', 'vs BF (focal)', 'vs BL† (logit adj.)'], rows, [2.4, 2.8, 2.8, 2.8, 3.2])
para('TMU-PC achieved significantly higher recall than the imbalanced baseline in all nine cells and than focal loss '
     'in eight (Table 8), for example +0.49 against focal loss on RSNA with ResNet50, and significantly higher F1 than '
     'both in four cells. Against the two class-balanced baselines the picture differed: F1 and MCC differed '
     'significantly from oversampling in one cell and from logit adjustment in two, all favouring TMU-PC, while logit '
     'adjustment reached significantly higher recall in six cells. On PCam, focal loss had a significantly higher MCC '
     'than TMU-PC with ResNet50 and ConvNeXt-T. The advantage of TMU-PC at the default threshold therefore reflects '
     'class balancing, which it shares with oversampling and logit adjustment. Logit adjustment predicts with '
     'unadjusted logits in our implementation, so its 0.5-threshold operating point is not strictly comparable.')

# ---------------- 6 ----------------
H('6  Margin Distribution and the Coverage Reference', 1)
figure(str(FIG / 'fig3_margin_en.png'), 16, 'Distribution of the E_d margins of positive synthetic images over the quintiles '
       'of the real positive training margins (real images: 20 % per bin by construction). TV: total-variation '
       'distance to the real distribution.')
para('We binned the E_d margins of the real positive training images into quintiles and measured how each selected '
     'set distributes over these bins (Figure 3). The gate removes the low-margin tail entirely, although 14–36 % of '
     'real images have negative margin, and TMU trims both tails further. Both TMU-based rules are therefore further '
     'from the real margin distribution than random selection from the same candidates: the total-variation '
     'distance for the positive class was 0.405, 0.556 and 0.232 for TMU-PC on ISIC, RSNA and PCam, versus 0.432, '
     '0.577 and 0.238 for DASS-RC and 0.351, 0.130 and 0.228 for A0.')
para('TMU-PC and DASS-RC selected 86–95 % of the same images; they differ only in the 5–14 % chosen by the coverage '
     'term. Covering the synthetic pool rather than the real images favours candidates in regions that real images '
     'cover sparsely, which adds images that are novel with respect to the training set. This is consistent with '
     'TMU-PC differing most from DASS-RC on ISIC, where the positive class has only 148 real images to serve as '
     'coverage anchors, and least on PCam, where it has 3,002. It does not, however, restore the margin distribution, '
     'which is set mainly by the gate and TMU.')

# ---------------- 7 ----------------
H('7  Discussion and Limitations', 1)
para('Measuring coverage over the synthetic pool rather than over the real images gave the most consistent '
     'descriptive ranking in our benchmark, with the clearest advantage on the dataset with the fewest real positive '
     'images. This agrees with Hen et al. [19], who found that a within-set diversity term helps when combined with '
     'a strong label-correctness score and that selection helps more when real data are scarcer. The same work also '
     'reports that diversity alone, or diversity combined with a weak judge such as a classifier trained on the few '
     'real images, does not beat random selection; Kumarasinghe et al. [20] report that within-set diversity alone '
     'falls below random sampling for synthetic skin lesions. In our setting the label-correctness signal is an '
     'encoder margin, and the gain of TMU-PC over random selection was small and not significant on RSNA and PCam, '
     'where real images are plentiful. A stronger correctness judge may be needed for within-set coverage to pay '
     'off reliably.')
para('Several limitations apply. (i) TMU-PC was identified as the best-ranked rule after the test results were seen; '
     'the pre-specified rule was DASS-RC, and none of the AP differences between the two was significant. A '
     'confirmatory study with TMU-PC declared in advance, on data whose test results have not been examined, is '
     'required before TMU-PC can be recommended. (ii) Hyperparameters were tuned for DASS-RC on one backbone and '
     'seed and reused by TMU-PC, which may not be optimal for it. (iii) A0 and A00 used a single random draw. (iv) '
     'The same encoder E_d was used for GAN snapshot selection, the gate and the selection rules. (v) Each dataset '
     'used one generator and one pool; class leakage in the conditional GAN reduced the gate pass rate of positive '
     'images by 11–25 points relative to real images. (vi) With a fixed number of updates and a class × source '
     'sampler, synthetic-image variants see each real negative image about 0.3 times per epoch, compared with once '
     'for B0. (vii) Frozen batch normalisation for ResNet50, the 0.5-threshold report and the A00 variant were '
     'decided after part of the test results had been seen; all decisions are documented with dates in the '
     'protocol, as was the comparison with the rebalancing baselines at the 0.5 threshold. (viii) The ISIC test set is '
     'small (75 positives).')

# ---------------- 8 ----------------
H('8  Conclusion', 1)
para('In a controlled comparison on three imbalanced medical imaging tasks, selecting GAN-synthesized images by '
     'target margin together with coverage of the filtered synthetic pool (TMU-PC) obtained the best overall rank '
     'among seven synthetic-image variants and the best AP on ISIC 2016, the dataset with the fewest real positive '
     'images. Its advantages over coverage of the real images and over random selection were small and not '
     'statistically significant, and it was identified after the test results were seen. At the default threshold '
     'it outperformed the imbalanced baseline and focal loss but not oversampling or logit adjustment, so its gain '
     'there reflects class balancing. Filtering the pool '
     'mattered more than the choice of selection rule, and recall gains at the default threshold mainly reflected '
     'threshold shifts. TMU-PC is a candidate for a pre-registered confirmatory evaluation, preferably in settings '
     'with few real images and with a stronger label-correctness judge.')
para([('Data and code availability. ', True), ('[To be completed: repository URL and licence; artefacts to be released '
      'upon submission.]', False)], italic=False)

# ---------------- refs ----------------
H('Appendix A  Pre-specified test families', 1)
para('The pre-specified Holm families of the study protocol place DASS-RC (A6), the pre-specified rule, on the left-hand side of every comparison. They are reported here for completeness (Table 9); the contrast relevant to TMU-PC is A6 vs A3.')
table('Holm-corrected paired bootstrap tests of AP (image-level; 9 dataset × backbone cells).',
      ['Family', 'Comparisons', 'Significant (p_Holm < 0.05)'],
      [['Research questions: A6 vs A1, A3, A4', '27', '0 (smallest p_Holm = 0.26)'],
       ['Baselines: A6 vs A0, B0, B2, BF, BL', '45', '7: A6 < B0, BF, BL (RSNA, ResNet50); A6 > A0, A6 > B2 '
        '(PCam, ResNet50); A6 > A0, A6 < BF (PCam, ConvNeXt-T)'],
       ['Post hoc: A6 vs A00, A0 vs A00', '18', '2: A0 > A00 (ISIC, ConvNeXt-T); A6 > A00 (PCam, Swin-T)']],
      [5.5, 2.4, 8.2])

H('References', 1)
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
