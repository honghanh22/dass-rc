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
OUT = sys.argv[1] if len(sys.argv) > 1 else str(HERE / 'build' / 'DASS-RC_conference_paper_draft.docx')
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
t.add_run('Does Targeted Selection of GAN-Synthesized Images Help Imbalanced Medical Image Classification? '
          'A Controlled Comparison on Three Datasets')
para('[Author names and affiliations — to be completed]', italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)

p = para([('Abstract. ', True), (
    'Class-conditional generative adversarial networks (GANs) are often used to enlarge the minority class in medical '
    'image classification, and several works filter or select the generated images before training. Whether a '
    'principled selection rule improves over simply sampling filtered synthetic images at random is rarely tested '
    'under controlled conditions. We compare eleven training-set constructions on three imbalanced binary tasks '
    '(ISIC 2016 dermoscopy, RSNA Pneumonia chest radiographs and a 6:1 subset of PatchCamelyon histopathology) with '
    'three backbones (ResNet50, ConvNeXt-T, Swin-T) and three seeds each (297 training runs). All synthetic-image '
    'variants share the same generator (snapshot chosen by class-wise KID against real training data), candidate pool, near-copy filter, margin gate, sampler and number of updates, '
    'and differ only in the selection rule: random, target-margin utility (TMU), real-data coverage (RDC), their '
    'combination (DASS-RC), coverage measured against the synthetic pool, or maximum margin. With average precision '
    '(AP) as the pre-specified primary metric, none of the 27 pre-specified comparisons between DASS-RC and its '
    'ablations was significant after Holm correction, and DASS-RC did not consistently outperform random selection '
    'from the same filtered candidates. A margin diagnostic suggests why: the gate and TMU concentrate the selected '
    'images in a narrow margin band, whereas random selection preserves the broader distribution of real images. At '
    'the default 0.5 threshold, all rebalancing strategies trade specificity for recall; when the specificity is '
    'fixed on validation data, recall differences between methods shrink to 1–4 percentage points. We release the '
    'protocol and code to support controlled evaluation of synthetic-data selection.', False)])
para([('Keywords: ', True), ('synthetic data, GAN, data selection, class imbalance, medical image classification', False)],
     align=WD_ALIGN_PARAGRAPH.LEFT)

# ---------------- 1 ----------------
H('1  Introduction', 1)
para('Medical image classification datasets are frequently imbalanced: positive findings such as melanoma, pneumonia '
     'or metastatic tissue are rarer than negative cases. Conditional GANs such as StyleGAN2-ADA [1] can generate '
     'additional images for each class, and synthetic augmentation has been reported to improve classifiers in some '
     'settings [3] but not in others [4, 9]. Because generated images vary in quality, a line of work filters or '
     'selects them before training, using classifier confidence, feature distance to real data, reinforcement '
     'learning or similarity to the opposite class [5–8].')
para('Two questions are rarely separated in this literature. First, how much of the benefit comes from filtering out '
     'poor images, and how much from choosing among the remaining good ones? Second, does a selection rule designed '
     'for difficulty and coverage beat a random draw from the same filtered candidates when everything else, '
     'including the number of training updates, is held fixed? We address these questions with a controlled '
     'comparison in which all synthetic-image variants share the generator, candidate pool, filters, budget, '
     'sampler and optimisation schedule.')
para('We study DASS-RC, a selection rule that combines a target-margin utility (TMU), which favours images of typical '
     'rather than extreme classifier margin, with real-data coverage (RDC), a facility-location objective that '
     'rewards covering all real training images of the class. We evaluate it against random selection, its '
     'ablations and loss- or resampling-based baselines. Our contributions are:')
bullet('A controlled benchmark of eleven training-set constructions on three imbalanced medical imaging tasks, three '
       'backbones and three seeds, with a pre-specified primary metric, Holm-corrected paired bootstrap tests and '
       'cluster-level (whole-slide) resampling for histopathology.')
bullet('A decomposition of the effect of synthetic data into filtering (near-copy removal and margin gate) and '
       'selection, showing that targeted selection does not consistently beat random selection after filtering.')
bullet('A margin-distribution diagnostic that explains this result, and an analysis showing that recall differences '
       'at the 0.5 threshold mostly reflect threshold shifts induced by rebalancing.')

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
    'coverage of every real image.', False)])
para([('Outlier detection and coverage. ', True), (
    'One-class SVMs [10] estimate the support of a distribution and can discard out-of-distribution samples. '
    'Facility location is a monotone submodular function for which greedy maximisation achieves a (1 − 1/e) '
    'approximation [11]; such functions are widely used for data subset selection [12].', False)])
para([('Loss-level rebalancing. ', True), (
    'Focal loss [13] down-weights easy examples and logit adjustment [14] shifts logits by class priors; we include '
    'both as baselines.', False)])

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
para([('DASS-RC. ', True), ('The combined objective', False)])
eq('F(U) = (α/K) Σ_{q∈U} T(q) + (1 − α) C(U)')
para('is a sum of monotone submodular functions and is maximised with exact lazy greedy under the budget K_c. '
     'Hyperparameters (η, μ, σ, α) were tuned sequentially on validation data with ConvNeXt-T and one seed, and then '
     'locked for each dataset (Table 2).')
table('Training-set constructions. All A-variants use the same filtered candidate set ℰ_c (except A00) and the same '
      'budget K_c = N_c per class.', ['Code', 'Construction', 'Role'],
      [['B0', 'Real images only, imbalanced', 'reference'],
       ['B2', 'Random oversampling of the minority class to 1:1', 'resampling baseline'],
       ['BF', 'Focal loss, γ = 2', 'loss baseline'], ['BL', 'Logit adjustment, τ = 1', 'loss baseline'],
       ['A00', 'Random from the raw pool (no NC, no gate)', 'effect of filtering'],
       ['A0', 'Random from ℰ_c', 'selection reference'],
       ['A1', 'Top-K by TMU', 'ablation: no RDC'], ['A2', 'Greedy RDC only (α = 0)', 'ablation: no TMU'],
       ['A3', 'TMU + coverage of ℰ_c instead of real images', 'ablation: coverage reference'],
       ['A4', 'Maximum margin + RDC', 'ablation: margin target'],
       ['A6', 'DASS-RC: TMU + RDC', 'studied rule']], [1.3, 9.0, 5.3], hl_rows={10})
table('Locked DASS-RC hyperparameters (selected on validation data).', ['Dataset', 'η', 'μ (percentile)', 'σ', 'α'],
      [['ISIC 2016', '2', '50', '2', '0.25'], ['RSNA', '0.5', '50', '1', '0.5'], ['PCam', '0.5', '75', '1', '0.5']],
      [3.0, 2.0, 3.0, 2.0, 2.0])

# ---------------- 4 ----------------
H('4  Experimental Setup', 1)
H('4.1  Datasets', 2)
table('Datasets and split sizes (negative / positive).', ['Dataset', 'Modality', 'Size (px)', 'Train', 'Validation',
                                                         'Test', 'Unit'],
      [['ISIC 2016 [15]', 'Dermoscopy, RGB', '256', '618 / 148', '109 / 25', '304 / 75', 'image'],
       ['RSNA Pneumonia [16]', 'Chest X-ray, 1 channel', '256', '7,522 / 1,059', '1,606 / 226', '1,610 / 226',
        'patient'],
       ['PCam, 6:1 subset [17]', 'H&E histopathology', '128', '18,012 / 3,002', '3,864 / 644', '3,864 / 644',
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
para('Classifiers were ImageNet-pretrained ResNet50 [18] (with frozen batch-normalisation statistics), ConvNeXt-T [19] '
     'and Swin-T [20], each with a global-average-pooling, dropout (0.3) and dense head. Training used a 5-epoch '
     'head phase (learning rate 1e-3) followed by up to 30 fine-tuning epochs (1e-5), batch size 16, early stopping '
     'with patience 8, and checkpoint selection by validation AP. Every construction used the same number of '
     'updates per epoch (⌈real training images / 16⌉), no data augmentation and no class weights. Variants with '
     'synthetic images used a class × source sampler: each batch contains 4 real negative, 4 synthetic negative, '
     '4 real positive and 4 synthetic positive images. Each configuration was trained with seeds 2026, 2027 and 2028.')
H('4.3  Evaluation and statistics', 2)
para('The pre-specified primary metric is AP of the positive class on the test set, which is predicted once. We also '
     'report the area under the ROC curve (AUROC) and, at the default threshold of 0.5, recall (sensitivity), '
     'specificity, F1 and the Matthews correlation coefficient (MCC). Differences in AP were tested with a paired, '
     'class-stratified bootstrap (2,000 resamples) on the seed-averaged predictions, separately for each dataset × '
     'backbone, with Holm correction within three pre-specified families: research questions (A6 vs A1, A3, A4), '
     'baselines (A6 vs A0, B0, B2, BF, BL) and a post-hoc family involving A00. For PCam we additionally resampled '
     'whole slides. The choice of reporting metrics at threshold 0.5 and the locked-specificity analysis were added '
     'after the primary results had been seen and are exploratory.')

# ---------------- 5 ----------------
H('5  Results', 1)
H('5.1  Primary metric', 2)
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
table('Test AP and AUROC, averaged over three backbones × three seeds. Best value per column in bold.',
      ['Code', 'ISIC AP', 'ISIC AUROC', 'RSNA AP', 'RSNA AUROC', 'PCam AP', 'PCam AUROC'], rows,
      [1.4, 2.4, 2.4, 2.4, 2.4, 2.4, 2.4], bold=bold, hl_rows=hl)
para('Table 5 shows that differences between constructions are small relative to differences between datasets. On '
     'ISIC, all filtered synthetic variants exceed B0 in AP (0.601–0.628 vs 0.594), while the raw-pool variant A00 '
     'matches B0. On RSNA and PCam, the loss-based baselines BF and BL obtain the highest AP and no synthetic variant '
     'exceeds B0 by more than 0.001 on average. For reference, the best AP on the official ISIC 2016 leaderboard is 0.640 [15]; our '
     'models were trained on 766 images without augmentation.')
table('Holm-corrected paired bootstrap tests of AP (image-level; 9 dataset × backbone cells).',
      ['Family', 'Comparisons', 'Significant (p_Holm < 0.05)'],
      [['Research questions: A6 vs A1, A3, A4', '27', '0 (smallest p_Holm = 0.26)'],
       ['Baselines: A6 vs A0, B0, B2, BF, BL', '45', '7: A6 < B0, BF, BL (RSNA, ResNet50); A6 > A0, A6 > B2 '
        '(PCam, ResNet50); A6 > A0, A6 < BF (PCam, ConvNeXt-T)'],
       ['Post hoc: A6 vs A00, A0 vs A00', '18', '2: A0 > A00 (ISIC, ConvNeXt-T); A6 > A00 (PCam, Swin-T)']],
      [5.5, 2.4, 8.2])
figure(str(FIG / 'fig2_forest_en.png'), 16, 'Paired-bootstrap differences in test AP between DASS-RC (A6) and its three '
       'ablations for each dataset and backbone (95 % CI, seed-averaged predictions). All intervals include zero.')
para('None of the 27 comparisons addressing the research questions was significant (Table 6, Figure 2): adding coverage to '
     'TMU (A6 vs A1), measuring coverage against real rather than synthetic images (A6 vs A3) and targeting a '
     'typical rather than maximal margin (A6 vs A4) produced no detectable change in AP. Among baseline comparisons, '
     'the significant differences did not share a direction across datasets. When PCam was resampled by slide, only '
     'A6 > A0 for ResNet50 remained significant (p_Holm = 0.010). Excluding three ISIC test images that are pixel '
     'duplicates of training images left 28 of 30 ISIC conclusions unchanged.')
H('5.2  Recall at the default threshold', 2)
R = s.groupby(['dataset', 'm'])[['sensitivity_t05_mean', 'specificity_t05_mean', 'f1_t05_mean', 'mcc_t05_mean']].mean()
rows = []; hl = set()
for i, m in enumerate(ORDER):
    rows.append([m] + [f'{f1(R.loc[(ds, m), "sensitivity_t05_mean"])} / {f1(R.loc[(ds, m), "specificity_t05_mean"])}'
                       for ds in DS])
    if m == 'A6': hl.add(i)
table('Recall / specificity (%) at threshold 0.5, averaged over backbones and seeds (exploratory).',
      ['Code', 'ISIC', 'RSNA', 'PCam'], rows, [1.6, 4.0, 4.0, 4.0], hl_rows=hl)
para('At threshold 0.5 (Table 7), every rebalancing strategy increased recall over B0 at the cost of specificity. '
     'DASS-RC ranked 3rd, 8th and 2nd of ten methods in recall on ISIC, RSNA and PCam (BL excluded because it '
     'predicts with unadjusted logits). On RSNA, oversampling (B2) reached 71.5 % recall versus 59.5 % for A6, but '
     'with 81.2 % versus 87.5 % specificity. To separate discrimination from threshold shift, we fixed the decision '
     'threshold on validation data to reach 90 % or 95 % specificity and applied it once to the test set. Under this '
     'protocol, recall differences between methods shrank to 1–4 percentage points; A6 versus A0 was +1.2, −1.9 and '
     '+1.0 points at 90 % specificity on ISIC, RSNA and PCam, and 6 of 108 Holm-corrected comparisons were '
     'significant (five favouring A6 over B2, BF or A00 in single dataset × backbone cells, none against A0 after '
     'slide-level resampling).')

# ---------------- 6 ----------------
H('6  Why Targeted Selection Does Not Beat Random Selection', 1)
figure(str(FIG / 'fig3_margin_en.png'), 16, 'Distribution of the E_d margins of positive synthetic images over the quintiles '
       'of the real positive training margins (real images: 20 % per bin by construction). TV: total-variation '
       'distance to the real distribution.')
para('We binned the E_d margins of the real positive training images into quintiles and measured how each selected '
     'set distributes over these bins (Figure 3). The gate removes the low-margin tail entirely, although 14–36 % of '
     'real images have negative margin. TMU additionally trims both tails: on ISIC and RSNA, 90–98 % of the images '
     'selected by A6 fall into the third and fourth quintiles. As a result, rules that use TMU (A1, A3, A6) or '
     'maximal margin (A4) are further from the real margin distribution than random selection from the same '
     'candidates (A0). On RSNA the distance rises from 0.13 for A0 to 0.58 for A6. Random selection inherits the '
     'broader distribution of ℰ_c and therefore represents the variability of real images better. On PCam, where '
     'all selected sets are similarly distant, the selection rules perform alike.')
para('Filtering itself has a mixed effect. On ISIC the gate removed 49 % of positive candidates and doubled the '
     'distance to the real margin distribution, yet A0 outperformed A00 in AP and recall, which suggests that the '
     'removed images were indeed of low quality. A gate relaxed by calibration lowered AP on ISIC in a preliminary '
     'single-seed run. On RSNA the gate changed the distribution little, and the main distortion came from TMU.')

# ---------------- 7 ----------------
H('7  Discussion and Limitations', 1)
para('Our results agree with reports that synthetic augmentation does not reliably improve classifiers when '
     'experiments are controlled [4, 9]. Under a fixed training budget, the benefit of synthetic images over the '
     'imbalanced baseline was small and dataset-dependent, and the choice of which filtered images to use mattered '
     'less than whether to filter at all. Selection objectives that concentrate on a band of typical margins reduce '
     'diversity; a rule intended to help may therefore need to match, rather than narrow, the real margin '
     'distribution.')
para('Several limitations apply. (i) Hyperparameters were tuned only for DASS-RC, on one backbone and seed, which '
     'favours A6. (ii) A0 and A00 used a single random draw. (iii) The same encoder E_d was used for GAN snapshot '
     'selection, the gate and the selection rules. (iv) Each dataset used one generator and one pool, so results '
     'may depend on generator quality; class leakage in the conditional GAN reduced the gate pass rate of positive '
     'images by 11–25 points relative to real images. (v) Several design decisions — frozen batch normalisation for '
     'ResNet50, the 0.5-threshold report and the A00 variant — were made after part of the test results had been '
     'seen; all are documented with dates in the released protocol. (vi) The ISIC test set is small (75 positives).')

# ---------------- 8 ----------------
H('8  Conclusion', 1)
para('In a controlled comparison on three imbalanced medical imaging tasks, selecting GAN-synthesized images by '
     'target margin and real-data coverage did not outperform random selection from the same filtered candidates, '
     'and none of its components produced a detectable gain in average precision. Recall gains at the default '
     'threshold mainly reflected threshold shifts. A margin diagnostic indicates that targeted selection narrows the '
     'distribution of synthetic images relative to real data. Future selection rules should be evaluated against a '
     'random draw from the same filtered pool, at matched specificity and with cluster-aware statistics.')
para([('Data and code availability. ', True), ('[To be completed: repository URL and licence; artefacts to be released '
      'upon submission.]', False)], italic=False)

# ---------------- refs ----------------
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
