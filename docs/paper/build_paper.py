"""Build the short paper (A4, two columns) from the text below and the figures
of ``scripts/reid_paper_figures.py``.

    pip install reportlab pyphen
    python scripts/reid_paper_figures.py      # figures + numbers.json
    python docs/paper/build_paper.py          # docs/paper/paper.pdf

Uses the Times New Roman TTF shipped with macOS (``FONT_DIR``).
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    CondPageBreak,
    Frame,
    FrameBreak,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIGS = ROOT / "results" / "figures" / "paper"
FONT_DIR = Path("/System/Library/Fonts/Supplemental")
AUTHORS = "Author names"  # to fill in
AFFILIATION = (
    "Team 07 · HABS Neuro-AI Hackathon · Université Paris-Saclay, November 2026"
)

for name, file in (
    ("TNR", "Times New Roman.ttf"),
    ("TNR-B", "Times New Roman Bold.ttf"),
    ("TNR-I", "Times New Roman Italic.ttf"),
    ("TNR-BI", "Times New Roman Bold Italic.ttf"),
):
    pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / file)))
pdfmetrics.registerFontFamily(
    "TNR", normal="TNR", bold="TNR-B", italic="TNR-I", boldItalic="TNR-BI"
)

PAGE_W, PAGE_H = A4
LM = RM = 17 * mm
TM, BM = 16 * mm, 17 * mm
GAP = 6 * mm
TEXT_W = PAGE_W - LM - RM
COL_W = (TEXT_W - GAP) / 2
INK = colors.HexColor("#1f2328")
MUTED = colors.HexColor("#59636e")
RULE = colors.HexColor("#8c959f")

HYPH = {"hyphenationLang": "en_US", "embeddedHyphenation": 1, "uriWasteReduce": 0.3}
BODY = ParagraphStyle(
    "body",
    fontName="TNR",
    fontSize=9.2,
    leading=11.1,
    alignment=TA_JUSTIFY,
    textColor=INK,
    **HYPH,
)
BODY_I = ParagraphStyle("bodyi", parent=BODY, firstLineIndent=9)
H1 = ParagraphStyle(
    "h1",
    fontName="TNR-B",
    fontSize=10,
    leading=12,
    spaceBefore=7,
    spaceAfter=3,
    textColor=INK,
)
H2 = ParagraphStyle(
    "h2",
    fontName="TNR-BI",
    fontSize=9.2,
    leading=11.1,
    spaceBefore=4,
    spaceAfter=1,
    textColor=INK,
)
CAP = ParagraphStyle(
    "cap",
    fontName="TNR",
    fontSize=8,
    leading=9.6,
    alignment=TA_JUSTIFY,
    textColor=INK,
    **HYPH,
)
TITLE = ParagraphStyle(
    "title",
    fontName="TNR-B",
    fontSize=16.5,
    leading=19.5,
    alignment=TA_CENTER,
    textColor=INK,
)
AUTH = ParagraphStyle(
    "auth",
    fontName="TNR",
    fontSize=10.5,
    leading=13,
    alignment=TA_CENTER,
    textColor=MUTED,
)
AFF = ParagraphStyle(
    "aff",
    fontName="TNR-I",
    fontSize=8.8,
    leading=11,
    alignment=TA_CENTER,
    textColor=INK,
)
ABS = ParagraphStyle(
    "abs", parent=BODY, fontSize=9, leading=10.9, leftIndent=8 * mm, rightIndent=8 * mm
)
REF = ParagraphStyle(
    "ref",
    fontName="TNR",
    fontSize=7.4,
    leading=8.6,
    alignment=TA_LEFT,
    leftIndent=10,
    firstLineIndent=-10,
    textColor=INK,
)
CELL = ParagraphStyle("cell", fontName="TNR", fontSize=7.8, leading=9.2, textColor=INK)
CELL_B = ParagraphStyle("cellb", parent=CELL, fontName="TNR-B")


def P(text, style=BODY_I):
    return Paragraph(text, style)


def figure(stem: str, caption: str, width: float = TEXT_W) -> list:
    img = Image(str(FIGS / f"{stem}.png"))
    img.drawWidth, img.drawHeight = width, width * img.imageHeight / img.imageWidth
    return [img, Spacer(1, 3), Paragraph(caption, CAP)]


def table(rows: list, widths: list, caption: str, bold_rows=(), rules=()) -> list:
    data = [
        [Paragraph(c, CELL_B if (i == 0 or i in bold_rows) else CELL) for c in r]
        for i, r in enumerate(rows)
    ]
    t = Table(data, colWidths=widths, hAlign="LEFT")
    style = [
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, INK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, INK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.3),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
    ]
    style += [("LINEABOVE", (0, r), (-1, r), 0.4, RULE) for r in rules]
    t.setStyle(TableStyle(style))
    return [Paragraph(caption, CAP), Spacer(1, 3), t]


# ---------------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------------
TITLE_TEXT = "Eleven Judges, One Vote: Recognising a Person a Week Later<br/>from EEG, Heartbeat Shape and Breathing"

ABSTRACT = (
    "<b>Abstract.</b> Physiological recordings are usually shared under a pseudonym, on the assumption that "
    "they do not identify anyone. We test this assumption on the HABS multimodal dataset by asking whether a "
    "recording made on one day can be matched to the same person among everyone recorded about a week earlier. "
    "On 208 people recorded on two days, we compare published fingerprinting methods, simple baselines and a "
    "final model under one protocol in which test people are never seen during training. Published "
    "fingerprinting methods identify 91 to 99% of people within a session but only 7 to 38% across days, in "
    "galleries of about 200 people, so most of what they capture belongs to the session rather than to the person. In "
    "galleries of 40 to 44 people, a linear discriminant model trained to ignore day-to-day changes reaches "
    "82.7% rank-1, above a demographic control (age and sex, 71.3%). Our final model averages the normalised "
    "scores of 11 judges: linear discriminant models and small contrastive networks, one per signal, applied "
    "to the resting state and to the video task recorded the same day. Each judge alone identifies 15 to 78% "
    "of people, but they fail on different people, and their plain average reaches 97.1% rank-1 (95% CI "
    "94.7 to 99.0) and 99.5% rank-5, for a chance level of 2.4%. The same score tells when the person was not "
    "enrolled (AUC 0.97). Self-supervised pretraining on 140 h of video EEG, end-to-end fusion and tuned "
    "fusion weights brought no gain."
)

INTRO = [
    P(
        "EEG and ECG have long been studied as biometric traits [2, 3], and the idea that brain activity "
        "carries an individual signature has gained weight in neuroimaging: functional connectivity identifies "
        "people across fMRI sessions [4], and the spectra of a few seconds of MEG are enough to tell individuals "
        "apart [5]. If short physiological recordings identify people, then a dataset released under pseudonyms "
        "is not anonymous, which matters for how such data are shared.",
        BODY,
    ),
    P(
        "The difficulty lies in the session. Between two visits the EEG cap sits slightly differently, "
        "electrode impedances change, ECG electrodes move, and the person's state differs. Many fingerprinting "
        "results come from a single session, where a model can rely on these session-specific factors. Within "
        "a day, identification is close to trivial on our data. Across days, it is not."
    ),
    P(
        "We ask a narrow question: <i>given a day-2 recording, can we find the same person among all people "
        "recorded on day 1, and how much of the answer comes from the person rather than from the session?</i> "
        "Our contributions are (i) a common evaluation protocol with a demographic control, used by the whole "
        "team, (ii) a reproduction of four published or standard methods on the HABS data, within and across "
        "days, (iii) a final model, a score-level ensemble of linear and contrastive judges that reaches 97.1% "
        "rank-1, and (iv) an analysis of absent people and of approaches that did not help."
    ),
]

DATA = [
    P(
        "<b>Dataset.</b> The HABS dataset [1] contains synchronised 64-channel EEG (ANT Neuro, 1 kHz), ECG from "
        "two infraclavicular electrodes, a thoracic respiratory effort belt, skin conductance, gaze and pupil "
        "size. The public release holds 355 participants and 596 sessions from five cohorts. Depending on the "
        "cohort, people came one to three times, about seven days apart. Each session contains a resting state "
        "(30 s eyes open, then 60 s eyes closed, 91 to 99 s in total), an emotional video task (about 14 min, "
        "36 clips of 10 s with ratings) and, for some, an artefact calibration block. That block exists on one "
        "day only for every person, so it cannot be used across days. 219 people have at least two days and "
        "208 have a resting state on both day 1 and day 2. These 208 people are our test population. The 136 "
        "people with a single day serve as extra training data or as distractors.",
        BODY,
    ),
    P(
        "<b>Signals kept.</b> We use EEG, ECG and respiration. Gaze and pupil were dropped because their stream "
        "is not reliably synchronised with the others. Skin conductance, heart rate, heart rate variability and "
        "breathing statistics were kept only in the baselines, since each of them alone identifies 7 to 10% of "
        "people. Electrodes T9 and T10 were removed (median peak-to-peak 917 µV against 65 µV elsewhere)."
    ),
    P(
        "<b>Preprocessing.</b> We start from the curated recordings rather than the released preprocessed "
        "version, whose per-session ICA removes a variable number of components and can add or erase "
        "session-specific information. EEG is average-referenced, band-pass filtered between 1 and 45 Hz "
        "(zero-phase Butterworth) and resampled to 128 Hz for the networks. A 2-s epoch is kept if its "
        "peak-to-peak amplitude is below the session median plus 5 MAD. For the linear models, each 10-s window "
        "gives the relative log power spectrum of each electrode (Welch, 2-s Hann windows, 0.5 Hz resolution, "
        "1 to 45 Hz, 62 × 89 values). ECG beats are cut from 250 ms before to 450 ms after each R peak and each "
        "beat is scaled to unit variance, because the unit of the ECG channel is uncertain. Beats whose "
        "correlation with the median beat is below 0.5 are removed. Respiration is cleaned and resampled to "
        "25 Hz."
    ),
    P(
        "<b>Ethics.</b> We only match sessions inside the dataset and never try to link a participant to an "
        "outside identity. Only aggregate results are published. The dataset documentation notes that a person "
        "who joined several cohorts may hold several identifiers. We did not try to find such cases."
    ),
]

PROTOCOL = [
    P(
        "People are split into five folds stratified by cohort. All sessions of a test person, including the "
        "day-1 session used as gallery, are excluded from training. For each fold, the gallery holds the day-1 "
        "resting sessions of its 40 to 44 test people (208 in total) and each day-2 resting session is a probe. "
        "A model returns a probe × gallery score matrix. We report rank-1 (the true person comes first), rank-5 "
        "and the mean reciprocal rank (MRR), pooled over folds, with 95% confidence intervals from 2,000 "
        "bootstrap draws over people. Chance is 1/|gallery|, 2.4% at rank-1 and 12.0% at rank-5.",
        BODY,
    ),
    P(
        "Every choice (PCA dimension, early stopping, fusion variant, open-set threshold) is made on an inner "
        "validation split, 20% of the training people with two days (about 33 per fold, 164 pooled). Three "
        "controls run with every model: shuffled identities (1.9% for the LDA, chance 2.4%), a demographic "
        "control that matches people on age in years and sex, and the prediction of the cohort from the "
        "embeddings, which never exceeded the majority class."
    ),
]

LIT = [
    P(
        "Before building our own models, team members reproduced four methods on HABS, each on all people with "
        "two sessions (galleries of 179 to 218 people) and, when possible, within a session.",
        BODY,
    ),
    P(
        "<b>Standard classifier.</b> A multinomial logistic regression (L2, C = 1, 218 classes) on 323 features "
        "per 15-s window: log band power in five bands for 62 electrodes, heart rate, RMSSD, breathing rate and "
        "amplitude, skin conductance and pupil size. It is trained on day 1, and the probabilities of five "
        "windows are averaged per day-2 session."
    ),
    P(
        "<b>Aperiodic EEG [6].</b> Demuru and Fraschini describe each electrode by the offset and exponent of "
        "the 1/f background of its spectrum (FOOOF [9]), computed on five 12-s windows, and compare people with "
        "1/(1 + Euclidean distance). They report an equal error rate of 5.7% on 109 people with one session."
    ),
    P(
        "<b>Breathing pattern [7].</b> Benchetrit et al. showed on 16 adults that inspiratory and expiratory "
        "times and the shape of the airflow cycle are individual and stable over four to five years. With a "
        "chest belt instead of a flow sensor, we detect breaths in about 50 s of eyes-closed rest (4,963 "
        "breaths, 97% valid), describe each session by median times, pause, variability and harmonics 2 to 6 "
        "of the mean cycle, and match by nearest neighbour after robust scaling fitted on day 1."
    ),
    P(
        "<b>ECG features [8].</b> Tanasković et al. average 10 beats into templates, locate the Q, S and T "
        "points, correct intervals with Bazett's formula and train a default random forest on 16 ECG features. "
        "They report 97% accuracy on 202 people with one session. We add the full beat shape (75 points) as a "
        "variant."
    ),
]

BASE = [
    P(
        "<b>Spectral correlation.</b> Pearson correlation between the log spectra of two sessions (eyes open "
        "and closed), z-scored on training sessions. <b>Riemannian covariances.</b> Spatial covariance of the "
        "EEG per frequency band (OAS shrinkage), compared with the affine-invariant distance or in the tangent "
        "space after standardisation on training data [10]. <b>Demographic control.</b> Age in years and sex, "
        "ties broken at random.",
        BODY,
    ),
    P(
        "<b>LDA.</b> The features of each 10-s window are standardised, reduced by PCA (16 to 256 dimensions, "
        "chosen on inner validation) and projected by a shrinkage LDA with one class per training person, as in "
        "Fisherfaces [11]. The LDA learns directions where people differ while the two days of one person stay "
        "close. A session is the mean of its window projections, and sessions are compared by cosine. We also "
        "tried a PLDA scoring [12] and a siamese MLP on the same features."
    ),
]

FINAL = [
    P(
        "The final model (Fig. 1) is an ensemble of 11 judges. A judge scores every pair made of a day-2 "
        "session and a day-1 person. There are two kinds of judges.",
        BODY,
    ),
    P(
        "<b>LDA judges</b> follow the recipe above on a single signal: EEG spectra, mean beat shape or breathing "
        "statistics."
    ),
    P(
        "<b>Contrastive networks</b> (10<super>4</super> to 10<super>5</super> parameters) are trained from "
        "scratch, one per signal. The EEG encoder turns each electrode's spectrum over a 4-s crop into a token, "
        "adds a learned electrode embedding and applies a two-layer transformer across electrodes, with 10% of "
        "electrodes masked during training. The heartbeat encoder is a 1-D CNN applied to each beat and averaged "
        "over 16 consecutive beats. The breathing encoder is a 1-D CNN on 20-s windows. All three are trained "
        "with a supervised contrastive loss [13] in which the positives of a sample are the same person "
        "<i>on the other day</i>. Same-day pairs are left out, and single-day people act as extra negatives. "
        "For EEG, the loss is computed on the mean of 8 crops, so the network learns at the level of the "
        "session, as it is evaluated. Batches hold 64 people with both days. Training uses AdamW with warm-up "
        "and cosine decay, augmentations (per-electrode gain of about 10%, R-peak jitter, noise), early stopping "
        "on inner validation, then a retraining on all training people up to the chosen step."
    ),
    P(
        "<b>Same-session video.</b> The video task of the same sessions gives about 14 min of signal instead of "
        "1.5 min. We train the same judges on it, with the same code and settings. Probes and gallery are the "
        "same people and sessions as at rest, so the test is unchanged. The breathing LDA at rest (9% alone) "
        "is not a member. Its video counterpart is weak too (15%) but was kept: when several variants tied on "
        "validation, we kept the one with every member rather than pick among ties."
    ),
    P(
        "<b>Fusion.</b> Each network is trained 10 times at rest and 6 times on video, and its scores are "
        "averaged over trainings, as in deep ensembles [15]. For each probe, the scores of each judge are "
        "z-normalised over the gallery, and the final score is the plain average of the 11 judges, the sum rule "
        "of classifier combination [14, 18]. No weight is learned."
    ),
    P(
        "<b>Absent people.</b> If the best fused score of a probe is below a threshold τ, the person is "
        "declared not enrolled. We simulate absence by removing the probe's true day-1 session from the gallery "
        "and recomputing every normalisation without it, and fix τ on validation so that at most 1% of absent "
        "probes are accepted. The 61 people seen only on day 2 provide a check with real absent people."
    ),
]

RESULTS_TXT = {
    "lit": [
        P(
            "Table 2 shows the same pattern for all four methods. Within a session they reproduce the published "
            "level, from 91% rank-1 for the aperiodic EEG to 99.5% for the beat shape, and the logistic "
            "regression recognises 98.4% of windows. Across days they fall to 6.9 to 38.4% in galleries of about "
            "200 people. Breathing is individual (AUC 0.72 between same-person and different-person "
            "distances) but far too weak alone. For the ECG, the full beat shape doubles the "
            "cross-day score of the 16 published features, so identity sits partly outside the classical fiducial "
            "points, in particular around the P wave. Measured on our fold galleries of 40 to 44 people, the 16 "
            "ECG features give 31% rank-1, against 60% for an LDA on the beat shape and the same features.",
            BODY,
        ),
    ],
    "base": [
        P(
            "The demographic control is the real bar: age and sex alone find the right person 71.3% of the time "
            "among 44 and almost always in the top 5 (Table 1). It fades with gallery size, from 96% among 5 "
            "people to 72% among 40 (Fig. 3b). The Riemannian covariances reach 51.9% in the tangent space but "
            "20% with the raw affine-invariant distance: the standardisation learned on training sessions "
            "absorbs day-specific electrode gains. The spectral correlation reaches 65.9%. Only the LDA beats "
            "the control, with 78.4% on EEG and 82.7% with all signals. PLDA (74%) and the siamese MLP (60%) "
            "did not improve on it. On the LDA, eyes closed beats eyes open (80% against 74%), accuracy grows "
            "with duration (71% with 10 s per condition, 83% with 60 s), the beat shape alone reaches 69%, and "
            "heart rate, skin conductance or breathing statistics alone stay near 10%.",
            BODY,
        ),
    ],
    "final": [
        P(
            "Alone, the networks perform about as well as the LDA judges on EEG and heartbeat (Fig. 1), but the "
            "breathing network finds 43% of people at rest where breathing statistics find 9%: the shape of the "
            "breathing wave identifies, its rate does not. The three networks together reach 89.9%, and the five "
            "rest judges 95.2% (Fig. 3a). Averaging 10 trainings per network adds 1.4 points (96.6%, paired gain "
            "+1.25 [0.5, 2.1]), and the video judges bring the final model to 97.1% rank-1 [94.7, 99.0], 99.5% "
            "rank-5 and an MRR of 0.98, that is 6 errors among 208 people.",
            BODY,
        ),
        P(
            "Figure 2 explains why a plain average works. The judges fail on different people: the EEG judges "
            "and the heartbeat judges miss largely disjoint sets, and the breathing judges add independent "
            "evidence. The few remaining errors are people for whom one or two signals change between days, for "
            "instance a true match ranked 38th of 41 by both ECG judges and first by EEG and breathing. Unlike "
            "the demographic control, the ensemble barely depends on gallery size, from 99.3% among 5 people to "
            "97.2% among 40 (Fig. 3b)."
        ),
        P(
            "<b>Absent people.</b> The best fused score separates enrolled from absent probes with an AUC of "
            "0.972 [0.957, 0.985] (Fig. 3c), whereas single judges reach 0.46 to 0.83. At the validation "
            "threshold, 86.5% of enrolled people are identified, 13% are rejected as unknown and 1.9% of absent "
            "people are wrongly matched. Real absent people score like simulated ones (best score 1.77 ± 0.47 "
            "against 1.75 ± 0.41 with the rest LDA judges), so the simulation is representative."
        ),
        P(
            "<b>What did not help.</b> Pretraining the EEG encoder on the video EEG of training people "
            "(about 410 sessions, 140 h, no labels) with masked spectrum reconstruction [16] raised the "
            "starting point of fine-tuning (validation rank-1 0.58 to 0.68), but the gain vanished after "
            "fine-tuning and the fusion stayed at 0.949 against 0.950 without pretraining. A temporal "
            "predictive objective in the style of JEPA [17], a same-session contrast and a cross-day contrast "
            "on video all ended below the control. A joint model with the three encoders and a fusion head "
            "trained end to end reached 0.81 alone, against 0.89 for the separate networks. Weights tuned on "
            "validation never beat equal weights, and rank normalisation lost 5 to 10 points against z-scores."
        ),
    ],
}

DISCUSSION = [
    P(
        "<b>The session is the main confound.</b> Every method we could test within a day identifies people "
        "almost perfectly there, the LDA included (100%), and the published fingerprints lose most of their accuracy "
        "across days. A single-session result therefore says little about identity. What worked across days was "
        "to learn the invariance explicitly: the LDA estimates the within-person scatter from two days, and the "
        "contrastive loss only accepts the other day as a positive. Self-supervised objectives on video learn "
        "what makes a recording look like itself, which here is largely the session.",
        BODY,
    ),
    P(
        "<b>Diversity beats a larger model.</b> No single judge exceeds 78%. The gain comes from judges that "
        "differ in signal, model family and recording, and whose errors are weakly correlated. With about 170 "
        "training people per fold, a plain average was more reliable than any learned combination, in line with "
        "classical results on classifier fusion [14] and multimodal biometrics [18]."
    ),
    P(
        "<b>Privacy.</b> A resting state and a video task recorded a week apart identify 97% of people among "
        "about 44. Pseudonymisation alone does not protect such data, as already argued for brain imaging [4, 5]."
    ),
    P(
        "<b>Limitations.</b> Galleries of 40 to 44 people are small: at this size, age and sex alone reach 71%, "
        "and one person is worth half a point on the test set, so the last gains (96.6 to 97.1%) are within the "
        "resolution of the protocol. The video judges also use about nine times more signal than the rest judges. "
        "Sessions are only about a week apart, all recordings come from one laboratory with the same hardware, "
        "and some people may appear under two identifiers. Finally, the choice of equal weights for the first "
        "five-judge fusion was made after seeing test results. The variant with tuned weights, fixed in advance, "
        "gives 93.6%, and every later step was chosen on validation only."
    ),
    P(
        "<b>Next steps.</b> Larger galleries, longer intervals and another dataset are the obvious tests. "
        "Weighting judges by signal quality could fix the remaining errors, which come from signals that change "
        "between days."
    ),
    P(
        "<b>Reproducibility.</b> Code, folds and score dumps are in the team repository. The final fusion, the "
        "open-set analysis and every figure of this paper are reproduced offline from the committed scores with "
        "three scripts of the repository (reid_offline_fusion, reid_open_set and reid_paper_figures).",
    ),
]

REFERENCES = [
    (
        "HABS NeuroAI team. A large EEG dataset with ECG, skin conductance, respiration, gaze and pupillometry for "
        "emotion decoding. Dataset paper, 2026. Hugging Face: HABSteam/multimodal-eeg-emotion."
    ),
    (
        "P. Campisi, D. La Rocca. Brain waves for automatic biometric-based user recognition. <i>IEEE Trans. "
        "Information Forensics and Security</i> 9(5):782–800, 2014."
    ),
    (
        "L. Biel, O. Pettersson, L. Philipson, P. Wide. ECG analysis: a new approach in human identification. "
        "<i>IEEE Trans. Instrumentation and Measurement</i> 50(3):808–812, 2001."
    ),
    (
        "E. S. Finn, X. Shen, D. Scheinost, et al. Functional connectome fingerprinting: identifying individuals "
        "using patterns of brain connectivity. <i>Nature Neuroscience</i> 18(11):1664–1671, 2015."
    ),
    (
        "J. da Silva Castanheira, H. D. Orozco Perez, B. Misic, S. Baillet. Brief segments of neurophysiological "
        "activity enable individual differentiation. <i>Nature Communications</i> 12:5713, 2021."
    ),
    (
        "M. Demuru, M. Fraschini. EEG fingerprinting: subject-specific signature based on the aperiodic component "
        "of power spectrum. <i>Computers in Biology and Medicine</i> 120:103748, 2020."
    ),
    (
        "G. Benchetrit, S. A. Shea, T. P. Dinh, et al. Individuality of breathing patterns in adults assessed over "
        "time. <i>Respiration Physiology</i> 75(2):199–209, 1989."
    ),
    "I. Tanasković, et al. Interpretable machine learning for cardiogram-based biometrics. arXiv:2510.19775, 2025.",
    (
        "T. Donoghue, M. Haller, E. J. Peterson, et al. Parameterizing neural power spectra into periodic and "
        "aperiodic components. <i>Nature Neuroscience</i> 23:1655–1665, 2020."
    ),
    (
        "A. Barachant, S. Bonnet, M. Congedo, C. Jutten. Multiclass brain-computer interface classification by "
        "Riemannian geometry. <i>IEEE Trans. Biomedical Engineering</i> 59(4):920–928, 2012."
    ),
    (
        "P. N. Belhumeur, J. P. Hespanha, D. J. Kriegman. Eigenfaces vs. Fisherfaces: recognition using class "
        "specific linear projection. <i>IEEE Trans. PAMI</i> 19(7):711–720, 1997."
    ),
    "S. Ioffe. Probabilistic linear discriminant analysis. <i>ECCV</i>, 531–542, 2006.",
    "P. Khosla, P. Teterwak, C. Wang, et al. Supervised contrastive learning. <i>NeurIPS</i>, 2020.",
    (
        "J. Kittler, M. Hatef, R. P. W. Duin, J. Matas. On combining classifiers. <i>IEEE Trans. PAMI</i> "
        "20(3):226–239, 1998."
    ),
    (
        "B. Lakshminarayanan, A. Pritzel, C. Blundell. Simple and scalable predictive uncertainty estimation using "
        "deep ensembles. <i>NeurIPS</i>, 2017."
    ),
    "K. He, X. Chen, S. Xie, et al. Masked autoencoders are scalable vision learners. <i>CVPR</i>, 2022.",
    (
        "M. Assran, Q. Duval, I. Misra, et al. Self-supervised learning from images with a joint-embedding "
        "predictive architecture. <i>CVPR</i>, 2023."
    ),
    "A. Ross, A. Jain. Information fusion in biometrics. <i>Pattern Recognition Letters</i> 24(13):2115–2125, 2003.",
]

CAP1 = (
    "<b>Figure 1.</b> Final model. Each day-2 session is scored against every day-1 session by 11 judges, "
    "trained separately: LDA judges and contrastive networks, on three signals, from the resting state and from "
    "the video task recorded in the same session. Each cell gives the rank-1 of that judge alone on the 208 test "
    "people (chance 2.4%). The LDA on breathing statistics at rest (9%) is not a member. Scores are z-normalised "
    "per probe and averaged with equal weights."
)
CAP2 = (
    "<b>Figure 2.</b> The judges fail on different people. (a) Each column is a test person, orange marks a "
    "wrong first choice. Errors of the EEG, heartbeat and breathing judges overlap little, so the average of the "
    "11 judges (bottom row) is wrong for only 6 of 208 people. (b) Rank-1 of each judge alone and of the "
    "average, test set, chance 2.4% (dotted)."
)
CAP3 = (
    "<b>Figure 3.</b> (a) Rank-1 (dark) and rank-5 (light) of the baselines (grey) and of the successive steps "
    "of the final model (green), same 208 test people and galleries of 40 to 44. (b) Rank-1 against the number "
    "of people in the gallery, from random sub-galleries of the test folds. The demographic control fades as "
    "the gallery grows, the 11 judges barely move. (c) Best fused score of each test probe when its day-1 "
    "session is in the gallery (enrolled) or removed (not enrolled). τ is fixed on validation."
)

T1_ROWS = [
    ["Method", "Rank-1 [95% CI]", "Rank-5"],
    ["Chance", "2.4", "12.0"],
    ["Age + sex (control)", "71.3 [67.4, 75.3]", "99.6"],
    ["Riemannian covariances, EEG", "51.9 [45.2, 58.7]", "80.3"],
    ["Spectral correlation, EEG", "65.9 [59.6, 72.1]", "86.1"],
    ["LDA, EEG", "78.4 [73.1, 84.1]", "90.9"],
    ["LDA, all signals", "82.7 [77.4, 88.0]", "95.2"],
    ["3 networks (rest), 1 training", "89.9", "97.0"],
    ["5 judges (rest), 1 training", "95.2", "98.6"],
    ["5 judges (rest), 10 trainings", "96.6 [94.2, 99.0]", "98.6"],
    ["<b>11 judges (rest + video)</b>", "<b>97.1 [94.7, 99.0]</b>", "<b>99.5</b>"],
]
T1_CAP = (
    "<b>Table 1.</b> Day 1 to day 2 identification (%) on the common protocol: 208 test people never seen in "
    "training, galleries of 40 to 44, chance 2.4%. Rank-1 of the steps with one training is the mean over 10 "
    "trainings. All signals: EEG, ECG, skin conductance and breathing. Networks and judges use EEG, heartbeat shape and breathing."
)
T2_ROWS = [
    [
        "Method (signal)",
        "Published result",
        "Same day, rank-1",
        "Day 1 to 2, rank-1 / rank-5",
        "People (chance)",
    ],
    [
        "Logistic regression, 323 features (all)",
        "standard classifier",
        "98.4*",
        "31.2 / 55.5",
        "218 (0.46)",
    ],
    [
        "Demuru & Fraschini [6] (EEG, 1/f offset and exponent)",
        "EER 5.7%, 109 people, 1 session",
        "91.0",
        "12.7 / 28",
        "179 (0.56)",
    ],
    [
        "Benchetrit et al. [7] (breathing timing and shape)",
        "individual over 4–5 years, 16 people",
        "n/a",
        "6.9 / 18.8",
        "218 (0.46)",
    ],
    [
        "Tanasković et al. [8] (ECG, 16 features)",
        "97% accuracy, 202 people, 1 session",
        "98.9",
        "18.9 / 39",
        "203 (0.49)",
    ],
    ["Same, with full beat shape (ours)", "", "99.5", "38.4 / 56", "203 (0.49)"],
]
T2_CAP = (
    "<b>Table 2.</b> Published methods reproduced on HABS (%). Galleries hold all people with two sessions, "
    "so chance is about 0.5% and the numbers are not directly comparable to Table 1. *Share of 15-s windows "
    "recognised within the same session. Same-day galleries hold 169 (EEG) and 274 (ECG) people."
)


# ---------------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------------
def header() -> list:
    h = 11 * mm
    logo = Image(str(HERE / "habs_saclay_logo.png"), width=h * 1557 / 334, height=h)
    return [
        logo,
        Spacer(1, 7),
        Paragraph(TITLE_TEXT, TITLE),
        Spacer(1, 7),
        Paragraph(AUTHORS, AUTH),
        Spacer(1, 2),
        Paragraph(AFFILIATION, AFF),
        Spacer(1, 9),
        Paragraph(ABSTRACT, ABS),
        Spacer(1, 4),
    ]


def block_height(flowables: list, width: float) -> float:
    return sum(
        f.wrap(width, PAGE_H)[1] + f.getSpaceBefore() + f.getSpaceAfter()
        for f in flowables
    )


def draw_block(canvas, flowables: list, y_top: float) -> None:
    y = y_top
    for f in flowables:
        w, h = f.wrap(TEXT_W, PAGE_H)
        y -= h + f.getSpaceBefore()
        f.drawOn(canvas, LM + (TEXT_W - w) / 2 if isinstance(f, Image) else LM, y)
        y -= f.getSpaceAfter()


def footer(canvas, doc) -> None:
    canvas.setFont("TNR", 8)
    canvas.setFillColor(MUTED)
    canvas.drawCentredString(PAGE_W / 2, BM - 9 * mm, str(doc.page))


def columns(top: float, bottom: float = BM) -> list:
    h = top - bottom
    return [
        Frame(
            LM,
            bottom,
            COL_W,
            h,
            id="c1",
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        ),
        Frame(
            LM + COL_W + GAP,
            bottom,
            COL_W,
            h,
            id="c2",
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        ),
    ]


def float_template(
    name: str, top_block: list | None = None, bottom_block: list | None = None
) -> PageTemplate:
    """Two columns with an optional full-width block drawn at the top and/or bottom."""
    top_h = block_height(top_block, TEXT_W) + 10 if top_block else 0
    bot_h = block_height(bottom_block, TEXT_W) + 10 if bottom_block else 0
    y_top = PAGE_H - TM

    def on_page(canvas, doc):
        if top_block:
            draw_block(canvas, top_block, y_top)
        if bottom_block:
            draw_block(canvas, bottom_block, BM + bot_h - 10)
        footer(canvas, doc)

    return PageTemplate(
        id=name, frames=columns(y_top - top_h, BM + bot_h), onPage=on_page
    )


def build(out: Path) -> int:
    head = header()
    head_h = block_height(head, TEXT_W)
    first = PageTemplate(
        id="first",
        frames=[
            Frame(
                LM,
                PAGE_H - TM - head_h,
                TEXT_W,
                head_h,
                id="head",
                leftPadding=0,
                rightPadding=0,
                topPadding=0,
                bottomPadding=0,
            ),
            *columns(PAGE_H - TM - head_h - 6),
        ],
        onPage=footer,
    )
    t2 = table(
        T2_ROWS,
        [TEXT_W * f for f in (0.33, 0.25, 0.12, 0.17, 0.13)],
        T2_CAP,
        rules=(5,),
    )
    templates = [
        first,
        float_template("p2", top_block=figure("fig1", CAP1)),
        float_template("p3", top_block=figure("fig3", CAP3) + [Spacer(1, 8)] + t2),
        float_template("p4", top_block=figure("fig2", CAP2)),
        float_template("plain"),
    ]
    doc = BaseDocTemplate(
        str(out),
        pagesize=A4,
        leftMargin=LM,
        rightMargin=RM,
        topMargin=TM,
        bottomMargin=BM,
        title="Eleven Judges, One Vote: Recognising a Person a Week Later from EEG, Heartbeat Shape and Breathing",
        author=AUTHORS,
        subject="HABS Neuro-AI Hackathon, Team 07",
    )
    doc.addPageTemplates(templates)

    t1 = table(
        T1_ROWS,
        [COL_W * f for f in (0.55, 0.30, 0.15)],
        T1_CAP,
        bold_rows=(10,),
        rules=(7,),
    )
    story = [*head, NextPageTemplate(["p2", "p3", "p4", "*", "plain"]), FrameBreak()]
    story += [Paragraph("1&nbsp;&nbsp;Introduction", H1), *INTRO]
    story += [Paragraph("2&nbsp;&nbsp;Data", H1), *DATA]
    story += [Paragraph("3&nbsp;&nbsp;Evaluation protocol", H1), *PROTOCOL]
    story += [Paragraph("4&nbsp;&nbsp;Methods", H1)]
    story += [
        Paragraph("4.1&nbsp;&nbsp;Published methods reproduced on HABS", H2),
        *LIT,
    ]
    story += [Paragraph("4.2&nbsp;&nbsp;Baselines", H2), *BASE]
    story += [Paragraph("4.3&nbsp;&nbsp;Final model: 11 judges", H2), *FINAL]
    story += [Paragraph("5&nbsp;&nbsp;Results", H1)]
    story += [
        Paragraph(
            "5.1&nbsp;&nbsp;Published methods hold within a day, not across days", H2
        ),
        *RESULTS_TXT["lit"],
    ]
    story += [Spacer(1, 5), KeepTogether(t1), Spacer(1, 3)]
    story += [Paragraph("5.2&nbsp;&nbsp;Baselines", H2), *RESULTS_TXT["base"]]
    story += [Paragraph("5.3&nbsp;&nbsp;Final model", H2), *RESULTS_TXT["final"]]
    story += [Paragraph("6&nbsp;&nbsp;Discussion", H1), *DISCUSSION]
    story += [CondPageBreak(30), Paragraph("References", H1)]
    story += [
        Paragraph(f"[{i}]&nbsp;&nbsp;{r}", REF) for i, r in enumerate(REFERENCES, 1)
    ]
    doc.build(story)
    return doc.page


if __name__ == "__main__":
    out = HERE / "paper.pdf"
    n = build(out)
    print(f"wrote {out} ({n} pages)")
