from pathlib import Path
import csv

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, Image, KeepTogether
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUTPUT = ROOT / "report" / "Face_Recognition_Evaluation_Report.pdf"
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

baseline = read_csv(RESULTS / "baseline_evaluation_blocked" / "baseline_summary.csv")[0]
verification = read_csv(RESULTS / "verification_evaluation_blocked" / "verification_metrics.csv")[0]
threshold = read_csv(RESULTS / "threshold_calibration_blocked" / "threshold_calibration_summary.csv")[0]
comparison = read_csv(RESULTS / "classifier_comparison_blocked" / "classifier_comparison.csv")

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(
    name="CoverTitle", parent=styles["Title"], fontSize=23,
    leading=29, alignment=TA_CENTER, spaceAfter=18
))
styles.add(ParagraphStyle(
    name="Section", parent=styles["Heading1"], fontSize=16,
    leading=20, spaceBefore=8, spaceAfter=10
))
styles.add(ParagraphStyle(
    name="SubSection", parent=styles["Heading2"], fontSize=11,
    leading=14, spaceBefore=8, spaceAfter=5
))
styles.add(ParagraphStyle(
    name="BodySmall", parent=styles["BodyText"], fontSize=9,
    leading=13, spaceAfter=7
))
styles.add(ParagraphStyle(
    name="SmallCenter", parent=styles["BodyText"], fontSize=9,
    leading=13, alignment=TA_CENTER
))

def para(text, style="BodySmall"):
    return Paragraph(text, styles[style])

def make_table(data, widths=None):
    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263B55")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("LEADING", (0, 0), (-1, -1), 10),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8C2CC")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F1F4F7")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return table

def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.grey)
    canvas.drawString(20 * mm, 12 * mm, "Face Recognition Evaluation | Jezt Technologies Assessment")
    canvas.drawRightString(190 * mm, 12 * mm, f"Page {doc.page}")
    canvas.restoreState()

doc = SimpleDocTemplate(
    str(OUTPUT), pagesize=A4,
    rightMargin=20 * mm, leftMargin=20 * mm,
    topMargin=18 * mm, bottomMargin=20 * mm
)

story = []

# PAGE 1: COVER
story += [
    Spacer(1, 35 * mm),
    para("FACE RECOGNITION<br/>EVALUATION", "CoverTitle"),
    para("Pretrained ArcFace Embeddings and Classifier Adaptation", "SmallCenter"),
    Spacer(1, 18 * mm),
    para("<b>Technical Assessment Report</b>", "SmallCenter"),
    Spacer(1, 12 * mm),
    para("Prepared by: Dilshada Jibin V", "SmallCenter"),
    para("Date: 29 December 2026", "SmallCenter"),
    Spacer(1, 25 * mm),
    para(
        "This report documents the dataset preparation, face embedding extraction, "
        "closed-set recognition evaluation, pairwise verification evaluation, "
        "threshold calibration, and classifier comparison performed for the "
        "Jezt Technologies AI Developer Intern assessment.",
        "BodySmall"
    ),
    PageBreak()
]

# PAGE 2: OVERVIEW AND METHODOLOGY
story += [
    para("1. Project Overview", "Section"),
    para(
        "The objective was to build and evaluate a face recognition pipeline using "
        "the supplied assessment dataset. The implementation uses a pretrained "
        "InsightFace buffalo_l recognition model with ArcFace embeddings. "
        "The pipeline extracts 512-dimensional face representations and evaluates "
        "identity recognition and pairwise face verification.",
    ),
    para("2. Tools and Model", "Section"),
    make_table([
        ["Component", "Implementation"],
        ["Programming language", "Python 3.12"],
        ["Face recognition", "InsightFace buffalo_l / ArcFace"],
        ["Face landmarks and alignment", "MediaPipe FaceLandmarker and OpenCV"],
        ["Embedding dimension", "512"],
        ["Classifier adaptation", "Scikit-learn Linear SVM"],
        ["Evaluation", "Scikit-learn metrics and Matplotlib charts"],
    ], [48 * mm, 112 * mm]),
    Spacer(1, 5 * mm),
    para("3. Processing Method", "Section"),
    para(
        "The processing pipeline reads the selected image manifest, detects and "
        "aligns faces, extracts normalized ArcFace embeddings, and stores metadata "
        "for successful and failed detections. Training embeddings are used to "
        "construct identity prototypes and train the adapted classifier. Evaluation "
        "embeddings are kept separate for final recognition and verification tests."
    ),
    para(
        "<b>Important implementation clarification:</b> The pretrained ArcFace "
        "network weights were not fine-tuned. The adaptation experiment trains a "
        "Linear SVM classifier using frozen ArcFace embeddings. Therefore, the "
        "adaptation results must not be described as neural-network fine-tuning."
    ),
    PageBreak()
]

# PAGE 3: DATASET AND SPLIT
story += [
    para("4. Dataset Preparation and Split", "Section"),
    para(
        "The dataset contained eight identities. The high-quality subset was used "
        "for the reported experiments. A blocked temporal split was created using "
        "blocks of 30 frames and random seed 42. Five-frame boundary-adjacent "
        "images were excluded to reduce the risk of near-adjacent frame overlap."
    ),
    make_table([
        ["Dataset split information", "Count"],
        ["High-quality images before exclusion", "4,314"],
        ["Boundary-adjacent images excluded", "531"],
        ["Retained images", "3,783"],
        ["Training images selected", "3,096"],
        ["Evaluation images selected", "687"],
        ["Successful embedding extraction", "3,330"],
        ["Successful training embeddings", "2,781"],
        ["Successful evaluation embeddings", "549"],
        ["Detection failures", "453"],
    ], [100 * mm, 60 * mm]),
    Spacer(1, 5 * mm),
    para("4.1 Split validation", "SubSection"),
    para(
        "Duplicate-group separation and same-frame separation checks passed. "
        "The nearest observed training/evaluation frame gap was 11 for each "
        "identity. The split was designed to reduce temporal adjacency and "
        "duplicate leakage between the subsets."
    ),
    para("4.2 Important limitation", "SubSection"),
    para(
        "Recording-session metadata was not available. A temporal frame gap does "
        "not prove that training and evaluation images came from independent "
        "recording sessions. The results should therefore be interpreted as "
        "performance on this blocked evaluation split, not as proof of "
        "session-independent generalization."
    ),
    para(
        "A total of 453 selected images did not produce usable embeddings because "
        "face detection or processing failed. These failures were excluded from "
        "embedding-based metrics and should not be interpreted as proof that the "
        "images contained no face."
    ),
    PageBreak()
]

# PAGE 4: RECOGNITION AND CLASSIFIER
story += [
    para("5. Closed-Set Identity Recognition", "Section"),
    para(
        f"The evaluation contained {baseline['evaluation_samples']} successfully "
        f"embedded images from {baseline['number_of_identities']} identities. "
        f"The prototype classifier was constructed from "
        f"{baseline['training_samples']} training embeddings. Each identity "
        "prototype was formed from its training representations, and evaluation "
        "embeddings were assigned to the nearest prototype."
    ),
    make_table([
        ["Metric", "Result"],
        ["Accuracy", f"{float(baseline['accuracy']):.4f}"],
        ["Balanced accuracy", f"{float(baseline['balanced_accuracy']):.4f}"],
        ["Macro precision", f"{float(baseline['macro_precision']):.4f}"],
        ["Macro recall", f"{float(baseline['macro_recall']):.4f}"],
        ["Macro F1-score", f"{float(baseline['macro_f1']):.4f}"],
    ], [75 * mm, 85 * mm]),
    Spacer(1, 5 * mm),
    para("6. Classifier Adaptation and Comparison", "Section"),
    para(
        "A Linear Support Vector Machine was trained using the frozen ArcFace "
        "training embeddings. The configuration used a linear kernel, C=1.0, "
        "class_weight='balanced', and random_state=42. The evaluation set was "
        "not used to fit the classifier."
    ),
]

comparison_rows = [["Model", "Training", "Evaluation", "Accuracy"]]
for row in comparison:
    comparison_rows.append([
        row.get("model", ""),
        row.get("training_images", ""),
        row.get("evaluation_images", ""),
        f"{float(row.get('accuracy', 0)):.4f}"
    ])
story.append(make_table(comparison_rows, [75 * mm, 27 * mm, 27 * mm, 31 * mm]))
story += [
    Spacer(1, 5 * mm),
    para(
        "Both the prototype classifier and the Linear SVM achieved the same "
        "reported accuracy on this evaluation split. The SVM did not improve "
        "the measured closed-set classification accuracy. The perfect scores "
        "should be interpreted cautiously in light of the dataset and split "
        "limitations described in this report."
    ),
    PageBreak()
]

# PAGE 5: VERIFICATION AND THRESHOLD
story += [
    para("7. Pairwise Face Verification", "Section"),
    para(
        f"The verification evaluation used {verification['evaluation_images']} "
        f"evaluation embeddings and generated {int(verification['total_pairs']):,} "
        f"image pairs. These consisted of "
        f"{int(verification['genuine_pairs']):,} genuine pairs and "
        f"{int(verification['impostor_pairs']):,} impostor pairs."
    ),
    make_table([
        ["Verification metric", "Result"],
        ["ROC-AUC", f"{float(verification['roc_auc']):.6f}"],
        ["Equal error rate (EER)", f"{float(verification['equal_error_rate']):.6f}"],
        ["EER threshold", f"{float(verification['eer_threshold']):.6f}"],
        ["Average precision", f"{float(verification['average_precision']):.6f}"],
    ], [75 * mm, 85 * mm]),
    Spacer(1, 5 * mm),
    para("8. Training-Based Threshold Calibration", "Section"),
    para(
        "A verification threshold was selected using training pairs only and "
        "then applied unchanged to evaluation pairs. The selected threshold was "
        f"{float(threshold['selected_threshold']):.6f}. The evaluation results "
        "at this threshold are:"
    ),
    make_table([
        ["Evaluation measure", "Result"],
        ["True positives", f"{int(threshold['true_positive']):,}"],
        ["False negatives", f"{int(threshold['false_negative']):,}"],
        ["True negatives", f"{int(threshold['true_negative']):,}"],
        ["False positives", f"{int(threshold['false_positive']):,}"],
        ["False acceptance rate (FAR)", f"{float(threshold['evaluation_far'])*100:.4f}%"],
        ["False rejection rate (FRR)", f"{float(threshold['evaluation_frr'])*100:.4f}%"],
        ["Pair accuracy", f"{float(threshold['evaluation_pair_accuracy'])*100:.4f}%"],
    ], [75 * mm, 85 * mm]),
    para(
        "The selected threshold is specific to this dataset and experimental "
        "setup. It should not be treated as a universal ArcFace threshold or "
        "a production deployment threshold."
    ),
    PageBreak()
]

# PAGE 6: CHARTS
story += [
    para("9. Verification Evaluation Charts", "Section"),
    para(
        "The following plots summarize the verification evaluation. They are "
        "generated from the evaluation pair scores."
    )
]

chart_dir = RESULTS / "verification_evaluation_blocked"
for filename, caption in [
    ("roc_curve.png", "Figure 1. Receiver Operating Characteristic (ROC) curve."),
    ("precision_recall_curve.png", "Figure 2. Precision-Recall curve."),
    ("similarity_distributions.png", "Figure 3. Genuine and impostor similarity distributions.")
]:
    p = chart_dir / filename
    if p.exists():
        img = Image(str(p), width=145 * mm, height=75 * mm, kind="proportional")
        story.append(KeepTogether([img, para(caption, "SmallCenter"), Spacer(1, 3 * mm)]))
    else:
        story.append(para(f"Chart not found: {filename}"))

story.append(PageBreak())

# PAGE 7: LIMITATIONS, CONCLUSION, DECLARATION
story += [
    para("10. Limitations and Responsible Interpretation", "Section"),
    para(
        "1. The ArcFace network weights remained frozen; only a Linear SVM "
        "classifier was trained as the adaptation experiment."
    ),
    para(
        "2. The evaluation results are based on one supplied dataset and one "
        "blocked split. They do not establish performance on unseen people, "
        "new environments, or independent recording sessions."
    ),
    para(
        "3. Recording-session metadata was unavailable. The temporal separation "
        "and duplicate checks reduce certain overlap risks but cannot establish "
        "session-level independence."
    ),
    para(
        "4. Pairwise verification observations are not statistically independent "
        "because the same image can appear in multiple pairs. Pair counts should "
        "not be interpreted as an equivalent number of independent images."
    ),
    para(
        "5. Detection failures were excluded from embedding-based evaluation. "
        "The reported metrics therefore describe successfully processed images."
    ),
    para("11. Conclusion", "Section"),
    para(
        "The implemented pipeline successfully extracted normalized ArcFace "
        "embeddings for 3,330 images and evaluated recognition and verification "
        "on 549 successfully embedded evaluation images. The prototype and "
        "Linear SVM classifiers both achieved 100% closed-set accuracy on this "
        "split. Pairwise verification produced a ROC-AUC of approximately "
        "0.999931. These are dataset-specific results and should be validated "
        "on independent recording sessions before any real-world deployment."
    ),
    para("12. Declaration", "Section"),
    para(
        "I declare that this report describes the implementation and experiments "
        "performed for the assessment. The supplied dataset was used for this "
        "assessment only. I have disclosed that the ArcFace weights were not "
        "fine-tuned and that classifier adaptation was performed using frozen "
        "ArcFace embeddings."
    ),
    Spacer(1, 12 * mm),
    para("Name: Dilshada Jibin V"),
    para("Signature: __________________________________________"),
    para("Date: ______________________________________________"),
]

doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(f"Report created: {OUTPUT}")
print(f"File size: {OUTPUT.stat().st_size:,} bytes")
