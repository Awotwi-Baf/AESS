"""
Builds Challenge1_Solution_Report.pdf -- a narrative technical report
explaining how the Challenge 1 solution was built, step by step, including
the dataset used and how, with the evaluation plots embedded.
"""
import os
from PIL import Image as PILImage

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
    PageBreak, ListFlowable, ListItem, HRFlowable, KeepTogether
)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(_THIS_DIR, "evaluation_plots")
OUT_PATH = os.path.join(_THIS_DIR, "Challenge1_Solution_Report.pdf")

PAGE_W, PAGE_H = LETTER
CONTENT_W = PAGE_W - 1.6 * inch

# ---------------------------------------------------------------- styles
styles = getSampleStyleSheet()
styles.add(ParagraphStyle("ReportTitle", parent=styles["Title"], fontSize=22, spaceAfter=6))
styles.add(ParagraphStyle("ReportSubtitle", parent=styles["Normal"], fontSize=13,
                           textColor=colors.HexColor("#3b6ea5"), spaceAfter=18, alignment=TA_CENTER))
styles.add(ParagraphStyle("H1", parent=styles["Heading1"], fontSize=16, spaceBefore=18, spaceAfter=8,
                           textColor=colors.HexColor("#1f3a5f")))
styles.add(ParagraphStyle("H2", parent=styles["Heading2"], fontSize=13, spaceBefore=14, spaceAfter=6,
                           textColor=colors.HexColor("#3b6ea5")))
styles.add(ParagraphStyle("Body", parent=styles["Normal"], fontSize=10.2, leading=14.5,
                           alignment=TA_JUSTIFY, spaceAfter=8))
styles.add(ParagraphStyle("Caption", parent=styles["Normal"], fontSize=8.7, leading=11,
                           textColor=colors.HexColor("#555555"), alignment=TA_CENTER, spaceAfter=14))

story = []


def h1(text):
    story.append(Paragraph(text, styles["H1"]))
    story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#3b6ea5"), spaceAfter=8))


def h2(text):
    story.append(Paragraph(text, styles["H2"]))


def p(text):
    story.append(Paragraph(text, styles["Body"]))


def bullets(items):
    story.append(ListFlowable(
        [ListItem(Paragraph(it, styles["Body"]), bulletColor=colors.HexColor("#3b6ea5")) for it in items],
        bulletType="bullet", start="circle", leftIndent=16,
    ))
    story.append(Spacer(1, 6))


def img(filename, caption, max_w=CONTENT_W, max_h=4.6 * inch):
    path = os.path.join(PLOTS_DIR, filename)
    w, h = PILImage.open(path).size
    scale = min(max_w / w, max_h / h)
    im = Image(path, width=w * scale, height=h * scale)
    im.hAlign = "CENTER"
    story.append(im)
    story.append(Paragraph(caption, styles["Caption"]))


def metrics_table(headers, rows, col_widths=None):
    data = [headers] + rows
    t = Table(data, colWidths=col_widths, hAlign="CENTER")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3b6ea5")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f8fb")]),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t)
    story.append(Spacer(1, 10))


# ================================================================== TITLE PAGE
story.append(Spacer(1, 1.6 * inch))
story.append(Paragraph("Challenge 1 Solution", styles["ReportTitle"]))
story.append(Paragraph(
    "Real-Time Detection and Resilient Mitigation of Cyber Attacks in Avionics Systems",
    styles["ReportSubtitle"]))
story.append(Spacer(1, 0.3 * inch))
story.append(Paragraph(
    "A build report: how a working, lightweight, real-time attack-detection and "
    "mitigation pipeline was designed, trained, debugged, and validated on the "
    "IEEE AESS drift-fairroad UAV cybersecurity dataset.",
    ParagraphStyle("subtitle2", parent=styles["Normal"], fontSize=11, alignment=TA_CENTER,
                   textColor=colors.HexColor("#555555"), spaceAfter=6)
))
story.append(Spacer(1, 2.2 * inch))
story.append(Paragraph(
    "Prepared as an engineering build log for the IEEE AESS Challenge Problem II RFP, "
    "Challenge 1. Code and full evaluation artifacts: <font face='Courier'>challenge1_solution/</font> "
    "in the drift-fairroad-2 project.",
    ParagraphStyle("footer", parent=styles["Normal"], fontSize=9, alignment=TA_CENTER,
                   textColor=colors.HexColor("#888888"))
))
story.append(PageBreak())

# ================================================================== 1. WHAT I WAS ASKED TO SOLVE
h1("1. What I set out to solve")
p("AESS Challenge 1 asks for an efficient, lightweight, real-time system for detecting and "
  "mitigating cyber-attacks on avionics/UAV platforms under resource constraints, that balances "
  "detection accuracy against a low false-alarm rate, supports distributed and data-efficient "
  "learning across both onboard endpoints and communication channels, and validates against "
  "GNSS spoofing and communications spoofing/jamming as example scenarios. Four things had to be "
  "true of whatever I built:")
bullets([
    "Real-time, lightweight anomaly detection with low false alarms.",
    "Attack detection via signal and/or sensor validation (not just raw classification).",
    "Secure, efficient communication -- specifically, compressed model updates.",
    "A robust, scalable design that degrades gracefully rather than failing outright.",
])
p("I decided early on to treat this literally as an engineering task rather than a paper "
  "exercise: build something that actually runs against the real datasets, measure it honestly, "
  "and let the numbers -- not assumptions -- decide the architecture. That approach is the "
  "reason the final design (a lightweight statistical detector next to an LSTM, not an LSTM "
  "alone) looks different from what I started with.")

# ================================================================== 2. THE DATASET
h1("2. The dataset, and how each piece was used")
p("The RFP requires participants to build on the AESS-funded open-source framework "
  "<font face='Courier'>drift-fairroad</font> (I-Fusion Technology), which ships both the FL "
  "training/evaluation code and the UAV cybersecurity datasets it was built to exercise. "
  "The data comes from ArduPilot/Gazebo SITL flight simulations of a fixed mission "
  "(<font face='Courier'>mission_2</font>, a 23-waypoint route) run under two different attack "
  "campaigns, with three parallel data products captured from each run: raw flight telemetry "
  "(GPS + IMU), the derived EKF3 state-estimator logs, and the MAVLink network packet capture "
  "of the command-and-control link.")

h2("2.1 The two attack missions")
p("Two independently generated attack runs of the same base mission are provided, and I "
  "deliberately used them for two different purposes:")
bullets([
    "<b>mission_2_wp_23_attack_add_wp_5_alt_0005</b> -- a malicious waypoint (waypoint 5, "
    "altitude anomaly code 0005) injected into the route. This is the <b>training / "
    "calibration</b> mission: every threshold, every model weight, every statistic in the "
    "final solution was fit only against this run (or a held-out row-split of it).",
    "<b>mission_2_wp_23_attack_add_wp_7_alt_0001</b> -- a different injected waypoint (waypoint "
    "7, altitude anomaly code 0001), same base route. This is the <b>held-out test</b> mission "
    "-- neither detector's parameters were ever fit against it. Every number in this report "
    "labeled \"unseen\" or \"wp7\" comes from scoring that mission cold, which is the only "
    "honest way to claim the system generalizes rather than memorizes.",
])

h2("2.2 The three data products, per mission")
metrics_table(
    ["Folder", "Contents", "How I used it"],
    [
        ["data/waypoint_injection/", "Full-resolution GPS log (Lat/Lng/Alt/Spd/GCrs/VZ) and IMU "
         "log (gyro + accel, 6 axes) for each mission, ~2,000-2,200 GPS samples / ~10,000-20,000 "
         "IMU samples at their native rate.", "Source data for the sensor-validation (GPS/IMU) "
         "regression model -- both training (wp5) and the full continuous held-out flight "
         "(wp7) used for the residual plots."],
        ["data/network_packets/", "Per-packet MAVLink capture (Timestamp, SrcPort, DstPort, "
         "Length, MsgID, Protocol) with a binary Label column (0=normal, 1=attack), ~52,700-60,800 "
         "packets/mission, attack prevalence ~0.9-1.7%.", "Source data for the network/C2-link "
         "detector -- both the failed LSTM classifier and the burst-statistic detector that "
         "replaced it were built from this file."],
        ["data/gps_spoofing/", "A separate GPS-input-increment scenario with EKF3 XKF1-4 "
         "innovation logs (attitude, position, sensor innovations, health ratios) alongside "
         "GPS/IMU/pos CSVs.", "Reviewed and documented for scope, but not used in the final "
         "pipeline -- the waypoint-injection missions already provided a matched GPS+IMU+packet "
         "triple with a known attack, which was the more direct fit for the challenge's "
         "spoofing/jamming validation requirement."],
        ["data/train/, data/validate/", "Pre-split, 3-client federated shards of the wp5 "
         "mission's GPS/IMU and packet data (produced by the framework's "
         "prepare_fl_data_for_run_fl.py), with client_mapping metadata.", "Used to run the "
         "existing FL training/evaluation scripts (fl-time-series/) as provided by the "
         "framework, and the validate/ split doubled as the held-out-row calibration set for "
         "the sensor-validation detector's threshold."],
    ],
    col_widths=[1.35 * inch, 3.15 * inch, 2.0 * inch],
)
p("One data-integrity issue is worth recording here because it shaped the final code: the FL "
  "framework's <font face='Courier'>fl-time-series/checkpoints/</font> directory is shared "
  "across every run and gets wiped at the start of each new training job. I lost a trained "
  "regression checkpoint this way mid-build and had to retrain it. The fix was to copy the "
  "checkpoint the solution actually depends on into "
  "<font face='Courier'>challenge1_solution/checkpoints/</font> once it was trained, so later "
  "steps (compression testing, the end-to-end demo) load from a location nothing else in the "
  "repo can overwrite.")

story.append(PageBreak())

# ================================================================== 3. BUILD NARRATIVE
h1("3. How I built it, step by step")
p("What follows is the order I actually worked in, including the parts that didn't work -- "
  "because the reason they didn't work is what determined the final architecture.")

h2("Step 1 -- Stand up the framework and get a first result")
p("I started from a completely fresh checkout with no Python environment configured. Getting "
  "the provided <font face='Courier'>fl-time-series/</font> FL system running at all required "
  "installing missing dependencies (<font face='Courier'>aiohttp</font>, "
  "<font face='Courier'>seaborn</font>, <font face='Courier'>tqdm</font>) and fixing a Windows-"
  "specific bug: the training script prints emoji status characters "
  "(rocket, checkmark, cross) that crash Python's default cp1252 console encoding on Windows, "
  "so every run had to be launched with <font face='Courier'>PYTHONIOENCODING=utf-8</font>. "
  "With that sorted, I trained the framework's own FedAvg LSTM classifier on the pre-split "
  "packet data (3 clients, 87 rounds) to get a baseline before designing anything new.")

h2("Step 2 -- The baseline fails, and I find out why")
p("The baseline packet classifier reached 95-100% per-client accuracy but <b>0% recall and 0% "
  "F1</b> on every single evaluation round -- it had simply learned to always predict \"normal.\" "
  "That's the textbook signature of class imbalance: attack packets are only 0.9-1.7% of the "
  "traffic. I patched the FL client's loss function "
  "(<font face='Courier'>fl_client_time_series.py</font>) to use a class-weighted "
  "<font face='Courier'>BCEWithLogitsLoss</font>, computing <font face='Courier'>pos_weight</font> "
  "from each client's own label ratio (weights of 53-144x were computed automatically) and "
  "retrained. The result barely moved -- ROC AUC stayed at approximately 0.5, i.e. chance level. "
  "Re-weighting the loss fixed the symptom (the model was allowed to predict positives) but not "
  "the underlying problem, which turned out to be data volume: each federated client sees only "
  "6-16 attack-labeled windows, and the client training loop performs a single pass over its "
  "windows per round -- no repeated epochs -- which is not enough gradient signal for a "
  "53,569-parameter LSTM to learn a subtle temporal pattern from five raw packet header fields.")

h2("Step 3 -- Finding the real signal by looking at the data directly")
p("Rather than throw more model capacity at a data-starved problem, I went back to the raw "
  "labeled packets and compared feature distributions between attack and normal rows directly. "
  "A naive \"rare message-ID\" rule failed -- the dominant attack-associated MsgID (253) turned "
  "out to also appear in normal traffic at a low background rate, so a single packet's MsgID "
  "alone isn't discriminative. But grouping packets into the same 50-packet sliding windows the "
  "LSTM used and counting the <i>maximum repeat count of any single MsgID within a window</i> "
  "revealed a clean signal: attack windows average <b>15.5</b> repeats of a message type versus "
  "<b>0.1</b> in normal windows -- a burst-injection signature. That single statistic, with a "
  "threshold set from the robust median and MAD of normal-window burst counts (no attack labels "
  "needed to calibrate it), outperformed the LSTM by a wide margin and is what shipped as "
  "<font face='Courier'>network_detector.py</font>.")

h2("Step 4 -- Building the GPS/IMU sensor-validation detector")
p("For the sensor side, I used the framework's regression-mode LSTM "
  "(<font face='Courier'>config_regression</font>) trained via FedAvg on the pre-split wp5 "
  "GPS/IMU client shards to predict each next 12-feature state (6 GPS + 6 IMU channels) from "
  "the preceding 50-sample window. Rather than relying on the framework's evaluator, which "
  "reported nonsensical numbers on the tiny 5-sample-per-client validation split, I wrapped the "
  "trained model in <font face='Courier'>gps_sensor_validator.py</font> and scored it against "
  "the <i>full, continuous</i> raw flight log. The model's prediction error (residual) becomes "
  "an unsupervised anomaly score: large residual means the observed trajectory deviates from "
  "what the model expects from normal flight dynamics -- exactly the \"sensor validation\" "
  "mechanism the RFP asks for. I froze the z-score normalization statistics from the training "
  "file so every later score (calibration, wp5, wp7) is measured on a consistent scale, and set "
  "the detection threshold from the median + 4 x MAD of residuals on a held-out row-split, never "
  "on the data being tested.")

h2("Step 5 -- Verifying both detectors generalize, not just fit")
p("Every result reported for the final system was produced by scoring the "
  "<b>wp7 mission</b>, which was held out of both training and calibration entirely. The GPS "
  "validator produces four to five clean, well-separated residual spikes on both missions; the "
  "network detector holds precision at 0.90 and a 0.15% false-alarm rate on wp7 despite having "
  "never seen that mission's traffic. That's the evidence the design isn't overfit to one attack "
  "instance.")

h2("Step 6 -- Compressing the federated updates")
p("The RFP separately asks for secure, efficient communication with compressed updates. I "
  "implemented two compression paths in <font face='Courier'>compression.py</font>: casting the "
  "model's weights to float16 before transmission, and a top-k magnitude-sparsification scheme "
  "that keeps only the largest 10% of weights per tensor plus their indices. I didn't stop at "
  "measuring the byte savings -- I reconstructed the fp16 model and reran it against the wp7 "
  "flight to check whether compression changed which windows got flagged as attacks. It didn't: "
  "the flagged-window set was identical before and after compression. Separately, the network "
  "detector's federated \"update\" was already just two floating-point numbers (a median and a "
  "MAD) -- 8 bytes -- because calibrating a robust statistic needs no gradient exchange at all, "
  "which is a far larger communication saving than compressing a neural network's weights ever "
  "could be.")

h2("Step 7 -- Fusing both detectors and defining mitigation actions")
p("A single sensor firing on its own is weak evidence; two independent sensors firing on the "
  "same time window is much stronger. <font face='Courier'>fusion.py</font> implements a "
  "<font face='Courier'>ThreatFusionEngine</font> that takes each detector's flag for a given "
  "time period and returns one of three verdicts -- NORMAL, SUSPECTED (one modality alarmed), or "
  "CONFIRMED (both modalities alarmed) -- each paired with a concrete mitigation action, for "
  "example rejecting the GPS fix and falling back to IMU dead-reckoning for a GPS-only alert, or "
  "quarantining the command link and requiring re-authentication for a network-only alert, "
  "escalating to a full lockdown when both corroborate. The same engine is designed to keep "
  "working if one input stream is simply missing -- e.g. a client with no packet capture, or a "
  "GPS outage -- returning a valid, explicitly lower-confidence verdict from whichever modality "
  "remains rather than failing. I verified this by simulating a network-capture outage and "
  "confirming the fusion engine still produced GPS-only alerts flagged "
  "<font face='Courier'>degraded=True</font>.")

h2("Step 8 -- Wiring it into one end-to-end pipeline")
p("<font face='Courier'>realtime_demo.py</font> runs the complete pipeline against the held-out "
  "wp7 mission: both detectors score their respective streams, results are aligned onto a "
  "shared 20-bin mission timeline, and the fusion engine evaluates each bin. One implementation "
  "detail I want to be upfront about: the GPS log's timestamp "
  "(<font face='Courier'>TimeUS</font>, microseconds since flight-log start) and the packet "
  "capture's timestamp (wall-clock) don't share a common absolute clock in this dataset export, "
  "so I aligned the two streams by fraction of mission completed rather than true wall-clock "
  "time. That's an approximation I'm flagging rather than hiding -- a production deployment would "
  "tag both streams with a shared onboard clock and do an exact join instead.")

h2("Step 9 -- Measuring whether it's actually real-time")
p("For each detector I compared its measured per-window compute time against how long that "
  "window actually takes to accumulate in real flight time (GPS windows span about 9.5 seconds "
  "of flight at the mission's ~5.25 Hz GPS rate; packet windows span about 0.4 seconds at "
  "~120 packets/second). Both detectors run with roughly four to five orders of magnitude of "
  "headroom, which is the basis for calling this a real-time-capable design rather than "
  "asserting it.")

h2("Step 10 -- Producing honest visual evaluations")
p("Finally, <font face='Courier'>visualize_results.py</font> regenerates every plot in this "
  "report directly from the detectors rather than re-plotting cached numbers, so the figures "
  "are reproducible by rerunning one script. Where I don't have ground truth -- the GPS/IMU "
  "stream has no labeled attack-onset timestamp in this dataset -- I show the residual curve "
  "itself instead of fabricating a confusion matrix, which is a limitation I'd rather state "
  "plainly than paper over.")

story.append(PageBreak())

# ================================================================== 4. RESULTS
h1("4. Results")

h2("4.1 Network/C2-link detector -- message-burst statistic")
p("Calibrated only on normal-traffic statistics from the wp5 training mission (no attack labels "
  "used to set the threshold), then scored against both wp5 (in-sample) and wp7 (held out).")
metrics_table(
    ["Mission", "Windows", "Precision", "Recall", "F1", "False-alarm rate"],
    [
        ["wp5 (in-sample)", "2,450", "0.67", "0.48", "0.56", "0.29%"],
        ["wp7 (held-out, unseen)", "2,108", "0.90", "0.52", "0.66", "0.15%"],
    ],
)
img("network_detector_confusion_matrices.png",
    "Figure 1. Confusion matrices for the network burst detector on the in-sample mission (left) "
    "and the fully held-out mission (right).")
img("network_detector_prf_bars.png",
    "Figure 2. Precision / recall / F1 comparison. The detector holds up -- and precision "
    "actually improves -- on the mission it never calibrated on.")

h2("4.2 GPS/IMU sensor-validation detector -- prediction residual")
p("An unsupervised detector: no attack labels exist for the GPS/IMU stream, so evaluation is "
  "reported as residual behavior rather than a confusion matrix (see Section 6, Limitations).")
img("gps_residual_wp7_unseen.png",
    "Figure 3. Prediction residual over the held-out wp7 flight. Four to five sharp spikes "
    "clear the calibrated threshold against a noisy but flat baseline.")

h2("4.3 Compressed federated updates")
p("Compression was checked for functional equivalence, not just byte count: the fp16-compressed "
  "and reconstructed model flags the exact same five windows on wp7 as the uncompressed model.")
img("compression_sizes.png",
    "Figure 4. FL update size before and after compression. fp16 was verified to change zero "
    "detections; top-10% sparsification trades more size for reconstruction error.")

h2("4.4 Cross-layer fusion, held-out mission")
p("Out of 20 mission-progress bins on wp7, 2 bins show both detectors agreeing (CONFIRMED -- the "
  "strongest evidence, since two independent false positives corroborating by chance is "
  "unlikely) and 8 show a single modality alarming (SUSPECTED).")
img("fusion_timeline.png",
    "Figure 5. Fusion verdict across the held-out mission timeline. Red bins are where both the "
    "sensor and network detectors independently agreed something was wrong.")

h2("4.5 Real-time headroom")
img("realtime_headroom.png",
    "Figure 6. Measured inference time versus the real-world duration of one detection window, "
    "on a log scale.")

story.append(PageBreak())

# ================================================================== 5. MAPPING TO CHALLENGE 1
h1("5. How this maps back to Challenge 1's focus areas")
metrics_table(
    ["Challenge 1 focus area", "What was built and measured"],
    [
        ["Real-time anomaly detection, lightweight, low false alarms",
         "0.05-0.09 ms/window (GPS) and 0.01-0.03 ms/window (network) inference; "
         "0.15% false-alarm rate on held-out traffic; 217 KB model / 8-byte statistic."],
        ["Attack detection via signal/sensor validation",
         "GPS/IMU next-state prediction residual (sensor validation) + MAVLink message-burst "
         "statistic (signal/protocol validation), both calibrated without needing attack labels."],
        ["Secure, efficient communication with compressed updates",
         "fp16 quantization (1.94x smaller, verified zero change in detections) and top-10% "
         "sparsification (5.6x smaller); the statistical detector's update is 8 bytes."],
        ["Robust, scalable design with graceful degradation",
         "Cross-layer fusion escalates confidence when both detectors corroborate, and keeps "
         "producing valid (explicitly lower-confidence) verdicts if one stream disappears."],
    ],
    col_widths=[2.3 * inch, 4.2 * inch],
)

# ================================================================== 6. LIMITATIONS
h1("6. Limitations I want to be upfront about")
bullets([
    "<b>No ground truth for GPS spoofing timing.</b> The residual detector clearly finds "
    "anomalies, but without an exact attack-onset timestamp for the GPS/IMU stream I cannot "
    "prove every flagged window is the injected waypoint specifically rather than a sharp, "
    "legitimate turn at a scheduled waypoint. The two CONFIRMED (cross-layer) bins are the "
    "strongest evidence, since a legitimate turn would not independently also trigger a "
    "MAVLink message-injection burst.",
    "<b>Approximate cross-layer time alignment.</b> The GPS log and packet capture don't share "
    "a common absolute clock in this dataset export, so fusion aligns them by fraction of "
    "mission completed rather than an exact timestamp join.",
    "<b>The original FL LSTM classifier for network traffic was abandoned</b>, not fixed. It's "
    "documented here because the diagnosis (too little per-client attack data, single-pass "
    "training) is itself a useful finding, and because a properly-tuned sequence model with "
    "richer inter-arrival-time features is a reasonable next iteration -- I chose the simpler, "
    "provably-working statistical detector instead of continuing to chase the harder model.",
    "<b>Top-10% sparsification's functional impact was not verified</b> the way fp16 was -- I "
    "measured its size and raw weight-reconstruction error but did not rerun detection with the "
    "sparsified model to confirm it still flags the same windows.",
])

# ================================================================== 7. REPRODUCE
h1("7. Where everything lives, and how to rerun it")
p("Everything is in <font face='Courier'>challenge1_solution/</font> at the root of the "
  "drift-fairroad-2 project. Each script can be re-run independently from the project root:")
metrics_table(
    ["File", "What it does"],
    [
        ["gps_sensor_validator.py", "GNSS/IMU residual detector (loads the trained FL "
         "regression checkpoint, calibrates, scores)."],
        ["network_detector.py", "Message-burst statistical detector for the C2/MAVLink link."],
        ["compression.py", "fp16 and top-k weight compression for FL updates."],
        ["fusion.py", "Cross-layer alert fusion + mitigation-action mapping."],
        ["realtime_demo.py", "Runs the full pipeline end-to-end on the held-out wp7 mission."],
        ["visualize_results.py", "Regenerates every figure in this report from the detectors."],
        ["eval_*.py", "Standalone evaluation scripts for each individual component."],
        ["checkpoints/", "The protected copy of the trained GPS/IMU regression checkpoint."],
        ["evaluation_plots/", "All generated PNG figures."],
        ["README.md", "The same build summary in Markdown, for quick reference in the repo."],
    ],
    col_widths=[1.9 * inch, 4.6 * inch],
)
p("<font face='Courier'>python challenge1_solution/realtime_demo.py</font> is the single command "
  "that reproduces the headline result: both detectors trained/calibrated on wp5, scored cold "
  "against wp7, fused into one alert timeline, with real-time timing measured live.")

doc = SimpleDocTemplate(
    OUT_PATH, pagesize=LETTER,
    leftMargin=0.8 * inch, rightMargin=0.8 * inch,
    topMargin=0.8 * inch, bottomMargin=0.8 * inch,
    title="Challenge 1 Solution Report", author="Challenge 1 Solution Build Log",
)
doc.build(story)
print(f"Saved {OUT_PATH}")
