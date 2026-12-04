"""
Builds Challenge1_Presentation.pptx -- a 16:9 slide deck covering the same
material as the "Two Ways to Detect an Attack" artifact and PDF report:
problem, dataset, the trained-vs-calibrated architecture, both detectors'
training/calibration + results, validation discipline, system integration,
compression, real-time performance, and honest limitations.

Uses the same visual identity (paper background, accent blue = trained,
amber = calibrated, red = alert/anomaly) established in the HTML artifact,
with fonts chosen to render correctly without embedding (Segoe UI / Consolas
are standard on Windows + PowerPoint, unlike the artifact's web fonts).
"""
import os
from PIL import Image as PILImage

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.oxml.ns import qn

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(_THIS_DIR, "evaluation_plots")
OUT_PATH = os.path.join(_THIS_DIR, "Challenge1_Presentation.pptx")

# ---------------------------------------------------------------- palette
PAPER = RGBColor(0xF6, 0xF4, 0xEE)
PAPER_RAISED = RGBColor(0xFF, 0xFD, 0xF8)
INK = RGBColor(0x1D, 0x21, 0x26)
INK_SOFT = RGBColor(0x56, 0x5C, 0x64)
INK_FAINT = RGBColor(0x8B, 0x90, 0x96)
LINE = RGBColor(0xDD, 0xD6, 0xC6)
ACCENT = RGBColor(0x2F, 0x5F, 0x8A)       # trained
ACCENT_SOFT = RGBColor(0xE3, 0xEB, 0xF2)
CALIB = RGBColor(0xA0, 0x6A, 0x1F)        # calibrated
CALIB_SOFT = RGBColor(0xF3, 0xE6, 0xCD)
ALERT = RGBColor(0xB3, 0x43, 0x2F)        # attack / anomaly
ALERT_SOFT = RGBColor(0xF5, 0xE1, 0xDC)
OK = RGBColor(0x3F, 0x7D, 0x5C)

FONT_HEAD = "Segoe UI Semibold"
FONT_BODY = "Segoe UI"
FONT_MONO = "Consolas"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)

prs = Presentation()
prs.slide_width = SLIDE_W
prs.slide_height = SLIDE_H
BLANK = prs.slide_layouts[6]


def new_slide(bg=PAPER):
    slide = prs.slides.add_slide(BLANK)
    bgfill = slide.background.fill
    bgfill.solid()
    bgfill.fore_color.rgb = bg
    return slide


def _set_font(run, size, color, bold=False, name=FONT_BODY, italic=False):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.name = name
    run.font.color.rgb = color


def textbox(slide, x, y, w, h, text, size=14, color=INK, bold=False, name=FONT_BODY,
            align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, line_spacing=1.15, italic=False,
            word_wrap=True):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = word_wrap
    tf.vertical_anchor = anchor
    tf.margin_left = 0; tf.margin_right = 0; tf.margin_top = 0; tf.margin_bottom = 0
    lines = text.split("\n")
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    r = p.add_run(); r.text = lines[0]
    _set_font(r, size, color, bold, name, italic)
    for line in lines[1:]:
        p = tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run(); r.text = line
        _set_font(r, size, color, bold, name, italic)
    return tb


def eyebrow(slide, x, y, text, dot_color=INK_SOFT):
    dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, x, y + Pt(3), Pt(8), Pt(8))
    dot.fill.solid(); dot.fill.fore_color.rgb = dot_color
    dot.line.fill.background()
    textbox(slide, x + Pt(16), y, Inches(6), Pt(18), text.upper(), size=11,
            color=INK_FAINT, bold=False, name=FONT_MONO)


def bullets(slide, x, y, w, h, items, size=15, color=INK, gap_pt=10, bold_lead=None):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = 0; tf.margin_right = 0; tf.margin_top = 0; tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap_pt)
        p.line_spacing = 1.2
        r = p.add_run(); r.text = "—  "
        _set_font(r, size, INK_FAINT, False, FONT_BODY)
        r2 = p.add_run(); r2.text = item
        _set_font(r2, size, color, False, FONT_BODY)
    return tb


def box(slide, x, y, w, h, fill=None, line_color=INK_SOFT, line_w=1.0, radius=True):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, x, y, w, h)
    if radius:
        try:
            sh.adjustments[0] = 0.08
        except Exception:
            pass
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid(); sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = line_color
    sh.line.width = Pt(line_w)
    sh.shadow.inherit = False
    return sh


def box_with_text(slide, x, y, w, h, title, sub=None, fill=None, line_color=INK_SOFT,
                   title_color=INK, sub_color=INK_SOFT, title_size=12, sub_size=9.5):
    b = box(slide, x, y, w, h, fill=fill, line_color=line_color)
    tf = b.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Pt(6); tf.margin_right = Pt(6); tf.margin_top = Pt(4); tf.margin_bottom = Pt(4)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = title
    _set_font(r, title_size, title_color, True, FONT_HEAD)
    if sub:
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        r2 = p2.add_run(); r2.text = sub
        _set_font(r2, sub_size, sub_color, False, FONT_MONO)
    return b


def arrow(slide, x1, y1, x2, y2, color=INK_SOFT, width=1.25, dashed=False, label=None,
          label_size=9, label_color=INK_FAINT):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x1, y1, x2, y2)
    conn.line.color.rgb = color
    conn.line.width = Pt(width)
    if dashed:
        ln = conn.line._get_or_add_ln()
        pd = ln.makeelement(qn('a:prstDash'), {'val': 'dash'})
        ln.append(pd)
    # arrowhead
    ln = conn.line._get_or_add_ln()
    tail = ln.makeelement(qn('a:tailEnd'), {'type': 'triangle', 'w': 'med', 'len': 'med'})
    ln.append(tail)
    if label:
        # Centered on the arrow's midpoint, with a paper-colored patch behind it
        # so it doesn't visually collide with a box border sitting right at the
        # arrow's endpoint.
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
        lw, lh = Inches(1.5), Pt(15)
        lx, ly = Emu(int(mid_x - lw / 2)), Emu(int(mid_y - lh / 2))
        patch = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, lx, ly, lw, lh)
        patch.fill.solid(); patch.fill.fore_color.rgb = PAPER
        patch.line.fill.background()
        patch.shadow.inherit = False
        textbox(slide, lx, ly, lw, lh, label, size=label_size, color=label_color,
                name=FONT_MONO, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    return conn


def picture_fit(slide, path, x, y, max_w, max_h):
    w, h = PILImage.open(path).size
    scale = min(max_w / w, max_h / h)
    pw, ph = Emu(int(w * scale)), Emu(int(h * scale))
    px = x + Emu(int((max_w - pw) / 2))
    py = y + Emu(int((max_h - ph) / 2))
    pic = slide.shapes.add_picture(path, px, py, width=pw, height=ph)
    pic.line.color.rgb = LINE
    pic.line.width = Pt(0.75)
    return pic


def stat_chip(slide, x, y, text, fill=PAPER_RAISED, line_color=LINE, text_color=INK_SOFT,
              size=11, width=Inches(2.4), height=Inches(0.36)):
    b = box(slide, x, y, width, height, fill=fill, line_color=line_color, line_w=0.75)
    tf = b.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Pt(8); tf.margin_right = Pt(8); tf.margin_top = 0; tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = text
    _set_font(r, size, text_color, False, FONT_MONO)
    return b


def footer(slide, text):
    textbox(slide, Inches(0.6), Inches(7.12), Inches(9), Inches(0.3), text, size=9,
            color=INK_FAINT, name=FONT_MONO)


def slide_number(slide, n):
    textbox(slide, Inches(12.6), Inches(7.12), Inches(0.6), Inches(0.3), f"{n:02d}", size=9,
            color=INK_FAINT, name=FONT_MONO, align=PP_ALIGN.RIGHT)


def divider_rule(slide, y=Inches(1.5)):
    ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(0.6), y, Inches(12.73), y)
    ln.line.color.rgb = LINE
    ln.line.width = Pt(0.75)


# ============================================================== SLIDE 1 -- TITLE
s = new_slide()
box(slide=s, x=Inches(0), y=Inches(0), w=Inches(0.16), h=SLIDE_H, fill=ACCENT, line_color=ACCENT, radius=False)
textbox(s, Inches(0.9), Inches(2.35), Inches(4), Inches(0.35),
        "CHALLENGE 1 · CYBERSECURE AND RESILIENT AVIONICS", size=12.5, color=INK_FAINT, name=FONT_MONO)
textbox(s, Inches(0.85), Inches(2.75), Inches(11.5), Inches(1.7),
        "Two Ways to Detect\nan Attack", size=46, color=INK, bold=True, name=FONT_HEAD, line_spacing=1.05)
textbox(s, Inches(0.9), Inches(4.35), Inches(10.5), Inches(1.0),
        "A trained federated LSTM watches GPS/IMU; a calibrated statistic watches the MAVLink\n"
        "link. Both are validated on an attack mission neither ever saw during fitting.",
        size=16, color=INK_SOFT, name=FONT_BODY, line_spacing=1.3)
textbox(s, Inches(0.9), Inches(6.6), Inches(8), Inches(0.4),
        "drift-fairroad federated learning framework  ·  IEEE AESS Challenge Problem II",
        size=11, color=INK_FAINT, name=FONT_MONO)

# ============================================================== SLIDE 2 -- THE CHALLENGE
s = new_slide()
eyebrow(s, Inches(0.6), Inches(0.55), "the brief")
textbox(s, Inches(0.6), Inches(0.78), Inches(10), Inches(0.6),
        "What Challenge 1 actually asks for", size=28, color=INK, bold=True, name=FONT_HEAD)
divider_rule(s)

focus = [
    ("Real-time, low false alarms", "Lightweight anomaly detection — accuracy has to be balanced against a low false-alarm rate.", ACCENT),
    ("Signal / sensor validation", "Detect spoofing and jamming by validating the signal or sensor itself, not just classifying traffic.", CALIB),
    ("Compressed communication", "Federated updates need to be secure and bandwidth-efficient.", ACCENT),
    ("Graceful degradation", "One robust design across multiple threats, that degrades gracefully rather than failing outright.", ALERT),
]
x0 = Inches(0.6); y0 = Inches(1.55); cw = Inches(5.9); ch = Inches(2.35); gx = Inches(0.35); gy = Inches(0.35)
for i, (title, desc, accent) in enumerate(focus):
    col, row = i % 2, i // 2
    x = x0 + col * (cw + gx)
    y = y0 + row * (ch + gy)
    box(s, x, y, cw, ch, fill=PAPER_RAISED, line_color=LINE)
    box(s, x, y, Inches(0.08), ch, fill=accent, line_color=accent, radius=False)
    textbox(s, x + Inches(0.35), y + Inches(0.28), cw - Inches(0.6), Inches(0.5), title,
            size=17, color=INK, bold=True, name=FONT_HEAD)
    textbox(s, x + Inches(0.35), y + Inches(0.85), cw - Inches(0.6), Inches(1.3), desc,
            size=13, color=INK_SOFT, name=FONT_BODY, line_spacing=1.3)
footer(s, "IEEE AESS RFP — Challenge Problem II, Challenge 1")
slide_number(s, 2)

# ============================================================== SLIDE 3 -- DATASET
s = new_slide()
eyebrow(s, Inches(0.6), Inches(0.55), "the dataset")
textbox(s, Inches(0.6), Inches(0.78), Inches(10), Inches(0.6),
        "One mission, two attacks, three data products", size=28, color=INK, bold=True, name=FONT_HEAD)
divider_rule(s)

textbox(s, Inches(0.6), Inches(1.4), Inches(11.8), Inches(0.7),
        "Same 23-waypoint ArduPilot/Gazebo mission, flown with a malicious waypoint injected at two "
        "different points — used for two different jobs:",
        size=14.5, color=INK_SOFT, name=FONT_BODY, line_spacing=1.3)

miss_y = Inches(2.25)
box(s, Inches(0.6), miss_y, Inches(5.85), Inches(1.0), fill=ACCENT_SOFT, line_color=ACCENT)
textbox(s, Inches(0.85), miss_y + Inches(0.14), Inches(5.3), Inches(0.35), "wp5 — waypoint 5 injected",
        size=15, color=ACCENT, bold=True, name=FONT_HEAD)
textbox(s, Inches(0.85), miss_y + Inches(0.5), Inches(5.3), Inches(0.42),
        "TRAIN + CALIBRATE — every weight and threshold is fit here", size=11.5, color=ACCENT, name=FONT_MONO)

box(s, Inches(6.75), miss_y, Inches(5.85), Inches(1.0), fill=ALERT_SOFT, line_color=ALERT)
textbox(s, Inches(7.0), miss_y + Inches(0.14), Inches(5.3), Inches(0.35), "wp7 — waypoint 7 injected",
        size=15, color=ALERT, bold=True, name=FONT_HEAD)
textbox(s, Inches(7.0), miss_y + Inches(0.5), Inches(5.3), Inches(0.42),
        "HELD OUT — scored exactly once, at the end", size=11.5, color=ALERT, name=FONT_MONO)

prod_y = Inches(3.55)
products = [
    ("GPS + IMU", "Lat/Lng/Alt/Spd/GCrs/VZ + 3-axis gyro/accel, ~5 Hz GPS rate. No attack labels."),
    ("MAVLink packets", "SrcPort/DstPort/MsgID/Protocol per packet, WITH a Label column (0/1)."),
    ("Payload imagery", "Aerial frames + adversarially perturbed copies (used in Challenge 2)."),
]
pw = Inches(3.85)
for i, (title, desc) in enumerate(products):
    x = Inches(0.6) + i * (pw + Inches(0.2))
    box(s, x, prod_y, pw, Inches(1.75), fill=PAPER_RAISED, line_color=LINE)
    textbox(s, x + Inches(0.25), prod_y + Inches(0.2), pw - Inches(0.5), Inches(0.4), title,
            size=14.5, color=INK, bold=True, name=FONT_HEAD)
    textbox(s, x + Inches(0.25), prod_y + Inches(0.65), pw - Inches(0.5), Inches(1.0), desc,
            size=11.5, color=INK_SOFT, name=FONT_BODY, line_spacing=1.3)
footer(s, "data/waypoint_injection/ · data/network_packets/ · data/payload/")
slide_number(s, 3)

# ============================================================== SLIDE 4 -- TRAINED VS CALIBRATED (diagram)
s = new_slide()
eyebrow(s, Inches(0.6), Inches(0.4), "the core distinction")
textbox(s, Inches(0.6), Inches(0.62), Inches(10), Inches(0.55),
        "Trained, or just calibrated?", size=26, color=INK, bold=True, name=FONT_HEAD)
divider_rule(s, y=Inches(1.42))

# shared source
src = box_with_text(s, Inches(4.9), Inches(1.5), Inches(3.5), Inches(0.55), "wp5 mission data",
                     "GPS + IMU + MAVLink packets", fill=PAPER_RAISED, line_color=INK_SOFT)
arrow(s, Inches(5.9), Inches(2.05), Inches(3.9), Inches(2.55), color=INK_SOFT)
arrow(s, Inches(7.4), Inches(2.05), Inches(9.4), Inches(2.55), color=INK_SOFT)

# lane headers
box_with_text(s, Inches(1.0), Inches(2.6), Inches(5.6), Inches(0.5), "TRAINED",
              "GPS/IMU LSTM validator", fill=ACCENT_SOFT, line_color=ACCENT, title_color=ACCENT)
box_with_text(s, Inches(7.7), Inches(2.6), Inches(5.6), Inches(0.5), "CALIBRATED — no training",
              "network burst detector", fill=CALIB_SOFT, line_color=CALIB, title_color=CALIB)

# left lane
box_with_text(s, Inches(1.3), Inches(3.35), Inches(5.0), Inches(0.7), "3 clients: local LSTM epoch",
              "on that client's GPS+IMU windows", fill=PAPER_RAISED, line_color=ACCENT)
arrow(s, Inches(3.8), Inches(4.05), Inches(3.8), Inches(4.35), color=ACCENT, label="local weights")
box_with_text(s, Inches(1.3), Inches(4.4), Inches(5.0), Inches(0.6), "FedAvg aggregate",
              "3 rounds (small dataset)", fill=PAPER_RAISED, line_color=ACCENT)
arrow(s, Inches(3.8), Inches(5.0), Inches(3.8), Inches(5.3), color=ACCENT, label="global weights")
box_with_text(s, Inches(1.1), Inches(5.35), Inches(5.4), Inches(0.7), "checkpoint",
              "55,724 params · 217.7 KB", fill=ACCENT_SOFT, line_color=ACCENT, title_color=ACCENT, sub_color=ACCENT)

# right lane
box_with_text(s, Inches(8.0), Inches(3.35), Inches(5.0), Inches(0.7), "count max MsgID repeats",
              "per 50-packet window, normal traffic only", fill=PAPER_RAISED, line_color=CALIB)
arrow(s, Inches(10.5), Inches(4.05), Inches(10.5), Inches(4.35), color=CALIB, label="counts")
box_with_text(s, Inches(8.0), Inches(4.4), Inches(5.0), Inches(0.6), "median + MAD",
              "one pass, no gradient, no labels", fill=PAPER_RAISED, line_color=CALIB)
arrow(s, Inches(10.5), Inches(5.0), Inches(10.5), Inches(5.3), color=CALIB, label="threshold")
box_with_text(s, Inches(9.2), Inches(5.35), Inches(2.6), Inches(0.7), "2 numbers",
              "8 bytes", fill=CALIB_SOFT, line_color=CALIB, title_color=CALIB, sub_color=CALIB)

textbox(s, Inches(0.6), Inches(6.35), Inches(11.8), Inches(0.6),
        "The right lane exists because an LSTM classifier tried here first — it collapsed to 0% recall with "
        "only 6–16 attack windows per client. The statistic replaced it and outperformed it.",
        size=12.5, color=INK_SOFT, name=FONT_BODY, italic=True, line_spacing=1.25)
slide_number(s, 4)

# ============================================================== SLIDE 5 -- DETECTOR 1 SETUP
s = new_slide()
eyebrow(s, Inches(0.6), Inches(0.55), "detector 1 · trained", dot_color=ACCENT)
textbox(s, Inches(0.6), Inches(0.78), Inches(10), Inches(0.6),
        "GPS/IMU sensor validator", size=28, color=INK, bold=True, name=FONT_HEAD)
divider_rule(s)

textbox(s, Inches(0.6), Inches(1.5), Inches(6.3), Inches(3.8),
        "The model's task is next-state prediction: given the last 50 GPS+IMU samples, predict the next "
        "sample.\n\n"
        "Trained on genuinely normal flight, its prediction error stays low. When the flight deviates — "
        "because of a spoofed waypoint — the error spikes.\n\n"
        "That error, the residual, is the entire anomaly signal. No attack label was ever shown to this "
        "model — it's fully unsupervised.",
        size=15.5, color=INK, name=FONT_BODY, line_spacing=1.4)

specs = [
    ("Architecture", "2-layer LSTM, hidden=64"),
    ("Parameters", "55,724"),
    ("Checkpoint size", "217.7 KB"),
    ("Input", "12 features × 50-step window"),
    ("Training", "FedAvg · 3 clients · 3 rounds"),
    ("Threshold", "median + 4×MAD (calibrated on held-out wp5 split)"),
]
sx, sy = Inches(7.3), Inches(1.5)
for i, (k, v) in enumerate(specs):
    y = sy + i * Inches(0.62)
    box(s, sx, y, Inches(5.4), Inches(0.5), fill=ACCENT_SOFT, line_color=ACCENT, line_w=0.75)
    textbox(s, sx + Inches(0.2), y + Inches(0.08), Inches(2.0), Inches(0.35), k, size=11.5,
            color=ACCENT, name=FONT_MONO)
    textbox(s, sx + Inches(2.2), y + Inches(0.08), Inches(3.05), Inches(0.35), v, size=12.5,
            color=INK, bold=True, name=FONT_HEAD)
slide_number(s, 5)

# ============================================================== SLIDE 6 -- DETECTOR 1 RESULTS
s = new_slide()
eyebrow(s, Inches(0.6), Inches(0.45), "detector 1 · results", dot_color=ACCENT)
textbox(s, Inches(0.6), Inches(0.68), Inches(10), Inches(0.55),
        "Residual cleanly separates from baseline noise", size=25, color=INK, bold=True, name=FONT_HEAD)
divider_rule(s, y=Inches(1.42))

picture_fit(s, os.path.join(PLOTS_DIR, "gps_residual_wp5_in_family.png"),
            Inches(0.6), Inches(1.5), Inches(12.13), Inches(2.55))
picture_fit(s, os.path.join(PLOTS_DIR, "gps_residual_wp7_unseen.png"),
            Inches(0.6), Inches(4.15), Inches(12.13), Inches(2.55))

textbox(s, Inches(0.6), Inches(6.85), Inches(12.1), Inches(0.35),
        "wp5 (top, in-family): 5/84 windows flagged, spikes to 7.6.   wp7 (bottom, held-out): 5/75 windows "
        "flagged, spikes to 5.5 — same threshold, calibrated only on wp5.",
        size=11.5, color=INK_SOFT, name=FONT_MONO)
slide_number(s, 6)

# ============================================================== SLIDE 7 -- DETECTOR 2 SETUP
s = new_slide()
eyebrow(s, Inches(0.6), Inches(0.55), "detector 2 · calibrated", dot_color=CALIB)
textbox(s, Inches(0.6), Inches(0.78), Inches(10), Inches(0.6),
        "Network burst detector", size=28, color=INK, bold=True, name=FONT_HEAD)
divider_rule(s)

textbox(s, Inches(0.6), Inches(1.5), Inches(6.3), Inches(3.8),
        "This one has ground-truth labels, so it gets a real confusion matrix.\n\n"
        "The signal: a message-injection attack makes one MAVLink message ID repeat unusually often "
        "inside a 50-packet window.\n\n"
        "The threshold is set from normal-window statistics only — no attack packets were used to "
        "calibrate it. That's what makes the wp7 result a genuine generalization test, not a memorized one.",
        size=15.5, color=INK, name=FONT_BODY, line_spacing=1.4)

specs2 = [
    ("Signal", "max MsgID repeat count / window"),
    ("Calibration", "median=2.0, MAD=1.0"),
    ("Threshold", "10.9 (median + k·MAD)"),
    ("Calibrated state", "8 bytes"),
    ("Training required", "none"),
]
sx, sy = Inches(7.3), Inches(1.5)
for i, (k, v) in enumerate(specs2):
    y = sy + i * Inches(0.62)
    box(s, sx, y, Inches(5.4), Inches(0.5), fill=CALIB_SOFT, line_color=CALIB, line_w=0.75)
    textbox(s, sx + Inches(0.2), y + Inches(0.08), Inches(2.0), Inches(0.35), k, size=11.5,
            color=CALIB, name=FONT_MONO)
    textbox(s, sx + Inches(2.2), y + Inches(0.08), Inches(3.05), Inches(0.35), v, size=12.5,
            color=INK, bold=True, name=FONT_HEAD)
slide_number(s, 7)

# ============================================================== SLIDE 8 -- DETECTOR 2 RESULTS
s = new_slide()
eyebrow(s, Inches(0.6), Inches(0.45), "detector 2 · results", dot_color=CALIB)
textbox(s, Inches(0.6), Inches(0.68), Inches(10), Inches(0.55),
        "Precision improves on the mission it never calibrated on", size=24, color=INK, bold=True, name=FONT_HEAD)
divider_rule(s, y=Inches(1.42))

picture_fit(s, os.path.join(PLOTS_DIR, "network_detector_confusion_matrices.png"),
            Inches(0.6), Inches(1.5), Inches(7.0), Inches(4.9))

tx = Inches(7.9)
textbox(s, tx, Inches(1.6), Inches(4.8), Inches(0.4), "wp5 (in-sample)", size=14, color=INK, bold=True, name=FONT_HEAD)
for i, (k, v) in enumerate([("Precision", "0.67"), ("Recall", "0.48"), ("F1", "0.56"), ("False-alarm rate", "0.29%")]):
    stat_chip(s, tx, Inches(2.05) + i * Inches(0.46), f"{k}: {v}", width=Inches(4.6), height=Inches(0.38))

textbox(s, tx, Inches(4.15), Inches(4.8), Inches(0.4), "wp7 (held-out, unseen)", size=14, color=ALERT, bold=True, name=FONT_HEAD)
for i, (k, v) in enumerate([("Precision", "0.90"), ("Recall", "0.52"), ("F1", "0.66"), ("False-alarm rate", "0.15%")]):
    stat_chip(s, tx, Inches(4.6) + i * Inches(0.46), f"{k}: {v}", width=Inches(4.6), height=Inches(0.38),
              fill=ALERT_SOFT, line_color=ALERT, text_color=ALERT)
slide_number(s, 8)

# ============================================================== SLIDE 9 -- VALIDATION DISCIPLINE
s = new_slide()
eyebrow(s, Inches(0.6), Inches(0.45), "validation discipline", dot_color=ALERT)
textbox(s, Inches(0.6), Inches(0.68), Inches(11.5), Inches(0.55),
        "The rule that makes any of these numbers credible", size=24, color=INK, bold=True, name=FONT_HEAD)
divider_rule(s, y=Inches(1.42))

box_with_text(s, Inches(0.8), Inches(1.6), Inches(5.4), Inches(0.7), "wp5 — add-waypoint-5 attack",
              "everything is fit against this mission", fill=PAPER_RAISED, line_color=INK_SOFT)
arrow(s, Inches(2.0), Inches(2.35), Inches(1.6), Inches(2.85), color=ACCENT)
arrow(s, Inches(3.5), Inches(2.35), Inches(3.5), Inches(2.85), color=ACCENT)
arrow(s, Inches(5.0), Inches(2.35), Inches(5.4), Inches(2.85), color=CALIB)
box_with_text(s, Inches(0.7), Inches(2.9), Inches(1.8), Inches(0.65), "fit LSTM", "weights",
              fill=ACCENT_SOFT, line_color=ACCENT, title_color=ACCENT, sub_color=ACCENT, title_size=11, sub_size=9)
box_with_text(s, Inches(2.65), Inches(2.9), Inches(1.8), Inches(0.65), "fit residual", "threshold",
              fill=ACCENT_SOFT, line_color=ACCENT, title_color=ACCENT, sub_color=ACCENT, title_size=11, sub_size=9)
box_with_text(s, Inches(4.6), Inches(2.9), Inches(1.8), Inches(0.65), "fit burst", "threshold",
              fill=CALIB_SOFT, line_color=CALIB, title_color=CALIB, sub_color=CALIB, title_size=11, sub_size=9)

arrow(s, Inches(6.8), Inches(2.42), Inches(6.8), Inches(4.6), color=ALERT, dashed=True)
textbox(s, Inches(7.0), Inches(2.98), Inches(1.3), Inches(0.42), "wp7 never used\nfor fitting", size=9.5,
        color=ALERT, name=FONT_MONO, align=PP_ALIGN.CENTER, line_spacing=1.1)

box_with_text(s, Inches(7.1), Inches(1.6), Inches(5.4), Inches(0.7), "wp7 — add-waypoint-7 attack",
              "different injection, never fit against", fill=PAPER_RAISED, line_color=INK_SOFT)
arrow(s, Inches(9.8), Inches(2.35), Inches(9.8), Inches(2.85), color=ALERT)
box_with_text(s, Inches(8.9), Inches(2.9), Inches(1.8), Inches(0.55), "scored once, cold", fill=None,
              line_color=ALERT, title_color=ALERT, title_size=11)
arrow(s, Inches(9.8), Inches(3.5), Inches(9.8), Inches(3.9), color=ALERT)
box_with_text(s, Inches(8.9), Inches(3.95), Inches(1.8), Inches(0.5), "reported number", fill=ALERT_SOFT,
              line_color=ALERT, title_color=ALERT, title_size=11)

textbox(s, Inches(0.8), Inches(5.35), Inches(11.5), Inches(1.2),
        "Two attack missions exist. Every weight and threshold either detector fits comes from wp5 alone. "
        "wp7 is touched exactly once — scored cold, at the end. Every \"unseen\" or \"held-out\" figure in "
        "this deck comes from that single, one-time pass.",
        size=14, color=INK_SOFT, name=FONT_BODY, line_spacing=1.35)
slide_number(s, 9)

# ============================================================== SLIDE 10 -- SYSTEM INTEGRATION
s = new_slide()
eyebrow(s, Inches(0.6), Inches(0.45), "system integration")
textbox(s, Inches(0.6), Inches(0.68), Inches(11.5), Inches(0.55),
        "Fusion: two independent sources, one verdict", size=25, color=INK, bold=True, name=FONT_HEAD)
divider_rule(s, y=Inches(1.42))

picture_fit(s, os.path.join(PLOTS_DIR, "fusion_timeline.png"), Inches(0.6), Inches(1.55), Inches(12.13), Inches(2.7))

col_w = Inches(5.85)
box(s, Inches(0.6), Inches(4.5), col_w, Inches(2.1), fill=PAPER_RAISED, line_color=LINE)
textbox(s, Inches(0.85), Inches(4.68), col_w - Inches(0.5), Inches(0.4), "Across 20 mission bins (wp7, held-out)",
        size=13, color=INK, bold=True, name=FONT_HEAD)
bullets(s, Inches(0.85), Inches(5.15), col_w - Inches(0.5), Inches(1.4),
        ["2 confirmed — both detectors independently agree",
         "8 suspected — a single detector fired",
         "10 normal — no alert from either side"],
        size=13, gap_pt=8)

box(s, Inches(6.65), Inches(4.5), col_w, Inches(2.1), fill=ALERT_SOFT, line_color=ALERT)
textbox(s, Inches(6.9), Inches(4.68), col_w - Inches(0.5), Inches(0.4), "Graceful degradation, tested",
        size=13, color=ALERT, bold=True, name=FONT_HEAD)
textbox(s, Inches(6.9), Inches(5.15), col_w - Inches(0.5), Inches(1.3),
        "Removing the network stream entirely still yields 4 GPS-only suspected bins instead of silence — "
        "the fusion engine downgrades confidence rather than failing.",
        size=13, color=ALERT, name=FONT_BODY, line_spacing=1.3)
slide_number(s, 10)

# ============================================================== SLIDE 11 -- COMPRESSION + REAL-TIME
s = new_slide()
eyebrow(s, Inches(0.6), Inches(0.45), "efficiency")
textbox(s, Inches(0.6), Inches(0.68), Inches(11.5), Inches(0.55),
        "Compressed updates, and real-time headroom", size=25, color=INK, bold=True, name=FONT_HEAD)
divider_rule(s, y=Inches(1.42))

picture_fit(s, os.path.join(PLOTS_DIR, "compression_sizes.png"), Inches(0.6), Inches(1.55), Inches(5.9), Inches(4.6))
picture_fit(s, os.path.join(PLOTS_DIR, "realtime_headroom.png"), Inches(6.85), Inches(1.55), Inches(5.9), Inches(4.6))

textbox(s, Inches(0.6), Inches(6.35), Inches(5.9), Inches(0.75),
        "fp16 halves the update (1.94×) — verified by rerunning detection on the compressed model: "
        "identical 5 flagged windows on wp7.",
        size=12, color=INK_SOFT, name=FONT_BODY, line_spacing=1.25)
textbox(s, Inches(6.85), Inches(6.35), Inches(5.9), Inches(0.75),
        "109,121× headroom for the LSTM, 13,221× for the burst statistic, vs. how long one window "
        "actually takes to accumulate in real flight.",
        size=12, color=INK_SOFT, name=FONT_BODY, line_spacing=1.25)
slide_number(s, 11)

# ============================================================== SLIDE 12 -- MAPPING TO FOCUS AREAS
s = new_slide()
eyebrow(s, Inches(0.6), Inches(0.55), "scorecard")
textbox(s, Inches(0.6), Inches(0.78), Inches(11), Inches(0.6),
        "Mapping back to Challenge 1's focus areas", size=27, color=INK, bold=True, name=FONT_HEAD)
divider_rule(s)

rows = [
    ("Real-time, lightweight, low false alarms",
     "0.05–0.09 ms/window (GPS), 0.01–0.03 ms/window (network); 0.15% false-alarm rate on held-out traffic."),
    ("Signal / sensor validation",
     "GPS/IMU next-state residual (sensor) + MAVLink burst statistic (signal) — neither needs attack labels to calibrate."),
    ("Compressed, efficient communication",
     "fp16 (1.94×, verified lossless in effect) + top-k sparsification; the network detector's update is 8 bytes."),
    ("Robust, graceful degradation",
     "Fusion escalates confidence when both detectors agree, and keeps producing valid verdicts if one stream drops."),
]
y = Inches(1.55)
for title, desc in rows:
    box(s, Inches(0.6), y, Inches(12.13), Inches(1.15), fill=PAPER_RAISED, line_color=LINE)
    box(s, Inches(0.6), y, Inches(0.08), Inches(1.15), fill=ACCENT, line_color=ACCENT, radius=False)
    textbox(s, Inches(0.95), y + Inches(0.14), Inches(4.1), Inches(0.9), title, size=14.5, color=INK,
            bold=True, name=FONT_HEAD, line_spacing=1.2, anchor=MSO_ANCHOR.MIDDLE)
    textbox(s, Inches(5.2), y + Inches(0.14), Inches(7.35), Inches(0.9), desc, size=12.5, color=INK_SOFT,
            name=FONT_BODY, line_spacing=1.25, anchor=MSO_ANCHOR.MIDDLE)
    y += Inches(1.28)
slide_number(s, 12)

# ============================================================== SLIDE 13 -- LIMITATIONS
s = new_slide()
eyebrow(s, Inches(0.6), Inches(0.55), "honest limits", dot_color=ALERT)
textbox(s, Inches(0.6), Inches(0.78), Inches(10), Inches(0.6),
        "What this doesn't prove", size=28, color=INK, bold=True, name=FONT_HEAD)
divider_rule(s)

lims = [
    ("No ground-truth GPS spoof timestamp",
     "The residual clearly separates from baseline noise, but without a labeled onset it can't be turned into precision/recall the way the packet detector's numbers can."),
    ("Two attack instances, not a broad distribution",
     "wp7 generalization is real evidence, but it's one held-out mission, not a large held-out population."),
    ("Only fp16 compression verified end-to-end",
     "Top-10% sparsification was measured for size but not re-tested for whether it still flags the right windows."),
]
y = Inches(1.65)
for title, desc in lims:
    box(s, Inches(0.6), y, Inches(0.08), Inches(1.35), fill=ALERT, line_color=ALERT, radius=False)
    textbox(s, Inches(0.95), y, Inches(11), Inches(0.4), title, size=16, color=INK, bold=True, name=FONT_HEAD)
    textbox(s, Inches(0.95), y + Inches(0.45), Inches(10.8), Inches(0.85), desc, size=13, color=INK_SOFT,
            name=FONT_BODY, line_spacing=1.3)
    y += Inches(1.55)
slide_number(s, 13)

# ============================================================== SLIDE 14 -- CLOSING
s = new_slide()
box(slide=s, x=Inches(0), y=Inches(0), w=Inches(0.16), h=SLIDE_H, fill=ACCENT, line_color=ACCENT, radius=False)
textbox(s, Inches(0.9), Inches(2.3), Inches(4), Inches(0.35), "WHERE THE CODE LIVES", size=12.5,
        color=INK_FAINT, name=FONT_MONO)
textbox(s, Inches(0.85), Inches(2.7), Inches(11), Inches(0.9), "challenge1_solution/", size=34, color=INK,
        bold=True, name=FONT_HEAD)
code_items = [
    ("gps_sensor_validator.py", "the trained LSTM residual detector"),
    ("network_detector.py", "the calibrated burst statistic"),
    ("fusion.py", "cross-layer alert fusion + mitigation actions"),
    ("compression.py", "fp16 / top-k update compression"),
    ("realtime_demo.py", "end-to-end pipeline on the held-out mission"),
    ("visualize_results.py", "regenerates every figure in this deck"),
]
cy = Inches(3.75)
for fname, desc in code_items:
    textbox(s, Inches(0.9), cy, Inches(3.3), Inches(0.4), fname, size=14.5, color=INK, bold=True, name=FONT_MONO)
    textbox(s, Inches(4.4), cy, Inches(7.3), Inches(0.4), desc, size=14.5, color=INK_SOFT, name=FONT_BODY)
    cy += Inches(0.42)
textbox(s, Inches(0.9), Inches(6.6), Inches(9), Inches(0.4),
        "drift-fairroad federated learning framework  ·  IEEE AESS Challenge Problem II",
        size=11, color=INK_FAINT, name=FONT_MONO)

prs.save(OUT_PATH)
print(f"Saved {OUT_PATH}")
print(f"Slides: {len(prs.slides)}")
