"""Fill the xTech|Live at CES 2027 quad chart template with AESS content.

Run:  python3 build_quadchart.py
In:   template.pptx (copy of Template_xTech_Live_CES_Quad_Chart.pptx)
Out:  Company_xTech_Live_CES_Quad_Chart.pptx  (rename "Company" before export)

Template rules: delete the instructions slide, black text only, body 11-13 pt,
BLUF 28-32 pt in at most 2 lines, 2 slides total, submit as PDF.
Text in RED below is a fill-in your team must complete before export.
"""
import copy
from pptx import Presentation
from pptx.util import Pt, Inches, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from lxml import etree

BLACK = RGBColor(0, 0, 0)
RED = RGBColor(0xC0, 0x00, 0x00)  # fill-in markers: replace, then make black
BODY = 11  # pt, template minimum

prs = Presentation("template.pptx")

# ---- delete the instructions slide (slide 1) ---------------------------------
sldIdLst = prs.slides._sldIdLst
first = sldIdLst[0]
prs.part.drop_rel(first.get(qn("r:id")))
sldIdLst.remove(first)

quad = prs.slides[0]
imgs = prs.slides[1]
shapes = {sh.name: sh for sh in quad.shapes}


def fill(shape, paras, size=BODY, autofit=True):
    """Replace a text box's paragraphs.

    paras: list of paragraphs; each paragraph is a list of runs
    (text, {"b":bool,"color":RGBColor}) or a dict {"runs":[...], "bullet":True}.
    """
    tf = shape.text_frame
    txBody = tf._txBody
    for p in list(txBody.findall(qn("a:p"))):
        txBody.remove(p)
    for para in paras:
        if isinstance(para, dict):
            runs, bullet, space = para["runs"], para.get("bullet", False), para.get("after", 2)
        else:
            runs, bullet, space = para, False, 2
        p = etree.SubElement(txBody, qn("a:p"))
        pPr = etree.SubElement(p, qn("a:pPr"))
        if bullet:
            pPr.set("marL", "171450")
            pPr.set("indent", "-171450")
        else:
            pPr.set("marL", "0")
            pPr.set("indent", "0")
        spcAft = etree.SubElement(pPr, qn("a:spcAft"))
        etree.SubElement(spcAft, qn("a:spcPts")).set("val", str(space * 100))
        if bullet:
            etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
            etree.SubElement(pPr, qn("a:buChar")).set("char", "•")
        else:
            etree.SubElement(pPr, qn("a:buNone"))
        for text, opt in runs:
            r = etree.SubElement(p, qn("a:r"))
            rPr = etree.SubElement(r, qn("a:rPr"))
            rPr.set("lang", "en-US")
            rPr.set("sz", str(int(opt.get("size", size) * 100)))
            rPr.set("b", "1" if opt.get("b") else "0")
            fillc = etree.SubElement(rPr, qn("a:solidFill"))
            etree.SubElement(fillc, qn("a:srgbClr")).set("val", str(opt.get("color", BLACK)))
            t = etree.SubElement(r, qn("a:t"))
            t.text = text
            if text != text.strip():
                t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    bodyPr = txBody.find(qn("a:bodyPr"))
    for tag in ("a:spAutoFit", "a:normAutofit", "a:noAutofit"):
        for el in bodyPr.findall(qn(tag)):
            bodyPr.remove(el)
    etree.SubElement(bodyPr, qn("a:noAutofit"))
    bodyPr.set("lIns", "45720"); bodyPr.set("rIns", "45720")
    bodyPr.set("tIns", "0"); bodyPr.set("bIns", "0")


def R(text, **kw):
    return (text, kw)


def B(text, **kw):
    kw["b"] = True
    return (text, kw)


def F(text, **kw):  # fill-in marker
    kw["color"] = RED
    return (text, kw)


def set_box(shape, top, height):
    shape.top = Inches(top)
    shape.height = Inches(height)


# ---- title / header ----------------------------------------------------------
title = shapes["Title 1"]
fill(title, [[B("BLUF: ", size=28), R("Software retrofit that lets Army small UAS detect and fly through GPS jamming, spoofing and C2 hijacking", size=28)]], size=28)
title.text_frame._txBody.find(qn("a:bodyPr")).set("anchor", "ctr")
title.top = Inches(0.33); title.height = Inches(0.98); title.width = Inches(10.55)

fill(shapes["TextBox 8"], [[F("[Company Name]", size=18, b=True)]], size=18)
shapes["TextBox 8"].top = Inches(1.37)
fill(shapes["TextBox 10"], [[B("Assured Small-UAS Navigation and Command Under Cyber-EM Attack", size=13)]], size=13)
shapes["TextBox 10"].width = Inches(6.3)

logo = shapes["TextBox 32"]
fill(logo, [[F("[Paste company logo]", size=11)]])

# ---- Concept of Operations (left top) ---------------------------------------
conops = shapes["TextBox 12"]
set_box(conops, 2.42, 2.08); conops.width = Inches(6.33)
fill(conops, [
    {"runs": [B("Problem: "), R("Small UAS depend on GPS and MAVLink C2, which has no authentication by default. In our red-team tests a laptop on the network jammed GPS, spoofed position and injected mission commands; the stock autopilot never noticed.")]},
    {"runs": [B("Army use: "), R("An ISR drone scouting ahead of a maneuver element in contested EW. Onboard detectors flag jamming, spoofing and C2 injection, fuse them into one operator verdict, and respond: a 2 s inertial bridge then hold, quarantine of only the injected message type, and commands accepted only from the verified ground station. One alarm triggers a reversible action; lockdown requires independent layers to agree. "), F("[Cite How the Army Fights Annex E vignette]")]},
    {"runs": [B("TRL 4, software component: "), R("closed-loop in ArduPilot SITL against a live attacker on a separate machine, plus held-out recorded flights. Runs beside any Pixhawk-class autopilot; QAV250 / Pixhawk 6C flight integration is next.")], "after": 0},
])

# ---- Topic Alignment (right top) --------------------------------------------
topic = shapes["TextBox 14"]
set_box(topic, 2.42, 2.08); topic.left = Inches(6.78); topic.width = Inches(6.3)
fill(topic, [
    {"runs": [B("Topic 1: Scaling Assured Autonomy for Operational Use")], "after": 3},
    {"runs": [B("Assured C2: "), R("detects and blocks command injection on the autonomy link before it reaches the autopilot.")], "bullet": True},
    {"runs": [B("Edge computing for autonomy: "), R("all detection runs onboard in under 0.1 ms per window; no cloud or reach-back link needed.")], "bullet": True},
    {"runs": [B("Scales across formations: "), R("detectors calibrate from a few normal flights with no attack data, and federated learning with signed, poisoning-resistant updates spreads improvements fleet-wide without moving raw flight data.")], "bullet": True},
    {"runs": [B("Advances capability: "), R("autonomous systems keep flying, degrade gracefully and keep the operator informed under EW attack instead of failing silently.")], "bullet": True, "after": 0},
])

# ---- Interoperability (left bottom) -----------------------------------------
interop = shapes["TextBox 16"]
set_box(interop, 4.9, 2.36); interop.left = Inches(0.36); interop.width = Inches(6.33)
fill(interop, [
    {"runs": [B("Interfaces and standards: "), R("reads standard MAVLink v2 telemetry and three packet-header fields (time, message ID, source port). Works with stock ArduPilot and PX4, QGroundControl and MAVProxy; no firmware changes or vendor SDK. Verdict published as "), F("[MAVLink message / ROS 2 topic / JSON over UDP]"), R(".")], "bullet": True},
    {"runs": [B("Independent integration: yes. "), R("Every detector shares one calibrate() → score() interface, and each threshold is a single documented number re-baselined from normal flights. Python 3.10 and Docker images; already ported by our team to a second, non-MAVLink drone (DJI Tello) using the same design.")], "bullet": True},
    {"runs": [B("Data rights: "), F("[Team decision, e.g. government purpose rights to source code, models and interface documentation; full right to repair and modify thresholds and detectors without vendor involvement.]")], "bullet": True, "after": 0},
])

# ---- Army Benefits (right bottom) -------------------------------------------
benefit = shapes["TextBox 18"]
set_box(benefit, 4.9, 1.32); benefit.left = Inches(6.78); benefit.width = Inches(6.3)
fill(benefit, [
    {"runs": [B("Measured (SITL and held-out flights): "), R("7/7 jamming missions caught, 0 false alarms; 65 m slow GPS drift caught, 0 false flags; C2 injection precision 0.88–1.00, false alarms cut 4 → 0, 51,778 of 51,778 legitimate packets untouched.")], "bullet": True},
    {"runs": [B("Why it matters: "), R("explainable, label-free detection on ~200 KB models protects drones the Army already owns as a software retrofit, versus "), F("[$ cost of anti-jam GNSS hardware]"), R(".")], "bullet": True, "after": 0},
])

# ---- Bottom-right fields (template sets these at 10 pt; keep its size) ------
fields = [
    ("TextBox 20", [R("Topic 1: Scaling Assured Autonomy for Operational Use", size=10)]),
    ("TextBox 22", [R("Assured Small-UAS Navigation and Command Under Cyber-EM Attack", size=10)]),
    ("TextBox 24", [F("[#]", size=10)]),
    ("TextBox 26", [F("[First Last, phone, email]", size=10)]),
    ("TextBox 28", [F("[https://…]", size=10)]),
    ("TextBox 30", [R("United States", size=10)]),
]
for name, runs in fields:
    sh = shapes[name]
    fill(sh, [runs], size=10)
    sh.left = Emu(int(sh.left + Inches(0.1)))
    sh.width = Emu(int(Inches(13.15) - sh.left))

# =============================================================================
# Slide 3: Images of Technology (native diagram, no rendered pictures)
# =============================================================================
for sh in list(imgs.shapes):
    if sh.is_placeholder and sh.placeholder_format.type is not None and "BODY" in str(sh.placeholder_format.type) and sh.name.startswith("Content"):
        sh._element.getparent().remove(sh._element)
    elif sh.name.startswith("Content"):
        sh._element.getparent().remove(sh._element)
# keep the template's own "Images of Technology" title on this slide

NAVY = RGBColor(0x1F, 0x2A, 0x44)
TEAL = RGBColor(0x0F, 0x6E, 0x6E)
AMBER = RGBColor(0xB4, 0x5F, 0x06)
RED_D = RGBColor(0xA3, 0x1F, 0x1F)
TINT = RGBColor(0xEE, 0xF2, 0xF6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def box(slide, x, y, w, h, fillc, lines, color=WHITE, size=12, shape=MSO_SHAPE.ROUNDED_RECTANGLE, align=PP_ALIGN.CENTER, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        s.name = name
    s.fill.solid(); s.fill.fore_color.rgb = fillc
    s.line.fill.background()
    s.shadow.inherit = False
    tf = s.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for m in ("margin_left", "margin_right"):
        setattr(tf, m, Inches(0.08))
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        text, bold = (ln[1:], True) if ln.startswith("*") else (ln, False)
        r = p.add_run(); r.text = text
        r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color
    return s


def arrow(slide, x1, y1, x2, y2):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = RGBColor(0x55, 0x5F, 0x6D); c.line.width = Pt(1.75)
    ln = c.line._get_or_add_ln()
    tail = etree.SubElement(ln, qn("a:tailEnd")); tail.set("type", "triangle"); tail.set("w", "med"); tail.set("len", "med")
    return c


def label(slide, x, y, w, h, text, size=11, bold=True, color=NAVY, align=PP_ALIGN.LEFT):
    t = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = t.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]; p.alignment = align
    r = p.add_run(); r.text = text; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color
    return t


s = imgs
# column headers
label(s, 0.5, 1.45, 2.6, 0.3, "THREATS")
label(s, 3.55, 1.45, 3.4, 0.3, "ONBOARD DETECTORS")
label(s, 7.35, 1.45, 2.3, 0.3, "FUSION")
label(s, 10.05, 1.45, 2.8, 0.3, "AUTOMATIC RESPONSE")

rows = [
    ("*GPS jamming", "fix lost or degraded", "*Fix-quality check", "degraded-fix rate vs. calibrated baseline", "*2 s inertial bridge, then hold", "inertial drift grows fast after 2 s"),
    ("*GPS spoofing", "fake, drifting position", "*GRU + CUSUM + route check", "motion model, GPS vs. IMU, mission path", "*Stop trusting GPS", "backup positioning + operator alert"),
    ("*C2 injection", "flooded MAVLink commands", "*Burst + direction gate", "message-repeat count, sender alternation", "*Quarantine + lock out", "injected type only; verified GCS only"),
]
ys = [1.9, 3.15, 4.4]
for (t1, t2, d1, d2, m1, m2), y in zip(rows, ys):
    box(s, 0.5, y, 2.6, 0.95, RED_D, [t1, t2], size=12)
    arrow(s, 3.1, y + 0.475, 3.55, y + 0.475)
    box(s, 3.55, y, 3.35, 0.95, TEAL, [d1, d2], size=12)
    arrow(s, 6.9, y + 0.475, 7.35, 3.62)
    box(s, 10.05, y, 2.8, 0.95, NAVY, [m1, m2], size=11)

fus = box(s, 7.35, 2.55, 2.3, 2.15, AMBER, ["*One operator verdict", "NORMAL", "SUSPECTED → reversible", "CONFIRMED → lockdown", "UNKNOWN → last safe"], size=12)
for y in ys:
    arrow(s, 9.65, 3.62, 10.05, y + 0.475)

# bottom evidence strip
band = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.5), Inches(5.65), Inches(12.35), Inches(1.05))
band.fill.solid(); band.fill.fore_color.rgb = TINT; band.line.fill.background(); band.shadow.inherit = False
stats = [("7 / 7", "jamming missions caught,\n0 false alarms"),
         ("4 → 0", "C2 false alarms after\nsender-direction gate"),
         ("< 0.1 ms", "compute per window;\n~200 KB models"),
         ("8 bytes", "federated update per client\n(signed, poisoning-resistant)")]
for i, (big, small) in enumerate(stats):
    x = 0.75 + i * 3.05
    label(s, x, 5.8, 2.8, 0.3, big, size=13, color=NAVY)
    t = label(s, x, 6.1, 2.8, 0.5, small.replace("\n", " "), size=11, bold=False, color=RGBColor(0x33, 0x33, 0x33))

prs.save("Company_xTech_Live_CES_Quad_Chart.pptx")
print("saved")
