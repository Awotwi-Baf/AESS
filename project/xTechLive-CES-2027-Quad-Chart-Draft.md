# xTech|Live at CES 2027: Quad Chart Draft (AESS / drift-fairroad)

**Due:** Nov 24, 2026, 5:00 PM ET, through Valid Eval. Paste this into `Template_xTech_Live_CES_Quad_Chart.pptx`; other formats aren't reviewed.
**Sources:** the `drift-fairroad-2` repo (`challenge1_solution/`, `challenge2_solution/`, `defender_dashboard/`, `live_defense_dashboard/`, `secondary_attacker/`, `tello_demo/`), plus the AESS progress summaries from Sep 11 to Nov 6.
**Topic:** Topic 1, Scaling Assured Autonomy for Operational Use (assured C2 and secure, resilient networks for autonomy).

Each section below is labeled with its scoring criterion. Items in [brackets] need your team's input.

---

## Title bar

**[Company name]: Layered Cyber-EM Defense for Small UAS**
*Real-time detection and mitigation of GPS spoofing, GPS jamming and MAVLink command injection, built on the open MAVLink standard*
POC: [name, email] · [CAGE code, if you have one]

---

## Quadrant 1: Technology / Problem (supports CONOPS 25%)

**Problem:** Most small UAS run MAVLink, which has **no authentication by default**. In our own red-team tests, an attacker on the same network disabled GPS, injected fake GPS fixes and flooded mission commands. GPS jamming and spoofing are cheap and widespread on today's battlefields.

**Our solution:** A detect → fuse → mitigate stack beside the autopilot:
- **Detect:**
  - GPS spoofing: a 166 KB GRU motion predictor, a GPS-vs-IMU CUSUM check and a mission-route deviation check.
  - Jamming: a fix-quality degradation check.
  - Command injection: a MAVLink burst detector plus a sender-direction gate.
- **Fuse:** A single operator verdict: NORMAL / SUSPECTED / CONFIRMED / UNKNOWN. If one data stream is lost, the engine keeps working on the others.
- **Mitigate:** A NORMAL → MITIGATING → RECOVERING state machine with hysteresis:
  - a 2-second IMU dead-reckoning bridge during jamming, then hold
  - quarantine of only the specific message ID being injected
  - lockdown only when independent layers agree.
- **Fleet learning:** Federated training with HMAC-signed, compressed updates and poisoning-resistant aggregation (Krum and trusted screening).

**TRL [4]:** Live closed-loop demo in ArduPilot software-in-the-loop. An attacker on a *separate machine* launches unscripted jamming, spoofing and injection attacks over the network, and the defender detects them live. *(Graphic: the attacker/defender setup or the Tier 1 → 3 fusion diagram.)*

---

## Quadrant 2: Concept of Operations (25%)

**Scenario:** *[Name the "How the Army Fights" Annex Echo vignette, p. 32+, that it supports.]* A platoon-level sUAS team flies ISR ahead of a maneuver element. The adversary jams GPS, spoofs a drifting position, and injects mission commands over the unauthenticated C2 link.

1. **Detect:** The jamming check flags degraded GPS fixes. The route-deviation and CUSUM checks flag the drift. The burst detector flags the one-sided command flood.
2. **Decide:** Two independent layers agree, so the verdict is CONFIRMED. The operator sees one alert, not raw telemetry.
3. **Respond:**
   - The aircraft bridges on dead reckoning for 2 seconds, then holds.
   - It quarantines the injected message type while legitimate traffic keeps flowing.
   - It blocks every command source except the verified ground station.
4. **Recover and learn:** Hysteresis prevents flapping. After the mission, logs improve the shared model through signed federated updates, with no raw flight data leaving the unit.

When only one layer alarms (SUSPECTED), the response stays reversible. A single false alarm never forces a landing.

---

## Quadrant 3: Interoperability / Modular Open Systems Approach (MOSA) (20%)

- **Open standards:** It reads standard MAVLink v2 telemetry and three packet-header fields. It works with stock ArduPilot and PX4 (tested with QGroundControl and MAVProxy), with no payload decoding, no vendor SDK and no autopilot firmware changes.
- **Modular:** Every detector shares one `calibrate() → score()` interface. Detectors plug into the fusion engine independently and can be added, swapped or removed without touching the others. The framework has already been ported to a second, non-MAVLink platform (DJI Tello) with the same architecture.
- **Integration without our engineers:** Detectors calibrate from a few *normal* flights (median + 3×MAD). No attack data or retraining is needed. Each threshold is one documented number a third party can re-baseline. Python 3.10, Docker images included.
- **Output:** The verdict is published as [a MAVLink STATUSTEXT / named-value message, a ROS 2 topic, or JSON over UDP]. Pick one.
- **Data rights:** [Team decision: open-source release with government purpose rights to source, models and interface docs. The government can modify thresholds and add detectors with no vendor involvement.]

---

## Quadrant 4: Army Benefits (25%)

**Measured results (software-in-the-loop and recorded flight data, held-out missions):**
- **Jamming:** detected **7 of 7** jamming missions (10–60 s) with **0 false alarms**.
- **Slow GPS spoofing:** caught **65 m drift** with **0 false flags** on a held-out clean flight.
- **Command injection:** precision **0.88–1.00** on held-out missions. The sender-direction gate cut false alarms **4 → 0** with no lost detections. Message quarantine left **51,778 of 51,778** legitimate packets untouched.
- **Edge-ready:** **0.004–0.09 ms** per scoring window (over 13,000× real-time headroom). Models are 166–217 KB. Signed updates add 0.014% overhead, and the network detector's federated update is **8 bytes**.

**Why it matters:**
- **Explainable:** Each alarm traces to a statistic an operator or auditor can check.
- **Fast to field:** No labeled attack data is needed, so it re-baselines in a few flights for new airframes and new threats.
- **Affordable:** Software on a ~$[X] companion computer that retrofits existing MAVLink fleets, compared with $[Y]+ for anti-jam GNSS hardware.

---

## Fill in before submitting

1. **Eligibility:** The RFI requires a *business attending CES 2027*. AESS is a Morgan State/CEAMLS research project. You need a company entity and a CES badge in Eureka Park. Confirm with Dr. Nyarko that the team agrees to enter and to present publicly.
2. **Annex Echo vignette:** Download *How the Army Fights* from Valid Eval and name a vignette in Quadrant 2.
3. **Output interface** (Quadrant 3) and **data rights:** These need team decisions. Partial openness ("integration theater") is penalized.
4. **Cost figures:** Fill in $[X] and $[Y], or remove that line.
5. **Graphic:** Add one visual. Submission quality is 10% of the score.

## Claims to keep accurate

- **TRL 4, not higher:** All results so far are from software-in-the-loop and recorded flight logs.
- **Live dashboard detectors:** The live spoofing and network detectors in `defender_dashboard` are lighter *live proxies*. The full offline models score finished log exports. Don't call the live demo "the ML models."
- **Tello:** The `--real` mode has **not been flown**. Only mock runs are verified. Don't claim hardware flight.
- **Network recall:** It's moderate (0.55–0.86 by mission). Lead with precision and false-alarm results, and be ready to answer questions on recall.
- **Jamming:** The live "jamming" attack works by disabling GPS in the simulator (`SIM_GPS1_ENABLE`), not by RF jamming. The 7/7 result comes from the project dataset's jamming missions.

## Live-pitch prep (if selected)

The trade-study question (part of the 25% Army value criterion) fits your dead-reckoning result:
- Dead reckoning beat freezing position only for about **2 seconds** (6.2 m vs 10.5 m error). At 22 seconds it was far worse (511 m vs 74 m).
- So you limited the dead-reckoning bridge to 2 seconds, then hold. That's a clear, evidence-based trade-off.

A second trade-off you can cite:
- You dropped the federated LSTM classifier (F1 0.0, roughly chance ROC) for a calibrated statistic (F1 0.66 zero-shot).
- You chose it because it's explainable and needs no attack labels.

TRL is 20% of the pitch score, and the RFI expects about TRL 6. Flying the QAV250 + Pixhawk 6C with the live detector before Jan 6, even tethered or in a netted cage, is the biggest upgrade available. The rules allow hardware and printed materials but no "presentation software." Ask usarmy.xtech@army.mil whether a laptop running the live attacker/defender demo is allowed at the booth.
