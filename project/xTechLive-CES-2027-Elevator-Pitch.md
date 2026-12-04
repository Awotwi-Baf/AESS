# xTech|Live at CES 2027: 60-Second Elevator Pitch

**When it's used:** On-site registration, Jan 6, 11:00 AM–3:00 PM PT, at Booth #60508 in Eureka Park. You get a strict 60 seconds, then the panel may ask follow-up questions that need about 30-second answers.
**How it's scored:** Concept of operations, topic alignment and Army value. These count *only* if you skip quad-chart pre-registration; the RFI allows one pathway per entity. If your quad chart gets you a slot, reuse this script as the first minute of your 5-minute pitch.

---

## The pitch (~145 words, about 55 seconds at a calm pace)

> **[Hook: problem]**
> Most small drones the Army flies talk MAVLink, and MAVLink has no authentication by default. In our lab, an attacker on a second laptop jammed GPS, spoofed the drone's position and injected fake mission commands. The autopilot never noticed.
>
> **[Concept of operations]**
> We built a lightweight defense layer that runs beside the autopilot. Picture a platoon's ISR drone ahead of a maneuver element. When GPS degrades, drifts or someone floods the command link, our detectors catch it, fuse the evidence into one verdict for the operator, and act. The drone bridges briefly on inertial navigation, quarantines only the injected messages and locks out everyone but the verified ground station.
>
> **[Topic alignment]**
> This is Topic 1, assured command and control for autonomy.
>
> **[Army value]**
> In simulation it caught 7 of 7 jamming missions with zero false alarms. It needs no attack data to calibrate, and it plugs into any ArduPilot or PX4 drone through open MAVLink, so the Army can protect the fleets it already owns.

**Delivery notes**
- Rehearse with a timer until you land at 50–55 seconds. Going over 60 seconds costs you.
- Bring one printed handout, such as the fusion diagram or the attacker/defender photo. Printed materials are allowed, but slides aren't.
- Say the team or company name once, at the start, before the hook.

---

## 30-second answers to likely follow-up questions

**"What's your TRL?"**
> TRL 4. We run it closed-loop in ArduPilot simulation against a live attacker on a separate machine, plus recorded flight logs. Next we fly it on a Holybro QAV250 with a Pixhawk 6C and an onboard Raspberry Pi. The detectors already speak that drone's protocol, so the work is integration, not redesign. [Update this if hardware flies before CES.]

**"MAVLink 2 has message signing. Why not just turn that on?"**
> You should. Signing stops forged commands when keys are managed well, but it's rarely enabled in the field, and it does nothing against GPS jamming or spoofing, which never touch the command link. We cover all three, and our fusion uses agreement between layers to decide how hard to respond.

**"What about false alarms? Could this crash the drone?"**
> That's the core of the design. A single detector alarming only triggers reversible actions: stop trusting GPS, or quarantine one message type. Lockdown needs two independent layers to agree. On held-out missions, the command-link gate cut false alarms from four to zero without losing a detection.

**"How well does it actually catch attacks?"**
> Jamming: 7 of 7 missions, zero false alarms. Slow GPS drift: caught 65 meters of drift with no false flags on clean flights. Command injection: precision is high, 0.88 to 1.0. Recall varies by mission, and quiet, low-volume injections are our known gap. Combining more signal types is how we're closing it.

**"Was that real RF jamming?"**
> No. All testing so far is in simulation, where jamming is modeled as GPS loss, which is how a receiver experiences it. Our detector watches the fix quality the receiver reports, so it doesn't care what caused the loss. Validating against real RF in a shielded enclosure or at an authorized range is on our roadmap.

**"How would a third party integrate this without you?"**
> It reads standard MAVLink, with no firmware changes. Each detector calibrates from a few normal flights and comes out as one documented threshold. Every detector uses the same calibrate-then-score interface, so you can add or swap one without touching the rest. [State the data-rights position your team agrees on.]

**"What does it cost, and what's the hardware?"**
> It's software on a companion computer around the class of a Raspberry Pi. Scoring takes under a tenth of a millisecond per window, and the models are about 200 KB. That's a retrofit for drones the Army already owns, not new airframes. [Insert the $ figure.]

**"Why federated learning?"**
> Units can improve a shared model from their own flights without shipping raw flight data anywhere. Updates are cryptographically signed, and we tested aggregation that resists poisoned updates from compromised clients.
