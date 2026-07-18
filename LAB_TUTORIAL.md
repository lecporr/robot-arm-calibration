# Lab Worker Tutorial — Arm Residual Calibration

**Audience:** Lab techs and new hires  
**Time:** ~15–20 minutes (software demo) · longer if using the physical arm  
**Goal:** Run a calibration, read the results, and know when to escalate

Keep this page open while you work. You do not need to understand the math.

---

## 1. What this tool does (one paragraph)

The arm’s software has an *ideal* model of where the tip should go. Real arms are slightly off (manufacturing, gear play, flex). This tool:

1. Moves the arm through many poses  
2. Compares **where we told it to go** vs **where it actually went**  
3. Learns that error pattern  
4. Uses the pattern to correct future moves  

**Success = tip positioning error goes down after calibration.**

| Term | Plain meaning |
|------|----------------|
| Commanded pose | Where the software *thinks* the tip is |
| Actual pose | Where the tip *really* is (sim or camera/AprilTag) |
| Residual / error | Actual − commanded (how far off, in mm) |
| Calibration | Learning that error so we can correct for it |

---

## 2. Before you start

### Safety (physical arm only)

- [ ] Clear the workspace — nothing in the arm’s reach  
- [ ] E-stop is within arm’s reach of the operator  
- [ ] Camera / AprilTag is mounted, lit, and in focus  
- [ ] No one stands in the work envelope during motion  

### Computer

- [ ] You have the `robot-arm-calibration` folder  
- [ ] Terminal (macOS: Terminal or iTerm) open  
- [ ] First-time setup done (Section 3) — skip if already set up  

---

## 3. First-time setup (once per computer)

Copy and paste these commands one block at a time:

```bash
cd robot-arm-calibration
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

You should see the prompt start with `(.venv)`.  
If setup fails, stop and ask a senior tech — do not improvise package installs.

**Every later session**, activate the environment first:

```bash
cd robot-arm-calibration
source .venv/bin/activate
```

---

## 4. Standard run (simulation — day-to-day practice)

This is the usual path for training and smoke checks. No robot moves.

```bash
arm-calibrate --samples 500 --eval-targets 100 --outdir outputs
```

Wait for `[1/4]` … `[4/4]` to finish (~30 seconds).

### What “good” looks like in the terminal

```
End-effector positioning error
  Before calibration: mean=… mm
  After  calibration: mean=… mm
  Mean error reduction: …%
```

| Check | Pass | Fail → escalate |
|-------|------|-----------------|
| Command finished without red errors | Yes | Paste the full error to Slack/email |
| **After** mean error **&lt;** **Before** | Yes | Re-run once; if still worse, escalate |
| Mean error reduction | Usually **&gt; 30%** in sim | &lt; 15% → escalate |
| Files appear in `outputs/` | See list below | Escalate |

### Files you care about

Open the `outputs/` folder after a run:

| File | What to do with it |
|------|--------------------|
| `metrics.json` | Record the before/after numbers in the lab log |
| `error_comparison.png` | Glance: “After” bar should be shorter than “Before” |
| `residual_fit.png` | Points should roughly follow the diagonal line |
| `calibration_data.csv` | Keep with the run; needed if engineering reviews the job |
| `residual_model.joblib` | The correction model — do not rename casually |

**Lab log tip:** Write date, your initials, before mean (mm), after mean (mm), and % reduction.

---

## 5. How to read the numbers

Example:

```
Before calibration: mean=7.58 mm
After  calibration: mean=4.14 mm
Mean error reduction: 45.4%
```

- **Before** — how wrong the tip was using the stock model  
- **After** — how wrong it was after applying the learned correction  
- **Reduction %** — how much better we got (higher is better)

Also in `metrics.json`:

- `p95_mm` — 95% of trials were this bad or better (useful “worst typical” number)  
- `residual_test_rmse_mm` — how well the error model predicts error on held-out poses  

You are not expected to tune models. If numbers look wrong, escalate with the `outputs/` folder attached.

---

## 6. Physical arm + AprilTag (when hardware is available)

Use this when a lead tech asks for a **hardware calibration**, not for everyday practice.

### Checklist

1. [ ] Power on arm, camera, and lighting  
2. [ ] Home / known-safe start pose confirmed  
3. [ ] AprilTag on the end-effector is visible in the camera view  
4. [ ] Collect poses: for each sample, record joint angles and measured tip XYZ  
5. [ ] Build a CSV (or use the lab’s collection script) with these columns:

```text
q0,q1,q2,q3,q4,q5,cx,cy,cz,ax,ay,az,ex,ey,ez
```

| Columns | Meaning |
|---------|---------|
| `q0`…`q5` | Joint angles (radians) |
| `cx,cy,cz` | Commanded tip position (meters) |
| `ax,ay,az` | Actual tip from AprilTag (meters) |
| `ex,ey,ez` | `ax−cx`, `ay−cy`, `az−cz` |

6. [ ] Hand the CSV to engineering **or** place it where the training script expects it  
7. [ ] Run evaluation / corrected moves only under a lead tech’s OK  
8. [ ] Power down / return arm to safe pose when done  

> Units matter: joint angles in **radians**, positions in **meters**. Mixing mm into meter columns will silently wreck calibration.

If you only have millimeter measurements, convert before saving:  
`meters = millimeters / 1000`.

---

## 7. Common problems

| Symptom | Likely cause | What to try |
|---------|--------------|-------------|
| `command not found: arm-calibrate` | venv not active | `source .venv/bin/activate` then retry |
| `No module named arm_calibration` | Package not installed | Re-run Section 3 |
| After error **worse** than before | Bad data / bad run | Re-run once; if repeat, escalate with `outputs/` |
| Plot files missing | Run crashed mid-way | Scroll up for the first error line |
| Physical tip jumps / tag lost | Occlusion, glare, loose tag | Fix lighting/mount; do not keep collecting bad frames |
| Permission / matplotlib warnings | Normal on some lab Macs | Ignore if the run still finishes and writes plots |

---

## 8. When to stop and ask for help

Stop and ping a senior tech if:

- The arm moves unexpectedly or near a hard stop  
- AprilTag tracking fails for more than a few poses in a row  
- Mean error **increases** after calibration on a second run  
- You are asked to change model type, joint limits, or DH parameters  
- Anything in the procedure is unclear — guessing with a moving arm is not OK  

---

## 9. Quick reference card

```text
# Start of shift
cd robot-arm-calibration
source .venv/bin/activate

# Standard sim calibration
arm-calibrate --samples 500 --eval-targets 100 --outdir outputs

# Pass rule of thumb (sim)
#   After mean < Before mean
#   Reduction usually > 30%

# Log: date | initials | before_mm | after_mm | reduction_%
```

Optional flags (only if a lead asks):

| Flag | Default | Meaning |
|------|---------|---------|
| `--samples` | 500 | How many calibration poses |
| `--eval-targets` | 100 | How many test targets for scoring |
| `--outdir` | `outputs` | Where results are written |
| `--noise-mm` | 0.5 | Assumed camera noise (sim) |

---

## 10. New-hire sign-off

Have a lead initial when you can do each item without help:

| Skill | Date | Lead |
|-------|------|------|
| Activate venv and run `arm-calibrate` | | |
| Find and explain before/after in the terminal or `metrics.json` | | |
| Say whether a run passed or failed | | |
| Know the physical-arm safety checklist | | |
| Know when to escalate | | |

---

*For engineering detail (API, model types, IK strategies), see `README.md`. This tutorial is the operator reference — prefer it on the bench.*
