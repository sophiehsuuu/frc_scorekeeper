# Portfolio Documentation Guide

This directory contains all documentation for showcasing the FRC Scorekeeper project in your MIT maker portfolio.

---

## 📄 Documents Overview

### 1. **[PORTFOLIO.md](PORTFOLIO.md)** - Full Technical Documentation
   - **Use for:** Comprehensive portfolio page, detailed technical write-up
   - **Contents:**
     - Complete pipeline architecture
     - All 7 stages explained in detail
     - Key code snippets with explanations
     - Technical challenges & solutions
     - Results & outputs
     - Performance metrics

### 2. **[PORTFOLIO_SUMMARY.md](PORTFOLIO_SUMMARY.md)** - Quick Reference
   - **Use for:** Quick reference, elevator pitch, code snippet selection
   - **Contents:**
     - Key code snippets (6 most important)
     - One-liner description
     - Quick demo commands
     - What makes this impressive
     - Portfolio presentation tips

### 3. **[PIPELINE_DIAGRAM.txt](PIPELINE_DIAGRAM.txt)** - ASCII Pipeline Diagram
   - **Use for:** Visual pipeline representation
   - **Contents:**
     - ASCII art diagram of 7-stage pipeline
     - Key technical innovations
     - Performance metrics summary

### 4. **[PORTFOLIO_VISUALS.md](PORTFOLIO_VISUALS.md)** - Screenshots Checklist
   - **Use for:** What visuals to capture for portfolio
   - **Contents:**
     - 12 types of screenshots to take
     - Code snippets to generate visuals
     - Portfolio page layout suggestion
     - Tips for consistency

---

## 🚀 Quick Start: Creating Your Portfolio Page

### Step 1: Read the Documentation
1. Start with **[PORTFOLIO_SUMMARY.md](PORTFOLIO_SUMMARY.md)** for overview
2. Deep dive into **[PORTFOLIO.md](PORTFOLIO.md)** for full details
3. Reference **[PIPELINE_DIAGRAM.txt](PIPELINE_DIAGRAM.txt)** for visual diagram

### Step 2: Capture Visuals
Follow **[PORTFOLIO_VISUALS.md](PORTFOLIO_VISUALS.md)** checklist:
- Detection output screenshot
- Tracking output screenshot
- Team binding UI
- Homography verification
- Overlay video frame
- Team summary CSV
- Events CSV sample
- Code snippets (3-4 key files)

### Step 3: Select Code Snippets
From **[PORTFOLIO_SUMMARY.md](PORTFOLIO_SUMMARY.md)**, highlight:
1. **YOLO Detection Wrapper** - Shows clean API design
2. **Multi-Object Tracking** - Shows occlusion handling innovation
3. **Homography Projection** - Shows geometric transformation
4. **Piece-in-ROI Event Generation** - Shows core scoring logic
5. **Event Deduplication** - Shows robust event handling
6. **Team Identity Upkeep** - Shows identity propagation

### Step 4: Write Your Portfolio Page
Structure (suggested):
1. **Hero:** One-liner + pipeline diagram
2. **Problem:** Why automate FRC scoring?
3. **Pipeline:** 7 stages overview
4. **Technical Components:** 4-6 key innovations with code
5. **Challenges & Solutions:** 4 main challenges
6. **Results:** Screenshots + metrics
7. **Future Work:** Enhancements planned

---

## 🎯 Key Points to Emphasize

### Technical Depth
- **Custom tracking algorithm** with occlusion handling
- **Geometric reasoning** via homography transforms
- **Temporal reasoning** in event generation
- **Robust identity management** through ID changes

### Real-World Application
- Solves actual FRC scoring problem
- Handles real-world challenges (occlusions, multi-camera)
- Production-ready (error handling, config-driven)

### Innovation
- Piece-in-ROI logic (not robot-in-ROI)
- Lost track reattachment (240-frame persistence)
- Event cooldown + per-frame deduplication
- Identity upkeep via IOU matching

---

## 📊 Metrics to Highlight

- **Detection:** YOLOv8s22 custom-trained on FRC 2025
- **Tracking:** Stable IDs through 240-frame occlusions
- **Accuracy:** ±2 events per match vs manual
- **Performance:** 15-20 FPS on GPU, 5-10 min end-to-end
- **Robustness:** Handles multi-camera, occlusions, ID churn

---

## 🔗 Links to Include

- **GitHub Repository:** [sophiehsuuu/frc_scorekeeper](https://github.com/sophiehsuuu/frc_scorekeeper)
- **Key Files:**
  - `src/tracking/bytetrack.py` - Tracking algorithm
  - `scripts/events_from_jsonl.py` - Event generation
  - `scripts/tracks_to_field.py` - Homography projection
  - `src/detection/yolo_infer.py` - Detection wrapper

---

## 📝 Code Snippets Priority

**Must Include:**
1. Tracking reattachment logic (occlusion handling)
2. Piece-in-ROI event generation (core innovation)

**Should Include:**
3. Homography projection (geometric reasoning)
4. Event deduplication (robustness)

**Nice to Have:**
5. YOLO wrapper (clean API design)
6. Identity upkeep (identity propagation)

---

## 🎨 Visual Priority

**Must Have:**
1. Pipeline diagram (visual or ASCII)
2. Detection output screenshot
3. Overlay video screenshot
4. Team summary CSV

**Should Have:**
5. Tracking output screenshot
6. Homography verification
7. Events CSV sample

**Nice to Have:**
8. Team binding UI
9. Terminal output
10. Repository structure

---

## 💡 Portfolio Writing Tips

1. **Lead with the problem:** "FRC matches are scored manually. Can we automate it?"

2. **Show, don't tell:** Use screenshots and code snippets liberally

3. **Explain innovations:** Don't just show code—explain WHY it's innovative

4. **Quantify results:** "Matches manual scoring within ±2 events" is better than "accurate"

5. **Highlight challenges:** Show you solved hard problems (occlusions, double-counting)

6. **Code quality:** Mention type hints, modular design, error handling

7. **Real-world impact:** This solves an actual problem teams face

---

## 📚 Additional Resources

- **Main README:** [../README.md](../README.md)
- **Labeling Guidelines:** [labeling_guidelines.md](labeling_guidelines.md)
- **Dataset Schema:** [dataset_schema.md](dataset_schema.md)

---

## ✅ Checklist Before Submitting

- [ ] Read PORTFOLIO.md and PORTFOLIO_SUMMARY.md
- [ ] Captured all visuals from PORTFOLIO_VISUALS.md
- [ ] Selected 4-6 key code snippets
- [ ] Written portfolio page with:
  - [ ] Problem statement
  - [ ] Pipeline overview
  - [ ] Technical components (with code)
  - [ ] Challenges & solutions
  - [ ] Results (screenshots + metrics)
- [ ] Included pipeline diagram
- [ ] Added GitHub link
- [ ] Proofread for clarity and technical accuracy

---

## 🎓 For MIT Maker Portfolio Specifically

**Emphasize:**
- **Computer Vision:** YOLO detection, multi-object tracking
- **Geometric Reasoning:** Homography transforms, point-in-polygon
- **Temporal Reasoning:** Event generation with temporal tolerance
- **Robustness:** Error handling, identity upkeep, deduplication
- **Real-World Application:** Solves actual FRC problem

**Show:**
- Technical depth (not just using libraries, but implementing algorithms)
- Problem-solving (challenges faced and how you solved them)
- Code quality (type hints, modular design, clean APIs)
- Results (quantified metrics, visual outputs)

---

Good luck with your portfolio! 🚀

