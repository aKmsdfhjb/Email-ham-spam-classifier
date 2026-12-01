# Demonstration video — script & storyboard

A complete, recordable script for a **60–75 second** project demo. Record
with any screen recorder (OBS, QuickTime, `peek`, or Streamlit's own
share button) while following the shots below.

## Pre-flight checklist

```bash
git clone https://github.com/aKmsdfhjb/Email-ham-spam-classifier.git
cd Email-ham-spam-classifier
pip install -r requirements.txt
python train.py                 # terminal output is Shot 2
streamlit run app.py            # browser is Shot 4–6
```

* Browser window at 1440 × 900, bookmarks bar hidden
* Terminal font size ≥ 14 pt
* Close notifications / other tabs

---

## Shot list

### 0:00–0:08 — Title card
**Visual:** black frame, ivory serif type:
“Email HAM / SPAM Classifier — full ML pipeline demo”.
Small red mono line beneath: `PYTHON · SCIKIT-LEARN · STREAMLIT`.
**Narration:**
> “A complete machine-learning project: from a raw CSV of five and a half
> thousand messages to a deployed spam classifier — in sixty seconds.”

### 0:08–0:20 — Shot 2 · Training
**Visual:** terminal, type and run `python train.py`. Let the audit output
scroll: the label investigation line showing the malformed JSON row being
dropped, then the four model blocks, then “Model saved”.
**Narration:**
> “One command audits the data — dropping a corrupted row and 415
> duplicates — then trains four algorithms inside leak-free pipelines and
> selects the best by spam F1.”

### 0:20–0:30 — Shot 3 · Results on screen
**Visual:** highlight the printed metrics; optionally open
`models/metrics.json` for one second.
**Narration:**
> “Multinomial Naive Bayes wins: 98.16 % accuracy and a 92.12 % spam
> F1-score on a held-out test set of 1,032 messages. Every number is
> computed, saved and covered by tests.”

### 0:30–0:42 — Shot 4 · The app, empty state
**Visual:** `streamlit run app.py`, browser opens. Mouse sweeps over the
headline, input box, example buttons.
**Narration:**
> “The Streamlit app puts the model behind a simple interface: paste a
> message, or start from one of the built-in examples.”

### 0:42–0:52 — Shot 5 · Classify SPAM
**Visual:** click “SPAM · example 2”, then **Classify message**. The verdict
card flips in: *Spam*, confidence bar, probabilities, explanation.
**Narration:**
> “The verdict card shows the predicted class, the model's confidence and
> the full probability split — plus a plain-language explanation.”

### 0:52–1:00 — Shot 6 · Classify HAM + history
**Visual:** click “HAM · example 1”, classify; scroll to Session history
showing both entries; hover the Clear button.
**Narration:**
> “History tracks every classification for the session — and clear wipes
> it. Nothing is stored server-side.”

### 1:00–1:10 — Shot 7 · CLI + tests
**Visual:** quick cuts —
`python predict.py "FREE entry! You have won…"` printing a SPAM verdict,
then `python -m pytest tests/ -q` ending in “39 passed”.
**Narration:**
> “The same model serves a command-line tool, and thirty-nine automated
> tests — including a live app boot — run in GitHub Actions on every push.”

### 1:10–1:18 — Shot 8 · Portfolio + outro
**Visual:** the GitHub Pages site scrolling once (hero → model table →
screenshots). End card: repository URL in mono, MIT license line.
**Narration:**
> “Documentation, a Swiss-style portfolio site and full deployment guides
> are linked in the repository. Thanks for watching.”

---

## Recording tips

* Keep each shot to one continuous take; cut dead air in post.
* Zoom (110–130 %) on terminal output so metrics stay readable.
* Use a plain ivory `#F6F3EE` desktop wallpaper to match the theme.
* Export at 1080p / 30 fps; total length target ≤ 80 s.
* Upload as `docs/demo/demo.mp4` and link it from the README (commit the
  file only if ≤ 25 MB — otherwise host it and link out).

## One-page narration (voice-over script, ~165 words)

> A complete machine-learning project, from raw CSV to deployed classifier.
> One command audits the data — dropping a corrupted row and four hundred
> fifteen duplicates — then trains four algorithms inside leak-free
> pipelines and selects the best by spam F1. Multinomial Naive Bayes wins
> with ninety-eight point one six percent accuracy and a ninety-two point
> one two percent spam F1 on a held-out test set. The Streamlit app puts
> that model behind a simple interface: paste a message, get a verdict with
> confidence and a plain-language explanation, and keep a per-session
> history that is never stored server-side. The same model powers a
> command-line tool, and thirty-nine automated tests run in GitHub Actions
> on every push. Full documentation and a portfolio site are linked in the
> repository.
