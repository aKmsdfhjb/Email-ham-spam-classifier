# Application Guide

## Start it

```bash
streamlit run app.py
# Local URL: http://localhost:8501
```

The app must be started **after** `python train.py` (a trained
`models/spam_classifier.joblib` must exist).

## Interface tour

```text
01 / TEXT CLASSIFICATION   headline
02 / MESSAGE INPUT         large text area + CLASSIFY / CLEAR buttons
03 / TRY EXAMPLE           four one-click example messages
04 / RESULT                verdict card (or setup instructions)
05 / SESSION HISTORY       every classification this session
footer                     disclaimer + repository link
```

### The verdict card

| Element | Meaning |
|---|---|
| **Ham / Spam** | the predicted class (largest text) |
| **Confidence xx.xx %** | the model probability of the *predicted* class |
| **P(HAM) / P(SPAM)** | full probability distribution, sums to 100 % |
| **Message** | truncated echo of what was classified |
| **Explanation** | plain-language reasoning + caveats |

### Example buttons

Four canned messages (2 ham, 2 spam) that fill the input box; press
**Classify message** to run them.

### History

Kept in `st.session_state` only — it disappears when the browser tab
reloads. **Clear** wipes input, result and history together.

## Error handling (what you'll see)

| Situation | Behaviour |
|---|---|
| Empty input + Classify | warning: *please enter a message* |
| Message > 10,000 chars | validation error (rejected before the model) |
| Model file missing | error panel with the exact two commands to fix it |
| Unexpected failure | generic apology — **never** a made-up result |

## Keyboard / accessibility notes

* Tab order follows the visual order (input → classify → clear → examples).
* Buttons carry visible text labels; colour is never the only signal
  (HAM/SPAM are spelled out).
* Layout reflows to a single column below 640 px.

## Customising

Theme colours live in two places:

1. `.streamlit/config.toml` — Streamlit chrome (background/text).
2. The `<style>` block at the top of `app.py` — editorial typography,
   result card, history rows.

Keep both in sync if you change the palette.
