# Deployment Guide

Three deployment targets are supported. **Only GitHub Pages is verified by
CI in this repository**; the Streamlit Cloud steps require an account login
and must be performed by the repository owner.

## 1. Streamlit Community Cloud (web app)

1. Ensure the repository is pushed to GitHub **with the trained model**
   (`models/spam_classifier.joblib` is committed, so the app boots without
   a training step).
2. Open [share.streamlit.io](https://share.streamlit.io) → **Create app**.
3. Settings:
   * Repository: `aKmsdfhjb/Email-ham-spam-classifier`
   * Branch: `main`
   * File path: `app.py`
   * Python version: **3.10+**
4. Deploy. Streamlit installs `requirements.txt` automatically.
5. Your app appears at
   `https://<your-app-name>.streamlit.app/`.

> **Honest status:** this README/wiki does not publish a live Streamlit URL
> because deployment requires an authenticated account session that this
> project cannot perform on your behalf. Follow the steps above to create
> one, then add the link to the README and portfolio page.

## 2. GitHub Pages (portfolio site)

The static site lives in `docs/` and is published by
`.github/workflows/pages.yml`:

```mermaid
flowchart LR
    A[Push to main<br/>touching docs/] --> B[pages.yml]
    B --> C[upload-pages-artifact<br/>docs/]
    C --> D[deploy-pages action]
    D --> E[akmsdfhjb.github.io/<br/>Email-ham-spam-classifier]
```

One-time setup: **Settings → Pages → Source: GitHub Actions**.

> **Current status:** the workflow is committed and green-checked for
> everything except site creation — GitHub blocks workflow tokens from
> creating the *first* Pages site (`Resource not accessible by
> integration`, verified on run 46692137806). After the one-time setting
> above, re-run the *Deploy GitHub Pages* workflow; every later merge to
> `main` republishes automatically at the target URL:
> `https://akmsdfhjb.github.io/Email-ham-spam-classifier/`

Local preview:

```bash
python -m http.server 4173 --directory docs
```

## 3. Self-hosting the app behind a proxy

The app binds `0.0.0.0` by default when given
`--server.address 0.0.0.0`. For nginx/caddy, proxy WebSocket traffic —
Streamlit communicates over `ws://…/_st/stream`:

```nginx
location / {
    proxy_pass http://127.0.0.1:8501;
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";
    proxy_set_header Host $host;
}
```

## Deployment checklist

- [ ] `python train.py` runs clean on a fresh clone
- [ ] `pytest` green (39 tests)
- [ ] model file committed (or training step added to the deploy script)
- [ ] no secrets in the repo (`streamlit/secrets.toml` is git-ignored)
- [ ] README links updated with the real URLs **after** first successful deploy
