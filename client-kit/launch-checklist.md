# Public launch checklist

## Repository access
- [ ] Review the complete repository for secrets, personal data and licensing issues.
- [ ] Decide explicitly whether the repository should be public. It is currently private.
- [ ] If approved, change visibility in GitHub Settings → General → Danger Zone → Change repository visibility.
- [ ] Confirm the public repository can be opened in a logged-out browser.

## CI and code
- [x] Latest GitHub Actions Tests workflow passed on 2026-12-04.
- [x] Training pipeline and test suite execute in CI.
- [ ] Rerun CI after any subsequent changes.
- [ ] Verify model and dataset licensing/provenance before commercial reuse.

## GitHub Pages
- [ ] Enable Pages in Settings → Pages and select GitHub Actions as the source.
- [ ] Rerun the Deploy GitHub Pages workflow.
- [ ] Confirm the site loads at https://akmsdfhjb.github.io/Email-ham-spam-classifier/ in a logged-out browser.
- [ ] Check all screenshot paths, anchors and mobile layout.

## Streamlit app
- [ ] Deploy the repository's app.py through Streamlit Community Cloud.
- [ ] Verify model loading, HAM example, SPAM example and error handling.
- [ ] Add the actual deployment URL to README and the portfolio page only after testing.

## Marketplace assets
- [ ] Add real screenshots from the current app and portfolio site.
- [ ] Record the 40–45 second demo using demo-script.md.
- [ ] Add the verified GitHub, Pages and Streamlit URLs to Fiverr, Upwork and Contra.
- [ ] Use the platform copy in this folder; do not claim paid client work or guaranteed model performance.

## Final status
The source code and CI are in good shape. The repository is **not yet ready for public sharing** until its private visibility, Pages setup and live Streamlit deployment are resolved.
