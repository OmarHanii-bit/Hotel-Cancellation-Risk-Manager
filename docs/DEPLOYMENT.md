# Deployment Guide

The dashboard needs only the repository's application code, `src/`, `models/`,
`reports/`, `assets/`, and `.streamlit/`. It does **not** need the Kaggle CSV at
runtime.

Two deployment options are supported.

---

## Option A - Streamlit Community Cloud (permanent)

Best for a stable public link that anyone can open.

**Verified live app:**
<https://hotel-cancellation-risk-manager-m7zhrkvpsgx9hsvdevkoes.streamlit.app/>

1. Push the repository to GitHub.
2. Sign in to <https://share.streamlit.io> with the GitHub account that owns the
   repository.
3. Choose **New app**, select the repository, branch `main`, and entry point
   `app.py`.
4. Deploy. `requirements.txt` pins `scikit-learn==1.9.1` to match the committed
   `models/hotel_cancellation_pipeline.joblib`; the model, metadata, and
   generated monitoring/experiment reports are enough. No dataset upload or
   secrets are required. Community Cloud runs Python 3.14; the pipeline is
   pickled under scikit-learn 1.9.1 and verified to load there with zero
   warnings.
5. Open the app in an incognito window to verify anonymous access.

The free tier may sleep after inactivity. The first request after sleep can take
a minute while the app restarts.

### Notes

- Do not add the Kaggle CSV to the repository. It is 17.3 MB and unnecessary for
  inference.
- Do not add Streamlit secrets unless a future feature needs them.
- If you upgrade scikit-learn, reload and re-save the pipeline under the pinned
  version and re-run `scripts/run_monitoring.py` and `scripts/run_experiment.py`
  so reports stay consistent with the artifact.
- The tracked files total about 20 MB, below the 50 MB constraint.

---

## Option B - Temporary public tunnel (live demo)

Useful when a permanent host account is not available. The link works only while
the local Streamlit server and tunnel process are running.

### Start the dashboard

```powershell
streamlit run app.py --server.headless=true --server.port=8501
```

Confirm the local health endpoint:

```powershell
Invoke-WebRequest -UseBasicParsing http://localhost:8501/_stcore/health
```

Expected response: `ok`.

### Start a Cloudflare quick tunnel

If `cloudflared` is installed:

```powershell
cloudflared tunnel --url http://localhost:8501 --no-autoupdate
```

The process prints a public URL such as:

```text
https://example-words.trycloudflare.com
```

Open that URL in a private browsing window to confirm anonymous access. Streamlit
uses WebSockets; Cloudflare quick tunnels support them.

### Stop the tunnel

Close the `cloudflared` process or press `Ctrl+C` in its terminal. The public URL
stops working immediately.

### Limitations

- The URL is temporary and changes if the tunnel restarts.
- Uptime depends on the local machine staying awake and online.
- A quick tunnel is not a production hosting service. Use Option A for a stable
  deployment.

---

## Verification checklist

- [ ] `http://localhost:8501/_stcore/health` returns `ok`.
- [ ] The Overview page renders charts and KPI cards.
- [ ] Risk Prediction accepts a booking and returns a score and SHAP drivers.
- [ ] Model Insights shows targeting value, threshold policy, segment matrix,
      bootstrap intervals, and calibration notes.
- [ ] Production shows monitoring status, calibration, drift, randomized replay,
      power analysis, and live-pilot protocol.
- [ ] User Guide renders all role sections.
- [ ] About shows the change log, benefits, and limitations.
- [ ] The public URL opens in an incognito window without a login.
- [ ] No dataset, secrets, or virtual environment are committed.

---

## Troubleshooting

| Symptom | Check |
|---|---|
| App shows "setup required" | `models/hotel_cancellation_pipeline.joblib` and `models/model_metadata.json` must exist |
| `streamlit` not found | Activate the virtual environment or use `python -m streamlit run app.py` |
| Model load error / unpickle traceback on Cloud | Confirm `requirements.txt` pins the scikit-learn version used to pickle the model (`scikit-learn==1.9.1`); repickle and commit if the runtime version changed |
| Production report missing | Run `scripts/run_monitoring.py --fail-on-alert` and `scripts/run_experiment.py` with `data/hotel_bookings.csv`, then restart the app |
| Tunnel returns 502 | The Streamlit server is not running or is on a different port |
| Page loads but charts do not | Check the browser console and the Streamlit server log |
| App sleeps on Community Cloud | Open the URL again and wait for the restart |
