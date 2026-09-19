# Deploying the dashboard so it is reachable from anywhere

The repository is self-contained. The Zenodo dataset (CC-BY-4.0) and all 18 trained
checkpoints are committed, so a clone runs the real thing immediately — there is no
download step, no API key, and no demo mode. Total repo size is about 25 MB.

Nothing needs a GPU. Every entry point defaults to `device='cpu'`; CUDA appears only
in hardware telemetry that is guarded by `torch.cuda.is_available()`.

---

## Option A — Streamlit Community Cloud (free, always-on, no card)

Best fit: it is free, gives a permanent `*.streamlit.app` URL, redeploys on every
push, and needs no server of your own.

1. Go to <https://share.streamlit.io> and sign in with the GitHub account that owns
   the repo.
2. **New app** → pick `shaifaliverma99/ai-native-6g`, branch `main`.
3. Set **Main file path** to `dashboard/app.py`.
4. Deploy. The first build takes ~5 minutes (it installs the 200 MB CPU torch wheel).

Requirements are read from the root `requirements.txt` automatically.

**The repository must be visible to that account.** It is currently **private**;
Streamlit Community Cloud can deploy a private repo once you grant it private-repo
access during sign-in, or you can make the repo public.

## Option B — Hugging Face Spaces (free, always-on, no card)

1. Create a Space at <https://huggingface.co/new-space> → SDK **Docker**.
2. Push this repository to the Space's git remote.
3. Prepend the YAML block in `deploy/huggingface-space-README.md` to the Space's
   `README.md` (Spaces reads `app_port` from it — without it the Space serves nothing).

Spaces runs the `Dockerfile`, which already creates the uid-1000 user and writable
`HOME` that Spaces requires.

## Option C — Docker, on any host you control

```bash
docker build -t ai-native-6g .
docker run --rm -p 8501:8501 ai-native-6g
# or
docker compose up
```

Then open <http://localhost:8501>. The image honours `$PORT`, so the same image works
on Render, Railway and Fly.io unchanged. `render.yaml` is a ready Render blueprint —
connect the repo at <https://dashboard.render.com/blueprints>. Note the measured
655 MB working set below: pick an instance with at least 1 GB. Render's **free** tier
is 512 MB and will OOM once a page loads the dataset.

## Option D — run it locally and expose it temporarily

```bash
./run_dashboard.sh                  # http://localhost:8501
```

To share that from a machine without a public IP, a Cloudflare quick tunnel gives a
throwaway HTTPS URL:

```bash
cloudflared tunnel --url http://127.0.0.1:8501
```

**A quick tunnel is not durable.** The URL is randomly generated, it changes every
restart, and it dies with the process and the machine. Use it for a demo or a viva,
not as the address you put in a paper. For a stable address use Option A or B, or a
named Cloudflare tunnel bound to a domain you own.

---

## Verifying a deployment is the real thing, not a demo

Three checks that a placeholder build would fail:

```bash
python -m pytest tests/ -q                 # expect: 124 passed
python -c "import pandas as pd; d=pd.read_csv('results/table3_baselines.csv'); print(d)"
```

In the running dashboard, the **Provenance** panel labels every figure
`REAL PROJECT RESULT`, `SIMULATION RESULT` or `UNAVAILABLE`, and pages 9–12 say
"not executed yet" if the result tables are missing rather than inventing numbers.

## Resource footprint

Measured on this machine (4-core x86-64, CUDA build of torch; the CPU wheel is
lighter on disk but the RSS figures below are dominated by the dataset, not torch):

| | Measured |
|---|---|
| Cold start to `/_stcore/health` = ok | **32.5 s** |
| RSS, server up but no browser session | **67 MB** |
| RSS, after serving pages with the 15,760-row dataset loaded | **655 MB** |
| Repo size (clone, incl. data + models) | see `git count-objects -vH` |
| GPU | not required |

**This rules out Render's free instance**, which caps at 512 MB — it will boot and
then OOM as soon as a page loads the dataset. `render.yaml` is still provided because
the paid Starter instance (2 GB) is fine, but do not expect the free tier to hold.

Headroom on the free tiers that do work:

| Host | Free RAM | Verdict |
|---|---|---|
| Hugging Face Spaces | 16 GB | comfortable |
| Streamlit Community Cloud | ~2.7 GB | comfortable |
| Render free | 512 MB | **too small** |
