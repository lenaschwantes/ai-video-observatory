# AI Video Observatory

**Paste a video link and see whether it looks AI-generated, with the evidence. Built to say "can't tell" rather than accuse a real video.**

**[Try the live demo](https://ai-video-observatory-140239038096.us-central1.run.app)** · [Project site](https://lenaschwantes.github.io/ai-video-observatory/) · Portuguese by default, English with `?lang=en`

![A report: 84% likely AI, with the frames that led to it](src/observatory/detect/static/og-en.jpg)

## Why it exists

AI-video detectors advertise 98%+ accuracy, but the numbers come from the vendors, and independent tests have caught them flagging real footage as fake. A wrong "this is AI" harms a real person. This project does two things about it:

1. **An analyzer anyone can use.** Paste a YouTube, TikTok, Instagram or X link and get a probability, a verdict in plain language and the moments of the video behind it.
2. **An open benchmark.** Commercial detectors and general vision models scored on the same labelled videos, Brazilian content included, with *real videos wrongly called AI* as the headline number. See [Benchmarks](#benchmarks).

> Status: working and deployed. First benchmark done: on 63 labelled videos, the vision signal flagged 9% of real videos as AI and caught 40% of AI ones ([results](#benchmarks)). The set is small and the signal weights are not yet fitted to it. Treat results as a triage aid, never as proof.

## What I built, and the decisions behind it

| Decision | Why |
|---|---|
| **Seven weak signals instead of one model** | Each fails differently. Combining them as log-likelihood ratios, and showing each one, beats a single black-box score. |
| **"Can't tell" is a first-class answer** | Between 25% and 75% the verdict is *inconclusive*. The tool stays quiet when the evidence is thin. |
| **Signals are kept only if they separate real from AI** | On labelled clips, "crisp text means a real camera" and "unreadable text means AI" both failed, so they were dropped or left unscored. The motion signal is capped until the benchmark calibrates it. |
| **Every claim points at a frame** | Findings carry a timestamp, and the cited frames are kept in the report. |
| **A public tool is an attack surface** | Downloads restricted to four platforms' extractors, a 10-minute cap, per-visitor and global daily limits, only curated examples on the home page, visitor reports not indexed, a content security policy, keys never stored. |
| **Free to run** | Cloud Run scales to zero, the vision model runs on a free tier, OCR and optical flow run on CPU. |

Stack: Python, FastAPI, Pydantic, yt-dlp, OpenCV, PySceneDetect, RapidOCR (ONNX), C2PA, d3, htmx, Docker, Google Cloud Run, GitHub Actions and Pages. Over 130 tests, none of which touch the network.

## What it checks

| Signal | How | Strength |
|---|---|---|
| **Platform AI label** | YouTube's `containsSyntheticMedia` declaration via the Data API | Strong when present, rarely exposed |
| **Content credentials** | C2PA manifest in the file (`c2pa-python`): AI vs camera digital source type | Very strong, usually stripped on re-encode |
| **Caption and tags** | Explicit statements ("made with AI", `#aigenerated`) and generator names | Weak to medium, cheap |
| **File fingerprint** | Generator and camera tags in the container; standard generator clip lengths (5, 6, 8, 10 s) | Strong for original files, weak after a platform re-encode |
| **Watermarks in the frames** | A generator's name in a corner of the picture, read by local OCR (RapidOCR) | Strong when present |
| **Motion consistency** | Optical flow between frames 0.1 s apart: how much of the change motion does not explain | Experimental, capped at ±0.6 |
| **Visual analysis** | Keyframes (one per scene) inspected by a multimodal model that must cite frame-level evidence, in the reader's language. Runs on Groq (open weights, free tier), Claude, GPT or Gemini | Medium, explains itself |

Each signal contributes a log-likelihood ratio. The score is `sigmoid(bias + Σ weight × llr)`, with versioned weights (`weights/`; v0 is the hand-set start, every weight 1), and the verdict is *likely AI* at 75% or more, *likely not AI* at 25% or less, and *inconclusive* in between or when nothing informative was found. Each report records the weights version that produced it.

Example output:

```
Dancing robot #aiart
94% -> likely_ai
  [    n/a] Content credentials (C2PA): No content credentials in the file. Common: platforms strip them on re-encode.
  [     ai] Title, caption and tags
            - (ai) Caption/tags say "#aiart"
  [     ai] Visual analysis of keyframes: Typical generator artifacts.
            - (ai) @1.5s Robot's hand merges into the wall
```

## Run it

```bash
python -m venv .venv && .venv/Scripts/activate   # source .venv/bin/activate on macOS/Linux
pip install -e ".[detect,dev]"
cp .env.example .env                              # add GROQ_API_KEY (or ANTHROPIC_API_KEY) for the visual signal

observatory analyze "https://www.youtube.com/shorts/<id>"   # command line (YouTube, TikTok, Instagram, X)
observatory analyze ./clip.mp4                               # or a local file
observatory serve                                            # web UI at http://127.0.0.1:8000
```

Without a key the visual signal is skipped and the other six still run.

### Three ways to run it

The analyzer asks **how do you want to run it?** before asking for a video:

| Mode | For whom | What happens |
|---|---|---|
| **My own key** (free) | Anyone with a Groq or Gemini key | The key is checked first (`POST /api/keys/check`), which lists the vision models it can use, so a wrong key fails in a second, not after a download. Used for that analysis only, never stored. |
| **Kaggle** (no install) | Anyone with a Kaggle account | [`notebooks/analyze_on_kaggle.ipynb`](notebooks/analyze_on_kaggle.ipynb) opens on Kaggle straight from GitHub: Copy & Edit, add a free key under *Add-ons → Secrets*, paste the link, Run all. The report renders in the notebook. |
| **Site demo** | Visitors of a deployment that has its own key | Uses the host's key under the daily limit. Only shown when the server has one. |

Before submitting, the form says which signals will run, so a missing key never looks like a broken tool. The static GitHub Pages copy offers Kaggle and running locally.

## Benchmarks

How well can each vision model tell AI video from real footage, looking only at the frames? [docs/benchmarks.md](docs/benchmarks.md) compares providers on a labelled set ([eval/dataset.csv](eval/dataset.csv)): AI clips whose uploader names the generator, and real videos uploaded before 2022. Every model sees the same cached keyframes and nothing else, and is scored on AUC, real videos wrongly flagged as AI, AI videos caught, calibration, speed and cost. The same table is on the site at `/benchmarks`.

**First result (Groq, `qwen/qwen3.8-27b`, 63 videos, 0 failures, run on the free tier over twelve days):**

| | Result | 95% interval |
|---|---|---|
| Real videos flagged as AI | **9%** (3 of 33) | 3%–24% |
| AI videos caught (scored ≥ 75%) | 40% (12 of 30) | 25%–58% |
| Left inconclusive | 37% | |
| AUC | 0.75 | 0.63–0.87 |

What it says: from the frames alone, a general vision model rarely accuses a real video, and when unsure it mostly says "can't tell" instead of guessing. That is why the analyzer does not rely on frames alone. On the Brazilian subset (23 videos) the AUC was 0.92 against 0.65 on the rest; the subset is too small to call that a difference, and it is the next thing worth testing. Resolution alone scores an AUC of 0.66, so part of any detector's edge here can come from AI videos being sharper than older real ones.

```bash
pip install -e ".[detect,bench]"
observatory bench prepare                  # download once, keep keyframes, delete videos
observatory bench run --provider all       # every provider with a key (and a model) in .env
observatory bench report                   # writes docs/benchmarks.md and .json
```

Supported:

- **Vision models**: Groq, Anthropic, OpenAI and Gemini. OpenAI and Gemini need the model name in `OPENAI_VISION_MODEL` / `GEMINI_VISION_MODEL`.
- **Commercial detectors**: Sightengine (`SIGHTENGINE_API_USER`, `SIGHTENGINE_API_SECRET`, free tier) and Hive, through NVIDIA's hosted endpoint (`NVIDIA_API_KEY`). Detectors score each keyframe and the video score is their mean in log-odds.

The dataset has a Brazilian subset (`region=br`): AI clips by Brazilian creators (fake TV reports, church sketches, ads) paired with real local news, church services and vlogs, to test whether detectors do worse on content they were not built around. Runs resume after interruptions; `--retry-errors` re-runs failed rows. Every rate comes with a 95% interval (Wilson for rates, a seeded bootstrap for AUC): with a set this small, overlapping intervals mean two models are not shown to differ.

### Running it for free

Everything above runs on free tiers; it only takes longer. `--provider free` uses the providers that have one: Groq and Gemini (vision models), Sightengine and Hive via NVIDIA (detectors). Claude and OpenAI are paid and are skipped.

```bash
VISION_BATCH_PAUSE=62 observatory bench run --provider groq --pace 62   # Groq's free tier: 8k tokens a minute and 200k a day, about 10 videos a day
observatory bench run --provider free --pace 3        # 3 s between calls for per-minute limits
observatory bench status                              # scored / failed / left per results file, tokens per call
```

When a provider's daily cap runs out, the run stops cleanly instead of filling the results with errors: nothing is written for the video it was on, and running the same command the next day continues from there. `bench status` shows tokens per call, so you can see how many videos fit in a day's quota. Gemini needs a model name in `GEMINI_VISION_MODEL`; pick one that AI Studio lists with a free tier.

Suggested order, so each day adds a usable result: the main benchmark on Groq first, then the robustness run with `--limit 10` (`--variant all`), then the rest of the dataset.

### Open models: on your machine or a free cloud GPU

The `ollama` provider runs an open vision model through [Ollama](https://ollama.com), with no key and no quota. It adds a row the hosted APIs cannot: how a model anyone can run at home compares with the commercial ones.

- **On a free cloud GPU (recommended):** [`notebooks/benchmark_on_kaggle.ipynb`](notebooks/benchmark_on_kaggle.ipynb) installs Ollama on Kaggle's free T4, pulls the model, runs the whole benchmark (re-compression included) and hands back `benchmark_results.zip`. Unzip it into your clone and run `observatory bench report`. If YouTube blocks downloads from Kaggle, run `bench prepare --variants all` at home and upload `eval/cache` as a dataset: only the frames travel.
- **On your own machine:** worth it with a GPU of about 8 GB or more; on a CPU each video takes minutes.

```bash
ollama pull qwen2.5vl:7b                                      # any vision model from ollama.com
pip install -e ".[detect,bench,local]"
OLLAMA_HOST=localhost:11434 observatory bench run --provider ollama --model qwen2.5vl:7b --variant all
```

Setting `OLLAMA_HOST` and `OLLAMA_VISION_MODEL` also makes a self-hosted site use the open model for its own analyses. It is never offered in the visitors' key form: the server must not call addresses a visitor types.

### Robustness to re-compression

Platforms re-encode every upload, and vendors never say what that does to their detectors. The benchmark re-encodes each video and scores every version on frames taken at the **same instants** (ffmpeg exact seek), so compression is the only difference:

| Version | ffmpeg | Stands for |
|---|---|---|
| `ref` | none | the file as downloaded (already platform-compressed) |
| `crf28` | H.264, CRF 28 | one more pass, like a repost |
| `720p-crf35` | short side ≤ 720, H.264, CRF 35 | a clip forwarded a few times |

```bash
observatory bench prepare --variants all                 # needs the normal prepare; downloads again
observatory bench run --provider groq --variant all      # ref twice (noise floor), then each version
observatory bench report
```

What makes the numbers hold up:

- **Noise floor.** `ref` is scored twice; the share of verdicts the model changes on identical frames is the bar a re-compression effect has to clear.
- **Paired statistics.** Changes are paired bootstraps over videos, and a two-sided exact McNemar test says whether flips lean toward "AI" or toward "real".
- **Alignment check.** Every frame's SSIM and PSNR against `ref` are stored; a video whose frames stop matching (SSIM < 0.5) is dropped from that version instead of compared on different pictures.
- **Traceability.** Each version writes a `manifest.json`: ffmpeg version, exact arguments, source and output bitrate, and the SHA-256 of every frame. Encoding uses a fixed thread count, so the same input gives the same bytes.
- **Leakage check.** The report shows how well resolution or bitrate *alone* predict the label. If they do, a detector can look good by learning the file rather than the generator.

ffmpeg comes from the system, or from the `imageio-ffmpeg` wheel in the `bench` extra (handy on Windows; it bundles a GPL ffmpeg binary). The variant levels follow the light/heavy compression split used by [SynthForensics](https://deepfake-demo.aisec.fraunhofer.de/related_work/2602.04939), so the numbers can be read against an external benchmark. Scoring all versions is about 3× the calls of a normal run (≈ $12–18 for 40 videos on Claude Opus; free tier on Groq); start with `--limit 10`.

## The website

| Page | What it shows |
|---|---|
| `/` | The question, the headline number with its counts ("9 of 33 real videos"), the interactive ranking and the analyzer |
| `/benchmarks` | Ranking with three views (real videos accused, AUC, Brazil vs global), the full table with 95% intervals and the re-compression table |
| `/report/<id>` | Probability bar with the three zones, a timeline of the clues, zoomable evidence frames and every signal |
| `/metodo` | How the test works, in plain language |
| `/docs` | This documentation and the benchmark report, rendered from the repository's Markdown |
| `/api/report/<id>`, `/api/benchmarks` | The same data as JSON (`/api/docs` lists the API) |

Built with server-rendered templates, d3 for the charts, htmx for live analysis progress and bigger-picture for the evidence lightbox. It works without JavaScript (the charts fall back to tables), is keyboard and screen-reader accessible, has light and dark themes, and shares well: each page has Open Graph previews in both languages.

## Learning from use

The analyzer is designed to improve from the cases people test, without letting anyone teach it to accuse real videos:

1. **Votes are hints.** A report can be marked "AI / real / not sure", optionally with a source. Voters are stored as a salted hash, one vote per report (`src/observatory/learn/feedback.py`).
2. **Only curated labels train.** Votes rank a curation queue (uncertain and disputed cases first: active learning); a label needs a source, such as the creator's own statement or an upload date before 2022.
3. **Champion / challenger.** Refitted weights replace the current ones only if they do not accuse more real videos on the fixed benchmark. Every attempt, adopted or not, is kept in `weights/history.jsonl`.
4. **The benchmark stays an exam.** Cases used for training never enter the test set; new test sets are cut by date as versioned releases.

Status: versioned weights and the vote/label store are in place; the refit, the vote button and the public version history are next.

## Documentation site

The site's `/docs` pages render `README.md` and `docs/benchmarks.md` from the repository (raw HTML in the Markdown is not rendered), so documentation never needs a trip to GitHub. `scripts/export_static.py` writes a static copy of the ranking, method and documentation pages to `site/`, and `.github/workflows/pages.yml` publishes it to GitHub Pages on every push to `main`. The static copy has no analyzer: that needs a server (run locally, or the Docker image).

## Deploy

The `Dockerfile` runs the web UI on port 7860. The public demo runs on **Google Cloud Run**: `scripts/deploy_cloudrun.ps1` builds from source, reads the keys from Secret Manager, keeps one instance at most and scales to zero when idle. It also works on Render or Fly; set `GROQ_API_KEY` (or `ANTHROPIC_API_KEY`) as a secret. Every public analysis costs a model call, so live analysis is rate limited (`LIVE_LIMIT_PER_IP`, `LIVE_LIMIT_PER_DAY`) and can be switched off with `ALLOW_LIVE=0`, in which case the site serves the reports in `examples/reports/`.

Visitors can also **bring their own key** (Groq, Anthropic, OpenAI or Gemini) in the analyzer form. The visual check then runs on their account, so live analysis stays available even with `ALLOW_LIVE=0`, under its own limit (`BYOK_LIMIT_PER_IP`, default 20/day; `ALLOW_BYOK=0` turns it off). The key is used for that one analysis and kept only in memory: it is never written to disk or logs, never returned in a response, and scrubbed from error messages (tested in `tests/test_web.py`). Serve the site over HTTPS.

**YouTube** blocks downloads from cloud servers with a bot check; the deployment passes cookies of a secondary account (`YTDLP_COOKIES`) and solves the JavaScript challenge with Deno. **Instagram and X** links work, but both often demand a login even for public Reels, and block server IPs more than home ones. When it does, the analyzer says so plainly. To get past it, set `YTDLP_COOKIES` to a `cookies.txt` exported from a *secondary* account (accounts used this way can be blocked; `cookies*.txt` is git-ignored).

**Local files** (mp4, mov, m4v, webm, mkv, up to 200 MB) can be uploaded in the web form or passed to the CLI. There is no caption or platform label to read, so the estimate rests on the frames and on content credentials, which an original file is far more likely to still carry than a re-encoded post. Uploads are deleted right after analysis; the report is keyed by a hash of the file, is never listed on the home page and asks search engines not to index it. Uploads are **off in the Docker image** (`ALLOW_UPLOAD=0`) so a public deployment does not host third-party video; set `ALLOW_UPLOAD=1` to turn them on.

Downloads from cloud servers are sometimes blocked by the platforms. When that happens the site says so; running locally always works.

## Also in this repository: the trend pipeline

The analyzer grew out of a daily pipeline that tracks AI video hashtags and flags breakouts. It is kept because the analyzer will run on it at scale (see roadmap).

- Swappable collectors with fallback, raw payloads landed next to normalized rows, contract violations quarantined (`src/observatory/sources`, `ingest.py`).
- dbt + DuckDB warehouse with data tests for duplicates, decreasing counters and volume collapse (`transform/`).
- Robust z-score (median/MAD) detection of emerging hashtags (`trends.py`).
- 14 days of synthetic fixtures with one hidden breakout; CI fails if the pipeline does not find it.

```bash
observatory ingest --sources fixture --start 2026-10-01 --end 2026-10-14
dbt build --project-dir transform --profiles-dir transform
observatory trends
```

Live TikTok collection through the unofficial client is currently blocked by bot detection, and TikTok's Research API only admits Brazilian institutions for youth-safety studies, so the pipeline runs on fixtures for now.

## Roadmap

- [x] **v0, analyzer**: four signals, combination with an inconclusive band, CLI, web UI, Docker.
- [x] **v0.2, three more signals**: file fingerprint (generator/camera tags, standard clip lengths), generator watermarks read by local OCR (RapidOCR), and motion consistency from optical flow (experimental, capped at ±0.6 until calibrated).
- [x] **Open benchmark**: commercial detectors and vision models on the same frames, Brazilian subset, 95% intervals, recall with no real video accused.
- [x] **Robustness to re-compression**: noise floor, paired bootstrap, McNemar, alignment check, leakage check.
- [x] **Website**: Portuguese/English, accessible charts, live progress, visitor keys, private uploads, docs inside the site.
- [x] **Deployed**: Cloud Run with secrets, cookies for YouTube, security headers, per-visitor limits behind the proxy.
- [ ] **Learning from use**: refit with champion/challenger, vote button, public version history (groundwork done).
- [ ] **v1, trustworthy**: hand-labelled evaluation set (Label Studio) plus a public benchmark (GenVidBench); fit the signal weights; calibration curve; publish accuracy and where it fails.
- [ ] **v1, honest uncertainty**: conformal prediction (MAPIE) so "inconclusive" comes with a guaranteed error rate.
- [ ] **v2, robustness**: run the evaluation set through public watermark and metadata removers and report how much accuracy drops; add a specialised detector model (e.g. Veritas) as a fifth signal.
- [ ] **v2, labelling audit**: run the analyzer over many videos and measure how much AI content reaches viewers without a label.

## Project layout

```
src/observatory/detect/   analyzer: fetch, frames, signals, vision, pipeline, web, docs, i18n
src/observatory/bench/    benchmark: runner, metrics, robustness, commercial detectors
src/observatory/learn/    learning from use: versioned weights, votes and curated labels
src/observatory/          trend pipeline: sources, ingest, trends, cli
eval/                     labelled dataset, prices; keyframe cache (not committed)
transform/                dbt project
tests/                    pytest (no network, no API calls)
Dockerfile                web deployment
```

## Ethics

Only public videos are analyzed, on request, one at a time. Nothing is redistributed, the video file is deleted after analysis, and every report carries a disclaimer. The tool is meant to prioritise human review, not to accuse anyone.

## Author

Made by **Helena Schwantes**: [LinkedIn](https://www.linkedin.com/in/helenags) · [GitHub](https://github.com/lenaschwantes).

Running the public demo costs API credits. If it helped you, you can [sponsor it](https://github.com/sponsors/lenaschwantes).

## License

MIT
