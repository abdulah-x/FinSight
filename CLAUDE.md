# FinSight

**Scope of this folder:** sessions opened here are about FinSight only. Work on other projects
belongs in their own folders and sessions; don't bring it here, and don't add it to this file.

## What this is
A hand-written ReAct agent that gives a **directional bias** (Bullish / Bearish / Neutral) with a
computed evidence score for **BTC-USD, ETH-USD and GC=F (gold)** on **1H, 4H, 1D and 1W**. Built on
LangGraph without `langgraph.prebuilt`. Runs at $0 on Groq's free tier.

**Hard product rule: bias only, never trade signals.** No entries, stop losses, take profits, sizing
or buy/sell wording, in prompts, output or UI. Key levels appear only as invalidation. Stocks, other
coins and Solana are out of scope (old `SOL-USD` rows remain in the predictions table).

## Architecture
```
guardrail (gpt-oss-20b, structured output)
  ├─ blocked / too long ─> refusal ─> END
  ├─ cache hit ─────────> serve_cached ─> END
  └─ agent (gpt-oss-120b) <─> tool_executor     ReAct loop
        └─ finalize: score_news -> confidence.py -> writer -> END
```
| File | Role |
|---|---|
| `FinSight-Backend/graph.py` | `StateGraph`, nodes, caps, checkpointer selection |
| `FinSight-Backend/prompts.py` | System, guardrail, news-scoring, writer prompts; refusals |
| `FinSight-Backend/tools.py` | Data tools (allowlisted symbols, never raise) and `gather_evidence` |
| `FinSight-Backend/confidence.py` | Pure-Python scoring engine; all thresholds in `CONFIG` |
| `FinSight-Backend/state.py` | `AgentState` and structured-output models |
| `FinSight-Backend/cache.py` | Analysis cache per asset and timeframe |
| `FinSight-Backend/db.py` | Postgres predictions table and conversation pruning |
| `FinSight-Backend/resolver.py` | Grades due predictions |
| `FinSight-Backend/collector.py` | Scheduled forward-test sampling (no agent loop, no writer) |
| `FinSight-Backend/alerts.py` | Discord webhook handler for ERROR logs |
| `FinSight-Backend/main.py` | FastAPI app, SSE streaming, scheduler, `/markets`, `/results` |
| `FinSight-Backend/eval/` | `golden.json`, `run_eval.py`, `calibration_report.py` |
| `FinSight-Frontend/` | Vanilla JS: agent page (`index.html`, `app.js`), results page (`results.html`, `results.js`), shared `bg.js` and `styles.css`; nginx |

### Agent loop
`gather_evidence` is a single tool that fetches its sources in parallel, because gpt-oss on Groq
makes one tool call per turn. `ask_user` calls `interrupt()` when the timeframe is unknown; the client
resumes on the same `thread_id`. Follow-up turns (`follow_up`) use the model **without tools**, so
"why?" can't trigger a new evidence run. A timeframe carries over to the next turn only for the
same asset; a new asset without one makes the agent ask.

The guardrail also sets `claimed_move` (up/down) when the trader states a move as fact ("gold is
crashing"). `claim_note` then adds one code-written sentence after the header that checks it against
the price: it fits if the last bar moved that way by more than 0.25 ATR (the resolver's rule) or the
last 20 bars by more than 1 ATR (`TREND_ATR`); "mixed" if one backs it and the other clearly moved the
other way; otherwise the data doesn't show it. Without price data it says it couldn't be checked. It never echoes the
trader's text and is added after caching, so cached answers stay clean.

### Hard caps (`graph.py`)
| Cap | Value |
|---|---|
| Query length | 500 chars, refused before any LLM |
| Tool rounds | 4 |
| Wall-clock deadline for gathering | 25 s |
| Calls per round | 6 |
| Tool timeout | 6 s |
| LLM timeout | 15 s |
| Recursion limit | `2 * MAX_TOOL_ROUNDS + 6` (backstop) |
| Past turns sent to the LLM | 3 |

Repeated tool calls also end the loop. Any cap routes to `finalize` with the evidence so far, which
lowers coverage and therefore the score.

### Scoring (`confidence.py`)
The LLM never decides the bias or score. Each source becomes `Evidence` (direction, strength) by a
written rule. Evidence is averaged per group (price, macro, news, positioning, sentiment), then the
groups are weighted by asset class and timeframe.

- `net` = weighted direction, -1 to +1. Neutral when `|net| < 0.15`.
- `score = 100 * |net| * coverage * event_penalty`. Buckets: Low < 35, Medium 35-65, High > 65.
- Event penalty: 0.7 with a high-impact USD event in the window, 0.85 if the calendar is unavailable.
- Fear & Greed and funding are contrarian, and only at extremes.

All values are starting guesses. Tune them only from forward-test data. The score measures how
strongly the evidence agrees; it is **not** a probability, and the UI must not present it as one.

### Data sources
yfinance (price, DXY, US10Y, VIX, S&P 500), Forex Factory calendar, alternative.me Fear & Greed,
Binance funding, Tavily news with Google News RSS fallback, CoinGecko community votes (crypto only;
StockTwits refuses cloud servers, so gold has no sentiment source; `NO_SOURCE` in `confidence.py` labels
it "not available" instead of "missing", and its 5% weight stays until the January review). Binance rejects US IPs, so
**never host in a US region**. Gold is `GC=F`, the front COMEX futures contract, about 10 minutes
delayed; it trades a little above spot XAU/USD, and Yahoo has no spot quote. The site labels it as
futures (markets strip and gold bias cards); switching sources would break the forward-test series.
Equibles was tested as an alternative in Dec 2026 and rejected: its XAU/USD is one exchange's
perpetual contract (daily closes up to 2.3% from GC=F, history only from Aug 2026), it has no DXY,
and its licence doesn't cover showing data on a public site below its Pro plan.

## API
| Endpoint | Purpose |
|---|---|
| `POST /analyze`, `POST /analyze/stream` | Run an analysis (JSON or SSE) |
| `POST /resume`, `POST /resume/stream` | Answer an `ask_user` pause; 409 if nothing is pending |
| `GET /markets` | Quotes and next event; no LLM, cached 60 s, 30/min |
| `GET /results` | Graded record vs baselines for the results page (`calibration_report.public_results`); no LLM, cached 15 min, 30/min, 503 without storage |
| `GET /health` | Status, which storage is active, minutes since the last prediction |

SSE events: `checked`, `planned`, `asking`, `gathered`, `agent_done`, then `result` or `error`. The
client reads them from a POST with `fetch`. The site calls the API at `/api/`; nginx proxies it, so
only the web port is public. nginx overwrites `X-Forwarded-For` and uvicorn trusts it, which keeps
per-client rate limits correct. Groq 429s return a "busy" response.

## Storage
| Data | Where | Lifetime |
|---|---|---|
| Predictions and grades | Postgres `predictions` | Permanent |
| Conversations and paused questions | `PostgresSaver` (`MemorySaver` without `DATABASE_URL`) | Pruned after 7 idle days, 03:30 UTC |
| Analysis cache | In process | 1H 10 min, 4H 30 min, 1D 2 h, 1W 12 h |
| Current page session | Browser `localStorage`, `finsight.session.v1` | Until "New conversation" |

Backups: `deploy/backup_to_discord.sh` runs from the server's crontab at 04:00 UTC. It gzips a
`pg_dump` of the database and posts it to the Discord alerts channel, deleting posts older than 30
days; failures are reported to the same channel. Conversation tables (`checkpoint*`) are dumped
without data: one long chat reached 56 MB and pushed the file over Discord's 10 MB limit.

## Scheduled jobs (APScheduler in `main.py`, UTC)
Resolver every 15 min; prune daily 03:30. With `COLLECTOR_ENABLED=true`: 1H at :05, 4H every 4 h at
:10, 1D at 00:15, 1W Monday 00:20. Grace period 300 s with coalescing.

A call is correct if price moved more than 0.25 ATR in the predicted direction, or for Neutral stayed
inside that band.

## Evaluation status
`docker exec finsight-backend python eval/calibration_report.py` on 2026-12-23, 3,984 graded calls (dropped assets such as Solana are stored but not counted):

| | 2026-12-23, n=3,984 | 2026-12-11, n=3,005 | 2026-11-24, n=1,456 |
|---|---|---|---|
| FinSight | 34.1% | 34.5% | 38.7% |
| Follow the EMA trend | 35.2% | 35.2% | 38.7% |
| Coin flip (bull/bear) | 36.3% | 36.5% | 35.9% |
| Always Bullish | 33.4% | 32.8% | 29.1% |
| Always Neutral | 27.3% | 27.0% | 28.3% |
| High / Medium / Low bucket | 38.8% (n=134) / 37.2% (n=1,218) / 32.4% (n=2,632) | 40.4% / 38.4% / 32.3% | 39.4% / 41.7% / 36.6% |

FinSight **trails** the trend baseline (1,359 vs 1,403 correct) and the coin flip, as it has since
early December; on 24 Nov it tied the trend. The score **ranks accuracy** (High > Medium > Low),
which it didn't on 24 Nov. Bearish calls carry the record (39.3%, n=1,901); Bullish (30.4%, n=741)
and Neutral (28.8%, n=1,342) are weak, and Neutral is barely above always-Neutral, so the Neutral
band (`|net| < 0.15`) is the first suspect. Always-Bullish rose from 29.1% (24 Nov) to 33.4%, so the
falling regime that flattered the Bearish-heavy record has eased. Since the CoinGecko switch
(2026-11-09): 34.2% vs trend 35.3% (n=3,797).

By timeframe: 1H 3,023 calls, 4H 783, 1D 145, 1W 33. The 1H/4H markets sit at 34-37% (ETH 1H
30.9%). Gold 1D (49.0%, n=51) looks better but is a small sample, and ETH 1D fell back to 39.6%
(n=48); every 1W market has fewer than 20 calls. Gold has no trades from Friday evening to Sunday
evening UTC, so its calls due then are graded at Sunday's open. Weights stay untouched until the
January results post.

`eval/run_eval.py` checks trajectories on the golden set; the pass baseline is in `eval/baseline.txt`
(90%). Last full run 2026-11-22 on the Oracle server: 12/12 passed. The December guardrail and
claim-check changes were run live only on cases 5 and 10, so a full run is due before the January
results post (`docker exec finsight-backend python eval/run_eval.py`, ~10 min, ~60-70K Groq tokens).

## Monitoring
`.github/workflows/uptime.yml` runs on GitHub every 30 minutes: it reads `/api/health` on the live
server and fails (GitHub emails the owner) if the site doesn't answer, the database can't be read, or
`last_prediction_minutes_ago` exceeds 120, which means the collector stopped. GitHub pauses scheduled
workflows after 60 days without commits. ERROR logs also go to Discord (`alerts.py`), but only while
the backend is running. Structured-output calls (guardrail, news scoring) retry once when Groq rejects
a misnamed tool call (`tool_use_failed`).

## Branches
One branch: `main`. It is the public default branch on GitHub (README and CI badge) and the branch
the server deploys from. `agent-rebuild`, used during the agent rebuild, was merged into `main` and
deleted in Dec 2026. `uptime-data` only holds the uptime chart, which the uptime workflow
force-pushes; never develop on it.

## Tests
```bash
cd FinSight-Backend   # local venv: FinSight-Backend/.venv
pytest            # offline: pure logic only, no mocks of external services
pytest -m live    # real APIs and a separate finsight_test database
```
CI (`.github/workflows/ci.yml`) runs the offline suite on every push to `main` and on
pull requests, with placeholder `GROQ_API_KEY`/`TAVILY_API_KEY` (clients are built at import) and no
secrets. There is no CD: deploys stay manual (`git pull` + `docker compose up -d --build
finsight-backend` on the server, adding `finsight-frontend` when `FinSight-Frontend/` changed). Live tests are paced 65 s apart (`groq_budget`). Outages are simulated with real clients holding
revoked keys. One full live run uses about 60-70K of Groq's 200K daily tokens for gpt-oss-120b.

The frontend has no automated tests. Check UI changes in a real browser (e.g. headless Edge through
Playwright), with `/api/markets` served by a running backend. Yahoo sometimes blocks or times out from
home connections; price-dependent checks then need to run on the server.

## Security model
Read-only tools with fixed endpoints and allowlisted symbols, so a successful injection can only
distort an analysis, and the score is computed in code. Third-party text is wrapped in
`<untrusted_data>`. Model and source text reaches the DOM only through `textContent`. nginx sets a CSP
with no `unsafe-inline`. Postgres and the backend port bind to localhost. FastAPI's `/docs`, `/redoc` and `/openapi.json` are off unless `API_DOCS=true`; nginx returns a real 404 for unknown paths. No user auth, by decision:
the `session_id` UUID is the only conversation key.

## Limits
Groq free tier for gpt-oss-120b: 8,000 tokens/min and 200,000/day. A full analysis is about 4,500+
tokens on the agent model, so back-to-back analyses can hit the per-minute limit.

## Running
```bash
cp .env.example .env    # GROQ_API_KEY, TAVILY_API_KEY, POSTGRES_PASSWORD
docker compose up --build
```
Site: http://localhost:8080 (`FRONTEND_PORT`). Optional: `LANGFUSE_*` for traces,
`DISCORD_WEBHOOK_URL` for error alerts, `COLLECTOR_ENABLED=true` for forward-test sampling.

Never commit `.env` or `FinSight_Interview_Revision.pdf`. Only public market data goes to free-tier
LLM providers.

## Deployment
Live at http://139.185.33.97 since 2026-11-20, on an Oracle Cloud **Always Free** Arm VM (1 OCPU,
3 GB RAM, Ubuntu 24.04 aarch64) in UAE East (Dubai), which keeps Binance reachable. The code is at
`~/FinSight` on the server, `FRONTEND_PORT=80`, `COLLECTOR_ENABLED=true`. SSH is key-only.

- Deploy: `git pull` on `main`, then `docker compose up -d --build finsight-backend` (plus
  `finsight-frontend` when the frontend changed). Check `/api/health` afterwards.
- Stay inside Oracle's Always Free limits; never upgrade the account to Pay As You Go. A $1/month
  budget alert guards against charges.
- GitHub's own cron fires the uptime workflow irregularly, so an external cron-job.org job triggers
  it (`workflow_dispatch`) every 30 minutes.

## Status and next steps (2026-12-23)
- Live and healthy; all December fixes deployed (timeframe carry, claim check, gold labels, the
  500-character counter).
- Before the January results post: run the full golden eval (see Evaluation status).
- January: publish the results post, then tune weights for the first time, starting with the
  Neutral band. Not before.
- Parked idea: an "explain this move" feature on FinSight's own chart.

## Local files (not in git)
| Path | What it is |
|---|---|
| `.env` | Keys and passwords |
| `FinSight-Backend/.venv` | Python environment for tests and checks (includes Playwright) |
| `FinSight-Backend/eval/last_run.json` | Per-case results of the last golden eval run (2026-11-22) |
| `FinSight_Interview_Revision.pdf` | Interview revision notes |
| `linkedin/` | FinSight 2.0 LinkedIn series: post HTML and scripts, the published PDFs and video in `out/`. `render_video.mjs` and `gen_sound.py` regenerate the video's frames and soundtrack, so those aren't kept |
| `.claude/skills/`, `skills-lock.json` | Claude Code skills used here (diagram-design, hallmark, humanizer) |

Render leftovers, check screenshots and Python caches were cleared out on 2026-12-23; don't keep
new ones.
