# Security review: what to tackle before go-live

> **Section A was largely closed by removing accounts** (28 October 2026). There is no email,
> password, signup, login or password reset, and no personal field of any kind; one click starts
> an anonymous session. What is collected, what is logged, for how long, and the release
> checklist: **[privacy.md](privacy.md)**. The rows below are kept so the reasoning and the
> remaining items stay on record.

Goal: user data is not exposed, bots and scrapers cannot use or mine the app, proprietary logic stays private.
Reality check first: **anything shipped to the browser can be read.** Frontend JS can be minified, not hidden.
So the rule is: secrets, thresholds and scoring logic live only on the server; the browser receives results, not rules.

## A. User information
| # | Risk | Action | Status |
|---|---|---|---|
| 1 | Secrets in git / images (`.env`, HF tokens, SMTP password). The UAT `migration/.env` contains live values | Keep secrets only in `/home/aiuser/AtmicAcharyav2/backend/.env` on the server (0600). **Rotate JWT_SECRET, HF token and any credential that was ever in a zip/repo/chat.** Add `.env` to `.gitignore` (check history) | to do |
| 2 | Passwords | **Gone.** No accounts, so no password, no hash, no lockout and nothing to brute-force. The one entry point (`POST /auth/session`) is gated by the Cloudflare Turnstile bot check and nginx's 6/min per IP | closed by removal |
| 3 | JWT | 60-min expiry, HS256, session `sid` claim. Use a >=32-byte secret; reject `alg=none` (PyJWT algorithms list already pinned). Logout token is the JWT: only its SHA-256 is stored; never log it or put it in a URL | done |
| 4 | Token storage in browser (sessionStorage) is readable by any XSS | Strict CSP (in deploy/), no `innerHTML` with model output, sanitise markdown. `chat.component.html` binds `[innerHTML]="msg.html"` (Angular sanitises it, keep it that way, never `bypassSecurityTheme`), and `source-chips`/`chat` build HTML blobs for the full-view tab: escape every interpolated value | to audit |
| 5 | Email enumeration | **Gone.** No email is collected, so there is no account to enumerate and no reset flow to probe | closed by removal |
| 6 | PII in logs and DB | Done: nginx logs a truncated IP (IPv4 /24, IPv6 /48) and no user agent or referer for an ordinary request; the agent is logged only for a request that was refused (403/429, `atmic_abuse.log`), which is what the `$bad_bot` list is grown from; the full IP is used in memory only, for rate limits and bot rules; no table has an IP column; the logout token is stored only as a SHA-256; exit feedback carries no session or visitor id, so its age band is attachable to nobody. Every field is listed in [privacy.md](privacy.md). Still to do: DB file 0600, encrypted disk, backups stored off-server and encrypted | mostly done |
| 7 | Chat history is personal, spiritual data | Done: there is no history to hold — nothing is stored for the visitor, and when the visit ends `db.unlink_session()` clears the session and visitor ids from the conversations it produced, so what remains cannot be traced to a visit, an IP or another conversation. Logs and technical rows are deleted after 180 days (`db.purge_old_data`, `deploy/logrotate-atmic`). Publication and fine-tuning draw only on conversations an expert has signed off, and the chat's "Don't use my conversation" switch keeps a conversation out of that corpus entirely | done |
| 8 | Password-reset | **Gone** with accounts, and with it the SMTP credential and the whole mail path (`backend/mailer.py`, `password_reset.py`) | closed by removal |
| 9 | Transport | HTTPS only, HSTS, TLS 1.2+ (deploy/). Backend on 127.0.0.1 | in deploy/ |
| 10 | HF endpoints | Tokens with least privilege; endpoints set to *protected* (token required), not public; never reachable from the browser | to verify |
| 11 | Anthropic API key (`LLM_PROVIDER=claude`) | Only in `backend/.env` (0600), never in the frontend or a log; a workspace key with a monthly spend limit set in the Anthropic Console; rotate it if it was ever pasted in a chat or a zip | to do: set the spend limit |

## B. Bots, scraping and abuse
| # | Risk | Action |
|---|---|---|
| 1 | Unlimited sessions: `/auth/session` creates one row per call | Cloudflare Turnstile on the endpoint (a token the widget hands to people, not scripts), nginx 6/min per IP, and `purge_old_data` deletes session rows after 180 days. The rows cost a few bytes and identify nobody |
| 2 | Automated querying to scrape the corpus or drain the API budget (each query costs Anthropic tokens) | per-IP limits (deploy/), **per-user daily query cap in the backend**, `max_turns_per_conversation`, response never returns full chunk text beyond the 2 quotes + short source chips |
| 3 | Crawlers / AI scrapers | `robots.txt` Disallow, `X-Robots-Tag: noindex`, UA blocklist (deploy/nginx-http.conf) — polite bots only; real defence is auth + rate limits + Cloudflare bot fight mode (free tier) in front |
| 4 | API discovery | `/docs`, `/redoc`, `/openapi.json` disabled in `main.py`; blocked in nginx |
| 5 | Direct API use with scripts | All data endpoints require a JWT; short expiry; rate limits keyed on IP. A session is cheap to obtain by design (that is the point of one-click entry), so the bot check and the per-IP limits carry this, not the token |
| 6 | Prompt injection / jailbreaking to leak the system prompt | Query sanitiser strips control tokens and prompt headers (exists). Keep prompt rules non-secret; never put secrets in prompts. Output filter for system-prompt echo |
| 7 | DoS | nginx limit_req/limit_conn, body size 64 KB, timeouts (deploy/); backend queue + concurrency cap (docs/capacity.md); pydantic max lengths on every field |
| 8 | API cost attack | A spend limit on the Anthropic workspace (each answer is ~$0.0004, so the per-IP limits bound the cost); small talk never calls the model |
| 9 | Server itself | fail2ban on ssh + nginx 429s, `ufw`, key-only SSH, unattended-upgrades, non-root service user (unit hardened) |

## C. Keeping logic and features private
- **Reliability cutoffs**: the frontend must contain no band thresholds. The cut-offs live only in `backend/postprocess.py` `reliability_band` (now 0.50 / 0.68 / 0.85, odds-calibrated against expert review; see the docstring). The browser receives the `reliability` label and the score, and colours by label. This had drifted: `chat.component.ts` carried its own `0.55 / 0.37` pair in `confidenceLabel`/`confidenceClass`, which also happened to be dead code — they are reached only when the backend sends no label, and every such response carries confidence 0.0, so they could only ever return "Low". Both are removed and the template states that one case directly. Keep it that way; do not add threshold constants to TypeScript.
- **Nothing personal to protect in the first place**: no accounts, no email, no password, no IP in the database and a truncated IP in the logs, so the blast radius of a breach is the corpus and the server's own secrets, not people. See [privacy.md](privacy.md).
- **Retrieval weights, cutoffs, prompts, gazetteer**: all server side. Do not return `rrf_score`, `rerank_score`, `themes`, chunk ids or scores in API responses (current `ChunkResponse` returns `rrf_score`, `themes`, `chunk_id`, `collection`: drop the score/ids the chips do not show).
- **Frontend build**: production only (`ng build --configuration production`, outputHashing on, **sourceMap off**, license extraction off). Do not deploy `frontend/src`. Optional: JS obfuscation (javascript-obfuscator) raises the effort but does not prevent copying.
- **Repo**: private repository, no forks, deploy keys only. `LICENSE` is Apache-2.0 (the code; the corpus is not published, see the README); `package.json` carries the same licence. Add a copyright header and Terms of Use page (no scraping, no automated access) which is what makes the legal claim enforceable.
- **Model and data**: HF repos private (Intel v2 is private per the notebook); data jsonl and embeddings never inside the web root (nginx rules block .jsonl/.npy/.db).

## D. Code issues found while reviewing
1. `CORS_ORIGINS` default has no scheme (`www.example.org`) so browsers would never match it; always set explicitly.
2. `.env.example` used `SRM_DB_PATH` but the setting is `DB_PATH` (fixed) — otherwise the DB silently lands in the working directory.
3. Session registry (`register_session`, `touch_session`) is in process memory: single uvicorn worker only, and sessions are lost on restart (users get logged out; server sweep stamps them).
4. Guest creation uses a millisecond timestamp for the email; two simultaneous calls collide (UNIQUE violation -> 500). **Moot**: guest accounts are gone, and `/auth/session` ids are random UUIDs with nothing unique to collide on.
5. The anonymising migration runs `PRAGMA foreign_keys=OFF` on the startup connection because it rebuilds referenced tables, and switches it back on afterwards. It also `VACUUM`s once, so the pages that held emails and password hashes are rewritten rather than merely freed.
