# Security review

Anything shipped to the browser can be read: secrets, thresholds and scoring logic stay on the server. There are no
accounts (no email, password or login), so the blast radius of a breach is the corpus and the server's secrets, not
people. What is stored and for how long: [privacy.md](privacy.md).

## A. User data
| # | Topic | Status |
|---|---|---|
| 1 | Secrets only in `backend/.env` on the server (0600), never in git or images; rotate any that was ever pasted or zipped | to do: rotate |
| 2 | Passwords, email enumeration, password reset: gone with accounts. Entry (`POST /auth/session`) is gated by Turnstile and nginx 6/min per IP | closed |
| 3 | JWT: 60 min, HS256, secret >= 32 bytes; only the logout token's SHA-256 is stored | done |
| 4 | Token in `sessionStorage`: strict CSP, no `innerHTML` with unsanitised model output, escape values in generated HTML | to audit |
| 5 | PII in logs and DB: truncated IP (IPv4 /24, IPv6 /48), no user agent except for refused requests, no IP column anywhere | done |
| 6 | Chat history: nothing stored for the visitor; `unlink_session()` clears ids at visit end; logs and technical rows purged after 180 days | done |
| 7 | Transport: HTTPS, HSTS, TLS 1.2+, backend on 127.0.0.1 | in deploy/ |
| 8 | Anthropic key: only in `.env`; workspace key with a monthly spend limit | to do: set limit |

## B. Bots and abuse
| Risk | Defence |
|---|---|
| Unlimited sessions | Turnstile, nginx 6/min per IP, session rows purged after 180 days |
| Scraping the corpus or draining the API budget | per-IP limits, per-user daily query cap, `max_turns_per_conversation`, responses carry only the 2 quotes and source chips |
| Crawlers | `robots.txt`, `X-Robots-Tag: noindex`, UA blocklist (polite bots only); real defence is rate limits plus Cloudflare bot fight mode |
| API discovery | `/docs`, `/redoc`, `/openapi.json` disabled and blocked in nginx |
| Direct API use | all data endpoints need a JWT; sessions are cheap by design, so the bot check and IP limits carry this |
| Prompt injection | query sanitiser strips control tokens; no secrets in prompts |
| DoS | nginx `limit_req`/`limit_conn`, 64 KB body cap, timeouts; generation queue; pydantic max lengths |
| API cost | spend limit on the workspace (~$0.0004 per answer); small talk never calls the model |
| Server | fail2ban (ssh + 429s), `ufw`, key-only SSH, unattended-upgrades, non-root service user |

## C. Keeping logic private
- Reliability cut-offs live only in `backend/postprocess.py` `reliability_band`; the browser gets the label and score.
  Add no threshold constants to TypeScript.
- Retrieval weights, cutoffs, prompts and gazetteer are server side; do not return scores, themes or chunk ids the UI
  does not show.
- Production frontend build only (`ng build --configuration production`, source maps off).
- Data files and embeddings never sit in the web root (nginx blocks `.jsonl`, `.npy`, `.db`).
- Licence is Apache-2.0 (code only). Add a Terms of Use page (no scraping or automated access).

## D. Known limits
1. `CORS_ORIGINS` needs the scheme (`https://www.example.org`); always set it.
2. The DB path setting is `DB_PATH`, not `SRM_DB_PATH`.
3. The session registry is in process memory: one uvicorn worker, and a restart ends sessions.
4. The anonymising migration turns `PRAGMA foreign_keys` off while it rebuilds tables, then on, and runs one `VACUUM`.
