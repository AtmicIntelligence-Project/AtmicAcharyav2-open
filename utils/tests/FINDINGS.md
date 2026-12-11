# Test findings (production-risk review)

Each finding has a test named `*_finding` (or a strict xfail). F-01 is fixed; the rest are open.

**Accounts were removed on 28 October 2026** ([../../docs/privacy.md](../../docs/privacy.md)), which
closed five of these outright — there is no login, signup, password, password reset or guest
account left to go wrong. They are marked **MOOT** below and their tests are gone with the code.

| ID | Sev | Where | Issue |
|---|---|---|---|
| F-01 | High | pipeline.py:298 | Blocking `llm.generate()` on the event loop froze all requests during HF cold start. FIXED (`asyncio.to_thread`) |
| F-16 | Med | main.py `/understood` | Ownership check skipped when session not in memory; can overwrite another user's cached conversation. **FIXED** (ownership from conversations table) |
| F-03 | Med | pipeline.py:71 | Sanitiser single pass: `<|<|end|>end|>` becomes a live token; `<s>`, `[INST]`, `<<SYS>>` not stripped. **FIXED** (token_firewall (NFKC, nesting, look-alikes)) |
| F-14 | Med | pipeline/ledger | Client `history` reaches the prompt unsanitised. **FIXED** (history stripped + rejected at /query) |
| F-17 | Med | config.py:22 | Default CORS origin has no scheme; `CORS_ORIGINS` missing from .env.example. **FIXED** (default https://www.example.org) |
| F-19 | Med | /auth/login | No lockout; unknown users skip bcrypt (timing leak); guest/signup unthrottled in-app. **MOOT** (no login: nothing to brute-force; the Turnstile bot check and nginx 6/min per IP guard the one entry point) |
| F-05 | Med | main.py:323 | Guest email from ms timestamp collides -> 500. **MOOT** (no guest accounts; `/auth/session` ids are random UUIDs) |
| F-04 | Med | db.py / main.py / password_reset.py | bcrypt rejects passwords > 72 bytes: signup 409, login/reset 500. **MOOT** (no passwords; bcrypt is out of the dependency list) |
| F-10 | Med | llm.py:245 | HF 429 not retried, no fallback, generic answer instead of retry notice |
| F-07 | Low | password_reset.py:61 | `/auth/forgot` email match is case-sensitive. **MOOT** (no password reset; `password_reset.py` and `mailer.py` deleted) |
| F-06 | Low | main.py:151 | Signup accepts an empty password (strict xfail). **MOOT** (no signup) |
| F-09 | Low | llm.py:252 | 200 with non-JSON body escapes as raw ValueError |
| F-15 | Low | main.py:174 | `history` has no size cap |
| F-08 | Low | db.py:270 | Foreign keys only enforced on the init connection. Still open, and the anonymising migration now turns them **off** on that connection on purpose (it rebuilds referenced tables), switching them back on at the end |
| F-13 | Low | glossary | 30 descriptions contain a literal `\'` (strict xfail) |
| F-12 | Low | chunk_fit._SENT | Closing quotes dropped when splitting |
| F-20 | Low | /understood | Feedback for nonexistent sessions/turns; duplicate rows. **FIXED** (404 for unknown session/turn) |
| F-11 | Low | llm.py | `cold_start` False for a call that succeeded after retries |

Not defects: 200 concurrent aiosqlite writers gave no "database is locked"; cache threshold is strictly > 0.95; `_sessions` is in-process (single worker only).

Checks added with the account removal (all in `utils/tests/`): `test_session_prod.py` (anonymous
sessions, logout, no personal claim or column anywhere), `test_privacy.py` (unlinking on logout and
on the idle sweep, 180-day purge, the publication opt-out, the publish sign-off),
`test_personal_data.py` and `test_download.py` (the real browser-side code run in node),
`test_docs_erd.py` (both ERDs compared against the live schema).
