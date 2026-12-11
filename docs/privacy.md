# Privacy: what is collected, what is logged, how long it is kept

The public one-page notice lives in the app at **`/privacy`**
([frontend/src/app/pages/privacy/privacy.component.html](../frontend/src/app/pages/privacy/privacy.component.html)).
This file is the engineering record behind it: every field that is written anywhere, why,
and for how long. If a change adds a field, it belongs in both.

Contact for privacy questions and publication takedowns: **yashasvi.alladi@gmail.com**
(`cfg.contact_email`).

## 1. No accounts

There is one way in: `POST /auth/session` returns a random session id, a random per-visit
`user_id` and a 60-minute JWT. Nothing is asked for and nothing is stored that identifies a
person.

| Gone | Where it was |
|---|---|
| Email, password, signup, login, password reset, consent record | `/auth/login`, `/auth/signup`, `/auth/forgot`, `/auth/reset`, `/auth/consent`, `backend/pii.py`, `backend/password_reset.py`, `backend/mailer.py`, `users.email`/`email_enc`/`pw_hash`/`consent_*`, `login_failures`, `password_resets` |
| Guest accounts (a real row with a fake email) | `/auth/guest` |
| Server-side saved-chat list (a cross-session profile) | `/saved-chats`, `saved_chats` table |

**Kept on purpose:** the age band on the exit feedback (`logout_feedback.age_group`). The row it
sits on has no `session_id` and no `user_id` — the table has no such column — so a band cannot be
attached to a person or to a conversation. It answers one question we need answered: which age
groups is the app actually working for. `test_logout_feedback_age_band_alone_is_enough_and_stays_unattached`
guards the property that makes it safe, namely that the table never gains a link column.

The `users` table is kept only because six other tables reference `user_id`; it now has two
columns, `user_id` and `created_at`. The session token lives in `sessionStorage`, so it dies
with the browser tab: no cookie, no `localStorage`, no "remember me".

**Acceptance:** `test_users_table_holds_only_a_random_id`,
`test_every_visit_is_a_new_unlinked_identity`, `test_account_endpoints_are_gone`
(`utils/tests/test_session_prod.py`) and `test_users_table_has_nothing_personal_in_it`
(`utils/tests/test_db_prod.py`).

## 2. Every field that is logged

### nginx — `/var/log/nginx/atmic_access.log` (`log_format atmic_anon`)

| Field | Value | Why |
|---|---|---|
| `$anon_ip` | IP with the host part removed: IPv4 `/24` (`203.0.113.47` → `203.0.113.0`), IPv6 `/48`, anything unparsed `0.0.0.0` | tell networks apart when investigating abuse |
| `$time_iso8601` | timestamp | ordering |
| `$request_method`, `$uri`, `$server_protocol` | the request line, **without the query string** | find what broke |
| `$status`, `$body_bytes_sent`, `$request_time` | response status, size, duration | errors and slowness |

Deliberately **not** logged: the full IP, `$http_user_agent`, `$http_referer`, cookies, request
bodies, query strings. The full IP is used in memory only — `limit_req_zone`/`limit_conn_zone`
key on `$binary_remote_addr`, and the user agent is matched against the bot maps — neither is
written down for an ordinary request.

### nginx — `/var/log/nginx/atmic_abuse.log` (`log_format atmic_abuse`)

One line per **refused** request only: 403 (the `$bad_bot` user-agent rule) and 429 (a rate or
connection limit), selected by `if=$atmic_is_abuse`. Same truncated IP, plus
`$http_user_agent` — because the one thing the main log cannot give us is which agent was
hammering the site, and that is what the `$bad_bot` list is grown from. An ordinary visitor's
agent is still never written down, because an ordinary visitor is not refused. The IP stays
truncated here too: per-IP blocking already happens in memory with the full address, so the log
does not need it.


### Database (`srm_app.db`)

| Table | Holds | Personal? |
|---|---|---|
| `users` | random `user_id`, `created_at` | no |
| `user_sessions` | session id, `user_id`, created/logout time, SHA-256 of the logout token | no — the token itself is never stored |
| `conversations` | the question, the answer, confidence, topic, `allow_publish`; `session_id`/`user_id` **until the visit ends, then NULL** | the visitor may type something personal (see §3) |
| `cached_conversations` | understood conversations as one record, review status and reviewer sign-off | as above; this is the publication corpus |
| `pipeline_timings`, `system_events`, `Retrievals` | per-stage durations, errors, which corpus chunks were retrieved | no |
| `feedback` | one row per "Understood" click | no |
| `logout_feedback` | age band, star rating and free-text comment, with **no** session or visitor id | the band identifies nobody on its own; only the free-text comment could, if the visitor types something personal into it |

No table has a column for an IP address (`test_no_table_stores_an_ip_address`).

### Outside services (processors)

| Service | Receives | Why |
|---|---|---|
| Anthropic API (Claude) — when `LLM_PROVIDER=claude` | per answer: the question, the conversation's earlier questions and answers (last 4), the retrieved passages and key terms; no session id, visitor id or IP | writes the explanation |
| Cloudflare Turnstile | the widget's token at entry; **not** the visitor's IP (`backend/botcheck.py`) | bot check |

Nothing identifying goes to any of them: there are no accounts, and the page warns before a visitor types personal
details (§3). The public notice names the AI service since 15 November 2026.

### Cookies

This site sets none. The "verify you are human" check (Cloudflare Turnstile) may set its own
strictly necessary cookie; nothing is set for analytics or advertising, so no consent banner is
required. The visitor's IP is **not** forwarded to Cloudflare's siteverify call
(`backend/botcheck.py`; asserted in `utils/tests/test_botcheck.py`).

### Retention — 180 days (CERT-In)

* Logs: `deploy/logrotate-atmic` → daily rotation, `rotate 180`, oldest deleted.
* Database: `db.purge_old_data()` deletes rows past `cfg.log_retention_days` from
  `pipeline_timings`, `system_events`, `Retrievals`, `feedback`,
  `logout_feedback`, `user_sessions` and `users`. It runs once a day from the app's sweep task
  (`backend/main.py` lifespan).
* Stored conversations are kept beyond that **because they are already unlinked** and are the
  corpus the quarterly publication is reviewed from.
* Access: logs are `0640 root adm`; the database file is `0600` and owned by `aiuser`.

**Acceptance:** `test_purge_deletes_logs_past_the_retention_period`,
`test_purge_keeps_rows_inside_the_retention_period` (`utils/tests/test_privacy.py`).

## 3. Conversation hygiene

A visitor can always type their own details into a chat, so there are three defences:

1. **A note before they do.** Every new conversation carries the chat-start notice: don't share
   personal details, nothing is kept for you, anonymised conversations may be published.
2. **A note when they do anyway.** A browser-side validator
   (`detectPersonalData`, `frontend/src/app/services/validation.service.ts`) recognises an email
   address, a phone number, an Aadhaar number (Verhoeff checksum, so dates and verse numbers do
   not trigger it), a US SSN, an Indian PAN and a payment card (Luhn), and shows
   *"Please don't share personal details."* It returns only the **kind** of detail, never the
   matched text, and it runs entirely in the page. It warns rather than blocks: it is the
   visitor's own information, and someone describing their situation should not be stopped.
3. **Unlinking.** When the visit ends — explicit logout, idle logout or the server's idle sweep
   — `db.unlink_session()` sets `session_id` and `user_id` to NULL on that visit's rows in
   `conversations` and `cached_conversations`. The words stay; the link to the visit, and
   through it to an IP or to another conversation, does not.

**Acceptance:** `utils/tests/test_personal_data.py` (runs the real detector in node) and
`test_logout_unlinks_the_conversation_from_the_session`,
`test_idle_sweep_unlinks_an_abandoned_session`, `test_logout_over_the_api_unlinks`
(`utils/tests/test_privacy.py`).

## 4. Quarterly expert-reviewed publication

Since nothing is kept for the visitor, the side panel publishes a reviewed list instead.

```
once per quarter:
  review_cache.py  DB list                          # read what is pending
  review_cache.py  DB edit <id> <turn> question|answer "paraphrased text"
  review_cache.py  DB approve --by "Reviewer name" <id> ...
  review_cache.py  DB reject <id> ...
  publish_review.py DB [--dry-run]                  # writes frontend/public/published.json
  rebuild and deploy the frontend
```

The reviewer is signing off on two things: **the content is accurate**, and **it contains no
identifying or sensitive personal story**. Identifying detail is paraphrased or removed with
`edit` first — which withdraws the sign-off and sends the row back to `pending`, so the edited
version is reviewed again.

Three gates stand between a conversation and the panel:

* `publish_review.py` exports only rows that are `approved` **and** have `reviewed_by` and
  `reviewed_at`; `approve` refuses to run without `--by`.
* `allow_publish = 0` (the "Don't use my conversation" switch in the chat) stops the
  conversation being cached at all, so it never enters the review corpus. The switch covers
  the **whole conversation**, not the turn it was clicked on: `db.set_conversation_publish()`
  writes the current state to every turn of the session on each `/query` and again on
  `/understood`, so whenever the visitor changes their mind, and in either direction, the
  last state is what the whole conversation carries.
* The frontend drops any published item missing a sign-off, so a hand-edited
  `published.json` cannot smuggle one in.

The query embedding is dropped on export. Takedown requests go to the contact address above.

**Acceptance:** `test_publish_exports_only_signed_off_approved_rows`,
`test_opted_out_conversation_is_never_cached_for_review`,
`test_one_opted_out_turn_blocks_the_whole_conversation`,
`test_switching_the_opt_out_mid_conversation_covers_earlier_turns`,
`test_switching_it_back_on_re_enables_the_whole_conversation`,
`test_published_file_in_the_repo_is_valid_and_signed_off` (`utils/tests/test_privacy.py`).

## 5. Release checklist — the change trigger

Run through this before any deploy that touches data handling:

- [ ] `python3 -m pytest` is green (the acceptance tests above are part of it).
- [ ] If a new field is collected, logged or published, or a new outside service receives data: this
      file's tables and the `/privacy` page both updated, and a test added.
- [ ] If the notice changed: `cfg.privacy_notice_version` (backend, and `PRIVACY_NOTICE_VERSION` in the
      server's `.env` if it is set there) **and** `NOTICE_DATE` in `privacy.component.ts` bumped to the
      same date, and the new notice is live **before** the change it describes.
- [ ] `GET /notice` returns that version and the contact address.
- [ ] `nginx -t` passes and the access log still shows a truncated IP with no user agent:
      `tail -1 /var/log/nginx/atmic_access.log`. The abuse log is the only place a user agent
      appears, and only for 403/429: `tail -1 /var/log/nginx/atmic_abuse.log`.
- [ ] `/etc/logrotate.d/atmic` installed: `logrotate -d /etc/logrotate.d/atmic`.
- [ ] Quarterly: `publish_review.py --dry-run` reviewed, then published, then the frontend
      rebuilt.
- [ ] Content stays suitable for a general adult audience and is not directed at children.
