# Privacy: what is collected, logged and kept

The public notice is the app's `/privacy` page
([privacy.component.html](../frontend/src/app/pages/privacy/privacy.component.html)). This file is the engineering
record behind it: every field written anywhere, why, and for how long. A change that adds a field updates both.
Contact for privacy questions and takedowns: `cfg.contact_email`.

## 1. No accounts
`POST /auth/session` returns a random session id, a random per-visit `user_id` and a 60-minute JWT. Nothing is asked
for or stored that identifies a person. There is no email, password, login, guest account or saved-chat list. The
token lives in `sessionStorage` (dies with the tab): no cookie, no `localStorage`.

`users` survives only because six tables reference `user_id`; it holds `user_id` and `created_at`.

**Kept on purpose:** the age band on exit feedback (`logout_feedback.age_group`). Its row has no session or visitor
id, so it cannot be tied to a person or conversation; it shows which age groups the app serves.

Tests: `test_users_table_holds_only_a_random_id`, `test_every_visit_is_a_new_unlinked_identity`,
`test_account_endpoints_are_gone` (`test_session_prod.py`), `test_users_table_has_nothing_personal_in_it`
(`test_db_prod.py`), `test_logout_feedback_age_band_alone_is_enough_and_stays_unattached`.

## 2. Every field logged

**nginx `atmic_access.log`** (`atmic_anon`): IP truncated (IPv4 /24, IPv6 /48), timestamp, method, URI **without
query string**, protocol, status, bytes, request time. Not logged: full IP, user agent, referer, cookies, bodies.
The full IP is used in memory only, for rate limits and bot rules.

**nginx `atmic_abuse.log`:** refused requests only (403 bot rule, 429 limits): the same truncated IP plus the user
agent, which is what the `$bad_bot` list is grown from.

**Database (`srm_app.db`):**

| Table | Holds | Personal? |
|---|---|---|
| `users` | random `user_id`, `created_at` | no |
| `user_sessions` | session id, `user_id`, times, SHA-256 of the logout token | no |
| `conversations` | question, answer, confidence, topic, `allow_publish`; session and user ids **until the visit ends, then NULL** | the visitor may type something personal (§3) |
| `cached_conversations` | understood conversations, review status, reviewer sign-off | as above; the publication corpus |
| `pipeline_timings`, `system_events`, `Retrievals` | stage durations, errors, retrieved chunks | no |
| `feedback` | one row per "Understood" click | no |
| `logout_feedback` | age band, stars, free-text comment; no session or visitor id | only the comment could |

No table has an IP column (`test_no_table_stores_an_ip_address`).

**Processors:**

| Service | Receives | Why |
|---|---|---|
| Anthropic API (`LLM_PROVIDER=claude`) | the question, the last 4 turns, retrieved passages and key terms; no ids or IP | writes the answer |
| Cloudflare Turnstile | the widget token; **not** the IP (`backend/botcheck.py`) | bot check |

**Cookies:** none set by the site; Turnstile may set its own strictly necessary one. No analytics or ads.

**Retention, 180 days (CERT-In):** logs rotate daily, `rotate 180` (`deploy/logrotate-atmic`).
`db.purge_old_data()` (daily, from the sweep task) deletes older rows from `pipeline_timings`, `system_events`,
`Retrievals`, `feedback`, `logout_feedback`, `user_sessions` and `users`. Stored conversations stay because they are
already unlinked and are the publication corpus. Logs are `0640 root adm`; the DB is `0600`, owned by `aiuser`.
Tests: `test_purge_deletes_logs_past_the_retention_period`, `test_purge_keeps_rows_inside_the_retention_period`.

## 3. Conversation hygiene
1. **Notice first:** every new conversation shows "don't share personal details; nothing is kept for you;
   anonymised conversations may be published".
2. **Warning when they do:** `detectPersonalData` (`validation.service.ts`, in the page only) recognises email,
   phone, Aadhaar (Verhoeff), US SSN, Indian PAN and cards (Luhn), returns only the kind, and warns without blocking.
3. **Unlinking:** at logout, idle logout or the idle sweep, `db.unlink_session()` NULLs `session_id` and `user_id`
   on that visit's `conversations` and `cached_conversations`.

Tests: `test_personal_data.py`; `test_logout_unlinks_the_conversation_from_the_session`,
`test_idle_sweep_unlinks_an_abandoned_session`, `test_logout_over_the_api_unlinks` (`test_privacy.py`).

## 4. Quarterly reviewed publication
```
review_cache.py DB list
review_cache.py DB edit <id> <turn> question|answer "paraphrased text"   # withdraws sign-off
review_cache.py DB approve --by "Reviewer name" <id> ...
review_cache.py DB reject <id> ...
publish_review.py DB [--dry-run]        # writes frontend/public/published.json; rebuild the frontend
```
The reviewer signs off that the content is accurate and holds no identifying personal story. Three gates:
- `publish_review.py` exports only `approved` rows with `reviewed_by` and `reviewed_at`; `approve` needs `--by`.
- `allow_publish = 0` ("Don't use my conversation") keeps the **whole conversation** out of the cache
  (`db.set_conversation_publish()` rewrites every turn on each `/query` and `/understood`).
- The frontend drops any published item without a sign-off.

The query embedding is dropped on export. Tests in `test_privacy.py` (`test_publish_exports_only_signed_off_approved_rows`,
`test_opted_out_conversation_is_never_cached_for_review`, the opt-out switching tests,
`test_published_file_in_the_repo_is_valid_and_signed_off`).

## 5. Release checklist
- [ ] `python3 -m pytest` is green.
- [ ] A new collected, logged or published field, or a new processor: update this file and `/privacy`, add a test.
- [ ] Notice changed: bump `cfg.privacy_notice_version` (and `.env`) and `NOTICE_DATE` in `privacy.component.ts` to
      the same date, live **before** the change; `GET /notice` returns it.
- [ ] `nginx -t`; the access log shows a truncated IP and no user agent; the abuse log is the only place an agent appears.
- [ ] `logrotate -d /etc/logrotate.d/atmic`.
- [ ] Quarterly: `publish_review.py --dry-run`, publish, rebuild the frontend.
- [ ] Content stays suitable for a general adult audience.
