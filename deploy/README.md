# Deploying Atmic Acharya (nginx + systemd)

Files in this folder: `acharya.service`, `atmic-backup.{service,timer}`, `nginx-http.conf`,
`nginx-site.conf` (reverse proxy to the backend on 127.0.0.1:8000), `atmic-security-headers.conf`.
`example.org` stands for your domain: replace it in `nginx-site.conf`, `nginx-http.conf` and the commands below.

You log in as **root** and run every command below as root. The app itself runs as `aiuser`
(`User=aiuser` in both units), and everything it uses lives in `/home/aiuser`:

| Path | What |
|---|---|
| `/home/aiuser/AtmicAcharyav2` | git clone: backend, venv, data, deploy files |
| `/home/aiuser/AtmicAcharyav2/backend/.env` | secrets (mode 600) |
| `/home/aiuser/db` | `srm_app.db` and `backup/` |
| `/home/aiuser/www` | frontend build, served by nginx |
| `/home/aiuser/.cache/huggingface` | models, downloaded on first start |

## What goes to the server

| What | How |
|---|---|
| Code, `deploy/`, `backend/data/{gazetteer,layer1_label_map,ocr_fixes}.json` | `git clone` |
| `backend/data/{layer1,layer2_biased,layer2_blind}.jsonl` (~350 MB) | `scp` from your machine |
| `backend/data_cache/citation_v3_vecs.npy` | `scp` from your machine |
| `frontend/dist/frontend/browser/` | build on your machine, `rsync` |
| `backend/.env` | written by hand on the server |
| old `srm_app.db` (optional, once) | `scp`, for user migration |

## 1. Server prep
```bash
apt update && apt install -y nginx certbot python3-certbot-nginx python3-venv sqlite3 ufw fail2ban git rsync
sudo -u aiuser mkdir -p /home/aiuser/db/backup /home/aiuser/www /home/aiuser/.cache
chmod 711 /home/aiuser          # nginx (www-data) may pass through to /home/aiuser/www, but not list the home folder
ufw default deny incoming && ufw allow OpenSSH && ufw allow 'Nginx Full' && ufw enable
```
Port 8000 is bound to 127.0.0.1 only; never open it in the firewall.

## 2. Clone
Private repo: when git asks for a password, paste a GitHub personal access token.
```bash
cd /home/aiuser
sudo -u aiuser git clone https://github.com/AtmicIntelligence-Project/AtmicAcharyav2.git
```

## 3. Backend venv
```bash
cd /home/aiuser/AtmicAcharyav2/backend
sudo -u aiuser python3 -m venv .venv
sudo -u aiuser .venv/bin/pip install --upgrade pip
# No GPU: install CPU torch first so pip skips several GB of CUDA wheels
sudo -u aiuser .venv/bin/pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu
sudo -u aiuser .venv/bin/pip install -r requirements.txt
```

## 4. Data
On your machine, in the repo root:
```bash
scp backend/data/layer1.jsonl backend/data/layer2_biased.jsonl backend/data/layer2_blind.jsonl \
    root@SERVER:/home/aiuser/AtmicAcharyav2/backend/data/
ssh root@SERVER mkdir -p /home/aiuser/AtmicAcharyav2/backend/data_cache
scp backend/data_cache/citation_v3_vecs.npy root@SERVER:/home/aiuser/AtmicAcharyav2/backend/data_cache/
```
On the server:
```bash
chown -R aiuser:aiuser /home/aiuser/AtmicAcharyav2
```
`citation_v3_vecs.npy` must match `layer1.jsonl` row for row; when either changes, copy both.

## 5. Secrets file
```bash
cd /home/aiuser/AtmicAcharyav2/backend
install -m 600 -o aiuser -g aiuser .env.example .env
python3 -c "import secrets;print(secrets.token_urlsafe(48))"     # JWT_SECRET
nano .env
```
Set:
```
JWT_SECRET=<value printed above>
LLM_PROVIDER=claude
ANTHROPIC_API_KEY=<Anthropic API key>
HF_API_TOKEN=<hf token>
DB_PATH=/home/aiuser/db/srm_app.db
CORS_ORIGINS=https://www.example.org
PRIVACY_NOTICE_VERSION=2026-11-15
CONTACT_EMAIL=yashasvi.alladi@gmail.com
LOG_RETENTION_DAYS=180
TURNSTILE_SECRET=<Cloudflare Turnstile secret key>
DEBUG=false
```
The variable is `DB_PATH` (not `SRM_DB_PATH`). `CORS_ORIGINS` must include the scheme.

**Answer model.** `LLM_PROVIDER=claude` answers with Claude through the Anthropic API (needs
`ANTHROPIC_API_KEY`; optional `CLAUDE_MODEL`, default `claude-haiku-5-5`, and `CLAUDE_EFFORT`, default `low`).
`LLM_PROVIDER=hf` runs AtmicIntelv2 locally (CPU / Apple MPS). `HF_API_TOKEN` downloads the private model repos. Set a monthly spend limit on the Anthropic workspace. The Anthropic
SDK needs Python 3.10 or later in the venv.

No email, password or SMTP settings: there are no accounts, nothing is mailed and nothing personal
is stored, so there is no key to keep and no deletion request to service. What *is* stored, and for
how long, is listed field by field in **[../docs/privacy.md](../docs/privacy.md)**.

`PRIVACY_NOTICE_VERSION` must equal `NOTICE_DATE` in
`frontend/src/app/pages/privacy/privacy.component.ts`; `GET /notice` returns it, so a mismatch is
visible straight away. `LOG_RETENTION_DAYS` (180, CERT-In) drives the daily database purge; the log
side is `/etc/logrotate.d/atmic` (step 7a).

`TURNSTILE_SECRET` (bot check on entering the app, `backend/botcheck.py`): create a Turnstile
widget for www.example.org in the Cloudflare dashboard (free; widget mode "Managed": most visitors see
nothing, and a doubtful one gets a checkbox instead of a refused entry).
Put its **site key** in `TURNSTILE_SITE_KEY` in `frontend/src/app/pages/login/login.component.ts` and its
**secret key** here. Deploy the secret and the frontend together: a site key without the secret only adds the
widget; a secret without the site key refuses every entry (no tokens are sent). Empty = check off.
The visitor's IP is deliberately not forwarded to Cloudflare's siteverify call.

## 6. systemd
```bash
cd /home/aiuser/AtmicAcharyav2
cp deploy/acharya.service deploy/atmic-backup.service deploy/atmic-backup.timer /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now acharya atmic-backup.timer
journalctl -u acharya -f          # first start downloads models; wait for "Application startup complete", then Ctrl+C
curl -s http://127.0.0.1:8000/health
```

## 7. Anonymise an existing database (once)
The first start in step 6 created the schema. If `DB_PATH` points at a database from the account
era, that same start already anonymised it in place — **take a backup first**, because it is not
reversible:

* `users` rebuilt as `(user_id, created_at)`: the email fingerprint and ciphertext, the password
  hash, `role`, `is_active`, `last_login` and the consent columns are gone with the table.
* `login_failures`, `password_resets` and `saved_chats` dropped.
* `age_group` dropped from `logout_feedback` (ratings and comments kept).
* `conversations` and `cached_conversations` rebuilt so their link columns can be NULL, then
  every pre-existing row has `session_id` and `user_id` cleared: those visits are over.

```bash
systemctl stop acharya
# .backup, not cp: the database runs in WAL mode, so a plain copy can miss whatever is
# still in srm_app.db-wal. This writes one consistent file.
sudo -u aiuser sqlite3 /home/aiuser/db/srm_app.db ".backup /home/aiuser/db/srm_app.pre-anon.db"
sudo -u aiuser sqlite3 /home/aiuser/db/srm_app.pre-anon.db "PRAGMA integrity_check;"   # expect: ok
# copy srm_app.pre-anon.db off the server before going further
systemctl start acharya
journalctl -u acharya | grep Anonymised                               # what the migration did
sudo -u aiuser sqlite3 /home/aiuser/db/srm_app.db "PRAGMA table_info(users);"
# expect exactly: user_id, created_at
sudo -u aiuser sqlite3 /home/aiuser/db/srm_app.db \
  "SELECT COUNT(*) FROM conversations WHERE session_id IS NOT NULL;"   # expect: 0
```

The migration runs in a single transaction, so an interruption (OOM, power loss) rolls it
back and the next start retries it. `VACUUM` at the end briefly needs free disk space about
the size of the database.

## 7a. Log retention (180 days, CERT-In)
```bash
cp deploy/logrotate-atmic /etc/logrotate.d/atmic
logrotate -d /etc/logrotate.d/atmic              # dry run: confirm it picks up all four logs
tail -1 /var/log/nginx/atmic_access.log          # expect a truncated IP and no user agent
tail -1 /var/log/nginx/atmic_abuse.log           # refused requests only (403/429), WITH the agent
```

`atmic_abuse.log` is the one place a user agent is recorded, and only for a request that was
refused. It is what the `$bad_bot` list in `deploy/nginx-http.conf` gets grown from. `fail2ban`
is installed but has no jail for this site; pointing one at this log would turn it from a record
into an active ban — not set up here.
The database side runs by itself: `purge_old_data()` once a day from the app's sweep task.

## 8. Frontend
On your machine:
```bash
cd frontend && npm ci && npx ng build --configuration production
rsync -av --delete --exclude '*.map' dist/frontend/browser/ root@SERVER:/home/aiuser/www/
```
On the server:
```bash
chown -R aiuser:aiuser /home/aiuser/www && chmod -R a+rX /home/aiuser/www
```
Repeat on every frontend change; no nginx reload needed.

## 9. nginx + TLS
The site file references certificates that don't exist yet, so start with the port-80 block only:
```bash
cd /home/aiuser/AtmicAcharyav2
cp deploy/nginx-http.conf /etc/nginx/conf.d/atmic-http.conf
cp deploy/atmic-security-headers.conf /etc/nginx/snippets/
rm -f /etc/nginx/sites-enabled/default /etc/nginx/sites-enabled/example.org   # old v1 site
head -10 deploy/nginx-site.conf > /etc/nginx/sites-available/atmic     # port-80 block only
ln -sf /etc/nginx/sites-available/atmic /etc/nginx/sites-enabled/atmic
nginx -t && systemctl reload nginx
certbot certonly --webroot -w /home/aiuser/www -d example.org -d www.example.org
cp deploy/nginx-site.conf /etc/nginx/sites-available/atmic             # full site
nginx -t && systemctl reload nginx
certbot renew --dry-run
```
Also in `/etc/nginx/nginx.conf` (inside `http { }`): add `server_tokens off;` and delete any `ssl_protocols TLSv1 TLSv1.1` line,
then `nginx -t && systemctl reload nginx`.

## 10. Verify
- Open https://www.example.org, log in, ask a question.
- `curl -I https://www.example.org` shows the security headers; `curl -A GPTBot https://...` returns 403.
- `/docs`, `/openapi.json`, `/health` (from outside), `/x.map`, `/.env` all fail (404/403).
- `ps -o user= -C uvicorn` prints `aiuser`.
- `systemctl list-timers | grep atmic` shows the 02:30 backup.
- Restart test: `systemctl restart acharya` while a chat is open; user recovers.

## Updating later (as root)

| Change | Do this |
|---|---|
| Backend code | `cd /home/aiuser/AtmicAcharyav2 && sudo -u aiuser git pull && systemctl restart acharya` |
| Frontend | step 8 again |
| Data files | step 4 again, then `systemctl restart acharya` |
| Secrets | `nano /home/aiuser/AtmicAcharyav2/backend/.env && systemctl restart acharya` |
| Answer model (Claude ↔ AtmicIntelv2) | set `LLM_PROVIDER=claude` or `hf` in `.env`, `systemctl restart acharya`; with `hf`, resume the HF answer endpoints |
| Python packages (`requirements.txt` changed) | `cd backend && sudo -u aiuser .venv/bin/pip install -r requirements.txt && systemctl restart acharya` |
| Privacy notice changed | step 8 (frontend) **and** `PRIVACY_NOTICE_VERSION` in `.env` to the new date, then restart; `GET /notice` must match the page |
| nginx config | `sudo -u aiuser git pull`, then the `cp deploy/...` lines of step 9 and `nginx -t && systemctl reload nginx` |
| Logs | `journalctl -u acharya -f` |

### Upgrading the running site to the no-accounts release (once)

This one is not an ordinary `git pull && restart`: the API changes shape, the database is
rewritten, and the two nginx files must move together. Expect a short interruption and every
open session to end (sessions live in process memory, so any restart ends them anyway).

**Order matters.** The frontend and backend change together — `/auth/login`, `/auth/signup`,
`/auth/guest` and `/saved-chats` are gone and `/auth/session` is new — so whichever side is
updated first is briefly talking to a counterpart that does not understand it. Do it in one
sitting, newest-first, and keep the window to seconds:

```bash
cd /home/aiuser/AtmicAcharyav2
sudo -u aiuser git pull                       # 1. code

systemctl stop acharya                        # 2. back the database up FIRST (step 7)
sudo -u aiuser sqlite3 /home/aiuser/db/srm_app.db ".backup /home/aiuser/db/srm_app.pre-anon.db"
sudo -u aiuser sqlite3 /home/aiuser/db/srm_app.pre-anon.db "PRAGMA integrity_check;"
# copy srm_app.pre-anon.db off the server now, before the next command rewrites the original

cp deploy/nginx-http.conf /etc/nginx/conf.d/atmic-http.conf     # 3. BOTH nginx files, together
cp deploy/nginx-site.conf /etc/nginx/sites-available/atmic
cp deploy/logrotate-atmic /etc/logrotate.d/atmic
nginx -t                                      # must pass before the reload; see the note below

# 4. frontend (step 8 on your machine, then copy dist/frontend/browser/ to /home/aiuser/www)
# 5. then, close together:
systemctl reload nginx
systemctl start acharya
journalctl -u acharya | grep -E "Anonymised|Startup complete"
```

Things that will bite if skipped:

* **Copy both nginx files or neither.** The site config uses `session_limit` and the
  `atmic_anon` log format, which only exist in the new `nginx-http.conf`. A half-upgrade fails
  `nginx -t` with `unknown log format "atmic_anon"`. That is the safe failure — the reload is
  refused and the old config keeps serving — but the deploy silently will not have applied, so
  never skip `nginx -t`.
* **The database rewrite is irreversible.** Emails, password hashes and the session links are
  destroyed, not hidden. It is one transaction, so an interruption rolls back and the next
  start retries; but once it commits, `srm_app.pre-anon.db` is the only way back. `VACUUM` at
  the end briefly needs free disk space about the size of the database.
* **`.env` needs no change.** `config.py` ignores unknown keys, so the now-dead
  `EMAIL_HMAC_KEY`, `EMAIL_ENC_KEY`, `SMTP_*` and `FRONTEND_URL` do no harm. Delete them when
  convenient, and keep `JWT_SECRET`, `HF_*`, `DB_PATH`, `CORS_ORIGINS` and `TURNSTILE_SECRET`.
* **No `pip install`.** Nothing new is imported; `bcrypt`, `cryptography` and `email-validator`
  are simply no longer needed and can stay in the venv.
* **Anyone with the app already open** will see errors until they reload: their tab is running
  the old JavaScript, which calls endpoints that now answer 404. `index.html` is served
  `no-store`, so one reload picks up the new app.
* **The side panel will say "The next list is being reviewed."** `published.json` ships empty.
  It fills on the first `review_cache.py` sign-off plus `publish_review.py` run (step 7b of
  [../docs/privacy.md](../docs/privacy.md)).
* **Check afterwards:** `PRAGMA table_info(users)` is exactly `user_id, created_at`;
  `SELECT COUNT(*) FROM conversations WHERE session_id IS NOT NULL` is 0; `/privacy` loads;
  `tail -1 /var/log/nginx/atmic_access.log` shows a truncated IP and no user agent; and
  `curl -A curl/8 -o /dev/null -sw '%{http_code}\n' https://www.example.org/` returns
  403 and puts one line **with** that user agent in `/var/log/nginx/atmic_abuse.log`.
