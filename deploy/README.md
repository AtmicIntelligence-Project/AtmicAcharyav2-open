# Deploying (nginx + systemd)

Files here: `acharya.service`, `atmic-backup.{service,timer}`, `nginx-http.conf`, `nginx-site.conf` (reverse proxy to
127.0.0.1:8000), `atmic-security-headers.conf`, `logrotate-atmic`. `example.org` stands for your domain: replace it in
the nginx files and the commands below. Run everything as root; the app runs as `aiuser` and lives in `/home/aiuser`:
`AtmicAcharyav2/` (clone, venv, data, `backend/.env` mode 600), `db/` (`srm_app.db`, `backup/`), `www/` (frontend
build), `.cache/huggingface` (models, downloaded on first start).

## 1. Server prep
```bash
apt update && apt install -y nginx certbot python3-certbot-nginx python3-venv sqlite3 ufw fail2ban git rsync
sudo -u aiuser mkdir -p /home/aiuser/db/backup /home/aiuser/www /home/aiuser/.cache
chmod 711 /home/aiuser
ufw default deny incoming && ufw allow OpenSSH && ufw allow 'Nginx Full' && ufw enable
```
Port 8000 listens on 127.0.0.1 only; never open it.

## 2. Clone and venv
```bash
cd /home/aiuser && sudo -u aiuser git clone <your-repo-url> AtmicAcharyav2
cd AtmicAcharyav2/backend
sudo -u aiuser python3 -m venv .venv
sudo -u aiuser .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU torch first
sudo -u aiuser .venv/bin/pip install -r requirements.txt
```

## 3. Data
Copy your corpus from your machine (it is not in git):
```bash
scp backend/data/{layer1,layer2_biased,layer2_blind}.jsonl root@SERVER:/home/aiuser/AtmicAcharyav2/backend/data/
ssh root@SERVER mkdir -p /home/aiuser/AtmicAcharyav2/backend/data_cache
scp backend/data_cache/citation_v3_vecs.npy root@SERVER:/home/aiuser/AtmicAcharyav2/backend/data_cache/
ssh root@SERVER chown -R aiuser:aiuser /home/aiuser/AtmicAcharyav2
```
`citation_v3_vecs.npy` must match `layer1.jsonl` row for row; copy both when either changes.

## 4. Secrets
```bash
cd /home/aiuser/AtmicAcharyav2/backend
install -m 600 -o aiuser -g aiuser .env.example .env
python3 -c "import secrets;print(secrets.token_urlsafe(48))"     # JWT_SECRET
nano .env
```
```
JWT_SECRET=<printed above>
LLM_PROVIDER=claude
ANTHROPIC_API_KEY=<key>
HF_API_TOKEN=<token, to download private model repos>
DB_PATH=/home/aiuser/db/srm_app.db
CORS_ORIGINS=https://www.example.org
PRIVACY_NOTICE_VERSION=<same date as NOTICE_DATE in privacy.component.ts>
CONTACT_EMAIL=<your contact address>
LOG_RETENTION_DAYS=180
TURNSTILE_SECRET=<Cloudflare Turnstile secret; empty = bot check off>
DEBUG=false
```
- `CORS_ORIGINS` needs the scheme. The DB variable is `DB_PATH`.
- `LLM_PROVIDER=claude` needs `ANTHROPIC_API_KEY` (optional `CLAUDE_MODEL`, default `claude-haiku-5-5`, and
  `CLAUDE_EFFORT`, default `low`) and Python 3.10+; set a monthly spend limit on the Anthropic workspace.
  `hf` runs the local model.
- Turnstile: create a Managed widget for your domain; put the **site key** in `login.component.ts` and the **secret**
  here, and deploy both together. The visitor's IP is not sent to Cloudflare.
- No email or SMTP settings: there are no accounts. Stored fields: [../docs/privacy.md](../docs/privacy.md).

## 5. systemd
```bash
cd /home/aiuser/AtmicAcharyav2
cp deploy/acharya.service deploy/atmic-backup.service deploy/atmic-backup.timer /etc/systemd/system/
systemctl daemon-reload && systemctl enable --now acharya atmic-backup.timer
journalctl -u acharya -f          # wait for "Application startup complete"
curl -s http://127.0.0.1:8000/health
```

## 6. Logs (180 days)
```bash
cp deploy/logrotate-atmic /etc/logrotate.d/atmic && logrotate -d /etc/logrotate.d/atmic
tail -1 /var/log/nginx/atmic_access.log   # truncated IP, no user agent
tail -1 /var/log/nginx/atmic_abuse.log    # refused requests (403/429) only, with the agent
```
The database is purged daily by the app's sweep task.

## 7. Frontend
```bash
cd frontend && npm ci && npx ng build --configuration production      # your machine
rsync -av --delete --exclude '*.map' dist/frontend/browser/ root@SERVER:/home/aiuser/www/
ssh root@SERVER 'chown -R aiuser:aiuser /home/aiuser/www && chmod -R a+rX /home/aiuser/www'
```

## 8. nginx + TLS
The site file needs certificates that do not exist yet, so start with the port-80 block:
```bash
cd /home/aiuser/AtmicAcharyav2
cp deploy/nginx-http.conf /etc/nginx/conf.d/atmic-http.conf
cp deploy/atmic-security-headers.conf /etc/nginx/snippets/
rm -f /etc/nginx/sites-enabled/default
head -10 deploy/nginx-site.conf > /etc/nginx/sites-available/atmic
ln -sf /etc/nginx/sites-available/atmic /etc/nginx/sites-enabled/atmic
nginx -t && systemctl reload nginx
certbot certonly --webroot -w /home/aiuser/www -d example.org -d www.example.org
cp deploy/nginx-site.conf /etc/nginx/sites-available/atmic
nginx -t && systemctl reload nginx && certbot renew --dry-run
```
In `/etc/nginx/nginx.conf` (`http { }`) add `server_tokens off;` and remove any `ssl_protocols TLSv1 TLSv1.1`.
Always copy **both** nginx files together and run `nginx -t` before reloading.

## 9. Verify
- The site loads and answers a question.
- `curl -I` shows the security headers; `curl -A GPTBot https://...` returns 403.
- `/docs`, `/openapi.json`, `/x.map`, `/.env` fail (404/403); `ps -o user= -C uvicorn` prints `aiuser`.
- `systemctl list-timers | grep atmic` shows the 02:30 backup.

## Updating (as root)
| Change | Do |
|---|---|
| Backend code | `cd /home/aiuser/AtmicAcharyav2 && sudo -u aiuser git pull && systemctl restart acharya` |
| Frontend | step 7 |
| Data files | step 3, then restart |
| Secrets, answer model | edit `backend/.env`, restart |
| `requirements.txt` | `cd backend && sudo -u aiuser .venv/bin/pip install -r requirements.txt`, restart |
| Privacy notice | step 7 and `PRIVACY_NOTICE_VERSION`, restart; `GET /notice` must match the page |
| nginx | `git pull`, the `cp` lines of step 8, `nginx -t && systemctl reload nginx` |
| Logs | `journalctl -u acharya -f` |

## Back up the database
Use `.backup`, not `cp` (WAL mode): `sudo -u aiuser sqlite3 /home/aiuser/db/srm_app.db ".backup /home/aiuser/db/copy.db"`.
