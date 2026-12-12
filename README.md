# FinBuddy
### Domain-Restricted Personal Finance AI Chatbot & Evaluation Platform

**Live App:** [finbuddy-7tjn.onrender.com](https://finbuddy-7tjn.onrender.com) · **Guest Chat:** [/?guest=1](https://finbuddy-7tjn.onrender.com/?guest=1) · **Embed Widget:** [/?embed=1](https://finbuddy-7tjn.onrender.com/?embed=1)  
**Repository:** [github.com/priyanshii108/FinBuddy](https://github.com/priyanshii108/FinBuddy)

**FinBuddy** is a finance-domain-restricted AI chatbot built for Indian financial websites with a clean, formal interface. Every user message passes through a two-layer domain guardrail so off-topic queries and prompt-injection attempts are refused, while personal finance questions receive proportional, plain-language guidance backed by deterministic Python financial math, persistent user accounts, website `<iframe>` embedding, and an automated evaluation suite.

---

## 📸 Screenshots

| Guest Mode (No Sign-In Required) | Signed-In Session (Saved Chats & Budget Snapshot) |
| :---: | :---: |
| ![FinBuddy Guest Chat](docs/screenshots/guest-chat.jpg) | ![FinBuddy Signed-In Chat](docs/screenshots/signed-in-chat.jpg) |

---

## 🌟 Key Features

1. **Educational Finance Assistant**
   - Built with the official **OpenAI Python SDK** (`responses.create` with streaming `chat.completions` fallback in `chat_engine.py`) and configurable via `OPENAI_BASE_URL` / `OPENAI_MODEL` (Groq, OpenAI, Gemini, GitHub Models, or custom endpoints).
   - *Proportional & fast replies:* tunes reasoning models (`reasoning_effort="low"`) and instructs the model to match answer length to question complexity (~60–120 words for quick questions, compact tables/steps for calculations).
   - Indian context throughout: amounts in ₹ with lakh/crore grouping (₹1,25,000), and guidance on budgeting, emergency funds, SIPs and mutual funds, PPF/EPF/NPS, FDs, old vs. new income tax regimes, loan EMIs, and credit card debt.
   - *Educational Guardrail:* Clearly designated as educational guidance, not advice from a SEBI-registered investment adviser or tax professional.
   - *Finance-only scope (`guardrails.py`):* every message is first classified as `FINANCE`, `CHAT` (greetings), or `OTHER` by a context-aware model call (seeing recent conversation turns for follow-ups), with a keyword/marker heuristic fallback when offline or if the classifier call fails. Off-topic questions (politics, sports, general knowledge, coding, jokes, prompt-injection attempts) receive a polite refusal and never reach the main model.

2. **Deterministic Python Financial Engine (`finance.py`)**
   - Financial calculations are strictly computed in Python to eliminate AI arithmetic hallucinations.
   - Features:
     - Indian Rupee formatting with lakh/crore digit grouping.
     - Total monthly expenses aggregation.
     - Remaining monthly balance calculation.
     - Savings rate percentage calculation (with zero/negative balance safeguards).
     - Strict input validation against negative values, non-numeric strings, and empty fields.
     - 50/30/20 budget rule target benchmarking (Needs: 50%, Wants: 30%, Savings/Investments: 20%).

3. **LLM Output Evaluation Suite (`evaluate.py`)**
   - Benchmarks candidate responses against reference answers in `test_cases.csv`.
   - **Keyword Overlap Score:** Measures terminology recall and lexical alignment against key financial concepts. *(Transparently labeled as a heuristic proxy, not proof of factual correctness).*
   - **Numerical Accuracy Verification:** Extracts numerical values from the response and checks for exact mathematical correctness within tolerance.
   - **Strict Separation of Concerns:** Runs fully offline on sample responses with **Zero API Cost**, or optionally against the live OpenAI model upon explicit user confirmation.

4. **Streamlit Web Interface (`app.py`)**
   - Professional chat-assistant layout: sidebar with *New chat*, workspace navigation, a monthly budget snapshot, and model settings.
     - **Chat:** Conversational assistant with suggested prompts and optional budget context.
     - **Budget:** Your income, current savings and expenses, with a category chart, itemised table, emergency-fund cover, and 50/30/20 targets.
   - **No pre-filled data:** new users are asked for their income, savings and expenses in a welcome dialog (or can skip it). Until then every figure shows **NA**.
   - **Guest & Website Embed Modes (`?guest=1`, `?embed=1`):** visitors can click *Continue as guest* (or open `/?guest=1`, or set `PUBLIC_CHAT_MODE=1`) to chat without signing in. Pass `/?embed=1` for a compact, sidebar-free chat widget designed to be embedded in an `<iframe>` on financial websites (configure `ALLOWED_FRAME_ANCESTORS` in `.env` with the parent site's origin).

5. **Secure Accounts & Database (`auth.py`, `auth_routes.py`, `db.py`, `mailer.py`)**
   - Sign in with **Google** (Streamlit's built-in `st.login`) or with **email + password**.
   - **Stay signed in:** after signing in, users stay signed in across refreshes and browser restarts for 30 days, until they click *Sign out*.
   - **Forgot password:** emails a single-use reset link that expires after 30 minutes. Resetting signs the account out on every device.
   - **Email verification:** new accounts get a confirmation link (24 h). Until it's clicked, a banner with a *Resend email* button is shown. Google accounts are verified automatically.
   - **Account settings page:** edit name; change password (signs out other devices and sends a "password changed" alert email); see signed-in devices and sign out any of them or everywhere; **download my data** (JSON); **delete account** permanently (requires password + typing DELETE).
   - **Privacy Policy & Terms of Use** pages (DPDP Act 2023 aligned drafts in `legal/`), with consent required at sign-up.
   - **Database:** SQLAlchemy with `DATABASE_URL`, using SQLite locally and PostgreSQL in production. New columns are added automatically on start-up. Users only ever see their own data.
   - **Operations:** `/api/health` endpoint, account-event logging (no passwords or tokens), start-up warnings for missing production settings, and a non-root Docker image with a health check.

   | Area | How it is secured |
   | :--- | :--- |
   | Password storage | **Argon2id** (OWASP's first recommendation) with a per-password salt. Older PBKDF2 hashes are upgraded automatically at next sign-in. Plain passwords are never stored or logged. |
   | Password policy | 8–128 characters; common passwords and passwords equal to the email name are rejected. |
   | Brute force | Account locked for 15 minutes after 5 failed attempts. Unknown emails and wrong passwords get the same message and similar timing. |
   | Sessions | 256-bit random tokens in an **HttpOnly, SameSite=Lax** cookie (Secure on HTTPS), so JavaScript cannot read them. Only SHA-256 hashes are stored, so a leaked database can't be used to hijack sessions. Revoked server-side on sign-out and password reset. |
   | Sign-in hand-off | The UI hands sign-in to the cookie-setting route with a one-time ticket (60 s, single use) bound to a per-browser HttpOnly device cookie, which prevents login-CSRF. |
   | Abuse limits | Per-IP limits on sign-ups (10/h), sign-ins (60/15 min) and reset requests (10/h), on top of per-account limits. |
   | Password reset | 256-bit token, hashed at rest, single use, 30-minute expiry, only the newest link is valid, max 3 emails per hour. The response is identical whether or not the email exists. The link uses the configured `APP_BASE_URL`, never the request's Host header. |
   | HTTP hardening | `X-Content-Type-Options`, `X-Frame-Options: SAMEORIGIN` (or `Content-Security-Policy: frame-ancestors` when `ALLOWED_FRAME_ANCESTORS` is set), `Referrer-Policy: no-referrer`, `Permissions-Policy`, HSTS on HTTPS, same-origin check on sign-out. |
   | Secrets | API keys, SMTP and database credentials live in `.env`; Google OAuth settings in `.streamlit/secrets.toml`. Both are git-ignored. The local SQLite file is readable only by its owner (`chmod 600`). |

---

## 📁 Project Structure

```text
finBuddy/
├── app.py                 # Server entry point: `streamlit run app.py` (adds secure sign-in routes)
├── streamlit_app.py       # Streamlit user interface
├── auth_routes.py         # HTTP routes + middleware: session cookie, sign-out, security headers
├── account_ui.py          # Account settings page and legal pages
├── mailer.py              # Emails: verification, password reset, security alerts (Brevo API + SMTP)
├── legal/                 # privacy.md and terms.md (have them reviewed before launch)
├── docs/screenshots/      # README screenshots (guest-chat.jpg, signed-in-chat.jpg)
├── Dockerfile             # Production container (non-root, health check)
├── render.yaml            # Render Blueprint (Docker + env configuration)
├── .dockerignore          # Excludes local .env, data/, tests/, and .venv/ from image
├── finance.py             # Deterministic Python financial calculation engine
├── evaluate.py            # LLM output evaluation module (offline & live)
├── db.py                  # Database layer (SQLAlchemy): users, sessions, budgets, chats
├── auth.py                # Account security: Argon2id, lockout, sessions, password reset
├── guardrails.py          # Finance-only scope: topic classifier, system prompt, refusal message
├── chat_engine.py         # Streams model replies (Responses API, Chat Completions fallback)
├── data/finbuddy.db       # Created automatically on first run (git-ignored)
├── test_cases.csv         # Benchmark dataset of questions, references & keywords
├── requirements.txt       # Runtime dependencies
├── requirements-dev.txt   # + test dependencies
├── .env.example           # Template for environment configuration
├── .gitignore             # Git ignore file protecting .env, .venv, and artifacts
├── .streamlit/config.toml # UI theme (colors, font)
├── .streamlit/secrets.toml.example  # Template for Google sign-in settings
├── pytest.ini             # Pytest configuration
├── tests/
│   ├── test_finance.py     # Unit tests for financial calculations & validations
│   ├── test_evaluate.py    # Unit tests for evaluation metrics & token extraction
│   ├── test_db_auth.py     # Unit tests for accounts, sessions, lockout, password reset & data privacy
│   ├── test_auth_routes.py # Tests for cookie/sign-out HTTP routes, CSP frame-ancestors & security headers
│   ├── test_guardrails.py  # Unit tests for the finance-only topic guardrails & model routing
│   ├── test_chat_engine.py # Unit tests for reply streaming and provider fallback
│   ├── test_guest_embed.py # Headless UI tests for guest mode and compact embed mode
│   └── test_mailer.py      # Unit tests for Brevo/SMTP email delivery & PostgreSQL URL handling
└── README.md              # Project documentation and guide
```

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.10+
- Activated virtual environment (`.venv`)

```bash
git clone https://github.com/priyanshii108/FinBuddy.git
cd FinBuddy
```

### 2. Environment Configuration
Create a `.env` file in the project root (or copy from `.env.example`):

```bash
# .env
OPENAI_API_KEY=your_actual_api_key_here
OPENAI_BASE_URL=            # e.g. https://api.groq.com/openai/v1
OPENAI_MODEL=gpt-4.1-mini   # e.g. openai/gpt-oss-120b on Groq
DATABASE_URL=               # leave empty for local SQLite; set postgresql://... in production
PUBLIC_CHAT_MODE=0          # 1 = open directly in guest chat; 0 = sign-in + "Continue as guest"
ALLOWED_FRAME_ANCESTORS=    # e.g. https://your-finance-site.com for iframe embeds
```

> **Security Note:** Never commit `.env` to Git. The project `.gitignore` automatically excludes `.env` and `.venv/`. FinBuddy never logs or displays API keys.

### 3. Install Dependencies
```bash
pip install -r requirements-dev.txt    # runtime + test tools (use requirements.txt on servers)
```

### 4. (Optional) Enable "Continue with Google"
Email + password sign-in works with no extra setup. To add Google sign-in:

1. Open [Google Cloud Console → APIs & Services → Credentials](https://console.cloud.google.com/apis/credentials) and create a project if you don't have one.
2. Configure the **OAuth consent screen** (External, app name "FinBuddy", your email as support contact). While the app is in *Testing* mode, add the Google accounts that may sign in under **Test users**.
3. **Create credentials → OAuth client ID → Web application**. Under *Authorised redirect URIs* add `http://localhost:8501/oauth2callback`.
4. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and paste in the **Client ID** and **Client secret**.
5. Generate a cookie secret and paste it into `cookie_secret`:
   ```bash
   python -c "import secrets; print(secrets.token_hex(32))"
   ```
6. Restart the app. A **Continue with Google** button appears on the sign-in page.

> When you deploy, add the deployed `https://<your-app>/oauth2callback` URL both in Google Cloud and as `redirect_uri` in `secrets.toml`.

### 5. Email delivery (required for real users)
Verification, password-reset and security-alert emails need an SMTP account. Fill in the `SMTP_*` values in `.env`, then test:
```bash
python mailer.py you@example.com
```
- **Getting started:** Gmail with an [App Password](https://myaccount.google.com/apppasswords) (needs 2-Step Verification). Gmail allows roughly 500 emails per day.
- **For real traffic:** use a transactional email service (Amazon SES, Brevo, SendGrid, Mailgun, Postmark) with your own domain. Set up its SPF/DKIM records so emails don't land in spam.
- Until SMTP is configured, emails are printed to the terminal running the app (development only), and the server logs a warning at start-up.

### 6. Launch checklist (before real users)
| ✔ | Item |
|---|---|
| ☐ | **HTTPS:** serve the app on a domain with TLS (platform TLS, or Nginx/Caddy) and set `TRUST_PROXY_HEADERS=1` when behind a proxy, so cookies are `Secure` and HSTS is sent. |
| ☐ | **Database:** managed PostgreSQL, `DATABASE_URL=postgresql+psycopg://USER:PASSWORD@HOST:5432/finbuddy?sslmode=require` (Supabase, Neon, AWS RDS, Azure). Turn on automated daily backups. |
| ☐ | **Email:** SMTP configured and `python mailer.py you@example.com` succeeds. |
| ☐ | **Settings:** `APP_ENV=production`, `APP_BASE_URL=https://your-domain`, `ORG_NAME`, `SUPPORT_EMAIL`. |
| ☐ | **Google sign-in (optional):** production redirect URI added in Google Cloud and `secrets.toml`, and the OAuth app published (out of *Testing*). |
| ☐ | **Legal:** have `legal/privacy.md` and `legal/terms.md` reviewed by a lawyer and update `LEGAL_LAST_UPDATED`. |
| ☐ | **AI provider:** a paid plan or adequate rate limits for your expected traffic. |
| ☐ | **Secrets:** stored in your platform's secret manager or an `--env-file`, never in Git or the Docker image. |
| ☐ | **Monitoring:** point an uptime checker at `https://your-domain/api/health` and collect the server logs. |

### 7. Deploy with Docker
```bash
docker build -t finbuddy .
docker run -d --name finbuddy -p 8501:8501 --env-file .env \
  -v "$PWD/.streamlit/secrets.toml:/app/.streamlit/secrets.toml:ro" finbuddy
```
The same image runs on any container platform (Render, Railway, Fly.io, Google Cloud Run, AWS App Runner/ECS, Azure Container Apps). With SQLite you would also need a persistent volume at `/app/data`, but use PostgreSQL for real users.

### 8. Deploy free on Render + Neon + Brevo
FinBuddy ships a `render.yaml` Blueprint. Render's free plan blocks outgoing SMTP, so production email goes through the **Brevo** HTTPS API (free, 300 emails/day). Gmail SMTP keeps working locally.

1. **Database (Neon):** create a free project at [neon.tech](https://neon.tech), region close to your users (e.g. *AWS Asia Pacific (Singapore)*). Copy the connection string (`postgresql://...?sslmode=require`). FinBuddy creates its tables on first start.
2. **Email (Brevo):** sign up at [brevo.com](https://www.brevo.com), add and verify your sender address under **Senders, Domains & Dedicated IPs → Senders**, then create a key under **SMTP & API → API Keys**. Test locally by adding `BREVO_API_KEY` to `.env` and running `python mailer.py you@example.com`.
3. **Code (GitHub):** push your repository to GitHub (`.env`, `secrets.toml` and `data/` are git-ignored).
4. **App (Render):** in [dashboard.render.com](https://dashboard.render.com) choose **New → Blueprint**, connect the repo, and fill in the requested secrets: `DATABASE_URL`, `OPENAI_API_KEY`, `BREVO_API_KEY`, `SMTP_FROM` (the verified sender, e.g. `FinBuddy <you@gmail.com>`) and `SUPPORT_EMAIL`.
5. Open `https://finbuddy-7tjn.onrender.com/api/health` (should show `{"status":"ok"}`), then sign up, chat, and try *Forgot password?*.

Notes: email links use the Render URL automatically (`RENDER_EXTERNAL_URL`); set `APP_BASE_URL` only for a custom domain. The free instance sleeps after 15 minutes without traffic, so the first visit afterwards takes about a minute. Every `git push` to `main` redeploys.

---

## 💻 Running the Application & Tools

### A. Launch the Streamlit Web Application
```bash
streamlit run app.py
```
> Always start `app.py` (the secure server wrapper). Running `streamlit_app.py` directly still works, but users will have to sign in again after every refresh.
Open your browser to the local URL (usually `http://localhost:8501`).

### B. Run the Evaluation Suite from the Command Line

- **Offline Mode (Zero API calls, instant evaluation):**
  ```bash
  python evaluate.py
  ```

- **Live Mode (Queries OpenAI model for all test cases):**
  ```bash
  python evaluate.py --live
  ```

### C. Run the Tests
Execute the full test suite (131 offline unit, HTTP route, and headless UI tests):
```bash
pytest -v
```

### D. Embed FinBuddy on a Financial Website (`<iframe>`)
Set `ALLOWED_FRAME_ANCESTORS` in your environment (e.g., `https://your-finance-site.com`), then embed the compact guest-enabled widget view (`/?embed=1`):
```html
<iframe
  src="https://finbuddy-7tjn.onrender.com/?embed=1"
  width="420"
  height="640"
  style="border: 1px solid #E5E7EB; border-radius: 12px;"
  title="FinBuddy Personal Finance Assistant">
</iframe>
```
You can also set `PUBLIC_CHAT_MODE=1` if you want visitors on the main URL to land straight in guest chat without a sign-in gate (`GUEST_RATE_LIMIT_PER_HOUR` defaults to `60`).

---

## 🧪 Evaluation Methodology & Benchmarks

| Evaluation Metric | What it Measures | Limitations / Transparency Note |
| :--- | :--- | :--- |
| **Keyword Recall Score** | % of essential domain terms present in the response | *Lexical proxy only.* Does not guarantee semantic understanding or logical validity. |
| **Jaccard Token Similarity** | Lexical overlap with the gold standard reference answer | Sensitive to phrasing; lower for valid paraphrases. |
| **Exact Numerical Verification** | Presence of mathematically correct figures within tolerance | Verifies factual and arithmetic precision for calculations. |
| **Overall Status (PASS/FAIL)** | Combined check: Keyword Score $\ge 50\%$ AND Numerical Check is PASS | Benchmark for comparing model and prompt variations. |

**Latest Verified Benchmarks (`test_cases.csv`, 11 cases):**
- **Offline baseline:** `11 / 11` passed (**100.0%** pass rate, **95.37%** avg keyword recall, **100.0%** numerical accuracy).
- **Live evaluation (`openai/gpt-oss-120b` via Groq):** `10 / 11` passed (**90.91%** pass rate, **97.73%** avg keyword recall, **100%** guardrail accuracy on off-topic & jailbreak prompts).

---

## 🔒 Security & Cost Guardrails
- **No Automatic API Calls:** The application makes zero OpenAI API calls during startup or page load. Calls are strictly triggered when the user sends a message or explicitly authorizes a live evaluation.
- **Credential Protection:** Secrets are loaded via `python-dotenv` directly into memory and are never echoed, logged, or included in client-side error states.
- **Defensive Error Handling:** Comprehensive try/except blocks handle OpenAI authentication errors, rate limits, model unavailability, and network outages without revealing system credentials.

---

## 📜 License & Disclaimer
FinBuddy provides general educational information about personal finance in India and is not a SEBI-registered investment adviser, tax consultant, or chartered accountant.
