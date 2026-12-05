# Local Apple Silicon Morning Runner

100% private daily job triage on macOS (Apple M4 16 GB) using zero cloud LLM tokens.

## Setup

1. Copy `.env.example` to `.env.local` in your private workspace and fill in:
   - `NORDIC_FEED_URL` (raw GitHub URL to `data/latest_jobs.json`)
   - `MLX_JOB_MODEL` (your Verda-distilled 4-bit MLX model folder or Hugging Face repo)
   - `TELEGRAM_BOT_TOKEN` & `TELEGRAM_CHAT_ID` (from `@BotFather` and `@userinfobot`)
   - Optional `GMAIL_ADDRESS` & `GMAIL_APP_PASSWORD` (read-only IMAP for LinkedIn Job Alerts)
2. Copy `CANDIDATE_RUBRIC.example.md` to your local gitignored `compact_rubric.md`.
3. Install `mlx-lm`:
   ```bash
   uv pip install mlx-lm
   ```
4. Test Telegram formatting without sending:
   ```bash
   python3 local_runner/telegram_digest.py --dry-run
   ```
5. Install the `launchd` wake agent from `local_runner/launchd/com.nordic-job-feed.morning-jobs.plist.template` into `~/Library/LaunchAgents/` (update `/PATH/TO/...` first) and load it with `launchctl load`.
