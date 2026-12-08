# Sea alerts

Multi-model wind/wave forecast (Open-Meteo) → activity windows (kite, spearfishing, boat fishing) → phone push (ntfy) + subscribable calendar.

## Setup
1. Public GitHub repo with these files (public so the calendar URL works without login; nothing secret is in the files).
2. Repo → Settings → Secrets and variables → Actions → secret `NTFY_TOPIC` = a random topic name.
3. Actions → `forecast` → **Run workflow** once.
4. Phone: install the **ntfy** app → subscribe to the same topic.
5. iPhone calendar: open `webcal://raw.githubusercontent.com/<user>/<repo>/main/calendar.ics` → Subscribe.

## Tuning
All thresholds, spots and models are in `config.yaml`.
Log real kite sessions in `sessions.yaml`: the daily calibration records what the station measured during each one (`calibration.json` → `sessions`).

## Test
`python -m pytest tests`
