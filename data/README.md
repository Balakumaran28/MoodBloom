# MoodBloom Data Directory

This directory stores local runtime data created automatically when MoodBloom runs:

- `moodbloom.db` (created automatically at startup, gitignored): Local SQLite database storing:
  - `users` (username & salted PBKDF2-SHA256 password hash)
  - `user_emotion_readings` (per-user text, vision, and aggregated emotion readings)
  - `sessions`, `predictions`, `fused_signals`, `negative_scores`, `app_settings`
  - `plant_state`, `emotional_growth_history`, `plant_events`
- `emotion_log.log` (created at runtime, gitignored): Append-only 1-minute cumulative emotion summary log.
- **Privacy Guarantee**: Raw typed text is processed in memory only and is **never** persisted to disk.
