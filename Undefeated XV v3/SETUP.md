# Backend setup

The app runs fully without this — `config.js` ships with blank keys, and
every save/load falls back to `localStorage`, identical to v2. This is only
needed to turn on accounts, cross-device sync, and the real cross-user
leaderboard.

## 1. Create a Supabase project

1. Go to [supabase.com](https://supabase.com), sign up (free tier, no card
   required), and create a new project.
2. Wait for it to finish provisioning (a couple of minutes).

## 2. Run the schema

1. In the project dashboard: **SQL Editor** → **New query**.
2. Paste in the entire contents of `backend/schema.sql` from this folder.
3. Run it. This creates the `teams` and `daily_entries` tables, row-level
   security policies (so users can only ever read/write their own rows),
   and the `public_leaderboard` view the global leaderboard reads from.

## 3. Get your API keys

**Project Settings → API**. You need two values:

- **Project URL** (looks like `https://xxxxx.supabase.co`)
- **anon / public key** (a long JWT string — this is safe to ship in
  client-side code; it only grants what the RLS policies in step 2 allow)

## 4. Paste them into `config.js`

```js
window.SUPABASE_CONFIG = {
  url: "https://xxxxx.supabase.co",
  anonKey: "eyJ...",
};
```

## 5. Enable email auth (usually on by default)

**Authentication → Providers → Email** should already be enabled with
"Confirm email" and magic-link sign-in on. No extra setup needed unless
you've changed defaults.

## 6. Reload the app

That's it — the account bar on the home screen will now show a working
"Sign in" button, saved teams and Daily Challenge streaks persist to the
database instead of `localStorage`, and the World Ranking screen gains a
second section showing the real cross-user leaderboard.

## Notes

- **Local dev / production URLs:** magic links redirect back to whatever
  URL the sign-in request was sent from (`window.location.href` at the
  time). If you later deploy this somewhere, Supabase's **Authentication →
  URL Configuration** needs that deployed URL added to the allow list, or
  the redirect will fail.
- **Nothing here touches `Undefeated XV v2`.** This is a separate copy —
  the working prototype used in the pitch decks is untouched.
