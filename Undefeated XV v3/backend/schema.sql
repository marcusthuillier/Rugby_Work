-- Undefeated XV v3 — Supabase schema
-- Run this once in the Supabase SQL editor (Project -> SQL Editor -> New query)
-- on a fresh project. Auth (auth.users) is provided by Supabase itself —
-- nothing to create there.

create table if not exists teams (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  name text not null,
  elo integer not null,
  slots jsonb not null,      -- the 15-player squad, same shape as client-side `slots`
  matches jsonb not null default '[]'::jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index if not exists teams_user_id_idx on teams(user_id);

create table if not exists daily_entries (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  day_key date not null,          -- one row per user per calendar day
  score integer not null,
  tiers jsonb not null,
  squad jsonb not null,
  opponent jsonb,
  result jsonb,
  created_at timestamptz not null default now(),
  unique (user_id, day_key)
);

create index if not exists daily_entries_user_id_idx on daily_entries(user_id);

-- Row-level security: every row is only ever readable/writable by the user
-- who owns it. The anon key ships in client-side JS, so RLS is what
-- actually enforces "your team" vs "everyone's team" — not optional.
alter table teams enable row level security;
alter table daily_entries enable row level security;

create policy "Users manage their own teams"
  on teams for all
  using (auth.uid() = user_id)
  with check (auth.uid() = user_id);

create policy "Users manage their own daily entries"
  on daily_entries for all
  using (auth.uid() = user_id)
  with check (auth.uid() = user_id);

-- Global leaderboard: a public, read-only view of team name/elo/nation-mix
-- (never squad detail, never anything tied back to an email) so anyone can
-- see the real cross-user ranking without exposing account data.
create or replace view public_leaderboard as
  select
    t.id,
    t.name,
    t.elo,
    t.updated_at
  from teams t
  order by t.elo desc;

grant select on public_leaderboard to anon, authenticated;
