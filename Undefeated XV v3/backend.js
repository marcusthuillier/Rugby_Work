// Thin wrapper around Supabase. Every function here degrades gracefully
// when no project is configured (config.js left blank) -- main.js checks
// isBackendConfigured() and falls back to localStorage itself, so this file
// never needs to know whether it's "the real backend" or "not set up yet."
(() => {
  "use strict";

  const cfg = window.SUPABASE_CONFIG || { url: "", anonKey: "" };
  const configured = Boolean(cfg.url && cfg.anonKey);

  // supabase-js is loaded via CDN in index.html (window.supabase). If the
  // CDN script failed to load (offline, blocked) this stays undefined and
  // isBackendConfigured() correctly reports "not usable."
  const client = configured && window.supabase
    ? window.supabase.createClient(cfg.url, cfg.anonKey)
    : null;

  function isBackendConfigured() {
    return Boolean(client);
  }

  // ---------- Auth ----------
  async function getSession() {
    if (!client) return null;
    const { data } = await client.auth.getSession();
    return data.session;
  }

  async function signInWithMagicLink(email) {
    if (!client) throw new Error("Backend not configured");
    const { error } = await client.auth.signInWithOtp({
      email,
      options: { emailRedirectTo: window.location.href },
    });
    if (error) throw error;
  }

  async function signOut() {
    if (!client) return;
    await client.auth.signOut();
  }

  function onAuthStateChange(callback) {
    if (!client) return () => {};
    const { data } = client.auth.onAuthStateChange((_event, session) => callback(session));
    return () => data.subscription.unsubscribe();
  }

  // ---------- Teams ----------
  async function remoteLoadTeams(userId) {
    const { data, error } = await client
      .from("teams")
      .select("id, name, elo, slots, matches, updated_at")
      .eq("user_id", userId)
      .order("updated_at", { ascending: false });
    if (error) throw error;
    // Reshape to the exact record shape main.js already works with
    // (savedAt as a millis timestamp, matching the localStorage version).
    return data.map((row) => ({
      id: row.id,
      name: row.name,
      elo: row.elo,
      slots: row.slots,
      matches: row.matches || [],
      savedAt: new Date(row.updated_at).getTime(),
    }));
  }

  async function remoteSaveTeam(userId, record) {
    const isNew = !record.id || record.id.startsWith("t_"); // "t_<timestamp>" is the old localStorage-style id
    const row = {
      user_id: userId,
      name: record.name,
      elo: record.elo,
      slots: record.slots,
      matches: record.matches,
      updated_at: new Date().toISOString(),
    };
    if (isNew) {
      const { data, error } = await client.from("teams").insert(row).select("id").single();
      if (error) throw error;
      return data.id; // caller replaces its local placeholder id with this real one
    }
    const { error } = await client.from("teams").update(row).eq("id", record.id).eq("user_id", userId);
    if (error) throw error;
    return record.id;
  }

  async function remoteDeleteTeam(userId, id) {
    const { error } = await client.from("teams").delete().eq("id", id).eq("user_id", userId);
    if (error) throw error;
  }

  // ---------- Daily Challenge ----------
  // The DB stores one row per user per day (see schema.sql); streak and
  // bestScore are never stored directly, they're derived fresh from the
  // rows every load -- no risk of a stored counter drifting from what
  // actually happened.
  function computeStreakFromHistory(history, todayKeyStr) {
    const days = Object.keys(history).sort().reverse(); // newest first
    if (days.length === 0) return 0;
    let streak = 0;
    let cursor = new Date(todayKeyStr);
    for (const key of days) {
      const entryDate = new Date(key);
      const diffDays = Math.round((cursor - entryDate) / 86400000);
      if (diffDays > 1) break;           // gap -- streak stops here
      if (!history[key].result?.won) break; // a loss/no-result breaks it too
      streak += 1;
      cursor = entryDate;
    }
    return streak;
  }

  async function remoteLoadDailyStore(userId, todayKeyStr) {
    const { data, error } = await client
      .from("daily_entries")
      .select("day_key, score, tiers, squad, opponent, result")
      .eq("user_id", userId)
      .order("day_key", { ascending: false });
    if (error) throw error;
    const history = {};
    let bestScore = 0;
    let lastPlayedDate = null;
    data.forEach((row) => {
      const key = row.day_key;
      history[key] = { score: row.score, tiers: row.tiers, squad: row.squad, opponent: row.opponent, result: row.result };
      bestScore = Math.max(bestScore, row.score);
      if (!lastPlayedDate || key > lastPlayedDate) lastPlayedDate = key;
    });
    return {
      streak: computeStreakFromHistory(history, todayKeyStr),
      lastPlayedDate,
      bestScore,
      history,
    };
  }

  async function remoteSaveDailyEntry(userId, dayKey, entry) {
    const row = {
      user_id: userId,
      day_key: dayKey,
      score: entry.score,
      tiers: entry.tiers,
      squad: entry.squad,
      opponent: entry.opponent || null,
      result: entry.result || null,
    };
    // upsert on the (user_id, day_key) unique constraint -- replays of the
    // same day (shouldn't happen via the UI, but defensively) just overwrite.
    const { error } = await client.from("daily_entries").upsert(row, { onConflict: "user_id,day_key" });
    if (error) throw error;
  }

  // ---------- Global leaderboard ----------
  async function remoteLoadPublicLeaderboard(limit = 100) {
    const { data, error } = await client
      .from("public_leaderboard")
      .select("id, name, elo, updated_at")
      .order("elo", { ascending: false })
      .limit(limit);
    if (error) throw error;
    return data;
  }

  window.UndefeatedBackend = {
    isBackendConfigured,
    getSession,
    signInWithMagicLink,
    signOut,
    onAuthStateChange,
    remoteLoadTeams,
    remoteSaveTeam,
    remoteDeleteTeam,
    remoteLoadDailyStore,
    remoteSaveDailyEntry,
    remoteLoadPublicLeaderboard,
  };
})();
