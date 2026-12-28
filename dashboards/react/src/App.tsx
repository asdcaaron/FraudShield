import { useCallback, useEffect, useState } from "react";
import { getStats, listAlerts, getAlert, patchAlert, clearToken } from "./api";
import type { TokenResponse } from "./api";
import { AuthError } from "./api";
import type { AlertListItem, AlertDetail, Stats } from "./types";
import { Login } from "./components/Login";
import { KpiBar } from "./components/KpiBar";
import { AlertsQueue } from "./components/AlertsQueue";
import { AlertDetailPanel } from "./components/AlertDetailPanel";
import { DispositionForm } from "./components/DispositionForm";

const REFRESH_MS = 5000;

type Session = Pick<TokenResponse, "username" | "role">;

export default function App() {
  const [session, setSession] = useState<Session | null>(null);
  const [stats, setStats] = useState<Stats | null>(null);
  const [items, setItems] = useState<AlertListItem[]>([]);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [detail, setDetail] = useState<AlertDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [filters, setFilters] = useState({ status: "Open", minScore: 70 });

  function signOut() {
    clearToken();
    setSession(null);
    setStats(null);
    setItems([]);
    setSelectedId(null);
    setDetail(null);
    setError(null);
  }

  function handleAuthError(e: unknown) {
    if (e instanceof AuthError) {
      signOut();
      setError("Session expired — please sign in again.");
    } else {
      setError(String(e));
    }
  }

  const refresh = useCallback(async () => {
    try {
      const [s, q] = await Promise.all([
        getStats(),
        listAlerts({ status: filters.status, min_score: filters.minScore, limit: 50 }),
      ]);
      setStats(s);
      setItems(q.items);
      setError(null);
    } catch (e) {
      handleAuthError(e);
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [filters]);

  useEffect(() => {
    if (!session) return;
    refresh();
    const timer = window.setInterval(refresh, REFRESH_MS);
    return () => window.clearInterval(timer);
  }, [session, refresh]);

  useEffect(() => {
    if (selectedId == null) { setDetail(null); return; }
    let cancelled = false;
    getAlert(selectedId)
      .then((d) => { if (!cancelled) setDetail(d); })
      .catch((e) => { if (!cancelled) handleAuthError(e); });
    return () => { cancelled = true; };
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedId, items]);

  if (!session) {
    return (
      <Login
        onSignIn={(tok) => setSession({ username: tok.username, role: tok.role })}
      />
    );
  }

  return (
    <div className="app">
      <header className="topbar">
        <h1>🛡️ FraudShield</h1>
        <span className="session">
          {session.username} · {session.role} ·{" "}
          <button className="ghost" onClick={signOut}>Sign out</button>
        </span>
      </header>

      {error && <div className="banner error">{error}</div>}

      {stats && <KpiBar stats={stats} />}

      <section className="layout">
        <AlertsQueue
          items={items}
          selectedId={selectedId}
          filters={filters}
          onFiltersChange={(next) => setFilters(next)}
          onSelect={(id) => setSelectedId(id)}
        />
        <div className="right-pane">
          {detail ? (
            <>
              <AlertDetailPanel detail={detail} />
              <DispositionForm
                detail={detail}
                onSubmit={async (status, notes) => {
                  await patchAlert(detail.alert_id, status, notes);
                  await refresh();
                  const updated = await getAlert(detail.alert_id);
                  setDetail(updated);
                }}
              />
            </>
          ) : (
            <div className="empty">Select an alert from the queue to investigate.</div>
          )}
        </div>
      </section>
    </div>
  );
}
