import { useState } from "react";
import type { AlertDetail } from "../types";

interface Props {
  detail: AlertDetail;
  onSubmit: (status: "Fraud" | "False Alarm", notes: string | null) => Promise<void>;
}

export function DispositionForm({ detail, onSubmit }: Props) {
  const [status, setStatus] = useState<"Fraud" | "False Alarm">("Fraud");
  const [notes, setNotes] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (detail.status !== "Open") {
    return (
      <div className="card" style={{ marginTop: 12 }}>
        Resolved as <strong>{detail.status}</strong>. Notes: {detail.notes ?? "(none)"}
      </div>
    );
  }

  return (
    <div className="card disposition" style={{ marginTop: 12 }}>
      <select value={status} onChange={(e) => setStatus(e.target.value as "Fraud" | "False Alarm")}>
        <option value="Fraud">Mark as Fraud</option>
        <option value="False Alarm">Mark as False Alarm</option>
      </select>
      <textarea
        value={notes}
        onChange={(e) => setNotes(e.target.value)}
        placeholder="Investigator notes (optional)"
      />
      <button
        disabled={busy}
        onClick={async () => {
          setBusy(true);
          setError(null);
          try {
            await onSubmit(status, notes.trim() ? notes.trim() : null);
          } catch (e) {
            setError(String(e));
          } finally {
            setBusy(false);
          }
        }}
      >
        {busy ? "Submitting…" : "Submit disposition"}
      </button>
      {error && <span style={{ color: "#9d1c1c" }}>{error}</span>}
    </div>
  );
}
