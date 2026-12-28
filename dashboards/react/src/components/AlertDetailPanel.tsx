import type { AlertDetail } from "../types";

export function AlertDetailPanel({ detail }: { detail: AlertDetail }) {
  return (
    <div className="card">
      <h3 style={{ marginTop: 0 }}>
        Transaction #{detail.transaction_id}{" "}
        <span className={`badge ${detail.level}`}>{detail.level}</span>{" "}
        <span className={`badge status-${detail.status.replace(" ", "-")}`}>{detail.status}</span>
      </h3>

      <div className="meter">
        <div style={{ width: `${detail.score}%` }} />
      </div>
      <strong>Risk score {detail.score} / 100</strong>

      <table className="queue" style={{ margin: "12px 0" }}>
        <tbody>
          <tr><td>Card</td><td>{detail.card_id_masked}</td></tr>
          <tr><td>Amount</td><td>${detail.amount.toLocaleString()}</td></tr>
          <tr><td>Merchant</td><td>{detail.merchant} ({detail.category})</td></tr>
          <tr><td>Model</td><td>{detail.model_version}</td></tr>
          <tr><td>Reviewed at</td><td>{detail.reviewed_at ?? "-"}</td></tr>
        </tbody>
      </table>

      <h4>Trigger reasons</h4>
      <ul className="reasons">
        {detail.reasons.map((r) => (
          <li key={r} className={r.startsWith("RULE:") ? "rule" : ""}>{r}</li>
        ))}
      </ul>

      <h4>Feature values</h4>
      <div className="features">
        {Object.entries(detail.features).map(([k, v]) => (
          <div key={k}>
            <strong>{k}</strong>: {typeof v === "number" ? v.toFixed(3) : String(v)}
          </div>
        ))}
      </div>
    </div>
  );
}
