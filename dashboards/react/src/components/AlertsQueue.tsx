import type { AlertListItem } from "../types";

interface Props {
  items: AlertListItem[];
  selectedId: number | null;
  filters: { status: string; minScore: number };
  onFiltersChange: (next: { status: string; minScore: number }) => void;
  onSelect: (id: number) => void;
}

export function AlertsQueue({ items, selectedId, filters, onFiltersChange, onSelect }: Props) {
  return (
    <div className="card">
      <div className="filters">
        <h3 style={{ margin: 0, marginRight: "auto" }}>Alert queue</h3>
        <label>
          Status{" "}
          <select
            value={filters.status}
            onChange={(e) => onFiltersChange({ ...filters, status: e.target.value })}
          >
            {["Open", "Fraud", "False Alarm"].map((s) => (
              <option key={s} value={s}>{s}</option>
            ))}
          </select>
        </label>
        <label>
          Min score{" "}
          <input
            type="number"
            min={0}
            max={100}
            value={filters.minScore}
            onChange={(e) =>
              onFiltersChange({ ...filters, minScore: Number(e.target.value) || 0 })
            }
            style={{ width: 64, padding: 4, borderRadius: 6, border: "1px solid #cfd8e0" }}
          />
        </label>
      </div>

      {items.length === 0 ? (
        <div className="empty">No alerts match the current filters.</div>
      ) : (
        <table className="queue">
          <thead>
            <tr>
              <th>Alert</th>
              <th>Score</th>
              <th>Level</th>
              <th>Status</th>
              <th>Amount</th>
              <th>Merchant</th>
              <th>Card</th>
              <th>Timestamp (UTC)</th>
            </tr>
          </thead>
          <tbody>
            {items.map((i) => (
              <tr
                key={i.alert_id}
                className={i.alert_id === selectedId ? "selected" : ""}
                onClick={() => onSelect(i.alert_id)}
              >
                <td>#{i.alert_id}</td>
                <td className="score">{i.score}</td>
                <td><span className={`badge ${i.level}`}>{i.level}</span></td>
                <td><span className={`badge status-${i.status.replace(" ", "-")}`}>{i.status}</span></td>
                <td>${i.amount.toLocaleString()}</td>
                <td>{i.merchant}</td>
                <td>{i.card_id_masked}</td>
                <td>{i.trans_ts.replace("T", " ").replace("Z", "")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
