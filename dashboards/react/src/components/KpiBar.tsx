import type { Stats } from "../types";

export function KpiBar({ stats }: { stats: Stats }) {
  const cards: Array<[string, string]> = [
    ["Scored (last 24h)", stats.scored_last_24h.toLocaleString()],
    ["Open high-risk alerts", String(stats.open_alerts)],
    ["Confirmed fraud", String(stats.confirmed_fraud)],
    ["False alarms", String(stats.false_alarms)],
    ["False alarm rate", `${(stats.false_alarm_rate * 100).toFixed(1)}%`],
  ];
  return (
    <div className="kpis">
      {cards.map(([label, value]) => (
        <div className="kpi" key={label}>
          <div className="label">{label}</div>
          <div className="value">{value}</div>
        </div>
      ))}
    </div>
  );
}
