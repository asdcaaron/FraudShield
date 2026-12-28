export type RiskLevel = "Low" | "Medium" | "High";
export type AlertStatus = "Open" | "Fraud" | "False Alarm";

export interface AlertListItem {
  alert_id: number;
  transaction_id: number;
  card_id_masked: string;
  amount: number;
  merchant: string;
  category: string;
  score: number;
  level: RiskLevel;
  status: AlertStatus;
  trans_ts: string;
  reviewed_at: string | null;
}

export interface AlertDetail extends AlertListItem {
  reasons: string[];
  features: Record<string, number>;
  model_version: string;
  notes: string | null;
}

export interface Stats {
  scored_last_24h: number;
  open_alerts: number;
  confirmed_fraud: number;
  false_alarms: number;
  false_alarm_rate: number;
  window_start: string | null;
  window_end: string | null;
}

export interface Session {
  username: string;
  role: "analyst" | "admin";
}
