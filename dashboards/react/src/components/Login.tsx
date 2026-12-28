import { useState } from "react";
import { login } from "../api";
import type { TokenResponse } from "../api";

interface Props {
  onSignIn: (session: TokenResponse) => void;
}

export function Login({ onSignIn }: Props) {
  const [username, setUsername] = useState("analyst.demo");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!username.trim() || !password) {
      setError("Enter both username and password.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const session = await login(username.trim(), password);
      onSignIn(session);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="login">
      <form className="card" onSubmit={handleSubmit}>
        <h2>🛡️ FraudShield sign-in</h2>
        <input
          value={username}
          onChange={(e) => setUsername(e.target.value)}
          placeholder="Username"
          autoComplete="username"
          disabled={busy}
        />
        <input
          type="password"
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          placeholder="Password"
          autoComplete="current-password"
          disabled={busy}
        />
        {error && (
          <div style={{ color: "#9d1c1c", fontSize: "0.9rem" }}>{error}</div>
        )}
        <button type="submit" disabled={busy}>
          {busy ? "Signing in…" : "Sign in"}
        </button>
        <small style={{ color: "#5a6b7c" }}>
          Demo accounts: <code>analyst.demo</code> / <code>admin</code>
        </small>
      </form>
    </div>
  );
}
