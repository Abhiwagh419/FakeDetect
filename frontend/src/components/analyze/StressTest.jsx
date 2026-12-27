import { useState } from "react";
import { stressTest } from "../../services/api";

export default function StressTest({ file }) {
  const [data, setData] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const run = async () => {
    setBusy(true);
    setError("");
    try {
      setData(await stressTest(file));
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="glass-panel p-5">
      <h3 className="font-display font-bold text-sm">Can this verdict be fooled?</h3>
      <p className="text-xs text-[var(--text-muted)] mt-1">
        Edit the picture 8 ways and see whether the answer changes.
      </p>

      {!data && (
        <button onClick={run} disabled={busy} className="hero-cta mt-4 text-sm">
          {busy ? "Testing…" : "Run stress test"}
        </button>
      )}
      {error && <p className="text-xs text-[var(--fake)] mt-3">{error}</p>}

      {data && (
        <div className="mt-4">
          <p className="font-display font-bold text-2xl">{data.stability}% stable</p>
          <p className="text-xs text-[var(--text-muted)] mb-3">
            Bars show the chance of AI-generated. A ✕ marks a flipped verdict.
          </p>
          {[{ name: "Unedited", fake_probability: data.original_fake_probability, same_verdict: true }, ...data.edits].map((e) => (
            <div key={e.name} className="stress-row">
              <span>{e.name}</span>
              <div>
                <i style={{ width: `${e.fake_probability}%`, background: e.fake_probability >= 50 ? "var(--fake)" : "var(--real)" }} />
              </div>
              <b>{Math.round(e.fake_probability)}% {e.same_verdict ? "" : "✕"}</b>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
