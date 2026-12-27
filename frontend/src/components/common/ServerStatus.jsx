import { useEffect, useState } from "react";

const API = import.meta.env.VITE_API_URL || "http://localhost:5000";

// live indicator: the free server sleeps, so show when it is ready
export default function ServerStatus() {
  const [online, setOnline] = useState(false);

  useEffect(() => {
    let timer;
    let stopped = false;
    const ping = () =>
      fetch(`${API}/api/health`)
        .then((r) => r.ok)
        .catch(() => false)
        .then((ok) => {
          if (stopped) return;
          setOnline(ok);
          if (!ok) timer = setTimeout(ping, 5000); // stop once it is awake
        });
    ping();
    return () => { stopped = true; clearTimeout(timer); };
  }, []);

  return (
    <div className={`server-status ${online ? "is-on" : ""}`} role="status">
      <span />
      {online ? "Detector ready" : "Waking the detector…"}
    </div>
  );
}
