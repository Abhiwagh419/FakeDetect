// History lives in the browser (IndexedDB), so it survives server restarts.
const STORE = "items";
const KEEP = 30;

function openDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open("fakedetect", 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE, { keyPath: "id" });
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function run(mode, action) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, mode);
    const req = action(tx.objectStore(STORE));
    tx.oncomplete = () => { db.close(); resolve(req.result); };
    tx.onabort = tx.onerror = () => { db.close(); reject(tx.error); };
  });
}

async function all() {
  const items = await run("readonly", (s) => s.getAll());
  return items.sort((a, b) => b.data.timestamp.localeCompare(a.data.timestamp));
}

export const get = (id) => run("readonly", (s) => s.get(id));
export const remove = (id) => run("readwrite", (s) => s.delete(id));

export async function save(data, file) {
  await run("readwrite", (s) => s.put({ id: data.analysis_id, data, file }));
  for (const old of (await all()).slice(KEEP)) await remove(old.id);
}

const summary = ({ data }) => ({
  analysis_id: data.analysis_id,
  filename: data.filename,
  timestamp: data.timestamp,
  prediction: data.prediction,
  fake_probability: data.fake_probability,
  real_probability: data.real_probability,
  sha256: data.hash.sha256,
  width: data.image.width,
  height: data.image.height,
  file_size_bytes: data.image.file_size_bytes,
  report_available: false,
});

export async function list({ prediction, search, limit = 200 } = {}) {
  return (await all())
    .map(summary)
    .filter((r) => !prediction || r.prediction === prediction)
    .filter((r) => !search || r.filename.toLowerCase().includes(search.toLowerCase()))
    .slice(0, limit);
}

export async function dashboard() {
  const rows = await list();
  const fake = rows.filter((r) => r.prediction === "FAKE").length;
  const sum = rows.reduce((t, r) => t + Math.max(r.fake_probability, r.real_probability), 0);
  const days = {};
  for (const r of [...rows].reverse()) {
    const day = r.timestamp.slice(0, 10);
    const key = `${day}|${r.prediction}`;
    days[key] ??= { day, prediction: r.prediction, c: 0 };
    days[key].c += 1;
  }
  return {
    total_analyses: rows.length,
    fake_detected: fake,
    real_detected: rows.length - fake,
    average_model_probability: rows.length ? Math.round((sum / rows.length) * 100) / 100 : 0,
    recent: rows.slice(0, 10),
    timeline: Object.values(days),
  };
}
