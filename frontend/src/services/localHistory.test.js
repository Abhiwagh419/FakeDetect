import "fake-indexeddb/auto";
import { expect, test } from "vitest";
import * as history from "./localHistory";

const make = (i) => ({
  analysis_id: `a${i}`, filename: `Pic${i}.jpg`,
  timestamp: new Date(2026, 0, 1, 0, i).toISOString(),
  prediction: i % 2 ? "FAKE" : "REAL",
  fake_probability: i % 2 ? 90 : 10, real_probability: i % 2 ? 10 : 90,
  hash: { sha256: "x" }, image: { width: 1, height: 1, file_size_bytes: 1 },
});

test("keeps the newest 30, filters, summarises and deletes", async () => {
  for (let i = 0; i < 33; i++) await history.save(make(i), new Blob(["x"]));
  const rows = await history.list();
  expect(rows).toHaveLength(30);
  expect(rows[0].analysis_id).toBe("a32");
  expect(await history.list({ search: "pic32", prediction: "REAL" })).toHaveLength(1);
  const stats = await history.dashboard();
  expect(stats.fake_detected + stats.real_detected).toBe(30);
  await history.remove("a32");
  expect(await history.get("a32")).toBeUndefined();
});
