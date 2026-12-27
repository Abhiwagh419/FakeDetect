import { useEffect, useRef } from "react";
import { Link } from "react-router-dom";

// A field of "pixels" with a forensic lens that follows the pointer.
export default function Hero() {
  const ref = useRef(null);

  useEffect(() => {
    const canvas = ref.current;
    const box = canvas.parentElement;
    const ctx = canvas.getContext("2d");
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let pointer = null;
    let ripple = null;
    let frame;

    const move = (e) => {
      const r = box.getBoundingClientRect();
      pointer = { x: e.clientX - r.left, y: e.clientY - r.top };
    };
    const leave = () => { pointer = null; };
    const click = (e) => { move(e); ripple = { ...pointer, at: performance.now() }; };
    box.addEventListener("pointermove", move);
    box.addEventListener("pointerleave", leave);
    box.addEventListener("pointerdown", click);

    const draw = (t) => {
      const w = box.clientWidth, h = box.clientHeight;
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      const lens = pointer || { x: w * (0.72 + 0.16 * Math.sin(t / 1700)), y: h * (0.5 + 0.3 * Math.cos(t / 1300)) };
      const wave = ripple ? (t - ripple.at) * 0.5 : 0;
      ctx.clearRect(0, 0, w, h);
      for (let x = 0; x < w; x += 18) {
        for (let y = 0; y < h; y += 18) {
          const near = Math.max(0, 1 - Math.hypot(x - lens.x, y - lens.y) / 130);
          const hit = ripple && Math.abs(Math.hypot(x - ripple.x, y - ripple.y) - wave) < 22;
          const flicker = 0.5 + 0.5 * Math.sin(t / 600 + x * 0.13 + y * 0.07);
          const hue = hit ? 345 : 255 - near * 85;
          ctx.fillStyle = `hsla(${hue},95%,${55 + near * 15}%,${hit ? 0.9 : 0.08 + flicker * 0.14 + near * 0.75})`;
          const s = 5 + near * 11;
          ctx.fillRect(x + (16 - s) / 2, y + (16 - s) / 2, s, s);
        }
      }
      ctx.strokeStyle = "#2ee6d6";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(lens.x, lens.y, 72, 0, Math.PI * 2);
      ctx.stroke();
      if (!still) frame = requestAnimationFrame(draw);
    };
    frame = requestAnimationFrame(draw);

    return () => {
      cancelAnimationFrame(frame);
      box.removeEventListener("pointermove", move);
      box.removeEventListener("pointerleave", leave);
      box.removeEventListener("pointerdown", click);
    };
  }, []);

  return (
    <section className="hero-lab">
      <canvas ref={ref} aria-hidden="true" />
      <div className="hero-copy">
        <h2>Real or made by AI?</h2>
        <p>Drop in a picture and look under its pixels. Move your cursor to scan, click to ping.</p>
        <Link to="/analyze" className="hero-cta">Analyze an image</Link>
      </div>
    </section>
  );
}
