import { memo, useEffect, useRef } from "react";

const PlantEnvironment = memo(function PlantEnvironment({
  stageIndex = 1,
  isWatering = false,
  waterLevel = 75,
}) {
  const canvasRef = useRef(null);
  const wateringRef = useRef(isWatering);
  const stageRef = useRef(stageIndex);

  useEffect(() => {
    wateringRef.current = isWatering;
  }, [isWatering]);

  useEffect(() => {
    stageRef.current = stageIndex;
  }, [stageIndex]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const prefersReduced =
      typeof window !== "undefined" &&
      window.matchMedia &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    let rafId = null;
    let width = 0;
    let height = 0;

    const resize = () => {
      const rect = canvas.parentElement?.getBoundingClientRect();
      if (!rect) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = Math.max(300, rect.width);
      height = Math.max(360, rect.height);
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    resize();
    window.addEventListener("resize", resize);

    // Ambient holographic particles (deterministic initial spread)
    const particles = Array.from({ length: 42 }, (_, i) => ({
      x: ((i * 73) % 100) / 100,
      y: ((i * 41) % 100) / 100,
      r: 1.1 + (i % 4) * 0.65,
      vx: ((i % 2 === 0 ? 1 : -1) * (0.06 + (i % 5) * 0.025)),
      vy: -(0.08 + (i % 6) * 0.03),
      alpha: 0.25 + (i % 5) * 0.12,
      cyan: i % 3 === 0,
    }));

    const droplets = [];
    const splashes = [];
    let spawnAcc = 0;

    const drawFrame = () => {
      if (document.hidden || prefersReduced) {
        rafId = requestAnimationFrame(drawFrame);
        return;
      }

      ctx.clearRect(0, 0, width, height);
      const soilY = height * 0.82;

      // Ambient particles
      const activeCount = Math.min(particles.length, 16 + stageRef.current * 4);
      for (let i = 0; i < activeCount; i++) {
        const p = particles[i];
        p.x += p.vx / width;
        p.y += p.vy / height;
        if (p.y < 0.02) p.y = 0.88;
        if (p.x < 0.02) p.x = 0.98;
        if (p.x > 0.98) p.x = 0.02;

        const px = p.x * width;
        const py = p.y * height;
        ctx.beginPath();
        ctx.arc(px, py, p.r, 0, Math.PI * 2);
        ctx.fillStyle = p.cyan
          ? `rgba(56, 239, 255, ${p.alpha})`
          : `rgba(74, 248, 136, ${p.alpha})`;
        ctx.fill();
      }

      // Watering droplet + soil splash physics
      if (wateringRef.current) {
        spawnAcc += 1;
        if (spawnAcc % 2 === 0 && droplets.length < 28) {
          droplets.push({
            x: width * 0.5 + (Math.random() - 0.5) * 140,
            y: 16 + Math.random() * 24,
            vy: 3.8 + Math.random() * 2.2,
            len: 10 + Math.random() * 8,
          });
        }
      }

      for (let i = droplets.length - 1; i >= 0; i--) {
        const d = droplets[i];
        d.y += d.vy;
        d.vy += 0.14;

        const grad = ctx.createLinearGradient(d.x, d.y - d.len, d.x, d.y);
        grad.addColorStop(0, "rgba(56, 239, 255, 0.0)");
        grad.addColorStop(1, "rgba(110, 247, 255, 0.92)");
        ctx.strokeStyle = grad;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(d.x, d.y - d.len);
        ctx.lineTo(d.x, d.y);
        ctx.stroke();

        if (d.y >= soilY) {
          splashes.push({ x: d.x, y: soilY, r: 2, alpha: 0.85 });
          droplets.splice(i, 1);
        }
      }

      for (let i = splashes.length - 1; i >= 0; i--) {
        const s = splashes[i];
        s.r += 1.4;
        s.alpha -= 0.04;
        if (s.alpha <= 0) {
          splashes.splice(i, 1);
          continue;
        }
        ctx.beginPath();
        ctx.ellipse(s.x, s.y, s.r * 1.6, s.r * 0.5, 0, 0, Math.PI * 2);
        ctx.strokeStyle = `rgba(56, 239, 255, ${s.alpha})`;
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }

      rafId = requestAnimationFrame(drawFrame);
    };

    rafId = requestAnimationFrame(drawFrame);
    return () => {
      if (rafId) cancelAnimationFrame(rafId);
      window.removeEventListener("resize", resize);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      className="plant-env-canvas"
      aria-hidden="true"
      data-water-level={waterLevel}
    />
  );
});

export default PlantEnvironment;
