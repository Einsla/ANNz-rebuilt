// The animated sky behind the loading screen: a turning spiral galaxy with a
// small glowing neural network. Used by loading.html (opened from the disk
// while the app starts) and by the app page's own start-up cover, so the
// hand-over between the two is seamless: the stars come from a fixed seed
// and the second page continues the rotation where the first one stopped.
"use strict";
window.GalaxySky = (function () {
  // A small seeded random generator so both pages draw the same stars.
  function seeded(seed) {
    return function () {
      seed |= 0;
      seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function start(canvas, startSeconds) {
    const random = seeded(20261211);
    const rand = (a, b) => a + random() * (b - a);
    const gauss = () => (random() + random() + random() - 1.5) / 1.5;
    const ctx = canvas.getContext("2d");
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const offset = (startSeconds || 0) * 1000 - performance.now();
    let W = 0, H = 0, scale = 1, running = true;

    function resize() {
      const dpr = window.devicePixelRatio || 1;
      W = canvas.width = Math.floor(innerWidth * dpr);
      H = canvas.height = Math.floor(innerHeight * dpr);
      scale = Math.min(W, H);
    }
    addEventListener("resize", resize);
    resize();

    const background = Array.from({ length: 260 }, () => ({
      x: random(), y: random(), r: rand(0.3, 1.3), phase: rand(0, 6.28), speed: rand(0.5, 2),
    }));

    // Galaxy stars on two logarithmic spiral arms plus a bright bulge.
    const galaxy = [];
    for (let i = 0; i < 1800; i++) {
      const bulge = i < 350;
      const d = bulge ? Math.abs(gauss()) * 0.07 : rand(0.04, 0.42);
      const arm = (i % 2) * Math.PI;
      const angle = bulge ? rand(0, 6.28) : arm + Math.log(d / 0.03) * 1.9 + gauss() * 0.35;
      const warm = Math.max(0, 1 - d / 0.18);
      galaxy.push({
        d, angle,
        size: bulge ? rand(0.6, 1.8) : rand(0.4, 1.5),
        colour: `rgba(${Math.round(150 + 105 * warm)},${Math.round(175 + 45 * warm)},${Math.round(255 - 90 * warm)},`,
        alpha: bulge ? rand(0.5, 0.95) : rand(0.25, 0.8),
      });
    }

    // A small network: nodes ride on the disc, signals run along the links.
    const nodes = Array.from({ length: 9 }, (_, i) => ({
      d: 0.12 + (i % 3) * 0.1 + rand(-0.02, 0.02),
      angle: (i / 9) * 6.28 + rand(-0.2, 0.2),
    }));
    const links = [];
    for (let i = 0; i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        if (Math.abs((i % 3) - (j % 3)) === 1 && random() < 0.55) links.push([i, j, rand(0, 1)]);
      }
    }

    function project(d, angle, t, cx, cy) {
      // Inner stars turn faster than outer ones; the disc is tilted.
      const turn = angle + t * (0.06 / (d + 0.06));
      return [cx + Math.cos(turn) * d * scale * 1.15, cy + Math.sin(turn) * d * scale * 0.55];
    }

    function seconds() {
      return still ? 0 : (performance.now() + offset) / 1000;
    }

    function draw() {
      if (!running) return;
      const t = seconds();
      const cx = W / 2, cy = H * 0.4;
      ctx.fillStyle = "#05070f";
      ctx.fillRect(0, 0, W, H);

      for (const s of background) {
        ctx.fillStyle = `rgba(220,230,255,${0.35 + 0.35 * Math.sin(t * s.speed + s.phase)})`;
        ctx.fillRect(s.x * W, s.y * H, s.r, s.r);
      }

      const glow = ctx.createRadialGradient(cx, cy, 0, cx, cy, scale * 0.28);
      glow.addColorStop(0, "rgba(255,230,190,0.55)");
      glow.addColorStop(0.25, "rgba(160,150,255,0.18)");
      glow.addColorStop(1, "rgba(20,30,80,0)");
      ctx.fillStyle = glow;
      ctx.beginPath();
      ctx.ellipse(cx, cy, scale * 0.5, scale * 0.25, 0, 0, 6.28);
      ctx.fill();

      ctx.globalCompositeOperation = "lighter";
      for (const s of galaxy) {
        const [x, y] = project(s.d, s.angle, t, cx, cy);
        ctx.fillStyle = s.colour + s.alpha + ")";
        ctx.fillRect(x, y, s.size, s.size);
      }
      const points = nodes.map((n) => project(n.d, n.angle, t, cx, cy));
      ctx.lineWidth = Math.max(1, scale / 900);
      for (const [i, j, phase] of links) {
        const [x1, y1] = points[i], [x2, y2] = points[j];
        ctx.strokeStyle = "rgba(143,176,255,0.16)";
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
        const p = (t * 0.45 + phase) % 1;
        ctx.fillStyle = "rgba(190,210,255,0.9)";
        ctx.beginPath();
        ctx.arc(x1 + (x2 - x1) * p, y1 + (y2 - y1) * p, scale / 380, 0, 6.28);
        ctx.fill();
      }
      for (const [x, y] of points) {
        ctx.fillStyle = "rgba(143,176,255,0.25)";
        ctx.beginPath(); ctx.arc(x, y, scale / 120, 0, 6.28); ctx.fill();
        ctx.fillStyle = "rgba(230,238,255,0.95)";
        ctx.beginPath(); ctx.arc(x, y, scale / 330, 0, 6.28); ctx.fill();
      }
      ctx.globalCompositeOperation = "source-over";
      if (!still) requestAnimationFrame(draw);
    }
    requestAnimationFrame(draw);
    return {
      seconds,
      stop() { running = false; removeEventListener("resize", resize); },
    };
  }

  return { start };
})();
