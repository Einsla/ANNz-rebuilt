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

  // Drawing is kept light on purpose: the app is starting up on the same
  // computer while this runs, so every bit of CPU used here slows it down.
  // At most 30 frames a second, the still parts (background stars and the
  // glow) drawn once, and the galaxy's stars drawn in a few batches of one
  // colour each instead of one by one.
  const FRAME_MS = 1000 / 30;
  const SHADES = 4; // colour steps from the warm core to the blue arms
  const LEVELS = 3; // brightness steps

  function start(canvas, startSeconds) {
    const random = seeded(20261211);
    const rand = (a, b) => a + random() * (b - a);
    const gauss = () => (random() + random() + random() - 1.5) / 1.5;
    const ctx = canvas.getContext("2d", { alpha: false });
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const offset = (startSeconds || 0) * 1000 - performance.now();
    let W = 0, H = 0, scale = 1, running = true, last = -Infinity;
    let backdrop = null;

    const background = Array.from({ length: 260 }, () => ({
      x: random(), y: random(), r: rand(0.3, 1.3), a: rand(0.2, 0.7),
    }));

    // Galaxy stars on two logarithmic spiral arms plus a bright bulge,
    // sorted into batches by colour and brightness.
    const batches = Array.from({ length: SHADES * LEVELS }, () => []);
    for (let i = 0; i < 1800; i++) {
      const bulge = i < 350;
      const d = bulge ? Math.abs(gauss()) * 0.07 : rand(0.04, 0.42);
      const arm = (i % 2) * Math.PI;
      const angle = bulge ? rand(0, 6.28) : arm + Math.log(d / 0.03) * 1.9 + gauss() * 0.35;
      const warm = Math.max(0, 1 - d / 0.18);
      const alpha = bulge ? rand(0.5, 0.95) : rand(0.25, 0.8);
      const shade = Math.min(SHADES - 1, Math.floor(warm * SHADES));
      const level = Math.min(LEVELS - 1, Math.floor(((alpha - 0.25) / 0.7) * LEVELS));
      batches[shade * LEVELS + level].push({
        d, angle, size: bulge ? rand(0.6, 1.8) : rand(0.4, 1.5),
      });
    }
    const batchStyle = batches.map((_, index) => {
      const warm = (Math.floor(index / LEVELS) + 0.5) / SHADES;
      const alpha = 0.25 + ((index % LEVELS) + 0.5) * (0.7 / LEVELS);
      return {
        colour: `rgb(${Math.round(150 + 105 * warm)},${Math.round(175 + 45 * warm)},${Math.round(255 - 90 * warm)})`,
        alpha,
      };
    });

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

    function drawBackdrop() {
      // The still parts, drawn once per window size.
      backdrop = document.createElement("canvas");
      backdrop.width = W;
      backdrop.height = H;
      const b = backdrop.getContext("2d");
      b.fillStyle = "#05070f";
      b.fillRect(0, 0, W, H);
      b.fillStyle = "rgb(220,230,255)";
      for (const s of background) {
        b.globalAlpha = s.a;
        b.fillRect(s.x * W, s.y * H, s.r, s.r);
      }
      b.globalAlpha = 1;
      const cx = W / 2, cy = H * 0.4;
      const glow = b.createRadialGradient(cx, cy, 0, cx, cy, scale * 0.28);
      glow.addColorStop(0, "rgba(255,230,190,0.55)");
      glow.addColorStop(0.25, "rgba(160,150,255,0.18)");
      glow.addColorStop(1, "rgba(20,30,80,0)");
      b.fillStyle = glow;
      b.beginPath();
      b.ellipse(cx, cy, scale * 0.5, scale * 0.25, 0, 0, 6.28);
      b.fill();
    }

    function resize() {
      // Sharp enough on high-resolution screens without drawing 4x the pixels.
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      W = canvas.width = Math.floor(innerWidth * dpr);
      H = canvas.height = Math.floor(innerHeight * dpr);
      scale = Math.min(W, H);
      drawBackdrop();
      last = -Infinity;
    }
    addEventListener("resize", resize);
    resize();

    function seconds() {
      return still ? 0 : (performance.now() + offset) / 1000;
    }

    function draw(now) {
      if (!running) return;
      if (!still) requestAnimationFrame(draw);
      if (now - last < FRAME_MS) return;
      last = now;
      const t = seconds();
      const cx = W / 2, cy = H * 0.4;
      const sx = scale * 1.15, sy = scale * 0.55;
      ctx.drawImage(backdrop, 0, 0);

      // Inner stars turn faster than outer ones; the disc is tilted.
      batches.forEach((stars, index) => {
        ctx.fillStyle = batchStyle[index].colour;
        ctx.globalAlpha = batchStyle[index].alpha;
        ctx.beginPath();
        for (const s of stars) {
          const turn = s.angle + t * (0.06 / (s.d + 0.06));
          ctx.rect(cx + Math.cos(turn) * s.d * sx, cy + Math.sin(turn) * s.d * sy, s.size, s.size);
        }
        ctx.fill();
      });
      ctx.globalAlpha = 1;

      const points = nodes.map((n) => {
        const turn = n.angle + t * (0.06 / (n.d + 0.06));
        return [cx + Math.cos(turn) * n.d * sx, cy + Math.sin(turn) * n.d * sy];
      });
      ctx.lineWidth = Math.max(1, scale / 900);
      ctx.strokeStyle = "rgba(143,176,255,0.16)";
      ctx.beginPath();
      for (const [i, j] of links) {
        ctx.moveTo(points[i][0], points[i][1]);
        ctx.lineTo(points[j][0], points[j][1]);
      }
      ctx.stroke();
      ctx.fillStyle = "rgba(190,210,255,0.9)";
      ctx.beginPath();
      for (const [i, j, phase] of links) {
        const [x1, y1] = points[i], [x2, y2] = points[j];
        const p = (t * 0.45 + phase) % 1;
        const x = x1 + (x2 - x1) * p, y = y1 + (y2 - y1) * p;
        ctx.moveTo(x + scale / 380, y);
        ctx.arc(x, y, scale / 380, 0, 6.28);
      }
      ctx.fill();
      ctx.fillStyle = "rgba(143,176,255,0.25)";
      ctx.beginPath();
      for (const [x, y] of points) {
        ctx.moveTo(x + scale / 120, y);
        ctx.arc(x, y, scale / 120, 0, 6.28);
      }
      ctx.fill();
      ctx.fillStyle = "rgba(230,238,255,0.95)";
      ctx.beginPath();
      for (const [x, y] of points) {
        ctx.moveTo(x + scale / 330, y);
        ctx.arc(x, y, scale / 330, 0, 6.28);
      }
      ctx.fill();
    }
    requestAnimationFrame(draw);
    return {
      seconds,
      stop() { running = false; removeEventListener("resize", resize); },
    };
  }

  return { start };
})();
