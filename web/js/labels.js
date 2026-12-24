"use strict";
// Flat artwork that gets printed on the 3D objects: glass print, paper labels, the dial.
(() => {
  const D = (globalThis.Distiller ??= {});
  const LOUD = '"Fraunces", "Cooper Black", Georgia, serif', PLAIN = '"Hanken Grotesk", "Helvetica Neue", Arial, sans-serif';   // as in site.css
  const C = D.colours;

  function sheet(w, h, draw) {
    const c = document.createElement("canvas");
    c.width = w; c.height = h;
    const x = c.getContext("2d");
    // text(string, x, y, size, { plain, align, color, fit })
    const text = (s, px, py, size, { plain = false, align = "left", color = C.onPaper, fit = 0 } = {}) => {
      const set = (z) => { x.font = plain ? `700 ${z}px ${PLAIN}` : `900 ${z}px ${LOUD}`; if ("letterSpacing" in x) x.letterSpacing = `${(plain ? -0.01 : -0.03) * z}px`; };
      set(size);
      if (fit) set((size * fit) / x.measureText(s).width);
      x.textAlign = align; x.fillStyle = color; x.fillText(s, px, py);
    };
    draw(x, text, w, h);
    return c;
  }

  // The logo: a big round vessel, an arm, and one small drop.
  function mark(x, cx, cy, s, color, drop = color) {
    x.save(); x.translate(cx, cy); x.scale(s / 32, s / 32);
    x.fillStyle = x.strokeStyle = color;
    x.beginPath(); x.arc(11, 21, 9.5, 0, 7); x.fill();
    x.lineWidth = 4; x.lineCap = "round"; x.stroke(new Path2D("M11 13V9.5C11 5 14 3 17.5 3S27 5.2 27 11.5"));
    x.fillStyle = drop; x.beginPath(); x.arc(27, 20.5, 3.5, 0, 7); x.fill();
    x.restore();
  }

  // White print on the pot. levels: [height 0..1, requests]
  const potPrint = (levels) => sheet(1024, 1024, (x, text, w, h) => {
    x.fillStyle = x.strokeStyle = C.print;
    for (const [t, n] of levels) {
      const y = h * (1 - t);
      x.fillRect(24, y - 5, 90, 10);
      text(n.toLocaleString("en-US"), 134, y + 20, 58, { plain: true, color: C.print });
    }
    text("Big", 372, 590, 270, { color: C.print });
    text("model", 372, 790, 270, { color: C.print, fit: 640 });
  });

  const smallLabel = () => sheet(1024, 460, (x, text, w, h) => {
    x.fillStyle = C.paper; x.fillRect(0, 0, w, h);
    x.fillStyle = C.routine; x.fillRect(0, 0, w, 34); x.fillRect(0, h - 34, w, 34);
    text("Small", w / 2, 214, 200, { align: "center" });
    text("model", w / 2, 372, 200, { align: "center" });
  });

  const number = (n) => n.toLocaleString("en-US");
  const batchLabel = ({ name, by, kept, wrong }) => sheet(1536, 1100, (x, text, w, h) => {
    x.fillStyle = C.paper; x.fillRect(0, 0, w, h);
    x.strokeStyle = C.onPaper; x.lineWidth = 6; x.strokeRect(34, 34, w - 68, h - 68);
    mark(x, 92, 84, 118, C.onPaper, C.routinePrint);
    text("Distiller", 226, 180, 118);
    text(name, w - 96, 178, 78, { plain: true, align: "right" });
    text(`${(100 - (wrong / kept) * 100).toFixed(1)}%`, 84, 670, 420, { color: C.routinePrint, fit: w - 178 });
    text(`right on the ${number(kept)} requests it answered itself`, 96, 790, 70, { plain: true, fit: w - 192 });
    x.fillRect(96, 850, w - 192, 6);
    text("Banking77", 96, 974, 76, { plain: true });
    text(by, w - 96, 974, 76, { plain: true, align: "right" });
  });

  const jarLabel = (n) => sheet(1024, 460, (x, text, w, h) => {
    x.fillStyle = C.paper; x.fillRect(0, 0, w, h);
    x.strokeStyle = C.onPaper; x.lineWidth = 6; x.strokeRect(26, 26, w - 52, h - 52);
    text(number(n), 70, 322, 320, { color: C.hardPrint, fit: 490 });
    text("sent to the", 600, 206, 76, { plain: true }); text("big model", 600, 300, 76, { plain: true });
  });

  // Confidence dial. Angles run from -130 to 130 degrees, straight up is 0.5.
  const SWEEP = (260 * Math.PI) / 180;
  const dialAngle = (v) => (v - 0.5) * SWEEP;
  const dial = (cut) => sheet(1280, 1280, (x, text, w) => {
    const c = w / 2, a = (v) => dialAngle(v) - Math.PI / 2;
    x.fillStyle = C.dial; x.beginPath(); x.arc(c, c, c, 0, 7); x.fill();
    x.lineWidth = 104;
    x.strokeStyle = C.hard; x.beginPath(); x.arc(c, c, 486, a(0), a(cut) - 0.018); x.stroke();
    x.strokeStyle = C.routine; x.beginPath(); x.arc(c, c, 486, a(cut) + 0.018, a(1)); x.stroke();
    x.strokeStyle = C.onDial; x.lineCap = "round";
    for (let i = 1; i < 20; i++) {
      const t = a(i / 20), long = i % 10 === 0 ? 84 : i % 2 === 0 ? 58 : 24;
      x.lineWidth = i % 2 === 0 ? 13 : 9;
      x.beginPath(); x.moveTo(c + Math.cos(t) * 404, c + Math.sin(t) * 404); x.lineTo(c + Math.cos(t) * (404 - long), c + Math.sin(t) * (404 - long)); x.stroke();
    }
    text("0", 384, 900, 120, { plain: true, align: "center", color: C.onDial });
    text("1", w - 384, 900, 120, { plain: true, align: "center", color: C.onDial });
    text("sure?", c, 1076, 170, { align: "center", color: C.onDial });
  });

  D.labels = { mark, potPrint, smallLabel, batchLabel, jarLabel, dial, dialAngle };
})();
