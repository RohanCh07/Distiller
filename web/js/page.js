"use strict";
// The page: scrolling moves the camera, the blade moves the numbers, and the words keep up.
(() => {
  const D = (globalThis.Distiller ??= {});
  const { at, pickRank, PICK, TOTAL, target } = D.data;
  const $ = (s) => document.querySelector(s), $$ = (s) => [...document.querySelectorAll(s)];
  const root = document.documentElement, nav = $(".nav"), canvas = $("#set"), giant = $(".giant"), how = $(".how"), items = $$(".steps li");
  const words = { hero: [$(".hero-text")], how: [$(".how .pin")], cut: $$("#cut .pin, #cut .behind > div"), proof: $$(".poster .pin, .poster .behind > div"), end: [$(".end-text")] };
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const percent = (v) => `${(v * 100).toFixed(1)}%`, count = (n) => Math.round(n).toLocaleString("en-US");
  let stage = null;
  const calm = () => (stage ? stage.calm : reduced);          // hold still: asked for, or because the machine is too slow

  // ---------- where things are ----------

  // A stop keeps the camera on one shot between two scroll positions. Between stops it travels.
  let stops = [], grounds = [], top = {}, last = {}, vh = 1;    // top, last: where a section starts, and where it stops holding still
  function measure() {
    const box = (el) => { const r = el.getBoundingClientRect(); return [r.top + scrollY, r.bottom + scrollY]; };
    vh = innerHeight;
    const [steps, stepsEnd] = box(how), [cut, cutEnd] = box($("#cut")), [results, resultsEnd] = box($("#results")), [batches] = box($(".batches")), [end] = box($(".end"));
    top = { how: steps, cut, proof: results, batches, end }; last = { how: Math.max(steps, stepsEnd - vh), cut: cutEnd - vh, proof: batches - vh };
    stops = [
      ["hero", 0, vh * (stage?.tall ? 0.3 : 0.08)],
      ["how", steps - vh * 0.08, last.how],
      ["cut", cut - (stage?.tall ? 0 : vh * 0.06), cutEnd - vh],
      ["proof", results - vh * 0.06, batches - vh],
      ["batch", batches - vh * 0.3, resultsEnd],
      ["end", end - vh, Infinity],
    ];
    grounds = $$("[data-ground]").map((el) => [el.dataset.ground, ...box(el)]);
    if (stage) makeRoom(); else placePicture();
    ends.length = 0;                                          // see drawLines
  }

  // Where the still stands on the first screen, in pixels: on the letters s, t, i, l, l, and on a phone under the name.
  function heroWindow() {
    const home = $(".hero").getBoundingClientRect(), name = giant.getBoundingClientRect(), up = name.top - home.top, down = name.bottom - home.top;
    if (matchMedia("(max-aspect-ratio: 95/100)").matches) return [innerWidth * 0.03, down - (down - up) * 0.35, innerWidth * 0.97, Math.min(home.height, Math.max(vh, down + 190)) - 16, (up + down) / 2];
    const still = giant.children[0].getBoundingClientRect();
    return [still.left, $(".hero-text").getBoundingClientRect().bottom - home.top + vh * 0.02, still.right, vh * 0.965, 0];
  }
  // The picture that is shown until the scene is there, or instead of it, has to stand at the same place, at the same size.
  function placePicture() {
    const [x0, y0, x1, y1] = heroWindow(), unit = Math.min((x1 - x0) / 6.7, (y1 - y0) / 5.7);            // see hero in SHOTS, and tools/pictures.mjs
    for (const [name, v] of Object.entries({ x: (x0 + x1) / 2 - unit * 4.35, y: y1 - unit * 6.237, w: unit * 10 })) $(".hero").style.setProperty(`--pic-${name}`, `${v.toFixed(1)}px`);
  }

  // The words come first: the camera fits each shot into the space they leave.
  function makeRoom() {
    const place = (el, home) => { const a = $(el).getBoundingClientRect(), b = $(home).getBoundingClientRect(); return [a.top - b.top, a.bottom - b.top, a.left, a.right]; };
    const verdict = $("#verdict"), below = place(".cut-head", ".cut .pin")[1];
    verdict.style.top = stage.tall ? `${below + 14}px` : "";
    const room = {}, set = (shot, from, to, left, right) => { room[shot] = Object.assign([], left && { 0: left / stage.width }, from && { 1: from / stage.height }, right && { 2: right / stage.width }, to && { 3: to / stage.height }); };
    if (stage.tall) set("cut", place("#verdict", ".cut .behind > div")[1] + 16, place(".reading", ".cut .pin")[0] - 10);
    else set("cut", Math.max(below, place(".reading", ".cut .pin")[1]) + 20);
    if (stage.tall) {
      const from = place(".how-head", ".how")[1] + 8, to = place(".steps li", ".how")[0] - 12;
      set("how", from, to); for (const li of items) set(li.dataset.near, from, to);
      words.how[0].style.setProperty("--list", `${to}px`);
      const [up, down] = place("#proof", ".poster .behind > div");
      const [text] = place(".proof-text", ".poster .pin");
      $(".poster").style.setProperty("--from", `${text}px`); set("proof", up + (down - up) * 0.62, text - 18);
      set("batch", 0, place(".batches > h3", ".batches")[0] - 26);
      set("end", place(".end-text", ".end")[1] + 10, place("footer", ".end")[0] - 16);
    } else {
      const [, , first, left] = place(".steps li", ".how"), [, , right] = place(".steps li:last-child", ".how");
      if (first < right - 20) set("how", vh * 0.1, place(".key", ".how")[0] - vh * 0.03, left + innerWidth * 0.014, right - 74);   // between the columns, with room for the numbers
      else { const low = place(".how-head", ".how")[1] + 6; for (const shot of ["how", ...items.map((li) => li.dataset.near)]) set(shot, low, vh - 12, 10, right - 16); }
      set("end", 0, place("footer", ".end")[0] - 14);
    }
    const [x0, y0, x1, y1, spout] = heroWindow();
    set("hero", y0, y1, x0, x1); stage.spout = spout;
    stage.room = room;
  }

  // ---------- following the scroll ----------

  let lastY = 0, covered = false, atEnd = false, passed = false;
  function follow() {
    const y = scrollY;
    if (Math.abs(y - lastY) > 4) {
      nav.classList.toggle("away", y > lastY && y > 24);
      lastY = y;
    }
    const under = grounds.find(([, a, b]) => y + 36 >= a && y + 36 < b);
    const loose = y > 8 && (stage ? stage.tall && y < top.cut : true);                 // here the words scroll away under the bar
    nav.dataset.on = under ? under[0] : loose || (y > top.batches - 80 && y < top.end) ? "text" : "set";
    covered = grounds.length > 0 && grounds[0][1] <= y && grounds.at(-1)[2] >= y + vh;

    if (!stage) return;

    let k = 0;
    while (k < stops.length - 1 && y >= stops[k + 1][1]) k++;
    const [shot, , until] = stops[k], next = stops[k + 1], far = next && y > until ? (y - until) / (next[1] - until) : 0, t = calm() ? Math.round(far) : far;
    if ((shot === "end") !== atEnd) { atEnd = !atEnd; stage.view = null; }   // no flight past the rack on the way there
    // On a phone the steps are a list that scrolls like any page. The still goes up with it, and once that is out of sight the rack comes in from below.
    const list = stage.tall && shot === "how", gone = list && performance.now() > fetching && y - top.how > stage.room.how[3] * stage.height + 50;
    if (gone !== passed) { passed = gone; stage.view = null; }
    if (near >= 0 && (shot !== "how" || (list ? gone : t > 0.1))) look(picked = -1);
    if (near >= 0) stage.aim("how", items[near].dataset.near, 1); else if (gone) stage.aim("cut", "cut", 0); else stage.aim(shot, next ? next[0] : shot, list ? 0 : t);
    // the last still belongs to its section, and on a phone the first one and the batch do too: they scroll with the words around them
    const px = shot === "end" ? y - top.end : !stage.tall ? 0 : shot === "hero" ? Math.min(y, until) * (1 - t * t * (3 - 2 * t)) : gone ? y - top.cut : list ? Math.max(0, y - top.how) : Math.max(0, y - top.batches);
    stage.lift = px / stage.height;
    makeWay(y, shot, next && next[0], t, list);
    // the bottle turns its label to you as you arrive, and away again as you leave
    stage.turn = -0.12 + (calm() ? 0 : clamp((top.proof - y) / vh, 0, 1) * 1.1 - clamp((y - stops.at(-2)[2] + vh) / vh, 0, 1) * 0.7);
    stage.flow.heat += ((near === 1 ? 1 : shot === "how" ? 0.25 : 0) - stage.flow.heat) * 0.04;
    if (stage.flow.pouring && y > 8) stage.flow.hurry();
    giant.style.opacity = shot === "hero" ? clamp(1.8 - t * 2.8, 0, 1) : 0;       // it slides up behind the still, and is gone when the steps come in
    if (how.classList.contains("on") !== shown.how > 0.4) { how.classList.toggle("on"); moving = performance.now() + 3300; }
  }

  // Words show while the camera rests on their section, and make way while it travels.
  const shown = {}, moved = {};
  function makeWay(y, from, to, t, list) {
    for (const name in words) {
      const seen = list ? +(name === from || name === to) : name === from ? (name === to ? 1 : clamp(1.42 - t * 4.2, 0, 1)) : name === to ? clamp(t * 4.2 - (name === "how" && stage.tall ? 1.7 : 2.95), 0, 1) : 0;
      const off = seen && !list && name in last ? y - clamp(y, top[name], last[name]) : 0;    // come and go in place
      if (shown[name] === seen && moved[name] === off) continue;
      shown[name] = seen; moved[name] = off;
      for (const { style } of words[name]) { style.opacity = seen; style.translate = off ? `0 ${off}px` : ""; style.pointerEvents = seen > 0.5 ? "" : "none"; }
    }
  }
  function showWords() { for (const { style } of [...Object.values(words).flat(), giant]) style.opacity = style.translate = style.pointerEvents = ""; }
  const glide = (to) => scrollTo({ top: to, behavior: calm() ? "instant" : "smooth" });
  // Tabbing through the page takes the camera along.
  addEventListener("focusin", ({ target }) => {
    if (!stage || !target.matches(":focus-visible")) return;
    const inside = (name) => scrollY > top[name] - vh * 0.05 && scrollY < last[name] + vh * 0.05;
    const to = target.closest(".hero") ? 0 : target.closest(".how") && !inside("how") ? top.how + 1 : target.closest("#cut") && !inside("cut") ? top.cut + vh * 0.2 : null;
    if (to !== null) setTimeout(glide, 0, to);
  });

  // ---------- the first screen ----------

  // The beads start as the letters s, t, i, l, l of the giant name. Look where its shapes are on screen, and pack beads
  // into them, a few layers deep and behind the still.
  function letters(count) {
    const span = $(".giant span"), text = span.firstChild, box = span.getBoundingClientRect(), k = 0.5, at = [];
    const pen = Object.assign(document.createElement("canvas"), { width: Math.ceil(box.width * k), height: Math.ceil(box.height * k) }).getContext("2d", { willReadFrequently: true });
    pen.font = `900 ${parseFloat(getComputedStyle(span).fontSize) * k}px Fraunces`;
    const base = pen.measureText("s").fontBoundingBoxAscent, one = document.createRange();
    [...text.data].forEach((letter, i) => { one.setStart(text, i); one.setEnd(text, i + 1); pen.fillText(letter, (one.getBoundingClientRect().left - box.left) * k, base); });
    const { data, width, height } = pen.getImageData(0, 0, pen.canvas.width, pen.canvas.height);
    const inked = (px, py) => { const x = Math.round((px - box.left) * k), y = Math.round((py - box.top) * k); return x >= 0 && y >= 0 && x < width && y < height && data[(y * width + x) * 4 + 3] > 128; };
    const R = D.shapes.BEAD, edge = Math.abs(stage.project(0, 0, -2.4)[0] - stage.project(R, 0, -2.4)[0]) * 0.45;
    for (let layer = 0; layer < 7 && at.length < count; layer++) for (let row = 0; row < 40; row++) for (let i = 0; i < 80; i++) {
      const x = -5 + (i * 2 + (row % 2) + (layer % 2)) * R, y = -1 + (row * 1.732 + (layer % 2) * 0.577) * R, z = -2.4 - layer * 1.633 * R;
      const [px, py] = stage.project(x, y, z);
      if (inked(px - edge, py) && inked(px + edge, py) && inked(px, py - edge) && inked(px, py + edge)) at.push([x, y, z]);
    }
    return at.slice(0, count);
  }

  // ---------- the five steps ----------

  // Where on the still each step happens. A line runs there from its word, level at first and then at an angle.
  const PARTS = [[-1.35, 2.5, 0.8], [-1.2, 0.16, 0.75], [4.5, 4.56, 0.1], [3.54, 2.5, 0.89], [3.6, 1.05, 0.9]];
  const lines = $$(".lines g"), wordsOf = $$(".steps .word");
  const ends = [], drawn = [];                                 // where each line starts, and all of it as it is now
  let moving = 0;                                             // the words change their shape until then
  function drawLines() {
    if (!stage || stage.tall || !(shown.how > 0)) return;
    if (performance.now() < moving || !ends.length) {
      const pin = words.how[0].getBoundingClientRect();       // it fills the window whenever it shows
      wordsOf.forEach((word, i) => { const box = word.getBoundingClientRect(); ends[i] = [(i < 2 ? box.right + 28 : box.left - 28) - pin.left, box.top - pin.top + box.height / 2.12]; });
    }
    lines.forEach((g, i) => {
      const [x, y] = ends[i], dir = i < 2 ? 1 : -1, to = stage.project(...PARTS[i]), old = drawn[i];
      if (old && Math.abs(old[0] - x) + Math.abs(old[1] - y) + Math.abs(old[2] - to[0]) + Math.abs(old[3] - to[1]) < 0.35) return;
      drawn[i] = [x, y, ...to];
      const knee = to[0] - dir * Math.min(Math.abs(to[1] - y) * 0.8, Math.max(0, Math.abs(to[0] - x) - 40));
      g.children[0].setAttribute("d", `M${(x + dir * 15).toFixed(1)} ${y.toFixed(1)}H${knee.toFixed(1)}L${to[0].toFixed(1)} ${to[1].toFixed(1)}`);
      const set = (el, a, b, x, y) => { el.setAttribute(a, x.toFixed(1)); el.setAttribute(b, y.toFixed(1)); };
      set(g.children[1], "cx", "cy", ...to); set(g.children[2], "cx", "cy", x, y); set(g.children[3], "x", "y", x, y);
    });
  }

  // Point at a step and the camera goes there; click to stay.
  let near = -1, picked = -1, soon = 0, fetching = 0;
  function look(i) {
    if (i === near) return;
    near = i;
    items.forEach((li, n) => { li.classList.toggle("near", n === i); lines[n].classList.toggle("near", n === i); wordsOf[n].setAttribute("aria-pressed", n === i); });
    how.classList.toggle("closer", i >= 0);
    moving = Math.max(moving, performance.now() + 1500);
  }
  const lookSoon = (i, ms) => { clearTimeout(soon); soon = setTimeout(look, ms, i); };
  items.forEach((li, i) => {
    li.addEventListener("pointerenter", (e) => { if (stage && e.pointerType === "mouse") lookSoon(i, 160); });
    li.addEventListener("pointerleave", (e) => { if (e.pointerType === "mouse") lookSoon(picked, 220); });
    li.addEventListener("click", () => {
      if (!stage || getSelection().type === "Range") return;
      clearTimeout(soon); look(picked = picked === i ? -1 : i);
      const seen = top.how + stage.room.how[1] * stage.height - 60;                    // the lowest place that shows all of the still
      if (stage.tall && near >= 0 && scrollY > seen) { fetching = performance.now() + 1500; glide(seen); }
    });
    wordsOf[i].addEventListener("blur", () => { if (picked === i) picked = -1; lookSoon(picked, 0); });
  });
  how.addEventListener("click", (e) => { if (!e.target.closest(".steps li")) { picked = -1; lookSoon(-1, 0); } });
  addEventListener("keydown", (e) => { if (e.key === "Escape" && near >= 0) look(picked = -1); });

  // ---------- the cut ----------

  const blade = $("#blade"), grab = $("#grab"), tag = $("#cutoff"), pick = $("#pick"), note = $("#pick-note"), noteAtPick = note.textContent;
  const cells = { kept: $("#kept"), right: $("#right"), wrong: $("#wrong"), back: $("#back") };
  let rank = pickRank, sweep = null, holding = false, greeted = false;

  // One word for how a cut tastes. Harsh letters are sharp, smooth ones are soft, and a weak cut wears thin.
  const verdict = $("#verdict");
  function taste({ rank, accuracy, share }) {
    const [word, color] = accuracy < target ? ["Harsh.", "--wrong"] : rank < pickRank * 0.9 ? ["Rough.", "--ink"] : rank < pickRank * 1.25 ? ["Smooth.", "--routine"] : share > 0.5 ? ["Weak.", "--ink"] : ["Water.", "--glass"];
    const thin = clamp((rank - pickRank * 1.25) / 1200, 0, 1);
    if (verdict.textContent !== word) { verdict.textContent = word; verdict.style.color = `var(${color})`; }
    verdict.style.fontWeight = Math.round(900 - 780 * thin ** 0.6);
    verdict.style.fontVariationSettings = `"SOFT" ${Math.round(clamp(rank / pickRank, 0, 1) * 100)}`;
    return word;
  }

  function setCut(to) {
    const now = at(to);
    rank = now.rank;
    cells.kept.textContent = percent(now.share); cells.right.textContent = percent(now.accuracy);
    cells.wrong.textContent = count(now.wrong); cells.back.textContent = count(now.returned);
    tag.lastElementChild.textContent = now.cutoff.toFixed(2);
    blade.value = rank;
    blade.setAttribute("aria-valuetext", `${taste(now)} Cut-off ${now.cutoff.toFixed(2)}. The small model answers ${percent(now.share)}, and ${percent(now.accuracy)} of those are right.`);
    note.textContent =
      rank === pickRank ? noteAtPick
      : now.accuracy < target ? `Too low. ${count(now.wrong)} wrong answers would reach your users, and that misses the 95% target.`
      : rank < pickRank ? "It still clears 95% on these requests, but with less room for bad luck than Distiller wants."
      : `Fewer mistakes, but ${count(rank - pickRank)} more requests go to the big model than at Distiller’s cut.`;
    if (stage) stage.cut.set(rank); else pick.hidden = rank === pickRank;
  }
  const moveTo = (to, seconds) => { sweep = { from: rank, to, at: 0, seconds: calm() ? 0 : seconds }; };

  function cutFrame(dt) {
    const { cut } = stage;
    if (cut.landed && !greeted) { greeted = true; if (rank === 0) moveTo(pickRank, 1.6); }   // make the first cut for you
    if (sweep) {
      sweep.at += dt;
      const t = sweep.seconds ? Math.min(1, sweep.at / sweep.seconds) : 1, e = t < 0.5 ? 4 * t * t * t : 1 - (2 - 2 * t) ** 3 / 2;
      setCut(sweep.from + (sweep.to - sweep.from) * e);
      if (t === 1) sweep = null;
    }
    // the reading rides beside the knob of the blade, and a second tag marks Distiller's own cut
    const here = cut.landed && Math.abs(stage.view[0] - D.shapes.RACK.x) < 0.6, height = stage.rack.top + 0.33;
    const put = (el, x) => {
      const [px, py] = stage.project(x, height, 0), clear = py - stage.project(x, height + 0.3, 0)[1] + 10, wide = el.offsetWidth;
      const left = px + clear + wide < innerWidth - 12 ? px + clear : px - clear - wide;                  // on its other side where the screen ends
      el.style.translate = `${left.toFixed(1)}px ${py.toFixed(1)}px`;
      return [left, left + wide];
    };
    tag.classList.toggle("in", here);
    pick.hidden = !here;
    if (!here) return;
    const [left] = put(tag, cut.bladeX), [, right] = put(pick, cut.xOf(pickRank));
    pick.classList.toggle("in", !sweep && left > right + 10);
  }

  function drag(e) { sweep = null; setCut(stage.cut.rankAt(stage.alongRack(e.clientX, e.clientY))); }
  grab.addEventListener("pointerdown", (e) => {
    if (e.button || !stage) return;
    holding = true; grab.classList.add("held"); grab.setPointerCapture(e.pointerId); drag(e);
  });
  grab.addEventListener("pointermove", (e) => { if (holding) drag(e); });
  for (const end of ["pointerup", "pointercancel"]) grab.addEventListener(end, () => { holding = false; grab.classList.remove("held"); });
  pick.addEventListener("click", () => { if (stage) moveTo(pickRank, 0.7); else setCut(pickRank); blade.focus({ preventScroll: true }); });
  blade.addEventListener("input", () => { sweep = null; setCut(+blade.value); });
  blade.addEventListener("keydown", (e) => {
    const by = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1, PageDown: -10, PageUp: 10 }[e.key];
    if (!by) return;
    e.preventDefault(); sweep = null; setCut(rank + by * (e.shiftKey ? 1 : 10));
  });

  // ---------- small things ----------

  const share = PICK.kept / TOTAL, ANGELS = 0.02, bill = $("#bill"), dollars = () => Number(bill.value.replace(/[^\d.]/g, "")) || 0;
  function settle() {
    const all = dollars(), kept = all * share, angels = kept * ANGELS;
    $(".bill").style.setProperty("--chars", Math.max(5, bill.value.length));
    const lines = { all: [all, ""], kept: [kept, "−"], angels: [angels, "+"], left: [all - kept + angels, ""] };
    for (const [id, [sum, sign]] of Object.entries(lines)) $(`#t-${id}`).textContent = `${sign}$${count(sum)}`;
  }
  bill.addEventListener("input", settle); settle();
  bill.addEventListener("blur", () => { bill.value = count(dollars()); });
  $("#spend").addEventListener("submit", (e) => { e.preventDefault(); bill.blur(); });
  for (const round of $$(".rounds button")) round.addEventListener("click", () => { bill.value = count(+round.value); settle(); });
  const once = (el, act) => new IntersectionObserver((seen, me) => { if (seen.some((s) => s.isIntersecting)) { act(); me.disconnect(); } }, { threshold: 0.4 }).observe(el);
  once($(".printer"), () => $(".printer").classList.add("out"));       // the receipt comes out when you get there

  // the same change in four places: [line before, the name, the address, line after]
  const HOST = ["https://api.openai.com/v1", "http://localhost:8000/v1"];
  const KINDS = [
    ["client = OpenAI(", "base_url=", (url) => `"${url}"`, ")"],
    ["const client = new OpenAI({", "baseURL: ", (url) => `"${url}"`, "});"],
    ["# .env", "OPENAI_BASE_URL=", (url) => url, ""],
    ["# in a terminal", "curl ", (url) => `${url}/chat/completions`, ""],
  ];
  const oneline = $("#oneline"), kinds = $$(".kinds button"), pour = (i) => {
    const [before, name, address, after] = KINDS[i];
    $("#pre").textContent = before; $("#post").textContent = after;
    HOST.forEach((url, n) => { const [a, b] = $(n ? "#new" : "#old").children; a.textContent = name; b.textContent = address(url); });
    oneline.style.setProperty("--chars", (name + address(HOST[0])).length); oneline.style.setProperty("--half", Math.max(name.length, address(HOST[0]).length));
    kinds.forEach((k, n) => { k.setAttribute("aria-selected", n === i); k.tabIndex = n === i ? 0 : -1; });
  };
  const strike = () => { oneline.classList.remove("go"); void oneline.offsetWidth; oneline.classList.add("go"); };     // cross the old line out, bring the new one in
  kinds.forEach((kind, i) => {
    kind.addEventListener("click", () => { pour(i); strike(); });
    kind.addEventListener("keydown", (e) => {
      const by = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
      if (by) { const to = (i + by + kinds.length) % kinds.length; pour(to); strike(); kinds[to].focus(); }
    });
  });
  pour(0); once(oneline, strike);

  const copy = $("#copy");
  copy.addEventListener("click", async () => {
    const commands = $$("#commands code").map((c) => c.textContent).join("\n");
    try { await navigator.clipboard.writeText(commands); copy.textContent = "Copied"; }
    catch { getSelection().selectAllChildren($("#commands")); copy.textContent = "Selected"; }
    setTimeout(() => { copy.textContent = "Copy all"; }, 1800);
  });

  // each house rule is as wide as the page, whatever it says: measure its words, in letter heights
  document.fonts.load('900 40px "Fraunces"').then(() => {
    const pen = document.createElement("canvas").getContext("2d"), wide = (s) => pen.measureText(s).width / 100 - s.length * 0.045;    // 0.045: the letter spacing
    pen.font = '900 100px "Fraunces"';
    for (const rule of $$(".rules li")) {
      const [a, b] = [...rule.querySelectorAll("h3 span")].map((s) => s.textContent);
      rule.style.setProperty("--em", (wide(a + b) + 0.05).toFixed(3)); rule.style.setProperty("--half", (Math.max(wide(a.trim()), wide(b)) + 0.05).toFixed(3));
    }
  });

  for (const coaster of $$(".coasters button")) {
    const [front, back] = coaster.children, turnOver = (over) => { coaster.setAttribute("aria-expanded", over); front.ariaHidden = over; back.ariaHidden = !over; };
    turnOver(false);
    coaster.addEventListener("click", () => turnOver(coaster.getAttribute("aria-expanded") !== "true"));
  }

  // a label goes on the bottle, and the giant number behind it and the counts beside it follow
  for (const label of $$(".label input")) label.addEventListener("change", () => {
    const { kept, wrong } = D.data.BATCHES[label.value];
    $("#proof").textContent = ((1 - wrong / kept) * 100).toFixed(1);
    [kept, kept - wrong, TOTAL - kept].forEach((n, i) => { $$(".proof-text .of")[i].textContent = count(n); });
    stage?.pourBatch(+label.value);
  });

  // turn the big bottle by hand
  const turn = $("#turn");
  turn.addEventListener("pointerdown", (e) => { if (e.button || !stage) return; stage.held = true; turn.classList.add("held"); turn.setPointerCapture(e.pointerId); });
  turn.addEventListener("pointermove", (e) => {
    if (!stage?.held) return;
    const by = (e.movementX / innerWidth) * 7;
    stage.spin += by; stage.spinSpeed = by * 60;
  });
  for (const end of ["pointerup", "pointercancel"]) turn.addEventListener(end, () => { if (stage) stage.held = false; turn.classList.remove("held"); });

  addEventListener("pointermove", (e) => { if (e.pointerType === "mouse") stage?.touch(e.clientX, e.clientY, e.movementX, e.movementY); }, { passive: true });

  // ---------- start ----------

  let before = 0, spelling = false;
  function frame(now) {
    if (!stage) return;
    requestAnimationFrame(frame);
    const dt = Math.min(1, (now - before) / 1000 || 0);
    before = now;
    follow();
    if (covered) return stage.rest();                         // nothing of the set shows, so draw nothing
    const news = stage.update(Math.min(dt, 0.05));
    cutFrame(dt); drawLines();
    const { flow } = stage;
    if (spelling) { giant.style.setProperty("--fill", flow.clock < 0.5 ? 1 : flow.filled.toFixed(3)); spelling = !!flow.pouring; }
    if (news) stage.render();
    stage.watch(dt);
  }

  // "none": no WebGL. "slow": the processor would have to draw everything. "fast": there is a graphics card.
  function graphics() {
    const gl = document.createElement("canvas").getContext("webgl2"), names = gl?.getExtension("WEBGL_debug_renderer_info");
    if (!gl) return "none";
    const name = gl.getParameter(names ? names.UNMASKED_RENDERER_WEBGL : gl.RENDERER);
    gl.getExtension("WEBGL_lose_context")?.loseContext();
    return /swiftshader|llvmpipe|softpipe|software|basic render/i.test(name) ? "slow" : "fast";
  }
  const pause = (ms) => new Promise((done) => setTimeout(done, ms));
  function withoutStage() { stage = null; showWords(); how.classList.add("on"); root.classList.remove("live", "slow"); root.classList.add("flat"); measure(); follow(); setCut(rank); }

  async function start() {
    measure(); follow();
    const power = graphics();
    if (power === "none") return withoutStage();
    if (power === "slow") {                                   // show a picture of the still first, the scene takes a while
      root.classList.add("slow");
      const picture = new Image(); picture.src = "img/still.webp";
      await Promise.race([picture.decode().catch(() => {}), pause(3000)]);
      await pause(150);
    }
    // the labels in the scene are drawn with the page's font, so it has to be here first
    const fonts = ['900 40px "Fraunces"', '700 40px "Hanken Grotesk"'].map((f) => document.fonts.load(f));
    await Promise.race([Promise.allSettled(fonts), pause(3000)]);
    try {
      const set = (D.stage = new D.Stage(canvas, { calm: reduced, slow: power === "slow", intro: scrollY < innerHeight * 0.5 }));
      await set.ready;
      stage = set; measure(); follow();
      if (stage.flow.pouring && !stage.tall) {
        stage.view = null; stage.moveCamera(0);
        const at = letters(stage.flow.pouring.length);
        if (at.length > 300) { stage.flow.spell(at); spelling = true; }
      }
    } catch (error) { console.warn("Showing pictures instead of the 3D scene:", error); return withoutStage(); }
    canvas.addEventListener("webglcontextlost", withoutStage);
    if (stage.calm) stage.cut.fall = 0; else setCut(0);
    requestAnimationFrame((now) => {
      before = now; frame(now);
      const gl = stage?.renderer.getContext();                // reading a pixel back waits until the first picture is drawn
      gl?.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
      root.classList.add("live");
    });
  }

  addEventListener("scroll", () => { if (!stage) follow(); }, { passive: true });
  const resized = () => { stage?.resize(); measure(); };
  new ResizeObserver(resized).observe(root);
  addEventListener("resize", resized);
  start();
})();
