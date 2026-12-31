"use strict";
const $ = id => document.getElementById(id);
const make = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};
const percent = (value, digits = 0) => (value * 100).toFixed(digits) + "%";
const initials = name => name.split(/\s+/).map(w => [...w][0] || "").slice(0, 2).join("").toUpperCase();
const TITLES = { live: "Live", people: "People", pitch: "Pitch analysis", results: "Results", history: "History", hardware: "ESP32 microphone" };
let state = { busy: true, listening: false, device: "laptop", threshold: 0.55 };
let page = "live", report = "speaker", reports = null;

/* ---- talking to the program ---- */
async function send(action, params = {}, body) {
  const answer = await fetch(`api/${action}?${new URLSearchParams(params)}`,
    { method: "POST", headers: { "X-Voice-App": "1" }, body }).catch(() => null);
  if (!answer) return problem("The program is not running. Close this window and start 2_START_APP.bat again.");
  const data = await answer.json();
  if (data.problem) problem(data.problem);
  return data.ok;
}
const get = async what => (await fetch(`api/${what}`)).json();

function ask(title, text, yes, no) {
  return new Promise(resolve => {
    $("dialog-title").textContent = title;
    $("dialog-text").textContent = text;
    $("dialog-yes").textContent = yes;
    $("dialog-no").textContent = no || "";
    $("dialog-no").hidden = !no;
    const box = $("dialog");
    if (box.open) box.close();
    $("dialog-yes").onclick = () => box.close("yes");
    $("dialog-no").onclick = () => box.close("no");
    box.returnValue = "";
    box.onclose = () => resolve(box.returnValue === "yes");
    box.showModal();
  });
}
const problem = text => ask("Something needs attention", text, "OK");

/* ---- the sound picture ---- */
const ROWS = 96, LOW = 60, HIGH = 6000, STEP = 0.02;
const COLORS = Array.from({ length: 256 }, (_, i) => {      // dark green to pale: louder = brighter
  const stops = [[8, 39, 43], [12, 74, 78], [24, 128, 124], [112, 196, 178], [240, 250, 236]];
  const at = (i / 255) ** 1.15 * 4, k = Math.min(3, Math.floor(at)), part = at - k;
  return stops[k].map((v, c) => Math.round(v + (stops[k + 1][c] - v) * part));
});
const unpack = text => Uint8Array.from(atob(text), c => c.charCodeAt(0));

class Scope {
  constructor(canvas, seconds) {
    this.canvas = canvas;
    this.fixed = seconds;
    this.clear();
    new ResizeObserver(() => this.draw()).observe(canvas);
  }
  clear(now = 0) {
    this.image = make("canvas", { width: 1, height: ROWS });
    this.columns = 0; this.lines = []; this.seconds = this.fixed; this.now = now; this.empty = true;
    this.draw();
  }
  /* columns: bytes, ROWS per moment. Keeps only what is visible when live. */
  add(bytes, live) {
    const count = bytes.length / ROWS;
    if (!count) return;
    const keep = live ? Math.min(this.columns, Math.ceil(this.fixed / STEP) - count) : 0;
    const image = make("canvas", { width: Math.max(1, keep + count), height: ROWS }), pen = image.getContext("2d");
    if (keep > 0) pen.drawImage(this.image, this.columns - keep, 0, keep, ROWS, 0, 0, keep, ROWS);
    const pixels = pen.createImageData(count, ROWS);
    for (let x = 0; x < count; x++) for (let y = 0; y < ROWS; y++) {
      const color = COLORS[bytes[x * ROWS + ROWS - 1 - y]], at = (y * count + x) * 4;
      pixels.data[at] = color[0]; pixels.data[at + 1] = color[1]; pixels.data[at + 2] = color[2]; pixels.data[at + 3] = 255;
    }
    pen.putImageData(pixels, Math.max(0, keep), 0);
    this.image = image; this.columns = Math.max(0, keep) + count; this.now += count * STEP; this.empty = false;
    if (!live) this.seconds = this.now;
    this.draw();
  }
  y(hz, height) { return height * (1 - Math.log(hz / LOW) / Math.log(HIGH / LOW)); }
  draw() {
    const box = this.canvas.getBoundingClientRect(), scale = devicePixelRatio || 1;
    if (!box.width) return;
    const w = box.width, h = box.height, pen = this.canvas.getContext("2d");
    this.canvas.width = w * scale; this.canvas.height = h * scale;
    pen.scale(scale, scale);
    pen.fillStyle = "#08272B"; pen.fillRect(0, 0, w, h);
    const perSecond = w / this.seconds, first = this.now - this.seconds;
    if (this.columns) {
      pen.imageSmoothingEnabled = true;
      pen.drawImage(this.image, w - this.columns * STEP * perSecond, 0, this.columns * STEP * perSecond, h);
    }
    pen.font = '12px "Instrument Sans", sans-serif'; pen.textBaseline = "middle";
    for (const hz of [100, 200, 500, 1000, 2000, 4000]) {
      const y = this.y(hz, h);
      pen.fillStyle = "#FFFFFF1C"; pen.fillRect(0, y, w, 1);
      if (this.empty) continue;
      const text = hz < 1000 ? `${hz} Hz` : `${hz / 1000} kHz`;
      pen.fillStyle = "#08272BB0"; pen.fillRect(6, y - 9, pen.measureText(text).width + 10, 18);
      pen.fillStyle = "#DCEBE9"; pen.fillText(text, 11, y + 1);
    }
    for (const line of this.lines) {
      const trace = (color, width) => {
        pen.strokeStyle = pen.fillStyle = color; pen.lineWidth = width; pen.lineCap = pen.lineJoin = "round";
        pen.beginPath();
        let last = null;
        line.f0.forEach((hz, i) => {
          const x = (line.start + i * 0.01 - first) * perSecond;
          if (hz === null || x < -5) { last = null; return; }
          const y = this.y(hz, h);
          if (line.dots) { pen.moveTo(x, y); pen.lineTo(x + 0.1, y); }
          else if (last !== null && Math.abs(Math.log(hz / last)) < 0.25) pen.lineTo(x, y);
          else { pen.moveTo(x, y); pen.lineTo(x + 0.1, y); }
          last = hz;
        });
        pen.stroke();
      };
      trace("#08272B", 7); trace(line.color, 3.6);
    }
  }
}
const scopes = { live: new Scope($("live-scope"), 10), people: new Scope($("record-scope"), 8),
  hardware: new Scope($("check-scope"), 5), pitch: new Scope($("pitch-scope"), 5) };
const AMBER = "#F2B04A", CORAL = "#FF7B6B";

/* ---- live page ---- */
const level = $("level");
for (let i = 0; i < 16; i++) level.append(make("i"));
function showLevel(value) {
  [...level.children].forEach((bar, i) => bar.className = i < Math.round(value * 16) ? (i > 13 ? "on hot" : "on") : "");
}
function bar(name, value, on, mark) {
  const fill = make("i"), track = make("div", { className: "track" }, fill);
  fill.style.width = percent(Math.min(1, Math.max(0, value)), 1);
  if (mark !== undefined) { const need = make("b", { title: `Needed: ${mark.toFixed(2)}` }); need.style.left = percent(mark); track.append(need); }
  return make("div", { className: on ? "bar on" : "bar" }, make("span", { textContent: name }), track,
    make("span", { textContent: mark === undefined ? percent(value) : value.toFixed(2) }));
}
const NOTES = { known: "Registered person", unsure: "Close, but not certain. Please speak a little longer.",
  unknown: "This person is not registered", silent: "Not enough clear speech was heard. Please try again." };
function showResult(r) {
  $("who").dataset.status = r.status === "silent" ? "none" : r.status;
  $("name").textContent = r.speaker;
  $("name-note").textContent = NOTES[r.status];
  $("initials").textContent = r.status === "known" ? initials(r.speaker) : "?";
  $("ring").style.strokeDasharray = `${Math.max(0, r.score) * 100} 100`;
  $("source").textContent = `${r.source}, ${r.time}`;
  $("matches").replaceChildren(...(r.scores.length ? r.scores.slice(0, 4).map(([name, value]) =>
    bar(name, value, value >= state.threshold, state.threshold)) : [make("p", { className: "note", textContent: "Nobody is registered yet." })]));
  $("emotion").textContent = r.emotion === "-" ? "\u2013" : r.emotion;
  $("emotions").replaceChildren(...["Happy", "Neutral", "Sad", "Angry"].filter(n => n in r.emotions)
    .map(n => bar(n, r.emotions[n], n === r.emotion)));
  $("pitch-value").textContent = r.median ? `${Math.round(r.median)} Hz` : "\u2013";
  $("gender").textContent = r.gender === "-" ? "" : r.gender;
  $("ruler-mark").hidden = !r.median;
  if (r.median) $("ruler-mark").style.left = percent(Math.log(r.median / 60) / Math.log(450 / 60), 1);
  $("timing").textContent = `${r.speech.toFixed(1)} s of speech, answered in ${r.taken.toFixed(1)} s`;
  const scope = scopes.live, line = { f0: r.f0, start: r.start, color: AMBER, finished: r.finished };
  const last = scope.lines.at(-1);
  if (last && !last.finished) scope.lines.pop();          // the newer answer covers the same words
  scope.lines = [...scope.lines, line].slice(-4);
  scope.draw();
}
$("listen").onclick = () => send("listen");

/* ---- files: also those that only the browser can read (m4a from phones) ---- */
function toWav(buffer) {
  const sound = buffer.getChannelData(0), view = new DataView(new ArrayBuffer(44 + sound.length * 2));
  const text = (at, s) => [...s].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  text(0, "RIFF"); view.setUint32(4, 36 + sound.length * 2, true); text(8, "WAVEfmt "); view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); view.setUint16(22, 1, true); view.setUint32(24, buffer.sampleRate, true);
  view.setUint32(28, buffer.sampleRate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  text(36, "data"); view.setUint32(40, sound.length * 2, true);
  sound.forEach((v, i) => view.setInt16(44 + i * 2, Math.max(-1, Math.min(1, v)) * 32767, true));
  return view.buffer;
}
async function upload(input, params) {
  const file = input.files[0];
  input.value = "";
  if (!file) return;
  let body = await file.arrayBuffer();
  if (!/\.(wav|flac|ogg|opus|mp3)$/i.test(file.name)) {
    try { body = toWav(await new OfflineAudioContext(1, 1, 16000).decodeAudioData(body)); }
    catch { return problem(`${file.name} could not be read. Please choose a sound file such as wav, mp3 or m4a.`); }
  }
  return send("upload", { ...params, file: file.name }, body);
}
$("identify-file").onchange = async e => { CLEAR.live(); $("live-empty").hidden = !!await upload(e.target, { for: "identify" }); };
$("register-file").onchange = e => upload(e.target, { for: "register", name: $("person").value, stranger: value("kind") });
$("pitch-file").onchange = e => upload(e.target, { for: "pitch", noise: value("noise") });

/* ---- choices ---- */
const value = id => $(id).querySelector(".on").dataset.value;
const choose = (id, wanted) => [...$(id).children].forEach(b => { b.classList.toggle("on", b.dataset.value === wanted); b.setAttribute("aria-pressed", b.dataset.value === wanted); });
function onChoice(id, action) { [...$(id).children].forEach(b => b.onclick = () => action(b.dataset.value)); }
onChoice("device", v => send("device", { name: v }));
onChoice("kind", v => { choose("kind", v); kindNote(); });
onChoice("noise", async v => { const old = value("noise"); choose("noise", v); if (!$("pitch-empty").hidden) return; if (!await send("pitch", { noise: v })) choose("noise", old); });
onChoice("report", v => { report = v; choose("report", v); showReport(); });
function kindNote() { $("kind-note").textContent = value("kind") === "1" ? "The app will not learn this voice. It only tests the answer Unknown." : "The app will learn this voice and say the name."; }
kindNote();

/* ---- people ---- */
$("record").onclick = () => send("record", { name: $("person").value, stranger: value("kind") });
$("person").onkeydown = e => { if (e.key === "Enter") $("record").click(); };
const player = new Audio();
const opened = new Set();
async function showPeople() {
  const people = await get("people"), list = $("people-list");
  const group = (title, rows, goal) => rows.length ? [make("h2", { textContent: title }), make("div", { className: "people" }, ...rows.map(p => person(p, goal)))] : [];
  list.replaceChildren(...group("Registered people", people.registered, 10), ...group("Strangers, only for testing", people.strangers, 3));
  if (!list.children.length) list.append(make("p", { className: "empty", textContent: "Nobody yet. Type a name above and press Record." }));
}
function person(p, goal) {
  const count = p.files.length, fill = make("i"), board = p.files.filter(f => f.esp32).length;
  fill.style.width = percent(Math.min(1, count / goal));
  const more = count >= goal ? "complete" : `${goal - count} more needed`;
  const box = make("details", { className: "card person", open: opened.has(p.name) },
    make("summary", {}, make("span", { className: "avatar", textContent: initials(p.name) }),
      make("div", {}, make("strong", { textContent: p.name }),
        make("span", { className: "note", textContent: `${count} recording${count === 1 ? "" : "s"}, ${more}` }),
        make("div", { className: "track" }, fill)),
      make("span", { className: "more", textContent: "Show" })),
    make("ul", {}, ...p.files.map((f, i) => make("li", {},
      make("span", { textContent: `Recording ${i + 1}${f.esp32 ? " (ESP32)" : ""}`, title: f.name }),
      make("button", { textContent: "Play", onclick: () => { player.src = `api/recording?${new URLSearchParams({ id: f.id })}`; player.play(); } }),
      make("button", { className: "remove", textContent: "Remove", onclick: async () => {
        if (await ask("Remove this recording?", `Recording ${i + 1} of ${p.name} is moved to the folder data/removed_recordings.`, "Remove", "Keep it")) send("remove", { id: f.id });
      } })))));
  if (board) box.querySelector(".note").textContent += `, ${board} with ESP32`;
  const word = () => box.querySelector(".more").textContent = box.open ? "Hide" : "Show";
  box.ontoggle = () => { box.open ? opened.add(p.name) : opened.delete(p.name); word(); };
  word();
  return box;
}

/* ---- pitch page ---- */
const tile = (number, text, best) => make("div", { className: best ? "tile best" : "tile" }, make("b", { textContent: number }), make("span", { textContent: text }));
function showPitch(d) {
  const scope = scopes.pitch;
  $("pitch-empty").hidden = true;
  $("pitch-name").textContent = d.name;
  scope.clear();
  scope.lines = [...(d.acf ? [{ f0: d.acf, start: 0, color: CORAL, dots: true }] : []), { f0: d.hybrid, start: 0, color: AMBER }];
  scope.add(unpack(d.columns), false);
  $("pitch-key").hidden = !d.acf;
  const hz = v => `${Math.round(v)} Hz`;
  $("pitch-tiles").replaceChildren(...(d.middle === undefined ? [tile("\u2013", "No pitch found in this recording")] :
    d.acf ? [tile(percent(d.acf_wrong, 1), "wrong pitch with ACF, the old method"), tile(percent(d.hybrid_wrong, 1), "wrong pitch with our hybrid", true), tile(hz(d.middle), "real middle pitch, measured without noise")] :
      [tile(hz(d.middle), "middle pitch", true), tile(hz(d.low), "lowest"), tile(hz(d.high), "highest")]));
}

/* ---- results ---- */
let testing = false;
const reportNote = text => $("report-body").replaceChildren(make("p", { className: "card empty", textContent: text }));
$("test").onclick = async () => {
  testing = true; report = "speaker"; choose("report", report);
  reportNote("Testing every recording. The new result appears here.");
  if (!await send("test")) { testing = false; showReport(); }
};
$("open-results").onclick = () => send("open-results");
$("remove-weak").onclick = async () => {
  if (!reports.weak) return ask("No weak recordings", "Press 'Test the system now' first. If it finds recordings that hurt the results, you can remove them here.", "OK");
  if (await ask("Remove weak recordings?", `${reports.weak} recordings hurt the results. They are moved to the folder data/removed_recordings. Record new ones afterwards.`, "Remove them", "Keep them")) send("remove-weak");
};
async function loadReports() { reports = await get("results"); showReport(); }
const card = (title, ...inside) => make("div", { className: "card" }, make("h2", { textContent: title }), ...inside);
function heat(rows, columns, table, text) {
  const cell = (v, row) => {
    const share = v / Math.max(1e-9, row.reduce((a, b) => a + b, 0)), td = make("td", { textContent: text(v) });
    td.style.background = `color-mix(in srgb, #0B6F6C ${Math.round(share * 100)}%, #EAF1F0)`;
    td.style.color = share > 0.5 ? "#fff" : "#0E2427";
    return td;
  };
  return make("table", { className: "heat" }, make("thead", {}, make("tr", {}, make("th"), ...columns.map(c => make("th", { textContent: c })))),
    make("tbody", {}, ...table.map((row, i) => make("tr", {}, make("th", { textContent: rows[i] }), ...row.map(v => cell(v, row))))));
}
const plain = (head, rows) => make("table", { className: "plain" }, make("tr", {}, ...head.map(h => make("th", { textContent: h }))),
  ...rows.map(r => make("tr", {}, ...r.map(c => make("td", { textContent: c })))));
function lineChart(data) {
  const groups = [["none"], ["white 10 dB", "pink 10 dB", "babble 10 dB"], ["white 5 dB", "pink 5 dB", "babble 5 dB"], ["white 0 dB", "pink 0 dB", "babble 0 dB"]];
  const names = ["AMDF", "CAMDF", "ACF", "APS", "Hybrid"], X = i => 46 + i * 118, Y = v => 262 - v * 6.6;
  const mean = (m, g) => g.reduce((s, l) => s + data.wrong[m][data.levels.indexOf(l)], 0) / g.length;
  let parts = [0, 10, 20, 30].map(v => `<line x1="46" x2="400" y1="${Y(v)}" y2="${Y(v)}" stroke="#CFDAD9"/><text x="38" y="${Y(v) + 4}" text-anchor="end" fill="#55696C">${v}%</text>`);
  parts.push(...["No noise", "Light", "Medium", "Heavy"].map((t, i) => `<text x="${X(i)}" y="286" text-anchor="middle" fill="#55696C">${t}</text>`));
  let below = -99;
  for (const m of names.sort((a, b) => mean(a, groups[3]) - mean(b, groups[3]))) {
    const v = groups.map(g => mean(m, g)), ours = m === "Hybrid", color = ours ? "#0B6F6C" : "#A3B4B4";
    parts.push(`<polyline points="${v.map((n, i) => `${X(i)},${Y(n)}`).join(" ")}" fill="none" stroke="${color}" stroke-width="${ours ? 4 : 2}" stroke-linejoin="round"/>` + v.map((n, i) => `<circle cx="${X(i)}" cy="${Y(n)}" r="${ours ? 5 : 3}" fill="${color}"/>`).join(""));
    const at = Math.max(v[3], below + 2.5); below = at;
    parts.push(`<text x="${X(3) + 12}" y="${Y(at) + 4}" fill="#0E2427" font-weight="${ours ? 700 : 400}">${ours ? "Our hybrid" : m} ${v[3].toFixed(0)}%</text>`);
  }
  return `<svg class="line-chart" viewBox="0 0 520 296" font-size="13" role="img" aria-label="Pitch errors of five methods at four noise levels">${parts.join("")}</svg>`;
}
function showReport() {
  const { text, data } = reports[report], body = $("report-body"), details = () => card("Full report", make("pre", { textContent: text }));
  const show = (tiles, ...cards) => body.replaceChildren(make("div", { className: "tiles" }, ...tiles), make("div", { className: "report" }, ...cards));
  if (!text) return body.replaceChildren(make("p", { className: "card empty", textContent: "No results yet. Press 'Test the system now'." }));
  if (report === "speaker" && data) {
    show([tile(percent(data.right), `right name given (${data.recordings} recordings)`, true),
      data.strangers ? tile(percent(data.strangers_named), `strangers given a wrong name (${data.strangers} recordings)`) : tile("\u2013", "No stranger recordings yet. Add some in People."),
      tile(percent(data.removed_named), "wrong name when the person is not registered"), tile(data.threshold.toFixed(2), "match needed to say a name")],
      card("Who was speaking (rows) and what the app answered (columns)", heat([...data.people, "Unknown"], [...data.people, "Not named"], data.table, v => v)), details());
  } else if (report === "outside_dataset") {
    const find = pattern => (text.match(pattern) || ["", "\u2013"])[1];
    show([tile(find(/Right name given: +(\d+ of \d+)/), "right name given", true), tile(find(/somebody's name: +(\d+ of \d+)/), "strangers given somebody's name"), tile(find(/People: (\d+)/), `people the app never met, from ${find(/Dataset: (\S+)/)}`)], details());
  } else if (report === "pitch" && data) {
    const average = m => (data.wrong[m].reduce((a, b) => a + b, 0) / data.levels.length).toFixed(1) + "%";
    const chart = make("div"); chart.innerHTML = lineChart(data);
    show([tile(average("Hybrid"), "wrong pitch with our hybrid, average", true), tile(average("ACF"), "with ACF, the old method"), tile(average("pYIN"), "with pYIN, a well-known tool")],
      card("Wrong pitch in more and more noise (lower is better)", chart), details());
  } else if (report === "emotion" && data) {
    const names = { subesco: "SUBESCO, Bangla", emozionalmente: "Emozionalmente, Italian", cremad: "CREMA-D, English", ravdess: "RAVDESS, English", emodb: "EmoDB, German", albemo: "AlbEmo, Albanian" };
    show([tile(percent(data.new_people), "right for new people", true), tile(percent(data.new_dataset), "right in a new language and microphone"), tile("25%", "right by only guessing"), tile(data.recordings.toLocaleString("en"), `recordings of ${data.people} people`)],
      card("Real emotion (rows) and what the app answered (columns)", heat(data.emotions, data.emotions, data.table, v => percent(v))),
      card("Each dataset", plain(["Dataset", "People", "New people", "New dataset"], data.datasets.map(([n, c, a, b]) => [names[n], c, percent(a), percent(b)])),
        make("p", { className: "fact-line", textContent: "All emotions were acted. Real feelings are weaker and harder to hear." })));
  } else body.replaceChildren(details());
}

/* ---- history ---- */
async function showHistory() {
  const rows = await get("history"), table = $("history");
  if (!rows.length) return table.replaceChildren(make("tr", {}, make("td", { className: "empty", textContent: "No answers yet. Use the Live page first." })));
  const line = (tag, cells) => make("tr", {}, ...cells.map(c => make(tag, { textContent: c })));
  table.replaceChildren(make("thead", {}, line("th", ["Time", "Speaker", "Match", "Emotion", "Gender", "Pitch", "From"])),
    make("tbody", {}, ...rows.map(([t, who, score, mood, gender, f0, , from]) => line("td", [t, who, score.toFixed(2), mood || "\u2013", gender, f0 ? `${Math.round(f0)} Hz` : "\u2013", from]))));
}
$("clear-history").onclick = async () => { if (await ask("Clear history?", "All saved answers are deleted. This cannot be undone.\nYour voice recordings are not affected.", "Delete all", "Keep them")) send("clear-history"); };

/* ---- ESP32 page ---- */
const WIRES = [["VDD", "3V3", "#C8372D", "red"], ["SCK", "4", "#2B6CC4", "blue"], ["WS", "5", "#D98A12", "orange"], ["SD", "6", "#1C7A48", "green"], ["L/R", "GND", "#7A8B8D", "grey"], ["GND", "GND", "#26323A", "black"]];
function drawWiring() {
  const left = ["3V3", "3V3", "RST", "4", "5", "6", "7", "15", "16", "17", "18", "8", "3", "46", "9", "10", "11", "12", "13", "14", "5V", "GND"];
  const right = ["GND", "TX", "RX", "1", "2", "42", "41", "40", "39", "38", "37", "36", "35", "0", "45", "48", "47", "21", "20", "19", "GND", "GND"];
  const x = 380, y = i => 40 + i * 20, used = [0, 3, 4, 5, 21];
  const mic = { VDD: 130, SCK: 160, WS: 190, SD: 220, "L/R": 300, GND: 330 }, end = { VDD: 0, SCK: 3, WS: 4, SD: 5, GND: 21 }, lane = { VDD: 220, SCK: 250, WS: 280, SD: 310, GND: 250 };
  let s = `<rect x="${x}" y="20" width="170" height="462" rx="10" fill="#12393E"/><rect x="${x + 50}" y="30" width="70" height="104" rx="4" fill="#C9D2D3"/><text x="${x + 85}" y="86" text-anchor="middle" fill="#0E2427" font-size="13" font-weight="600">ESP32-S3</text>`;
  for (const [at, name] of [[x + 40, "COM"], [x + 92, "USB"]]) s += `<rect x="${at}" y="466" width="38" height="24" rx="4" fill="#AEBBBC"/><text x="${at + 19}" y="506" text-anchor="middle" fill="#55696C" font-size="13">${name}</text>`;
  left.forEach((p, i) => { const on = used.includes(i); s += `<circle cx="${x + 9}" cy="${y(i)}" r="5" fill="${on ? "#F2B04A" : "#7F9395"}"/><text x="${x + 20}" y="${y(i) + 4}" fill="${on ? "#fff" : "#8FA9AA"}" font-size="12" font-weight="${on ? 700 : 400}">${p}</text>`; });
  right.forEach((p, i) => s += `<circle cx="${x + 161}" cy="${y(i)}" r="5" fill="#7F9395"/><text x="${x + 150}" y="${y(i) + 4}" text-anchor="end" fill="#8FA9AA" font-size="12">${p}</text>`);
  s += `<rect x="20" y="100" width="144" height="262" rx="18" fill="#2A5FA8"/><circle cx="62" cy="214" r="20" fill="#D9C06A"/><circle cx="62" cy="214" r="5" fill="#0E2427"/><text x="66" y="258" text-anchor="middle" fill="#fff" font-weight="600">INMP441</text><text x="66" y="275" text-anchor="middle" fill="#D5E3F5" font-size="12">microphone</text>`;
  for (const [name, , color] of WIRES) {
    const way = name === "L/R" ? `M154 ${mic[name]} H206 V${mic.GND}` : `M154 ${mic[name]} H${lane[name]} V${y(end[name])} H${x + 4}`;
    s += `<path d="${way}" fill="none" stroke="${color}" stroke-width="4.500" stroke-linejoin="round"/><circle cx="146" cy="${mic[name]}" r="6" fill="#F2B04A"/><text x="134" y="${mic[name] + 4}" text-anchor="end" fill="#fff" font-size="13" font-weight="700">${name}</text>`;
  }
  s += `<circle cx="206" cy="${mic.GND}" r="6" fill="#26323A"/>`;
  $("wiring").innerHTML = `<svg viewBox="10 12 550 500" font-size="14" role="img" aria-label="Wiring of the INMP441 microphone to the ESP32-S3">${s}</svg>`;
  $("wires").replaceChildren(plain(["Microphone pin", "ESP32 pin", "Wire in the picture"], WIRES.map(([from, to, , color]) => [from, to, color])),
    make("p", { className: "fact-line", textContent: "Unplug the USB cable before you change wires. VDD goes to 3V3 only, never to 5V. Pins can sit in another order on your parts: always follow the printed names." }));
}
const STEPS = ["USB cable", "Program on the ESP32", "Microphone"];
function showChecks(steps) {
  $("checks").replaceChildren(...STEPS.map(name => {
    const found = steps.find(s => s[0] === name);
    return make("li", { className: found ? (found[1] ? "" : "bad") : "wait" }, make("div", {}, make("strong", { textContent: name }), make("span", { textContent: found ? found[2] : "Not tested yet" })));
  }));
}
$("check").onclick = async () => { showChecks([]); if (await send("hardware")) scopes.hardware.clear(); };
drawWiring(); showChecks([]);

/* ---- refresh: an empty screen for the next person; nothing that is saved is touched ---- */
const EMPTY_LIVE = ["who", "matches", "emotion", "emotions", "pitch-value", "gender", "timing"].map(id => [id, $(id).innerHTML]);
const CLEAR = {
  live(now = 0) {
    scopes.live.clear(now);
    $("live-empty").hidden = state.listening;
    for (const [id, content] of EMPTY_LIVE) $(id).innerHTML = content;
    $("who").dataset.status = "none"; $("ruler-mark").hidden = true;
    showLevel(0);
  },
  people() { scopes.people.clear(); $("record-empty").hidden = false; $("person").value = ""; $("person").focus(); },
  pitch() { scopes.pitch.clear(); $("pitch-empty").hidden = false; $("pitch-key").hidden = true; $("pitch-tiles").replaceChildren(); $("pitch-name").textContent = ""; choose("noise", "none"); },
  results() { reportNote("The screen is clear. Press 'Test the system now' for a new result, or a name on the right to see a saved one."); },
  hardware() { scopes.hardware.clear(); $("check-scope").nextElementSibling.hidden = false; showChecks([]); },
};
$("refresh").onclick = () => CLEAR[page](page === "live" && state.listening ? scopes.live.now : 0);   // the clock of the pitch line goes on

/* ---- pages and news ---- */
function openPage(name) {
  page = name;
  for (const key in TITLES) $(`page-${key}`).hidden = key !== name;
  document.querySelectorAll(".rail button").forEach(b => { b.classList.toggle("on", b.dataset.page === name); b.setAttribute("aria-current", b.dataset.page === name ? "page" : "false"); });
  $("title").textContent = TITLES[name];
  $("device").hidden = !["live", "people"].includes(name);
  $("refresh").hidden = !CLEAR[name];
  if (scopes[name]) scopes[name].draw();
  ({ people: showPeople, results: loadReports, history: showHistory })[name]?.();
}
document.querySelectorAll(".rail button").forEach(b => b.onclick = () => openPage(b.dataset.page));

function showState(s) {
  state = s;
  document.body.classList.toggle("busy", s.busy);
  $("message").textContent = s.message;
  $("listen").classList.toggle("listening", s.listening);
  $("listen-text").textContent = s.listening ? "Stop" : "Start listening";
  $("listen").disabled = $("refresh").disabled = s.busy && !s.listening;
  if (testing && !s.busy) { testing = false; loadReports(); }
  for (const id of ["record", "test", "remove-weak", "check"]) $(id).disabled = s.busy;
  document.querySelectorAll("#device button, #noise button, .person li .remove").forEach(b => b.disabled = s.busy);
  document.querySelectorAll("input[type=file]").forEach(b => b.disabled = s.busy);
  $("record").textContent = `Record ${s.seconds} seconds`;
  choose("device", s.device);
  if (!s.busy) showLevel(0);
}
const NEWS = {
  state: showState,
  clear() { if (state.listening) CLEAR.live(); else if (page === "people") scopes.people.clear(); $("record-empty").hidden = page === "people" || $("record-empty").hidden; },
  sound(d) { showLevel(d.level); const s = scopes[page]; if (s && page !== "pitch") { if (page === "live") $("live-empty").hidden = true; if (page === "hardware") $("check-scope").nextElementSibling.hidden = true; s.add(unpack(d.columns), true); } else scopes.live.add(unpack(d.columns), true); },
  picture(d) { const s = scopes.live; s.clear(); $("live-empty").hidden = true; s.add(unpack(d.columns), false); },
  result: showResult,
  countdown(d) { $("count").hidden = !d.left; $("count").innerHTML = d.left ? `${Math.ceil(d.left)}<small>Speak now</small>` : ""; },
  people() { if (page === "people") showPeople(); },
  history() { if (page === "history") showHistory(); },
  results() { report = "speaker"; choose("report", report); loadReports(); },
  pitch: showPitch,
  hardware: d => showChecks(d.steps),
  problem: d => problem(d.text),
  async doubt(d) {
    if (await ask("Check this recording", `This recording does not sound much like the earlier ones of ${d.name} (match ${d.match.toFixed(2)}).\nWas it noisy, or a different person?`, "Take it out", "Keep it")) send("remove-doubtful");
  },
};
function connect() {
  const news = new EventSource("api/news");
  news.onmessage = e => { const d = JSON.parse(e.data); NEWS[d.kind]?.(d); };
  news.onerror = () => { $("message").textContent = "The program is not running. Start 2_START_APP.bat again."; };
}
openPage("live");
connect();
