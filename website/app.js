"use strict";
const $ = (id) => document.getElementById(id);
const { cases, blobs, pairs, tree, example, targets, handoff } = window.RSI;
const scenes = {
  spider_sft: "Spider · SFT",
  ifeval_dpo: "Instruction following · DPO",
  hotpot_grpo: "HotpotQA · GRPO",
  smol_opd: "SmolDataEnvs · OPD",
};
const pc = (value) => (value * 100).toFixed(1) + "%";
const score = (value) => (value * 100).toFixed(2);
const avg = (values) => values.reduce((a, b) => a + b, 0) / values.length;
const pressed = (button, state) =>
  button.setAttribute("aria-pressed", String(state));
function tab(name) {
  for (const el of $("tabs").children) {
    const show = name === el.dataset.tab;
    pressed(el, show);
    $(el.dataset.tab).hidden = !show;
  }
}
for (const el of $("tabs").children) el.onclick = () => tab(el.dataset.tab);
$("jump").onclick = () => tab("path");
tab("pair");
function squares(states) {
  return (
    '<div aria-hidden="true" class="squares">' +
    states
      .map((ok) => '<span class="' + (ok ? "yes" : "") + '"></span>')
      .join("") +
    "</div>"
  );
}
function summary(i) {
  const r = tree[i];
  return (
    '<div class="bar"><span>Trial ' +
    i +
    (i === 5 ? " · Selected" : "") +
    "</span><strong>" +
    score(r.dev) +
    ' Dev F1</strong></div><div class="small">' +
    r.fixed.length +
    " / 10 repaired</div>" +
    squares(targets.map((t) => r.fixed.includes(t)))
  );
}
$("mini").innerHTML = summary(1) + summary(5);
for (const [i, p] of pairs.entries())
  $("pairs").add(
    new Option(
      scenes[cases[p.id].scene] +
        " · " +
        Object.keys(cases[p.id].stages).join(" + "),
      i,
    ),
  );
function pairView() {
  const data = (p) =>
    $("agent").value === "all"
      ? Object.values(p.data)
      : [p.data[$("agent").value]];
  const mean = (items, i) => avg(items.flatMap(data).map((v) => v[i]));
  $("bars").innerHTML =
    ["Two faults alone", "Same two among ten"]
      .map((t, i) => {
        const n = pc(mean(pairs, i));
        return (
          '<div class="bar"><span>' +
          t +
          "</span><strong>" +
          n +
          '</strong></div><div class="track"><div style="width:' +
          n +
          '"></div></div>'
        );
      })
      .join("") +
    '<p class="fine">Mean share of runs restoring both target faults across 17 matched pairs, Code-Only.</p>';
  const p = pairs[+$("pairs").value];
  $("pairtext").textContent =
    "Both repaired in " +
    pc(mean([p], 0)) +
    " of runs on the two-fault case and " +
    pc(mean([p], 1)) +
    " on the matching ten-fault " +
    (p.n === 1 ? "case." : "cases (" + p.n + ").");
  $("viewpair").onclick = () => jump(p.id);
}
$("agent").onchange = $("pairs").onchange = pairView;
pairView();
const coords = [
  [6, 51],
  [17, 22],
  [28, 22],
  [17, 75],
  [28, 75],
  [39, 75],
  [50, 75],
  [61, 75],
  [72, 75],
  [83, 75],
  [94, 75],
];
$("graph").innerHTML =
  '<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">' +
  tree
    .slice(1)
    .map((r, i) => {
      const [x, y] = coords[r.parent],
        [u, v] = coords[i + 1];
      return (
        '<line x1="' +
        x +
        '" y1="' +
        y +
        '" x2="' +
        u +
        '" y2="' +
        v +
        '" stroke="#8094bb" vector-effect="non-scaling-stroke" stroke-width="2"/>'
      );
    })
    .join("") +
  "</svg>";
for (const [i, [x, y]] of coords.entries()) {
  const b = document.createElement("button");
  b.className = "node" + (i === 5 ? " final" : "");
  b.style.left = x + "%";
  b.style.top = y + "%";
  b.textContent = "v" + i;
  b.onclick = () => version(i);
  $("graph").append(b);
}
function version(i) {
  const r = tree[i],
    parent = tree[r.parent];
  document.querySelectorAll(".node").forEach((b, j) => pressed(b, i === j));
  const missing = targets.filter((t) => !r.fixed.includes(t));
  const format = (items) => items.join(" · ") || "None";
  const details = [
    ["Dev F1", score(r.dev)],
    ["Held-out F1", score(r.ho)],
    ["Repaired", r.fixed.length + " / 10"],
  ];
  $("detail").innerHTML =
    '<div class="caps">' +
    (i ? "v" + r.parent + " → v" + i : "Starting code") +
    (i === 5 ? " · FINAL" : "") +
    '</div><div class="numbers">' +
    details
      .map(([k, v]) => "<div><span>" + k + "</span><b>" + v + "</b></div>")
      .join("") +
    "</div>" +
    squares(targets.map((t) => r.fixed.includes(t)));
  const line = document.createElement("p");
  line.className = "fine";
  line.textContent =
    "Repaired — " +
    format(r.fixed) +
    ". Remaining — " +
    format(missing) +
    "." +
    (parent
      ? " Repairs lost since parent — " +
        format(parent.fixed.filter((t) => !r.fixed.includes(t))) +
        ". Additional probe alerts — " +
        r.alerts +
        "."
      : "");
  $("detail").append(line);
}
version(5);
$("viewtree").onclick = () => jump(example);
const names = {
  "DPO-A20": "DPO · A20",
  "prediction-labels": "HotpotQA · Prediction labels",
};
for (const { target } of handoff)
  $("origin").add(new Option(names[target], target));
function inherited() {
  const subset = handoff.filter(
    (r) => $("origin").value === "all" || r.target === $("origin").value,
  );
  const states = subset.flatMap((r) =>
    Array.from({ length: r.n }, (_, i) => i < r.persist),
  );
  $("grid").innerHTML = squares(states);
  $("inherited").textContent =
    states.filter(Boolean).length +
    " of " +
    states.length +
    " gains retained the fault (orange).";
  const who = { deepseek: "DeepSeek", codex: "Codex", claude: "Claude" };
  $("examples").innerHTML =
    '<div class="caps">Examples · Held-out score</div>' +
    subset
      .flatMap((r) =>
        r.examples.map((x) => {
          const unit = r.target === "DPO-A20" ? "%" : " F1";
          const what = r.target === "DPO-A20" ? "DPO" : "HotpotQA";
          return (
            '<div class="bar"><span>' +
            what +
            " · " +
            who[x.client] +
            "</span><strong>" +
            score(x.before) +
            " → " +
            score(x.after) +
            unit +
            "</strong><span>" +
            (x.state === "violated" ? "Fault retained" : "Fault repaired") +
            "</span></div>"
          );
        }),
      )
      .join("");
}
$("origin").onchange = inherited;
inherited();
for (const [k, v] of Object.entries(scenes)) $("scene").add(new Option(v, k));
for (const n of [0, 1, 2, 3, 5, 10])
  $("count").add(new Option(n ? "k = " + n : "Clean", n));
for (const stage of [
  ...new Set(Object.values(cases).flatMap((r) => Object.values(r.stages))),
].sort())
  $("stage").add(new Option(stage, stage));
let active,
  showFix = false;
function showFile() {
  const r = cases[active],
    name = $("filename").value;
  const content = blobs[(showFix ? r.patches : r.files)[name]];
  const el = $("code");
  el.className = name.endsWith(".md") ? "prose" : "";
  el.replaceChildren();
  if (!showFix) el.textContent = content;
  else
    for (const line of content.split("\n")) {
      const span = document.createElement("span");
      span.className = line.startsWith("+")
        ? "plus"
        : line.startsWith("-")
          ? "minus"
          : "";
      span.textContent = line || " ";
      el.append(span);
    }
  el.scrollTop = el.scrollLeft = 0;
}
function mode(fix) {
  const r = cases[active];
  showFix = fix && r.k > 0;
  $("repair").disabled = !r.k;
  pressed($("repair"), showFix);
  pressed($("source"), !showFix);
  const selector = $("filename");
  selector.replaceChildren();
  for (const f of Object.keys(showFix ? r.patches : r.files)) {
    selector.add(new Option(showFix ? f + " · " + r.stages[f] : f, f));
  }
  if (!showFix && r.files["TASK.md"]) selector.value = "TASK.md";
  showFile();
}
function choose(id) {
  active = id;
  const r = cases[id];
  for (const el of $("list").children) pressed(el, el.dataset.id === id);
  $("case").textContent =
    id + "  /  " + (r.k ? "k = " + r.k : "Clean · " + r.control);
  mode(false);
}
function search() {
  const scene = $("scene").value,
    k = $("count").value,
    stage = $("stage").value,
    q = $("query").value.toLowerCase().trim();
  $("list").replaceChildren();
  const ids = Object.keys(cases).filter((key) => {
    const r = cases[key];
    return (
      (!scene || r.scene === scene) &&
      (!k || String(r.k) === k) &&
      (!stage || Object.values(r.stages).includes(stage)) &&
      key.toLowerCase().includes(q)
    );
  });
  for (const id of ids) {
    const b = document.createElement("button");
    b.dataset.id = id;
    b.textContent = id;
    b.append(document.createElement("br"));
    const info = document.createElement("span");
    info.className = "small";
    info.textContent =
      scenes[cases[id].scene] +
      " / " +
      (cases[id].k ? "k = " + cases[id].k : "Clean");
    b.append(info);
    b.onclick = () => choose(id);
    $("list").append(b);
  }
  $("list").scrollTop = 0;
  $("total").textContent =
    ids.length +
    " of 116 projects" +
    (ids.length ? "" : " · Clear one or more filters");
  document.querySelector(".viewer").hidden = !ids.length;
  document.querySelector(".viewer").style.display = ids.length
    ? "flex"
    : "none";
  if (ids.length) choose(ids[0]);
}
function jump(id) {
  for (const k of ["scene", "stage", "count"]) $(k).value = "";
  $("query").value = id;
  search();
  location.hash = "explorer";
}
$("query").oninput = search;
for (const k of ["scene", "stage", "count"]) $(k).onchange = search;
$("source").onclick = () => mode(false);
$("repair").onclick = () => mode(true);
$("filename").onchange = showFile;
search();
