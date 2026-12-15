// MERIDIAN agent mesh — a sphere of dots. Tools live on its surface, agents orbit as small dot-spheres,
// plug in with dotted cables, and every tool call travels as a dot and ripples across the sphere.
import * as THREE from "three";

const TOOLS = [
  ["get_market_snapshot", "snapshot", "mkt"], ["get_security", "security", "mkt"], ["compare_securities", "compare", "mkt"],
  ["refresh_market_data", "refresh", "mkt"], ["list_portfolios", "portfolios", "pf"], ["get_portfolio", "holdings", "pf"],
  ["analyze_portfolio_risk", "risk", "risk"], ["backtest_var_model", "var-test", "risk"], ["stress_test_portfolio", "stress", "risk"],
  ["run_custom_shock", "shock", "risk"], ["check_compliance", "compliance", "risk"], ["tax_vs_risk_frontier", "frontier", "dec"],
  ["propose_rebalance", "propose", "dec"], ["get_proposal", "proposal", "dec"], ["decide_proposal", "decide", "dec"],
  ["get_trade_blotter", "blotter", "dec"], ["backtest_strategies", "backtest", "res"], ["verify_audit_trail", "audit", "gov"],
  ["generate_risk_report", "report", "gov"], ["reset_demo_data", "reset", "gov"]];
const GC = {mkt: 0x3ad0ff, pf: 0xd7e3d7, risk: 0x00ff88, dec: 0xffb000, res: 0xc58bff, gov: 0xff6bd6};
const GREEN = 0x00ff88, RED = 0xff4d4d, AMBER = 0xffb000;
const BASE = new THREE.Color(0x35b878);

const host = document.getElementById("mesh"), hud = document.getElementById("meshhud");
const renderer = new THREE.WebGLRenderer({antialias: true});
renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
host.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x000000);
const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 200);
const uScale = {value: 400};
function resize() {
  const w = host.clientWidth, h = host.clientHeight; if (!w || !h) return;
  renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
  uScale.value = h * renderer.getPixelRatio() * 0.5;
}
new ResizeObserver(resize).observe(host);

// ---------- one round-dot material for everything --------------------------------------------------------------
function dotMaterial(depthFade) {
  return new THREE.ShaderMaterial({
    transparent: true, depthWrite: false,
    uniforms: {uScale, uFade: {value: depthFade ? 1 : 0}},
    vertexShader: `
      attribute float size; attribute float alpha; attribute vec3 color;
      uniform float uScale; uniform float uFade;
      varying vec3 vC; varying float vA;
      void main(){
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vec4 mv = viewMatrix * wp;
        float facing = dot(normalize(wp.xyz), normalize(cameraPosition));
        vA = alpha * mix(1.0, mix(0.22, 1.0, smoothstep(-0.55, 0.65, facing)), uFade);
        vC = color;
        gl_PointSize = size * uScale / -mv.z;
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: `
      varying vec3 vC; varying float vA;
      void main(){ vec2 c = gl_PointCoord - 0.5; float d = length(c); if (d > 0.5) discard;
        gl_FragColor = vec4(vC, vA * smoothstep(0.5, 0.36, d)); }`,
  });
}
function dotLayer(n, depthFade) {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(n * 3), 3));
  g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(n * 3), 3));
  g.setAttribute("size", new THREE.BufferAttribute(new Float32Array(n), 1));
  g.setAttribute("alpha", new THREE.BufferAttribute(new Float32Array(n), 1));
  const p = new THREE.Points(g, dotMaterial(depthFade)); p.frustumCulled = false; return p;
}
function fib(n, r) {
  const out = [], ga = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < n; i++) { const y = 1 - (i + .5) / n * 2, rr = Math.sqrt(1 - y * y), a = i * ga;
    out.push(new THREE.Vector3(Math.cos(a) * rr * r, y * r, Math.sin(a) * rr * r)); }
  return out;
}

// ---------- the sphere (MCP server) ---------------------------------------------------------------------------------
const R = 4;
const globe = new THREE.Group(); globe.rotation.z = 0.22; scene.add(globe);
const SP = fib(3200, R), sphere = dotLayer(SP.length, true); globe.add(sphere);
const sDir = SP.map(p => p.clone().normalize());
{ const pa = sphere.geometry.attributes.position; SP.forEach((p, i) => pa.setXYZ(i, p.x, p.y, p.z)); }
const ripples = [];
function ripple(dirLocal, color, reach = 1.1, life = 1.4, strength = 1) {
  ripples.push({d: dirLocal.clone().normalize(), c: new THREE.Color(color), reach, life, t: 0, strength});
}
// equator + meridian rings of fine dots
const rings = dotLayer(720, false); globe.add(rings);
{ const pa = rings.geometry.attributes.position, ca = rings.geometry.attributes.color, sa = rings.geometry.attributes.size, aa = rings.geometry.attributes.alpha;
  for (let i = 0; i < 720; i++) { const a = (i % 360) / 360 * Math.PI * 2, r = R * 1.32;
    if (i < 360) pa.setXYZ(i, Math.cos(a) * r, 0, Math.sin(a) * r); else pa.setXYZ(i, Math.cos(a) * r * .0 + 0, Math.sin(a) * r, Math.cos(a) * r);
    ca.setXYZ(i, .1, .45, .3); sa.setX(i, .06); aa.setX(i, i % 3 ? .3 : .55); } }

// ---------- tools: points on the surface ----------------------------------------------------------------------------
function label(text, color, h) {
  const c = document.createElement("canvas"), g = c.getContext("2d"), fs = 40;
  const lines = Array.isArray(text) ? text : [text];
  g.font = `500 ${fs}px ui-monospace,Menlo,monospace`;
  c.width = Math.ceil(Math.max(...lines.map(l => g.measureText(l).width)) + 16); c.height = Math.ceil(fs * 1.25 * lines.length + 8);
  g.textAlign = "center"; g.textBaseline = "top";
  lines.forEach((l, i) => { g.font = `${i ? 400 : 500} ${i ? fs * .75 : fs}px ui-monospace,Menlo,monospace`;
    g.fillStyle = i ? "rgba(160,175,160,.9)" : color; g.fillText(l, c.width / 2, 4 + i * fs * 1.25); });
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({map: t, transparent: true, depthWrite: false}));
  s.scale.set(h * c.width / (fs * 1.25), h * c.height / (fs * 1.25), 1); s.userData.h = h; return s;
}
function relabel(s, text, color) { const n = label(text, color, s.userData.h); s.material.map.dispose();
  s.material.map = n.material.map; s.scale.copy(n.scale); s.material.needsUpdate = true; }
const hex = n => "#" + n.toString(16).padStart(6, "0");

const anchors = fib(TOOLS.length, 1);
const tools = TOOLS.map(([id, name, g], i) => {
  const d = anchors[i].clone().normalize(), col = GC[g];
  const l = label(name, hex(col), .24); l.position.copy(d.clone().multiplyScalar(R + .55)); globe.add(l);
  return {id, name, col: new THREE.Color(col), d, l, heat: 0};
});
const toolBy = Object.fromEntries(tools.map(t => [t.id, t]));
const TRADING = new Set(["propose_rebalance", "decide_proposal"]);  // frozen by the desk's kill switch
const RED_C = new THREE.Color(0xff3030);
let halted = false;
const toolWorld = t => globe.localToWorld(t.d.clone().multiplyScalar(R + .05));

// ---------- agents --------------------------------------------------------------------------------------------------
const MINI = fib(110, .48);
const agents = new Map();
function agent(name, human = false) {
  human = human || name === "desk";
  if (agents.has(name)) return agents.get(name);
  const col = new THREE.Color(human ? AMBER : GREEN);
  const l = label([name, human ? (name === "desk" ? "human desk" : "human approver") : "connecting"], hex(human ? AMBER : GREEN), .36); scene.add(l);
  const ag = {name, human, col, l, plug: 0, target: 0, flash: 0, until: 0, calls: 0, status: "", ang: Math.random() * 6.28,
    phase: Math.random() * 6.28, born: performance.now(), pos: new THREE.Vector3(30, 0, 0), spin: 0, seen: false};
  agents.set(name, ag); return ag;
}

// ---------- dynamic dots: agent spheres, cables, packets, sparks ----------------------------------------------------
const dyn = dotLayer(12000, false); scene.add(dyn);
let dn = 0;
const dp = dyn.geometry.attributes.position, dc = dyn.geometry.attributes.color, ds = dyn.geometry.attributes.size, da = dyn.geometry.attributes.alpha;
function dot(p, c, size, a) { if (dn >= 12000) return; dp.setXYZ(dn, p.x, p.y, p.z); dc.setXYZ(dn, c.r, c.g, c.b); ds.setX(dn, size); da.setX(dn, a); dn++; }

const packets = [], sparks = [], floats = [];
function arc(a, b, lift) { const mid = a.clone().add(b).multiplyScalar(.5); mid.setLength(Math.max(mid.length(), R) + lift);
  return new THREE.QuadraticBezierCurve3(a, mid, b); }
function send(points, color, dur, onHop, size = .26) { packets.push({points, c: new THREE.Color(color), dur, onHop, seg: 0, t: 0, size}); }
function spray(p, color, n, speed = 1) { for (let i = 0; i < n; i++) sparks.push({p: p.clone(),
  v: new THREE.Vector3().randomDirection().multiplyScalar((.02 + Math.random() * .05) * speed), c: new THREE.Color(color), life: 1}); }
function float(text, pos, color) { const s = label(text, hex(color), .42); s.position.copy(pos); scene.add(s); floats.push({s, t: 0}); }

const cam = {want: new THREE.Vector3(), focus: new THREE.Vector3(), dist: 17, wantDist: 17, until: 0};
function lookAt(p, ms = 2500, dist = 14) { cam.want.copy(p).multiplyScalar(.35); cam.push = dist / 17; cam.until = performance.now() + ms; }
function say(html, color = "#00ff88") { hud.innerHTML = `<span style="color:${color}">▸</span> ${html}`;
  hud.classList.remove("in"); void hud.offsetWidth; hud.classList.add("in"); }
const toLocal = w => globe.worldToLocal(w.clone()).normalize();

// ---------- events --------------------------------------------------------------------------------------------------
function fire(c) {
  if (c.tool === "__connect__" || c.tool === "__disconnect__") {
    const on = c.tool === "__connect__", ag = agent(c.actor); ag.target = on ? 1 : 0;
    spray(ag.pos, on ? GREEN : RED, 40, 1); float(on ? "plugged in" : "unplugged", ag.pos.clone().add(new THREE.Vector3(0, 1.4, 0)), on ? GREEN : RED);
    if (on) setTimeout(() => ripple(toLocal(ag.pos), GREEN, 1.6, 1.8), 900);
    lookAt(ag.pos, 2600, 15);
    say(`<b>${c.actor}</b> ${on ? "opened an MCP session" : "closed its MCP session"}`, on ? "#00ff88" : "#ff4d4d");
    return;
  }
  if (c.tool === "__tools_list__") {
    const ag = agent(c.actor); ag.target = 1; const a = c.args || {};
    float(`sees ${a.visible} of ${a.total} tools`, ag.pos.clone().add(new THREE.Vector3(0, 1.4, 0)), GREEN);
    for (const t of tools) t.heat = Math.max(t.heat, .5);
    say(`<b>${c.actor}</b> tools/list → ${a.visible} of ${a.total} tools <span style="opacity:.55">(${c.role || "?"})</span>`);
    return;
  }
  if (c.tool === "__unauthorized__") {
    float("401 · unknown caller", new THREE.Vector3(0, R + 1.6, 0), RED);
    say(`<span style="color:#ff4d4d">connection refused · ${c.summary}</span>`, "#ff4d4d");
    return;
  }
  const t = toolBy[c.tool]; if (!t) return;
  let src = agent(c.actor); src.target = 1; src.calls++;
  const approver = c.tool === "decide_proposal" && c.args && c.args.approver;
  if (approver && approver !== c.actor) { src = agent(approver, true); src.target = 1; src.until = performance.now() + 9000; }
  const col = !c.ok ? RED : approver ? AMBER : t.col.getHex();
  const dur = 700 + Math.min(c.ms || 0, 3000) * .4;
  say(`<b>${c.actor}</b> → ${c.tool}${approver ? ` <span style="color:#ffb000">· ${approver}</span>` : ""} <span style="opacity:.55">${Math.round(c.ms)}ms</span>`);
  send([() => src.pos.clone(), () => toolWorld(t)], col, dur, () => {
    t.heat = 1; ripple(t.d, col, c.ok ? .9 : 1.4, 1.3, c.ok ? 1 : 1.4);
    float(`${t.name} ${Math.round(c.ms)}ms`, toolWorld(t).multiplyScalar(1.22), col);
    if (!c.ok) {
      const label = { role: "permission denied", halt: "trading halted", rate: "rate limited" }[c.gate] ||
        (/approver|approve up to|note|code|segregation/i.test(c.summary || "") ? "access denied" : "refused");
      float(label, new THREE.Vector3(0, R + 1.6, 0), RED); lookAt(toolWorld(t), 2200, 13);
      say(`<span style="color:#ff4d4d">${(c.summary || "").slice(0, 110)}</span>`, "#ff4d4d");
    }
    if (/EXECUTED/.test(c.summary || "")) {
      const n = +((c.summary.match(/(\d+) fills/) || [])[1] || 10);
      float(`executed · ${n} fills`, new THREE.Vector3(0, R + 1.6, 0), GREEN); lookAt(new THREE.Vector3(), 3200, 13);
      say(`<span style="color:#00ff88">trade executed on paper venue · ${n} fills</span>`);
      for (let i = 0; i < n; i++) setTimeout(() => ripple(new THREE.Vector3().randomDirection(), GREEN, 1.3, 1.6, .8), i * 110);
    }
    send([() => toolWorld(t), () => src.pos.clone()], c.ok ? 0xbfffe0 : RED, dur * .8, () => { src.flash = 1; }, .2);
  });
}

let queueAt = 0;
window.Ring = {
  onCalls(calls, live) {
    if (!live) return;
    const now = performance.now(); queueAt = Math.max(queueAt, now);
    for (const c of calls) { setTimeout(() => fire(c), queueAt - now); queueAt += 520; }
  },
  setHalt(h, live) {
    const now = !!h; if (now === halted) return; halted = now;
    for (const id of TRADING) { const t = toolBy[id]; if (!t) continue;
      relabel(t.l, now ? `${t.name} · OFFLINE` : t.name, now ? "#ff3030" : hex(t.col.getHex()));
      if (live) ripple(t.d, now ? RED : GREEN, 1.4, 1.6, 1.2); }
    if (live) { float(now ? "trading halted by the desk" : "trading resumed", new THREE.Vector3(0, R + 1.6, 0), now ? RED : GREEN);
      say(now ? `<span style="color:#ff4d4d">KILL SWITCH · trading tools offline for every agent</span>` : `<span style="color:#00ff88">trading resumed by the desk</span>`); }
  },
  setAgents(list, live) {
    for (const a of list) { const ag = agent(a.actor); ag.calls = a.calls;
      if (!ag.seen) { ag.seen = true; if (!live && a.sessions > 0) ag.plug = 1; }
      ag.target = a.sessions > 0 ? 1 : 0; }
  },
};
if (window.__meshBoot) window.Ring.setAgents(window.__meshBoot, false);

// ---------- loop ----------------------------------------------------------------------------------------------------
const clock = new THREE.Clock(), tmp = new THREE.Color(), V = new THREE.Vector3();
function frame() {
  const dt = Math.min(clock.getDelta(), .05), T = clock.elapsedTime;
  globe.rotation.y += dt * .07;

  // sphere dots: base + ripples + tool hotspots
  for (const r of ripples) r.t += dt / r.life;
  for (let i = ripples.length - 1; i >= 0; i--) if (ripples[i].t >= 1) ripples.splice(i, 1);
  tools.forEach(t => { t.heat *= .97; t.l.material.opacity = .55 + t.heat * .45; });
  const ca = sphere.geometry.attributes.color, sa = sphere.geometry.attributes.size, aa = sphere.geometry.attributes.alpha;
  for (let i = 0; i < sDir.length; i++) {
    const d = sDir[i]; let k = 0; tmp.copy(BASE);
    let size = .12, a = .78;
    for (const r of ripples) {
      const ang = Math.acos(Math.max(-1, Math.min(1, d.dot(r.d)))), front = r.t * r.reach * 1.2;
      const w = Math.exp(-Math.pow((ang - front) / .09, 2)) * (1 - r.t) * r.strength;
      if (w > .01) { tmp.lerp(r.c, Math.min(1, w)); k = Math.max(k, w); }
    }
    for (const t of tools) { const dd = d.dot(t.d); if (dd > .985) { const w = (dd - .985) / .015;
      const off = halted && TRADING.has(t.id);
      tmp.lerp(off ? RED_C : t.col, Math.min(1, .35 + t.heat) * w); k = Math.max(k, w * (off ? .25 : .3 + t.heat)); } }
    ca.setXYZ(i, tmp.r, tmp.g, tmp.b); sa.setX(i, size + k * .12); aa.setX(i, Math.min(1, a + k * .4));
  }
  ca.needsUpdate = sa.needsUpdate = aa.needsUpdate = true;

  // dynamic dots
  dn = 0;
  const list = [...agents.values()].sort((a, b) => a.born - b.born), n = Math.max(1, list.length);
  list.forEach((ag, k) => {
    if (ag.human && ag.until && performance.now() > ag.until) ag.target = 0;
    ag.plug += (ag.target - ag.plug) * Math.min(1, dt * 1.5); ag.flash *= .93; ag.spin += dt * (.5 + ag.flash * 3);
    const want = T * .05 + k * Math.PI * 2 / n + (ag.human ? .5 : 0); ag.ang += (want - ag.ang) * Math.min(1, dt);
    const r = 8.2 + (1 - ag.plug) * 3.5, y = (k % 3 - 1) * 1.6 + Math.sin(T * .6 + ag.phase) * .35;
    ag.pos.set(Math.cos(ag.ang) * r, y, Math.sin(ag.ang) * r);
    const vis = .25 + .75 * ag.plug, cs = Math.cos(ag.spin), sn = Math.sin(ag.spin);
    for (const m of MINI) { V.set(m.x * cs - m.z * sn, m.y, m.x * sn + m.z * cs).multiplyScalar(1 + ag.flash * .25).add(ag.pos);
      dot(V, ag.col, .09 + ag.flash * .05, vis * (.55 + .45 * Math.max(0, m.y / .48 + .2))); }
    ag.l.position.copy(ag.pos).add(V.set(0, -1.05, 0)); ag.l.material.opacity = .35 + .65 * ag.plug;
    const status = ag.human ? (ag.name === "desk" ? "human desk" : "human approver") : `${ag.target ? "plugged in" : "offline"} · ${ag.calls} calls`;
    if (status !== ag.status) { ag.status = status; relabel(ag.l, [ag.name, status], hex(ag.col.getHex())); }
    // dotted cable to the nearest point of the sphere, marching dots
    if (ag.plug > .01) {
      const end = ag.pos.clone().setLength(R * 1.03), cv = arc(ag.pos.clone().multiplyScalar(.94), end, .6);
      const N = 34, shown = Math.floor(N * ag.plug);
      for (let i = 0; i < shown; i++) { const u = i / (N - 1), march = (u * 6 - T * 1.6) % 1;
        dot(cv.getPoint(u), ag.col, .08, (.25 + .55 * Math.pow(1 - Math.abs(march < 0 ? march + 1 : march), 4)) * ag.plug); }
    }
  });
  // packets: a dot with a dotted tail along an arc
  for (let i = packets.length - 1; i >= 0; i--) {
    const p = packets[i]; p.t += dt * 1000 / p.dur;
    const a = p.points[0](), b = p.points[1](), cv = arc(a, b, 1.2 + a.distanceTo(b) * .08);
    const u = Math.min(1, p.t), e = u < .5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
    for (let j = 0; j < 14; j++) { const uu = e - j * .018; if (uu < 0) break;
      dot(cv.getPoint(uu), p.c, p.size * (1 - j / 16), 1 - j / 14); }
    if (p.t >= 1) { packets.splice(i, 1); p.onHop && p.onHop(); }
  }
  for (let i = sparks.length - 1; i >= 0; i--) { const s = sparks[i]; s.p.add(s.v); s.v.multiplyScalar(.96); s.life -= dt * .9;
    if (s.life <= 0) { sparks.splice(i, 1); continue; } dot(s.p, s.c, .09, s.life); }
  dyn.geometry.setDrawRange(0, dn);
  dp.needsUpdate = dc.needsUpdate = ds.needsUpdate = da.needsUpdate = true;

  for (let i = floats.length - 1; i >= 0; i--) { const f = floats[i]; f.t += dt / 2.2; f.s.position.y += dt * .5;
    f.s.material.opacity = f.t < .12 ? f.t / .12 : 1 - (f.t - .12) / .88;
    if (f.t >= 1) { scene.remove(f.s); f.s.material.map.dispose(); f.s.material.dispose(); floats.splice(i, 1); } }

  // camera: slow orbit, gentle push toward events
  // fit: keep the whole agent orbit (radius ~11) inside the frame at any aspect ratio
  const hf = 2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * camera.aspect);
  const fit = Math.max(6.2 / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)), 9.8 / Math.tan(hf / 2));
  if (performance.now() > cam.until) { cam.want.set(0, 0, 0); cam.push = 1; }
  cam.wantDist = fit * (cam.push || 1);
  cam.focus.lerp(cam.want, Math.min(1, dt * 1.2)); cam.dist += (cam.wantDist - cam.dist) * Math.min(1, dt);
  const ang = T * .04;
  camera.position.set(cam.focus.x + Math.cos(ang) * cam.dist, 4.2 + Math.sin(T * .15) * 1.2, cam.focus.z + Math.sin(ang) * cam.dist);
  camera.lookAt(cam.focus);
  const st = document.getElementById("ringstat");
  if (st) st.textContent = `${list.filter(a => a.target > 0).length} plugged · ${tools.length} tools · ${packets.length} in flight`;
  renderer.render(scene, camera);
  requestAnimationFrame(frame);
}
resize(); say("mesh online · waiting for agents"); frame();
