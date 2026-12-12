/* Junkyard Biomimicry showcase. Renders what the project files hold; the only thing computed
   here is forward kinematics for display. No network request is made. */
(function () {
  'use strict';
  const T = window.THREE;
  const D = JSON.parse(document.getElementById('data').textContent);
  const F = D.files;
  const SK = F['skeleton.json'], MO = F['motion.json'], GAIT = F['gait.json'], KG = F['kinematic_graph.json'];
  const SH = F['shell.json'], CAM = F['cameras.json'], REP = F['report.json'];
  const $ = (s) => document.querySelector(s);
  const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
  const PROV = ['observed', 'inferred', 'synthetic', 'measured', 'designed', 'simulated'];
  const PCOL = { observed: 0x34c98a, measured: 0x3aa0ff, inferred: 0xf2b53a, synthetic: 0xb388ff, designed: 0x9aa3b2, simulated: 0x5fd4e0 };
  const STRENGTH = ['designed', 'synthetic', 'simulated', 'inferred', 'observed', 'measured'];
  const ACCENT = 0xff7a1a;
  const Lref = SK.reference_length_m.value;

  // ---------- numbers: every figure on a panel carries the file and path it was read from ----------
  const badge = (p) => `<span class="badge ${p}" data-prov="${p}">${p}</span>`;
  const conf = (c) => c == null ? '' : `<span class="conf" title="confidence ${c}"><i style="width:${Math.round(c * 100)}%"></i></span>`;
  function num(value, digits, unit, src, scale) {
    if (value == null) return '<span class="muted">unknown</span>';
    const shown = (value * (scale || 1)).toFixed(digits);
    return `<span class="num" data-src="${src}" data-raw="${value}" data-scale="${scale || 1}" data-digits="${digits}">${shown}</span>${unit ? ' ' + unit : ''}`;
  }
  // a number printed with the decimals the file holds (gate values in the report)
  const asHeld = (v, src) => { const t = String(v); return /^-?\d+(\.\d+)?$/.test(t) ? num(v, (t.split('.')[1] || '').length, '', src) : t; };
  const qn = (q, digits, unit, src, scale) => num(q.value, digits, unit, src + '.value', scale) + ' ' + badge(q.provenance);

  // ---------- small maths ----------
  const V = (a) => new T.Vector3(a[0], a[1], a[2]);
  function quatFromRotvec(r) {
    const a = Math.hypot(r[0], r[1], r[2]);
    return a < 1e-12 ? new T.Quaternion() : new T.Quaternion().setFromAxisAngle(new T.Vector3(r[0] / a, r[1] / a, r[2] / a), a);
  }
  const quatAxis = (axis, angle) => new T.Quaternion().setFromAxisAngle(axis, angle);
  function sampleAt(phase, K) { const x = ((phase % 1) + 1) % 1 * K; const i = Math.floor(x) % K; return [i, (i + 1) % K, x - Math.floor(x)]; }
  const lerp = (a, b, t) => a + (b - a) * t;
  const lerp3 = (a, b, t) => new T.Vector3(lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t));

  // ---------- model tables ----------
  const names = MO ? MO.joints : SK.joints.filter((j) => j.present).map((j) => j.id);
  const linkIds = SK.links.map((l) => l.id);
  const linkOf = Object.fromEntries(SK.links.map((l) => [l.id, l]));
  const rootLink = SK.links.find((l) => l.parent == null);
  const rest = Object.fromEntries(SK.joints.filter((j) => j.present).map((j) => [j.id, j.rest_position_m.value]));
  const restCentre = rootLink.points.reduce((s, k) => s.add(V(rest[k])), new T.Vector3()).multiplyScalar(1 / rootLink.points.length);
  const restGround = Math.min(...Object.values(rest).map((p) => p[2]));
  const K = MO ? MO.samples : 1;
  const hasMotion = !!D.motion, hasKin = !!KG;
  const provCode = MO ? Object.fromEntries(Object.entries(MO.provenance_codes).map(([k, v]) => [v, k])) : {};
  const weakest = (list) => list.reduce((a, b) => (STRENGTH.indexOf(a) <= STRENGTH.indexOf(b) ? a : b));
  const kpProv = (name) => {
    if (!hasMotion) return [SK.joints.find((j) => j.id === name).rest_position_m.provenance];
    return D.motion.provenance[names.indexOf(name)].map((c) => provCode[c]);
  };
  const feet = GAIT ? Object.keys(GAIT.feet) : [];
  // a joint the model file flags `observed: false` is drawn ghosted and held at its neutral angle (never animated)
  const unobserved = new Set((KG ? KG.joints : []).filter((j) => j.observed === false).map((j) => j.id));
  const jointOfLink = Object.fromEntries((KG ? KG.joints : []).map((j) => [j.child, j]));
  const linkSeen = (id) => !(jointOfLink[id] && unobserved.has(jointOfLink[id].id));
  const alt = {};      // joint id -> candidate model shown instead of the chosen one (display only)
  const drag = {};     // coordinate id -> angle in degrees set by hand

  function jointDef(j) {
    const pick = alt[j.id] && j.candidates.find((c) => c.model === alt[j.id]);
    return pick ? { home: pick.home, coords: pick.coordinates } : { home: j.home, coords: j.coordinates };
  }

  // ---------- poses: link id -> {q, p}; keypoints: name -> Vector3 ----------
  function poseRest() {
    const links = {}, kps = {};
    const lift = new T.Vector3(0, 0, -restGround);
    for (const l of SK.links) links[l.id] = { q: new T.Quaternion(), p: (l.parent == null ? restCentre.clone() : V(rest[l.origin])).add(lift) };
    for (const n of names) kps[n] = V(rest[n]).add(lift);
    return { links, kps };
  }
  function poseMotion(phase) {
    const [i, j, t] = sampleAt(phase, K);
    const P = D.motion.positions, Rv = D.motion.link_rotation;
    const kps = {}, links = {};
    names.forEach((n, a) => { kps[n] = lerp3(P[i][a], P[j][a], t); });
    MO.links.forEach((id, a) => {
      const q = quatFromRotvec(Rv[i][a]).slerp(quatFromRotvec(Rv[j][a]), t);
      const l = linkOf[id];
      const p = l.parent == null ? l.points.reduce((s, k) => s.add(kps[k]), new T.Vector3()).multiplyScalar(1 / l.points.length) : kps[l.origin].clone();
      links[id] = { q, p };
    });
    return { links, kps };
  }
  function poseKin(phase, useDrag) {
    const [i, j, t] = sampleAt(phase, K);
    const rt = KG.root_trajectory;
    const links = {}, kps = {}, axes = {};
    links[KG.root] = { q: quatFromRotvec(rt.rotation[i]).slerp(quatFromRotvec(rt.rotation[j]), t), p: lerp3(rt.position_m[i], rt.position_m[j], t) };
    for (const jt of KG.joints) {
      const par = links[jt.parent], def = jointDef(jt);
      const q = par.q.clone().multiply(quatFromRotvec(def.home));
      axes[jt.id] = [];
      const still = unobserved.has(jt.id);
      for (const c of def.coords) {
        let a0 = c.trajectory_deg[i], a1 = c.trajectory_deg[j];
        if (a1 - a0 > 180) a1 -= 360; else if (a0 - a1 > 180) a1 += 360;
        let ang = still ? (c.neutral_deg != null ? c.neutral_deg : 0) : lerp(a0, a1, t);
        if (useDrag && !still) { if (S.locks[c.id] != null) ang = S.locks[c.id]; else if (drag[c.id] != null) ang = drag[c.id]; }
        const ax = V(c.axis_child);
        axes[jt.id].push({ frame: q.clone(), axis: ax, angle: ang });
        q.multiply(quatAxis(ax, ang * Math.PI / 180));
      }
      links[jt.child] = { q, p: par.p.clone().add(V(jt.origin_m).applyQuaternion(par.q)) };
    }
    for (const l of KG.links) for (const [k, off] of Object.entries(l.points_m)) kps[k] = links[l.id].p.clone().add(V(off).applyQuaternion(links[l.id].q));
    return { links, kps, axes };
  }
  const poseFor = (stage, phase) => (stage === 3 && hasKin ? poseKin(phase, true) : stage >= 2 && hasMotion ? poseMotion(phase) : poseRest());

  // ---------- scene ----------
  const canvas = $('#gl');
  const renderer = new T.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = T.PCFSoftShadowMap;
  renderer.toneMapping = T.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.05;
  const scene = new T.Scene();
  scene.background = new T.Color();
  const camera = new T.PerspectiveCamera(35, 1, 0.01, 100);
  camera.up.set(0, 0, 1);
  // soft studio light: a broad sky, one key light that throws the ground shadow, a cool fill
  const hemi = new T.HemisphereLight(0xffffff, 0xcfcabd, 1.25); scene.add(hemi);
  const sun = new T.DirectionalLight(0xffffff, 1.7); sun.position.set(1.2 * Lref * 2, 2.0 * Lref * 2, 3.0 * Lref * 2); sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048); sun.shadow.radius = 6; sun.shadow.bias = -0.0004;
  Object.assign(sun.shadow.camera, { left: -Lref * 2.4, right: Lref * 2.4, top: Lref * 2.4, bottom: -Lref * 2.4, near: 0.01, far: Lref * 14 });
  scene.add(sun); scene.add(sun.target);
  const fill = new T.DirectionalLight(0xbfd4ff, 0.45); fill.position.set(-2, -1.5, 1.0); scene.add(fill);
  // what the metal reflects: a pale room with three soft light panels, rendered once into an environment map
  (function studio() {
    const room = new T.Scene();
    room.add(new T.Mesh(new T.SphereGeometry(20, 24, 12), new T.MeshBasicMaterial({ color: 0xbdbab3, side: T.BackSide })));
    const panel = (x, y, z, w, h, v) => { const m = new T.Mesh(new T.PlaneGeometry(w, h), new T.MeshBasicMaterial({ color: new T.Color(v, v, v), side: T.DoubleSide })); m.position.set(x, y, z); m.lookAt(0, 0, 0); room.add(m); };
    panel(4, 6, 9, 9, 9, 3.2); panel(-9, -3, 5, 7, 10, 1.6); panel(8, -7, 2, 6, 6, 1.1); panel(0, 0, -9, 30, 30, 0.35);
    const pm = new T.PMREMGenerator(renderer);
    scene.environment = pm.fromScene(room, 0.04).texture; pm.dispose();
  })();
  const cell = Lref * 0.25;
  const ground = new T.Mesh(new T.PlaneGeometry(cell * 48, cell * 48), new T.ShadowMaterial({ opacity: 0.2 })); ground.receiveShadow = true; scene.add(ground);
  let grid = null;
  // themes: the same page in light (default) and dark; a view state, nothing in the project depends on it
  const THEMES = {
    light: { bg: 0xeceae4, grid: [0xc4c0b4, 0xdcd9d0], edge: 0x7d8087, bone: 0x4a4f58, sky: 0xcfcabd, shadow: 0.2, well: '#1c1e2214', ink: '#1c1e22', mute: '#6d727b', zero: '#1c1e2233', stance: '#12845a' },
    dark: { bg: 0x0e1013, grid: [0x3a4150, 0x22262d], edge: 0x20242b, bone: 0xd7dbe2, sky: 0x30343c, shadow: 0.45, well: '#ffffff14', ink: '#e8eaed', mute: '#8b93a1', zero: '#ffffff33', stance: '#34c98a' },
  };
  let TH = THEMES.light;
  const orbit = { target: new T.Vector3(0, 0, Lref * 0.42), az: 2.2, el: 0.22, dist: Lref * 3.9 };
  function placeCamera() {
    const c = Math.cos(orbit.el);
    camera.position.set(orbit.target.x + orbit.dist * c * Math.cos(orbit.az), orbit.target.y + orbit.dist * c * Math.sin(orbit.az), orbit.target.z + orbit.dist * Math.sin(orbit.el));
    camera.lookAt(orbit.target);
  }

  function parseGLB(b64) {
    const bin = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
    const dv = new DataView(bin.buffer);
    const jl = dv.getUint32(12, true);
    const doc = JSON.parse(new TextDecoder().decode(bin.subarray(20, 20 + jl)));
    const start = 20 + jl + 8;
    const acc = (i) => {
      const a = doc.accessors[i], v = doc.bufferViews[a.bufferView];
      const n = a.count * (a.type === 'VEC3' ? 3 : 1), buf = bin.buffer.slice(start + v.byteOffset, start + v.byteOffset + n * 4);
      return a.componentType === 5126 ? new Float32Array(buf) : new Uint32Array(buf);
    };
    return doc.nodes.map((nd) => {
      const pr = doc.meshes[nd.mesh].primitives[0], g = new T.BufferGeometry();
      g.setAttribute('position', new T.BufferAttribute(acc(pr.attributes.POSITION), 3));
      g.setAttribute('normal', new T.BufferAttribute(acc(pr.attributes.NORMAL), 3));
      g.setIndex(new T.BufferAttribute(acc(pr.indices), 1));
      const m = doc.materials[pr.material].pbrMetallicRoughness;
      return { name: nd.name, extras: nd.extras || {}, geometry: g, color: m.baseColorFactor, metal: m.metallicFactor, rough: m.roughnessFactor };
    });
  }

  const linkGroup = {};
  for (const id of linkIds) { linkGroup[id] = new T.Group(); scene.add(linkGroup[id]); }
  const pickable = [];
  const bodyMeshes = [];
  if (D.glb.body) for (const n of parseGLB(D.glb.body)) {
    const mat = new T.MeshStandardMaterial({ color: 0x6f7b8c, roughness: 0.75, metalness: 0.0, transparent: true });
    const mesh = new T.Mesh(n.geometry, mat); mesh.castShadow = true; mesh.userData = { kind: 'link', id: n.extras.link };
    linkGroup[n.extras.link].add(mesh); bodyMeshes.push(mesh); pickable.push(mesh);
  }
  // ---------- the kinematic model as the visual ----------
  // Bars: one per link, from the joint that carries it to its tip, so its length is the link length of the model
  // file. Bearings: one per joint coordinate, a short cylinder on the fitted axis. Nothing here is fitted or sized
  // by the page beyond the bar section, which is a drawing choice.
  const BAR_W = Lref * 0.05, BAR_T = Lref * 0.022;
  const metal = (color, rough, m) => new T.MeshStandardMaterial({ color, metalness: m == null ? 0.9 : m, roughness: rough, transparent: true, envMapIntensity: 1.0 });
  const machine = [];   // {mesh, kind: 'bar'|'lug'|'hub'|'bearing'|'ring'|'bolt'|'pad', link, joint, ci, base, seen}
  const drawn = { bars: [], bearings: [] };
  function part(mesh, info, parent) {
    mesh.castShadow = info.seen !== false; mesh.receiveShadow = true;
    mesh.userData = info.joint ? { kind: 'joint', id: info.joint } : { kind: 'link', id: info.link };
    const rec = Object.assign({ mesh, base: mesh.material.color.clone(), seen: true }, info);
    machine.push(rec); pickable.push(mesh); parent.add(mesh); return rec;
  }
  function barBetween(link, a, b, lateral) {
    const d = b.clone().sub(a), len = d.length(); if (len < 1e-9) return;
    const y = d.clone().multiplyScalar(1 / len);
    let z = lateral.clone().addScaledVector(y, -lateral.dot(y)); if (z.length() < 1e-3) z = new T.Vector3(1, 0, 0).addScaledVector(y, -y.x);
    z.normalize(); const x = new T.Vector3().crossVectors(y, z);
    const q = new T.Quaternion().setFromRotationMatrix(new T.Matrix4().makeBasis(x, y, z));
    const w = Math.min(BAR_W, len * 0.42), seen = linkSeen(link);
    const g = new T.BoxGeometry(w, len, BAR_T);
    const bar = part(new T.Mesh(g, metal(0xe2e5e9, 0.27)), { kind: 'bar', link, seen }, linkGroup[link]);
    bar.mesh.position.copy(a).addScaledVector(d, 0.5); bar.mesh.quaternion.copy(q);
    bar.mesh.add(new T.LineSegments(new T.EdgesGeometry(g), new T.LineBasicMaterial({ color: 0x3a3f47, transparent: true, opacity: 0.55 })));
    // a pocket milled along the bar (a darker inset on both faces): drawing only
    if (len > 3.2 * w) { const pocket = new T.Mesh(new T.BoxGeometry(w * 0.46, len - 2.6 * w, BAR_T * 1.04), metal(0x8e949d, 0.55, 0.7)); bar.mesh.add(pocket); bar.pocket = pocket; }
    for (const end of [a, b]) {
      const lug = part(new T.Mesh(new T.CylinderGeometry(w * 0.62, w * 0.62, BAR_T, 28), metal(0xe2e5e9, 0.27)), { kind: 'lug', link, seen }, linkGroup[link]);
      lug.mesh.position.copy(end); lug.mesh.quaternion.setFromUnitVectors(UPY, z);
    }
    if (jointOfLink[link]) drawn.bars.push({ link, length_m: len });
  }
  const UPY = new T.Vector3(0, 1, 0), LAT = new T.Vector3(0, 1, 0);
  if (hasKin) for (const l of KG.links) {
    if (l.parent == null) {   // the trunk: a hub at the link origin and a bar to each mount it carries
      // the trunk is a frame: a cross-member between each left and right mount, and a spine through the
      // midline points and the middles of the cross-members, front to back. Only points of the file are joined.
      const pts = Object.values(l.points_m).map(V), tol = Lref * 0.01, used = new Set(), mid = [];
      pts.forEach((a, i) => { if (used.has(i) || Math.abs(a.y) < tol) return;
        const k = pts.findIndex((b, n) => n !== i && !used.has(n) && Math.abs(b.y + a.y) < tol && Math.abs(b.x - a.x) < tol && Math.abs(b.z - a.z) < tol);
        if (k < 0) return; used.add(i); used.add(k); barBetween(l.id, a, pts[k], new T.Vector3(1, 0, 0)); mid.push(a.clone().add(pts[k]).multiplyScalar(0.5)); });
      pts.forEach((a, i) => { if (!used.has(i) && Math.abs(a.y) < tol) { used.add(i); mid.push(a); } });
      mid.sort((a, b) => b.x - a.x);
      for (let i = 1; i < mid.length; i++) barBetween(l.id, mid[i - 1], mid[i], LAT);
      pts.forEach((a, i) => { if (!used.has(i)) barBetween(l.id, new T.Vector3(), a, new T.Vector3(0, 0, 1)); });   // anything else hangs from the link origin
    } else if (l.tip_m) {
      const jt = jointOfLink[l.id], cs = jt ? jt.coordinates : [];
      barBetween(l.id, new T.Vector3(), V(l.tip_m), cs.length ? V(cs[cs.length - 1].axis_child) : LAT);
    }
  }
  const modelGroup = new T.Group(); scene.add(modelGroup);   // bearings and pads: placed in the world at every pose
  const bearings = [], pads = [];
  // skeleton: a ball per keypoint and a stick per bone
  const skel = new T.Group(); scene.add(skel);
  const ballGeo = new T.SphereGeometry(1, 16, 12), stickGeo = new T.CylinderGeometry(1, 1, 1, 10);
  const balls = {};
  names.forEach((n, a) => {
    const p = weakest(kpProv(n)), c = hasMotion ? D.motion.confidence[a] : 1;
    const m = new T.Mesh(ballGeo, new T.MeshStandardMaterial({ color: PCOL[p], roughness: 0.5 }));
    m.userData = { kind: 'keypoint', id: n, r: Lref * (0.012 + 0.012 * c) }; m.scale.setScalar(m.userData.r); skel.add(m); balls[n] = m; pickable.push(m);
  });
  const bones = [];
  for (const l of SK.links) {
    if (l.parent == null) l.points.forEach((k) => bones.push({ a: k, b: null, link: l.id })); else bones.push({ a: l.origin, b: l.tip, link: l.id });
  }
  const UP = UPY;
  function stick(mesh, a, b, r) {
    const d = b.clone().sub(a), len = d.length();
    mesh.position.copy(a).addScaledVector(d, 0.5); mesh.scale.set(r, Math.max(len, 1e-6), r);
    mesh.quaternion.setFromUnitVectors(UP, d.multiplyScalar(1 / Math.max(len, 1e-9)));
  }
  const boneMat = new T.MeshStandardMaterial({ color: 0x4a4f58, roughness: 0.6 }), rigidMat = new T.MeshStandardMaterial({ color: ACCENT, roughness: 0.5 });
  const pickedMat = new T.MeshStandardMaterial({ color: 0xffffff, roughness: 0.4, emissive: 0x777777 }), fadedMat = new T.MeshStandardMaterial({ color: 0xd7dbe2, roughness: 0.6, transparent: true, opacity: 0.15, depthWrite: false });
  for (const b of bones) { b.mesh = new T.Mesh(stickGeo, boneMat); skel.add(b.mesh); }

  // kinematic layer: axes, observed-range fans, foot paths, contacts
  const kin = new T.Group(); scene.add(kin);
  const axisObjs = [], fanObjs = [], pathObjs = [], contactObjs = [];
  const jointBalls = {};
  // a ring on each joint that has a locked coordinate (a view state; drawn over the model)
  const LOCKCOL = 0xff4d8d, lockRings = {}, ringGeo = new T.TorusGeometry(1, 0.16, 8, 28);
  if (hasKin) for (const jt of KG.joints) {
    const ring = new T.Mesh(ringGeo, new T.MeshBasicMaterial({ color: LOCKCOL, depthTest: false, transparent: true }));
    ring.scale.setScalar(Lref * 0.036); ring.renderOrder = 10; ring.visible = false; scene.add(ring); lockRings[jt.id] = ring;
  }
  function buildKin() {
    for (const o of [...axisObjs, ...fanObjs, ...pathObjs, ...contactObjs, ...Object.values(jointBalls)]) { kin.remove(o.obj || o); }
    axisObjs.length = fanObjs.length = pathObjs.length = contactObjs.length = 0;
    for (const b of [...bearings, ...pads]) for (const r of b.recs) { r.mesh.parent.remove(r.mesh); machine.splice(machine.indexOf(r), 1); pickable.splice(pickable.indexOf(r.mesh), 1); }
    bearings.length = pads.length = 0; drawn.bearings.length = 0;
    if (!hasKin) return;
    for (const jt of KG.joints) {
      const def = jointDef(jt), seen = !unobserved.has(jt.id);
      // bearings: the outer race in dark steel, a ring in the colour of the axis provenance; the second and third
      // coordinate of a joint nest inside the first. A joint without a coordinate is a bolted plate.
      def.coords.forEach((c, ci) => {
        const k = 1 - 0.22 * ci, r = BAR_W * 0.86 * k, h = BAR_T * (2.3 + 0.5 * ci);
        const race = part(new T.Mesh(new T.CylinderGeometry(r, r, h, 36), metal(0x2c3038, 0.38)), { kind: 'bearing', joint: jt.id, ci, seen }, modelGroup);
        const ring = part(new T.Mesh(new T.CylinderGeometry(r * 0.56, r * 0.56, h * 1.12, 28), metal(PCOL[c.provenance], 0.45, 0.4)), { kind: 'ring', joint: jt.id, ci, seen }, modelGroup);
        bearings.push({ joint: jt.id, ci, recs: [race, ring] });
        drawn.bearings.push({ joint: jt.id, coordinate: c.id, axis_child: c.axis_child.slice() });
      });
      if (!def.coords.length) {
        const bolt = part(new T.Mesh(new T.BoxGeometry(BAR_W * 1.25, BAR_W * 1.25, BAR_T * 1.7), metal(0x2c3038, 0.45)), { kind: 'bolt', joint: jt.id, seen }, linkGroup[jt.child]);
        bearings.push({ joint: jt.id, ci: -1, recs: [bolt] });
      }
      const ball = jointBalls[jt.id] || new T.Mesh(ballGeo, new T.MeshStandardMaterial({ color: ACCENT, roughness: 0.4 }));
      ball.scale.setScalar(Lref * 0.022); ball.userData = { kind: 'joint', id: jt.id }; kin.add(ball);
      if (!jointBalls[jt.id]) { jointBalls[jt.id] = ball; pickable.push(ball); }
      const child = KG.links.find((l) => l.id === jt.child);
      const tip = child.tip_m ? V(child.tip_m) : new T.Vector3(0, 0, -0.1 * Lref);
      def.coords.forEach((c, ci) => {
        const mat = new T.MeshStandardMaterial({ color: PCOL[c.provenance], roughness: 0.4, transparent: true, opacity: 0.35 + 0.65 * c.confidence });
        const obj = new T.Mesh(stickGeo, mat);
        axisObjs.push({ obj, joint: jt.id, ci, r: Lref * (0.004 + 0.008 * c.confidence), len: Lref * 0.11 }); kin.add(obj);
        // fan swept by the child bone over the observed range, in the frame just before this coordinate turns
        const ax = V(c.axis_child);
        let dir = tip.clone();
        for (let k = def.coords.length - 1; k > ci; k--) dir.applyQuaternion(quatAxis(V(def.coords[k].axis_child), 0));
        dir.addScaledVector(ax, -dir.dot(ax));
        if (dir.length() < 1e-6) return;
        dir.setLength(Math.min(tip.length() * 0.55, Lref * 0.14));
        const [lo, hi] = c.observed_range_deg, steps = Math.max(2, Math.ceil((hi - lo) / 4));
        const pts = [0, 0, 0];
        for (let s = 0; s <= steps; s++) { const p = dir.clone().applyQuaternion(quatAxis(ax, (lo + (hi - lo) * s / steps) * Math.PI / 180)); pts.push(p.x, p.y, p.z); }
        const idx = []; for (let s = 1; s <= steps; s++) idx.push(0, s, s + 1);
        const g = new T.BufferGeometry(); g.setAttribute('position', new T.Float32BufferAttribute(pts, 3)); g.setIndex(idx);
        const fan = new T.Mesh(g, new T.MeshBasicMaterial({ color: PCOL[c.provenance], transparent: true, opacity: 0.22, side: T.DoubleSide, depthWrite: false }));
        // the arc that bounds the observed range, and its two end strokes
        const rim = new T.Line(new T.BufferGeometry().setAttribute('position', new T.Float32BufferAttribute(pts.concat(pts.slice(0, 3)), 3)), new T.LineBasicMaterial({ color: PCOL[c.provenance] }));
        fan.add(rim);
        fanObjs.push({ obj: fan, joint: jt.id, ci }); kin.add(fan);
      });
    }
    for (const f of feet) {
      const pts = [];
      for (let k = 0; k <= K; k++) { const p = poseKin(k / K, false).kps[f]; pts.push(p.x, p.y, p.z); }
      const g = new T.BufferGeometry(); g.setAttribute('position', new T.Float32BufferAttribute(pts, 3));
      const line = new T.Line(g, new T.LineBasicMaterial({ color: ACCENT })); pathObjs.push(line); kin.add(line);
      const disc = new T.Mesh(new T.CircleGeometry(Lref * 0.05, 24), new T.MeshBasicMaterial({ color: 0x34c98a, transparent: true, opacity: 0.8, side: T.DoubleSide }));
      contactObjs.push({ obj: disc, foot: f }); kin.add(disc);
      // the pad under the foot: dark rubber, lit while the gait file says the foot is on the ground
      const owner = KG.links.find((l) => f in l.points_m);
      const pad = part(new T.Mesh(new T.CylinderGeometry(BAR_W * 0.8, BAR_W * 0.95, BAR_T * 1.1, 28), new T.MeshStandardMaterial({ color: 0x24272c, roughness: 0.9, metalness: 0, transparent: true })),
        { kind: 'pad', link: owner.id, foot: f, seen: linkSeen(owner.id) }, modelGroup);
      pad.mesh.rotation.x = Math.PI / 2; pads.push({ foot: f, recs: [pad] });
    }
  }

  function applyTheme(name) {
    TH = THEMES[name] || THEMES.light;
    document.body.classList.toggle('dark', TH === THEMES.dark);
    scene.background.setHex(TH.bg); hemi.groundColor.setHex(TH.sky); ground.material.opacity = TH.shadow;
    if (grid) scene.remove(grid);
    grid = new T.GridHelper(cell * 48, 48, TH.grid[0], TH.grid[1]); grid.rotation.x = Math.PI / 2; grid.position.z = 0.0005; scene.add(grid);
    boneMat.color.setHex(TH.bone); fadedMat.color.setHex(TH.bone);
    const b = $('#btn-theme'); if (b) b.textContent = TH === THEMES.dark ? 'Light' : 'Dark';
  }

  // ---------- state ----------
  const S = { stage: hasKin ? 3 : hasMotion ? 2 : 1, compare: false, compareStage: 2, phase: 0, playing: true, speed: 0.25,
    layers: { videos: true, body: false, skeleton: true, model: true, kinematic: true, axes: true, ranges: true, paths: true, contacts: true },
    model: 'solid', isolate: false, selected: null, caption: '', locks: {}, theme: 'light' };   // locks: coordinate id -> angle held in the view, degrees
  // display-only easing of the drawn model: its opacity blends after a click and between tour beats
  const MODEL_OPACITY = { solid: 1, ghost: 0.2, hidden: 0 };
  const GHOST = 0.2;   // a part that was not observed: always this faint, never animated
  const shown = { op: 1 };
  let trans = null, tourOpacity = null;
  const TRANS_MS = 380;
  const STAGES = [[1, 'Geometry'], [2, 'Motion'], [3, 'Kinematics']];
  const stageOK = (s) => s === 1 || (s === 2 && hasMotion) || (s === 3 && hasKin);

  function applyPose(stage, phase) {
    const pose = poseFor(stage, phase);
    for (const id of linkIds) { const g = linkGroup[id], l = pose.links[id]; if (!l) { g.visible = false; continue; } g.visible = true; g.position.copy(l.p); g.quaternion.copy(l.q); }
    const centre = pose.links[rootLink.id].p;
    for (const n of names) if (pose.kps[n]) balls[n].position.copy(pose.kps[n]);
    const L = S.layers, sel = S.selected;
    const selJoint = sel && sel.kind === 'joint' && hasKin ? KG.joints.find((j) => j.id === sel.id) : null;
    const selLink = sel ? (sel.kind === 'link' ? sel.id : selJoint ? selJoint.child : null) : null;
    const iso = S.isolate && selLink;   // isolate: the other links fade and stay clickable
    for (const b of bones) {
      const A = pose.kps[b.a], B = b.b ? pose.kps[b.b] : centre, picked = b.link === selLink && !selJoint;
      b.mesh.material = picked ? pickedMat : iso && b.link !== selLink ? fadedMat : stage === 3 ? rigidMat : boneMat;
      stick(b.mesh, A, B, Lref * (stage === 3 ? 0.009 : 0.006) * (picked ? 1.5 : 1));
    }
    for (const n of names) {
      const b = balls[n], picked = !!sel && sel.kind === 'keypoint' && sel.id === n;
      b.scale.setScalar(b.userData.r * (picked ? 1.9 : 1)); b.material.emissive.setHex(picked ? 0x8a8a8a : 0x000000);
    }
    for (const m of bodyMeshes) {
      m.visible = L.body; const picked = m.userData.id === selLink && !selJoint, faded = iso && m.userData.id !== selLink;
      m.material.emissive.setHex(picked ? 0x553311 : 0x000000); m.material.opacity = faded ? 0.12 : 1; m.material.depthWrite = !faded;
    }
    // model opacity: the mode sets the target, a click or a tour beat eases towards it
    let op = tourOpacity != null ? tourOpacity : MODEL_OPACITY[S.model];
    if (trans) op = lerp(trans.op, op, ease(Math.min(1, (performance.now() - trans.t0) / TRANS_MS)));
    shown.op = op;
    const modelOn = L.model && stage === 3 && hasKin && op > 0.004;
    skel.visible = L.skeleton && !(modelOn && op > 0.9);   // under the solid model the sticks would only repeat the bars
    modelGroup.visible = modelOn;
    const planted = GAIT && stage >= 2 ? sampleAt(phase, K)[0] : -1;
    if (modelOn) {
      for (const b of bearings) {
        if (b.ci < 0) continue;
        const info = pose.axes[b.joint][b.ci], at = pose.links[KG.joints.find((j) => j.id === b.joint).child].p;
        for (const r of b.recs) { r.mesh.visible = !!info; if (info) { r.mesh.position.copy(at); r.mesh.quaternion.copy(info.frame).multiply(new T.Quaternion().setFromUnitVectors(UPY, info.axis)); } }
      }
      for (const pd of pads) pd.recs[0].mesh.position.copy(pose.kps[pd.foot]);
    }
    for (const r of machine) {
      const m = r.mesh, mat = m.material, owner = r.joint ? KG.joints.find((j) => j.id === r.joint).child : r.link;
      if (r.kind !== 'bearing' && r.kind !== 'ring' && r.kind !== 'pad') m.visible = modelOn;
      const faded = iso && owner !== selLink, picked = selJoint ? r.joint === selJoint.id : !!selLink && r.link === selLink;
      const o = op * (r.seen ? 1 : GHOST) * (faded ? 0.12 : 1);
      mat.opacity = o; mat.depthWrite = o > 0.99; m.castShadow = o > 0.5;
      mat.color.copy(r.base); if (!r.seen) mat.color.lerp(new T.Color(TH.bg), 0.55);
      mat.emissive.setHex(picked ? 0x7a3a08 : 0x000000);
      if (r.kind === 'pad' && r.seen && planted >= 0 && GAIT.contact[r.foot] && GAIT.contact[r.foot][planted] === 1) { mat.color.setHex(ACCENT); mat.emissive.setHex(0x8a3500); }
      if (r.pocket) { r.pocket.material.opacity = o; r.pocket.material.depthWrite = o > 0.99; }
      if (m.children[0] && m.children[0].isLineSegments) m.children[0].material.opacity = 0.55 * o;
    }
    for (const jt of hasKin ? KG.joints : []) {
      const ring = lockRings[jt.id];
      ring.visible = stage === 3 && jointDef(jt).coords.some((c) => S.locks[c.id] != null);
      if (ring.visible) { ring.position.copy(pose.links[jt.child].p); ring.quaternion.copy(camera.quaternion); }
    }
    kin.visible = L.kinematic && stage === 3 && hasKin;
    if (kin.visible) {
      for (const jt of KG.joints) { const b = jointBalls[jt.id]; b.visible = !modelOn || op < 0.9; b.position.copy(pose.links[jt.child].p); b.material.color.setHex(sel && sel.kind === 'joint' && sel.id === jt.id ? 0xffffff : ACCENT); }
      for (const a of axisObjs) {
        const info = pose.axes[a.joint][a.ci]; a.obj.visible = L.axes && !!info && !unobserved.has(a.joint); if (!info) continue;
        const o = pose.links[KG.joints.find((j) => j.id === a.joint).child].p, d = info.axis.clone().applyQuaternion(info.frame).multiplyScalar(a.len);
        stick(a.obj, o.clone().sub(d), o.clone().add(d), a.r);
      }
      for (const f of fanObjs) {
        const info = pose.axes[f.joint][f.ci]; f.obj.visible = L.ranges && !!info && !unobserved.has(f.joint); if (!info) continue;
        f.obj.position.copy(pose.links[KG.joints.find((j) => j.id === f.joint).child].p); f.obj.quaternion.copy(info.frame);
      }
      for (const p of pathObjs) p.visible = L.paths;
      const [i] = sampleAt(phase, K);
      for (const c of contactObjs) { c.obj.visible = L.contacts && GAIT.contact[c.foot][i] === 1; c.obj.position.copy(pose.kps[c.foot]); c.obj.position.z = 0.002; }
    }
    const stride = hasMotion ? D.motion.stride[0] : 0;
    grid.position.x = stage >= 2 ? -((stride * phase) % cell) : 0;
  }

  function resize() {
    const r = canvas.parentElement.getBoundingClientRect();
    renderer.setSize(r.width, r.height, false);
    const c = $('#curve'), cr = c.parentElement.getBoundingClientRect();
    c.width = Math.max(10, cr.width * 2); c.height = Math.max(10, cr.height * 2);
  }
  function render() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    placeCamera();
    renderer.setScissorTest(S.compare);
    if (S.compare && stageOK(S.compareStage)) {
      camera.clearViewOffset(); camera.zoom = 0.62; camera.aspect = w / 2 / h; camera.updateProjectionMatrix();
      [[S.stage, 0], [S.compareStage, w / 2]].forEach(([st, x]) => { applyPose(st, S.phase); renderer.setViewport(x, 0, w / 2, h); renderer.setScissor(x, 0, w / 2, h); renderer.render(scene, camera); });
    } else {
      camera.aspect = w / h;
      // the subject sits in the middle of the area the panels leave free
      const free = (sel) => { const e = $(sel); return e ? e.getBoundingClientRect() : null; }, L = free('#left'), R = free('#right'), B = free('#bottom'), Tp = free('#top');
      if (L && R && B && Tp && R.left - L.right > 200) camera.setViewOffset(w, h, Math.round(w / 2 - (L.right + R.left) / 2), Math.round(h / 2 - (Tp.bottom + 56 + B.top) / 2), w, h); else camera.clearViewOffset();
      camera.zoom = L && R && B && Tp ? Math.max(0.45, Math.min(1, 1.05 * Math.min((R.left - L.right) / w, (B.top - Tp.bottom - 56) / h))) : 1;
      camera.updateProjectionMatrix();
      applyPose(S.stage, S.phase); renderer.setViewport(0, 0, w, h); renderer.render(scene, camera);
    }
    const perPx = 2 * orbit.dist * Math.tan(camera.fov * Math.PI / 360) / h / camera.zoom;
    const nice = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1].find((v) => v / perPx > 60) || 1;
    $('#scalebar i').style.width = (nice / perPx) + 'px'; $('#scalebar span').textContent = nice >= 1 ? nice + ' m' : (nice * 100) + ' cm';
  }

  // ---------- panels ----------
  function summary() {
    const rows = [];
    const add = (k, v) => rows.push(`<dt>${k}</dt><dd>${v}</dd>`);
    add('Subject', D.subject);
    add('Body length', qn(SK.reference_length_m, 3, 'm', 'skeleton.json#reference_length_m'));
    const html = [`<h3>Project</h3><dl>${rows.join('')}</dl>`];
    html.push(`<p class="reason">Scale: ${SK.scale_source}.</p>`);
    if (REP) html.push(`<p class="reason">${REP.wording}</p>`);
    $('#summary').innerHTML = html.join('');
    const ts = D.requirements.target_scale || {}; const keys = Object.keys(ts);
    $('#target').innerHTML = keys.length ? `target robot size: ${keys[0].replace(/_m$/, '').replace(/_/g, ' ')} ${num(ts[keys[0]].value, 2, 'm', 'requirements.yaml#target_scale.' + keys[0] + '.value')} ${badge(ts[keys[0]].provenance)}`
      : 'target robot size: not set';
    const parts = D.project.replace(/_/g, ' ').split('-');
    $('#t-name').innerHTML = parts[0] + (parts.length > 1 ? ' <i>' + parts.slice(1).join('-') + '</i>' : '');
    $('#t-sub').textContent = `${D.subject} · ${CAM ? 'capture mode ' + CAM.mode + ' · ' + CAM.cameras.length + ' view' + (CAM.cameras.length > 1 ? 's' : '') : 'no cameras'}` + (KG ? ` · ${KG.joints.length} joints` : '');
    $('#p-name').textContent = 'Junkyard Biomimicry'; $('#p-sub').textContent = 'from video to a kinematic model';
    if (REP) {
      const used = REP.research_only_components.map((c) => c.component).join(', ');
      $('#status-line').innerHTML = `<span class="state">${nice(REP.status)}</span>` + (used ? ` · research-only: ${used}` : '');
    }
  }
  // ---------- floating panels of live numbers: gait, model, evidence, status ----------
  const nice = (s) => String(s).replace(/_/g, ' ');
  function panels() {
    let h = '';
    if (GAIT) {
      h = '<h3>Gait</h3><div class="big">' + [['period_s', 'period', 3, 's'], ['stride_length_m', 'stride', 3, 'm'], ['speed_m_s', 'speed', 2, 'm/s']]
        .map(([k, label, d, u]) => `<div><b>${num(GAIT[k].value, d, '', `gait.json#${k}.value`)}</b><span>${label} · ${u}</span> ${badge(GAIT[k].provenance)}</div>`).join('') + '</div>';
      h += '<div class="duty">' + feet.map((f) => { const q = GAIT.feet[f].duty_factor;
        return `<span>${nice(f)}</span><div class="bar"><i style="width:${Math.round(q.value * 100)}%"></i></div><span>${num(q.value, 2, '', `gait.json#feet.${f}.duty_factor.value`)}</span>`; }).join('') + '</div>';
      h += '<p class="reason">Bars: share of the cycle each foot is on the ground (duty factor), estimated from the videos.</p>';
    }
    $('#gait').innerHTML = h;
    h = '';
    if (KG) {
      const types = {}; for (const j of KG.joints) types[j.type] = (types[j.type] || 0) + 1;
      h = `<h3>Model</h3><dl><dt>Degrees of freedom</dt><dd>${num(KG.dof, 0, '', 'kinematic_graph.json#dof')}</dd>`;
      h += `<dt>Joints</dt><dd>${Object.entries(types).map(([k, v]) => `${v} ${k}`).join(' · ')}</dd>`;
      h += `<dt>Open questions</dt><dd>${KG.ambiguities.length}</dd>`;
      const ik = KG.validation && KG.validation.ik_residual_m;
      if (ik && ik.overall_rms != null) h += `<dt>Keypoint leftover</dt><dd>${num(ik.overall_rms, 1, 'mm', 'kinematic_graph.json#validation.ik_residual_m.overall_rms', 1000)}</dd>`;
      if (unobserved.size) h += `<dt>Not observed</dt><dd>${unobserved.size} joint${unobserved.size === 1 ? '' : 's'} · held still</dd>`;
      h += '<dt>Robot shell</dt><dd>later stage</dd>';
      h += '</dl>';
      h += '<p class="reason">The drawing is the model: each bar is as long as its link, each bearing sits on a fitted axis. ' + (SH && SH.note ? SH.note : 'The robot shell is a later stage.') + '</p>';
    }
    $('#model').innerHTML = h;
    h = '<h3>Evidence</h3><dl>';
    if (CAM) h += `<dt>Capture</dt><dd>${nice(CAM.mode)} · ${CAM.cameras.length} view${CAM.cameras.length > 1 ? 's' : ''}</dd>`;
    const si = REP ? REP.steps.findIndex((s) => s.step === 's2b') : -1, per = si >= 0 ? REP.steps[si].numbers || {} : {};
    for (const [view, v] of Object.entries(per)) if (v && typeof v === 'object' && v.complete_cycles != null)
      h += `<dt>${nice(view)}</dt><dd>${num(v.complete_cycles, 0, '', `report.json#steps.${si}.numbers.${view}.complete_cycles`)} complete cycle${v.complete_cycles === 1 ? '' : 's'}</dd>`;
    if (CAM) CAM.cameras.forEach((c, i) => { if (c.reprojection_rms != null) h += `<dt>${nice(c.view)} fit</dt><dd>${num(c.reprojection_rms, 3, '', `cameras.json#cameras.${i}.reprojection_rms`)} ${badge(c.provenance)}</dd>`; });
    h += `</dl><p class="reason">Scale: ${SK.scale_source}.</p>`;
    if (REP && REP.research_only_components.length) h += `<p class="reason">Research-only components: ${REP.research_only_components.map((c) => c.component).join(', ')}.</p>`;
    $('#evidence').innerHTML = h;
    if (REP) {
      const bad = REP.blocking_failures.length > 0;
      $('#status').classList.toggle('missed', bad);
      $('#status-body').innerHTML = '<ul class="gates">' + REP.blocking_failures.map((g) => `<li class="block">${g} <span class="tag">blocking</span></li>`).join('') + REP.missed.filter((g) => !REP.blocking_failures.includes(g)).map((g) => `<li>${g}</li>`).join('') + '</ul>' +
        (REP.blocking_failures.length + REP.missed.length ? '<p class="reason">Gates this project misses' + (bad ? '' : ', none of them blocking') + '. The report lists each value and threshold.</p>' : '<p class="reason">No gate missed.</p>');
    }
  }
  // ---------- part list: every bar and bearing of the model, click to select and isolate ----------
  const NOT_SEEN = '<span class="tag unseen">not observed</span>';
  function buildParts() {
    const box = $('#parts'); box.innerHTML = '';
    if (!KG) { box.innerHTML = '<p class="muted">No kinematic model in this project yet.</p>'; return; }
    const row = (kind, id, right, seen) => {
      const r = el('div', 'part' + (seen ? '' : ' unseen'), `<i class="sw ${kind}"></i><span class="n">${nice(id)}</span><span class="c">${right}</span>`);
      r.dataset.id = kind + '|' + id; r.title = seen ? id : id + ' · not observed: drawn still and ghosted';
      r.onclick = () => { touch(); const same = selKey(S.selected) === r.dataset.id; setState(same ? { selected: null, isolate: false } : { selected: { kind, id }, isolate: true }); };
      box.append(r);
    };
    const head = (t) => { box.append(el('h3', '', t)); box.lastChild.style.margin = '6px 6px 3px'; };
    head(`Bars · ${KG.links.length} links`);
    KG.links.forEach((l, i) => row('link', l.id, l.length_m == null ? (linkSeen(l.id) ? 'frame' : 'not observed') : (linkSeen(l.id) ? '' : 'not observed · ') + num(l.length_m, 0, 'mm', `kinematic_graph.json#links.${i}.length_m`, 1000), linkSeen(l.id)));
    head(`Bearings · ${KG.joints.length} joints`);
    KG.joints.forEach((j) => row('joint', j.id, unobserved.has(j.id) ? 'not observed' : j.type, !unobserved.has(j.id)));
    $('#parts-all').onclick = () => { touch(); setState({ selected: null, isolate: false }); };
  }
  function syncParts() {
    const id = selKey(S.selected);
    document.querySelectorAll('#parts .part').forEach((r) => r.classList.toggle('on', r.dataset.id === id));
  }
  function showSelection() {
    const box = $('#sel-body'), s = S.selected;
    live = []; showLocks(); syncParts(); $('#pick').value = s ? s.kind + '|' + s.id : '';
    if (!s) { box.innerHTML = '<p class="muted">Click a bearing, a bar or a keypoint, or choose one in the list.</p>'; drawCurves(); return; }
    let h = '';
    if (s.kind === 'joint') {
      const ji = KG.joints.findIndex((j) => j.id === s.id), jt = KG.joints[ji], src = `kinematic_graph.json#joints.${ji}`;
      const shown = alt[jt.id] || jt.type, def = jointDef(jt), still = unobserved.has(jt.id);
      h += `<h3>Joint${still ? ' ' + NOT_SEEN : ''}</h3>`;
      if (still) h += `<div class="note">Not observed: ${jt.observed_note || 'the media do not show this joint well enough to fit it'}. It is drawn ghosted and held still at its neutral angle; the type and axis below are priors, not results.</div>`;
      h += `<dl><dt>Id</dt><dd>${jt.id}</dd><dt>Type</dt><dd>${shown}${shown !== jt.type ? ' <span class="tag">alternative</span>' : ''} ${badge(jt.provenance)}</dd>`;
      h += `<dt>Confidence</dt><dd>${num(jt.confidence, 2, '', src + '.confidence')}${conf(jt.confidence)}</dd>`;
      h += `<dt>Leftover rotation</dt><dd>${num(jt.residual_deg, 2, '°', src + '.residual_deg')}</dd>`;
      if (jt.margin != null) h += `<dt>Score gap to next</dt><dd>${num(jt.margin, 1, '', src + '.margin')}</dd>`;
      h += '</dl>';
      def.coords.forEach((c, ci) => {
        const cs = alt[jt.id] ? `${src}.candidates.${jt.candidates.findIndex((x) => x.model === alt[jt.id])}.coordinates.${ci}` : `${src}.coordinates.${ci}`;
        const r = (v, d, u, p) => num(v, d, u, cs + p), locked = S.locks[c.id] != null, i = sampleAt(S.phase, K)[0];
        h += `<h3 style="margin-top:12px">Axis ${ci} ${badge(c.provenance)}${locked ? ' <span class="tag locked">locked</span>' : ''}</h3><dl>`;
        h += `<dt>In the parent frame</dt><dd>${c.axis_parent.map((v, k) => r(v, 2, '', '.axis_parent.' + k)).join(', ')}</dd>`;
        if (still) h += `<dt>Angle</dt><dd>${c.neutral_deg != null ? r(c.neutral_deg, 1, '°', '.neutral_deg') : 'neutral'} · not observed</dd><dt>Observed range</dt><dd>not observed</dd>`;
        else {
        h += `<dt>Fitted angle at the cursor</dt><dd data-live="${ci}" data-cs="${cs}">${r(c.trajectory_deg[i], 1, '°', '.trajectory_deg.' + i)}</dd>`;
        h += `<dt>Observed range</dt><dd>${r(c.observed_range_deg[0], 1, '', '.observed_range_deg.0')} … ${r(c.observed_range_deg[1], 1, '°', '.observed_range_deg.1')}</dd>`;
        }
        h += `<dt>Confidence</dt><dd>${r(c.confidence, 2, '', '.confidence')}${conf(c.confidence)}</dd>`;
        if (c.axis_spread_deg != null) h += `<dt>Axis spread (resampled cycles)</dt><dd>${r(c.axis_spread_deg, 1, '°', '.axis_spread_deg')}</dd>`;
        h += '</dl>'; if (still) return;
        h += `<div class="row"><label class="grow">drag <input type="range" data-drag="${c.id}" min="${c.observed_range_deg[0]}" max="${c.observed_range_deg[1]}" step="0.1" value="${locked ? S.locks[c.id] : drag[c.id] != null ? drag[c.id] : c.trajectory_deg[i]}"></label><label class="lock${locked ? ' on' : ''}" title="Hold this coordinate in the view while the cycle plays"><input type="checkbox" data-lock="${c.id}" ${locked ? 'checked' : ''}> lock</label></div>`;
      });
      h += `<p class="muted" style="font-size:11px;margin:6px 0 0">Observed ranges are what this cycle shows, not joint limits. A lock holds a coordinate where it is while the cycle plays on the others; it changes the view, not the model.</p>`;
      h += `<p class="reason">${jt.reason}.</p>`;
      for (const a of KG.ambiguities.filter((a) => a.joint === jt.id)) h += `<div class="amb"><b>${a.reason.replace(/_/g, ' ')}</b> (${a.parameter}): ${a.detail}</div>`;
      const others = jt.candidates.filter((c) => c.score < 1e8);
      if (others.length > 1) {
        h += `<label class="row">show as <select id="alt">${others.map((c) => `<option value="${c.model}" ${c.model === shown ? 'selected' : ''}>${c.model}${c.model === jt.type ? ' (chosen)' : ''} · leftover ${c.residual_deg.toFixed(1)}°</option>`).join('')}</select></label>`;
      }
    } else if (s.kind === 'link') {
      const id = s.id, li = SK.links.findIndex((l) => l.id === id), l = SK.links[li], src = `skeleton.json#links.${li}`;
      if (!linkSeen(id)) h += `<div class="note">${NOT_SEEN} This link hangs from a joint that was not observed: it is drawn ghosted and held still.</div>`;
      h += `<h3>Link</h3><dl><dt>Id</dt><dd>${l.id}</dd>`;
      if (l.length_m) h += `<dt>Length</dt><dd>${qn(l.length_m, 3, 'm', src + '.length_m')}${conf(l.length_m.confidence)}</dd>`;
      h += `<dt>Segment radius</dt><dd>${qn(l.radius_m, 3, 'm', src + '.radius_m')}${conf(l.radius_m.confidence)}</dd></dl>`;
      if (l.radius_m.note) h += `<p class="muted" style="font-size:11px">${l.radius_m.note}</p>`;
      if (KG) {
        const gi = KG.links.findIndex((x) => x.id === id);
        if (KG.links[gi].length_m != null) h += `<dl><dt>Bar drawn at</dt><dd>${num(KG.links[gi].length_m, 3, 'm', `kinematic_graph.json#links.${gi}.length_m`)}</dd></dl>`;
        h += `<h3 style="margin-top:12px">Credibility</h3><div>${num(KG.links[gi].credibility, 0, '%', `kinematic_graph.json#links.${gi}.credibility`, 100)} of this link's quantities are observed or measured</div><div class="meter"><i style="width:${KG.links[gi].credibility * 100}%"></i></div>`;
      }
    } else if (s.kind === 'keypoint') {
      const a = names.indexOf(s.id), p = kpProv(s.id);
      h += `<h3>Keypoint</h3><dl><dt>Id</dt><dd>${s.id}</dd>`;
      if (hasMotion) { h += `<dt>Confidence</dt><dd>${D.motion.confidence[a].toFixed(2)}${conf(D.motion.confidence[a])}</dd>`; ['x', 'y', 'z'].forEach((ax, i) => { h += `<dt>${ax}</dt><dd>${badge(p[i])}</dd>`; }); }
      else h += `<dt>Rest position</dt><dd>${badge(p[0])}</dd>`;
      if (MO && MO.components[s.id]) h += `<dt>Views</dt><dd>${MO.components[s.id].views.join(', ') || 'none'}</dd>`;
      h += '</dl>';
    }
    box.innerHTML = h;
    if (tourT == null) $('#selection').scrollIntoView({ block: 'nearest' });
    // dragging a locked coordinate moves the held angle and the cycle keeps playing; dragging a free one pauses
    box.querySelectorAll('[data-drag]').forEach((inp) => inp.addEventListener('input', () => { const id = inp.dataset.drag; if (S.locks[id] != null) S.locks[id] = +inp.value; else { drag[id] = +inp.value; S.playing = false; } syncUI(); render(); }));
    box.querySelectorAll('[data-lock]').forEach((inp) => inp.addEventListener('change', () => { const id = inp.dataset.lock; setLocks(Object.assign({}, S.locks, { [id]: inp.checked ? true : null })); delete drag[id]; showSelection(); render(); }));
    if (s.kind === 'joint') {
      const coords = jointDef(KG.joints.find((j) => j.id === s.id)).coords;
      box.querySelectorAll('[data-live]').forEach((dd) => { const c = coords[+dd.dataset.live]; live.push({ dd, c, cs: dd.dataset.cs, inp: box.querySelector(`[data-drag="${c.id}"]`), i: sampleAt(S.phase, K)[0] }); });
    }
    const sel = box.querySelector('#alt');
    if (sel) sel.addEventListener('change', () => { const jt = KG.joints.find((j) => j.id === s.id); for (const c of jointDef(jt).coords) delete S.locks[c.id]; if (sel.value === jt.type) delete alt[jt.id]; else alt[jt.id] = sel.value; for (const k of Object.keys(drag)) delete drag[k]; buildKin(); showSelection(); render(); });
    drawCurves();
  }
  // the selected joint follows the phase cursor: the angle is the file's sample under the cursor, the slider follows unless held
  let live = [];
  function liveSelection() {
    const i = sampleAt(S.phase, K)[0];
    for (const l of live) {
      if (l.i !== i) { l.i = i; l.dd.innerHTML = num(l.c.trajectory_deg[i], 1, '°', `${l.cs}.trajectory_deg.${i}`); }
      const held = S.locks[l.c.id] != null ? S.locks[l.c.id] : drag[l.c.id];
      l.inp.value = held != null ? held : l.c.trajectory_deg[i];
    }
  }
  // ---------- locks: a coordinate held in the view; the project files are never touched ----------
  function shownAngles() {
    const out = {}; if (!hasKin) return out;
    const axes = poseKin(S.phase, true).axes;
    for (const jt of KG.joints) jointDef(jt).coords.forEach((c, ci) => { out[c.id] = axes[jt.id][ci].angle; });
    return out;
  }
  function setLocks(want) {   // id -> true (hold where it is now) | angle in degrees (kept inside the observed range) | null (release)
    const now = shownAngles(), out = {};
    const range = {}; for (const jt of hasKin ? KG.joints : []) if (!unobserved.has(jt.id)) for (const c of jointDef(jt).coords) range[c.id] = c.observed_range_deg;
    for (const [id, v] of Object.entries(want || {})) {
      if (!(id in now) || !(id in range) || v == null || v === false || (v !== true && !isFinite(+v))) continue;
      out[id] = v === S.locks[id] ? v : v === true ? now[id] : Math.max(range[id][0], Math.min(range[id][1], +v));
    }
    S.locks = out;
  }
  function showLocks() {
    const ids = Object.keys(S.locks), box = $('#locks');
    box.innerHTML = ids.length ? `<div class="lockbar"><div><span class="tag locked">locked</span> ${ids.join(', ')}</div><button id="release">Release all</button></div><p class="muted" style="font-size:11px;margin:4px 0 12px">Locks change the view, not the model.</p>` : '';
    const b = box.querySelector('#release'); if (b) b.onclick = () => { touch(); setState({ locks: {} }); };
  }
  // every part by id, so nothing has to be hit in the 3D view
  function buildPicker() {
    const group = (label, kind, ids) => ids.length ? `<optgroup label="${label}">${ids.map((id) => `<option value="${kind}|${id}">${id}</option>`).join('')}</optgroup>` : '';
    $('#pick').innerHTML = '<option value="">nothing selected</option>' + group('Joints', 'joint', KG ? KG.joints.map((j) => j.id) : []) + group('Links', 'link', linkIds) + group('Keypoints', 'keypoint', names);
    $('#pick').onchange = (e) => { touch(); const [kind, id] = e.target.value.split('|'); e.target.blur(); S.selected = kind ? { kind, id } : null; showSelection(); render(); };
  }

  function drawCurves() {
    const c = $('#curve'), g = c.getContext('2d'), w = c.width, h = c.height;
    g.clearRect(0, 0, w, h); g.font = '20px system-ui'; g.lineWidth = 2;
    const pad = 16, barH = feet.length ? 24 : 0, top = pad + feet.length * (barH + 6) + 8;
    feet.forEach((f, r) => {
      const y = pad + r * (barH + 6); g.fillStyle = TH.well; g.fillRect(pad, y, w - 2 * pad, barH); g.fillStyle = TH.stance;
      GAIT.contact[f].forEach((v, k) => { if (v) g.fillRect(pad + (w - 2 * pad) * k / K, y, (w - 2 * pad) / K + 1, barH); });
      g.fillStyle = TH.ink; g.fillText(f.replace(/_/g, ' '), pad + 6, y + barH - 5);
    });
    const jt = S.selected && S.selected.kind === 'joint' && KG ? KG.joints.find((j) => j.id === S.selected.id) : null;
    g.fillStyle = TH.mute;
    if (jt && unobserved.has(jt.id)) g.fillText(`${jt.id} · not observed: held still, no angle to plot`, pad, h - 6);
    else if (jt) {
      const cs = jointDef(jt).coords, all = cs.flatMap((x) => x.trajectory_deg), lo = Math.min(...all, -1), hi = Math.max(...all, 1);
      const Y = (v) => top + (h - top - pad) * (1 - (v - lo) / (hi - lo));
      g.strokeStyle = TH.zero; g.beginPath(); g.moveTo(pad, Y(0)); g.lineTo(w - pad, Y(0)); g.stroke();
      cs.forEach((cc, i) => { g.strokeStyle = ['#e8590c', '#16808c', '#7446c9'][i]; g.beginPath(); cc.trajectory_deg.concat([cc.trajectory_deg[0]]).forEach((v, k) => { const x = pad + (w - 2 * pad) * k / K; k ? g.lineTo(x, Y(v)) : g.moveTo(x, Y(v)); }); g.stroke(); });
      g.fillText(`${jt.id} · ${hi.toFixed(0)}° … ${lo.toFixed(0)}°`, pad, h - 4);
    } else if (hasKin) g.fillText('contacts per foot · select a joint to see its angle over the cycle', pad, h - 6);
    g.strokeStyle = TH.ink; g.beginPath(); const x = pad + (w - 2 * pad) * S.phase; g.moveTo(x, 4); g.lineTo(x, h - 4); g.stroke();
  }

  // ---------- videos ----------
  const tiles = [];
  for (const v of D.videos) {
    const tile = el('div', 'tile');
    tile.innerHTML = `<div class="cap">${v.view.replace(/_/g, ' ')} ${badge(v.provenance)}</div>`;
    let video = null;
    if (v.file) { video = el('video'); video.muted = true; video.playsInline = true; video.preload = 'auto'; video.src = v.file; tile.prepend(video); video.addEventListener('error', () => { tile.append(el('div', 'none', 'video not found next to the page')); }); }
    else tile.append(el('div', 'none', 'no media file'));
    const cv = el('canvas'); cv.width = 480; cv.height = 270; tile.append(cv);
    $('#videos').append(tile); tiles.push({ v, video, cv, tile });
  }
  const period = GAIT ? GAIT.period_s.value : 1;
  function syncVideos(force) {
    for (const t of tiles) {
      const time = t.v.cycle_start_s + S.phase * t.v.period_s, frame = Math.min(t.v.keypoints.length - 1, Math.max(0, Math.round(time * t.v.fps)));
      if (t.video && t.video.readyState >= 1) {
        const want = Math.min(time, (t.video.duration || 1e9) - 0.01);
        if (S.playing && !force) {
          const rate = S.speed * t.v.period_s / period;
          if (rate >= 0.07) { t.video.playbackRate = rate; if (t.video.paused) t.video.play().catch(() => {}); if (Math.abs(t.video.currentTime - want) > 0.12) t.video.currentTime = want; }
          else { t.video.pause(); t.video.currentTime = want; }
        } else { if (!t.video.paused) t.video.pause(); if (Math.abs(t.video.currentTime - want) > 0.005) t.video.currentTime = want; }
      }
      const g = t.cv.getContext('2d'); g.clearRect(0, 0, 480, 270);
      if (!S.layers.videos) continue;
      const sx = 480 / t.v.size[0], sy = 270 / t.v.size[1], pts = t.v.keypoints[frame], cf = t.v.confidence[frame];
      g.strokeStyle = '#ffffffaa'; g.lineWidth = 1.5;
      for (const b of bones) { if (!b.b) continue; const A = pts[names.indexOf(b.a)], B = pts[names.indexOf(b.b)]; if (!A || !B || A[0] < 0 || B[0] < 0) continue; g.beginPath(); g.moveTo(A[0] * sx, A[1] * sy); g.lineTo(B[0] * sx, B[1] * sy); g.stroke(); }
      pts.forEach((p, i) => { if (p[0] < 0 || cf[i] === 0) return; g.fillStyle = '#ff7a1a'; g.beginPath(); g.arc(p[0] * sx, p[1] * sy, 2.2 + cf[i] * 0.15, 0, 7); g.fill(); });
    }
    $('#videos').style.display = S.layers.videos && tiles.length ? '' : 'none';
  }

  // ---------- controls ----------
  function syncUI() {
    document.querySelectorAll('#stages button').forEach((b) => b.classList.toggle('on', +b.dataset.stage === S.stage));
    document.querySelectorAll('#model-modes button').forEach((b) => b.classList.toggle('on', b.dataset.mode === S.model));
    document.querySelectorAll('#layers input').forEach((i) => { i.checked = S.layers[i.dataset.layer]; });
    $('#isolate').checked = S.isolate; $('#compare').checked = S.compare; $('#compare-stage').value = S.compareStage;
    $('#play').textContent = S.playing ? '❚❚' : '▶'; $('#speed').value = String(S.speed); $('#phase').value = S.phase;
    $('#phase-out').textContent = `phase ${S.phase.toFixed(3)}` + (GAIT ? ` · ${(S.phase * period).toFixed(3)} s` : '');
    const lab = $('#split-labels'); lab.classList.toggle('on', S.compare);
    lab.children[0].textContent = 'Stage ' + S.stage + ' · ' + STAGES[S.stage - 1][1]; lab.children[1].textContent = 'Stage ' + S.compareStage + ' · ' + STAGES[S.compareStage - 1][1];
    syncParts();
    const cap = $('#caption'); cap.textContent = S.caption; cap.classList.toggle('show', !!S.caption);
  }
  function setState(patch) {
    for (const [k, v] of Object.entries(patch)) { if (k === 'layers') Object.assign(S.layers, v); else if (k === 'orbit') Object.assign(orbit, v); else if (k !== 'locks') S[k] = v; }
    if (!stageOK(S.stage)) S.stage = 1;
    if (!(S.model in MODEL_OPACITY)) S.model = 'solid';
    if ('theme' in patch) applyTheme(S.theme);
    trans = null;
    if ('locks' in patch) setLocks(patch.locks);   // after the phase, so that `true` holds the angle shown at that phase
    tourOpacity = null;
    syncUI(); syncVideos(true); showSelection(); render();
  }
  // a change made by hand eases the model from what is on screen; scripted changes (setState) apply at once
  function eased(patch) { const from = { op: shown.op }; setState(patch); trans = Object.assign({ t0: performance.now() }, from); render(); }
  const modelMode = (m) => eased({ model: m });
  const togglePlay = () => { for (const k of Object.keys(drag)) delete drag[k]; setState({ playing: !S.playing }); };
  STAGES.forEach(([n, label]) => { const b = el('button', '', `${n} · ${label}`); b.dataset.stage = n; b.disabled = !stageOK(n); b.onclick = () => { touch(); setState({ stage: n }); }; $('#stages').append(b);
    const o = el('option', '', `${n} · ${label}`); o.value = n; o.disabled = !stageOK(n); $('#compare-stage').append(o); });
  [['solid', 'Solid'], ['ghost', 'Ghost'], ['hidden', 'Hidden']].forEach(([m, label]) => { const b = el('button', '', label); b.dataset.mode = m; b.onclick = () => { touch(); modelMode(m); }; $('#model-modes').append(b); });
  [['videos', 'Source videos', 0], ['body', 'Body segments', 0], ['skeleton', 'Skeleton', 0], ['model', 'Bars and bearings', 0], ['kinematic', 'Kinematic marks', 0], ['axes', 'joint axes', 1], ['ranges', 'observed ranges', 1], ['paths', 'foot paths', 1], ['contacts', 'contacts', 1]]
    .forEach(([k, label, sub]) => { const l = el('label', sub ? 'sub' : '', `<input type="checkbox" data-layer="${k}"> ${label}`); l.firstChild.onchange = (e) => { touch(); setState({ layers: { [k]: e.target.checked } }); }; $('#layers').append(l); });
  $('#legend').innerHTML = [['observed', 'seen in filmed media'], ['measured', 'physical measurement'], ['inferred', 'computed from observations'], ['synthetic', 'AI-generated, rendered or template'], ['designed', 'chosen, not derived']]
    .map(([p, t]) => `<div>${badge(p)}<span>${t}</span></div>`).join('');
  $('#isolate').onchange = (e) => { touch(); setState({ isolate: e.target.checked }); };
  $('#compare').onchange = (e) => { touch(); setState({ compare: e.target.checked }); };
  $('#compare-stage').onchange = (e) => { touch(); setState({ compareStage: +e.target.value }); };
  $('#play').onclick = () => { touch(); togglePlay(); };
  $('#speed').onchange = (e) => { touch(); setState({ speed: +e.target.value }); };
  $('#phase').oninput = (e) => { touch(); setState({ phase: +e.target.value, playing: false }); };
  // camera presets: a view state
  [['Cine', 2.2, 0.22], ['Side', Math.PI / 2, 0.04], ['Front', 0, 0.06], ['Top', Math.PI / 2, 1.45]].forEach(([label, az, elv]) => {
    const b = el('button', '', label); b.onclick = () => { touch(); setState({ orbit: { az, el: elv } }); }; $('#views').append(b); });
  $('#btn-theme').onclick = () => { touch(); setState({ theme: S.theme === 'dark' ? 'light' : 'dark' }); };
  $('#btn-report').onclick = () => { touch(); $('#report').showModal(); };
  $('#report-close').onclick = () => $('#report').close();

  // orbit, zoom, pan, pick
  let down = null;
  canvas.addEventListener('pointerdown', (e) => { touch(); down = { x: e.clientX, y: e.clientY, az: orbit.az, el: orbit.el, t: orbit.target.clone(), moved: false, pan: e.button === 2 || e.shiftKey }; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener('pointermove', (e) => {
    if (!down) return; const dx = e.clientX - down.x, dy = e.clientY - down.y; if (Math.abs(dx) + Math.abs(dy) > 4) down.moved = true;
    if (down.pan) { const k = orbit.dist * 0.0012; const right = new T.Vector3(-Math.sin(orbit.az), Math.cos(orbit.az), 0); orbit.target.copy(down.t).addScaledVector(right, -dx * k).add(new T.Vector3(0, 0, dy * k)); }
    else { orbit.az = down.az - dx * 0.006; orbit.el = Math.max(-0.2, Math.min(1.45, down.el + dy * 0.006)); }
    if (!S.playing) render();
  });
  canvas.addEventListener('pointerup', (e) => {
    if (down && !down.moved) {
      const r = canvas.getBoundingClientRect(), ray = new T.Raycaster();
      let x = (e.clientX - r.left) / r.width; if (S.compare) x = (x % 0.5) * 2;
      ray.setFromCamera(new T.Vector2(x * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1), camera);
      const hit = ray.intersectObjects(pickable.filter((o) => { let v = true; for (let p = o; p; p = p.parent) v = v && p.visible; return v; }), false)[0];
      S.selected = hit ? { kind: hit.object.userData.kind, id: hit.object.userData.id } : null; showSelection(); render();
    }
    down = null;
  });
  canvas.addEventListener('wheel', (e) => { e.preventDefault(); touch(); orbit.dist = Math.max(Lref * 1.2, Math.min(Lref * 14, orbit.dist * Math.exp(e.deltaY * 0.001))); if (!S.playing) render(); }, { passive: false });
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  window.addEventListener('resize', () => { resize(); render(); });
  // keyboard: space plays or pauses, 1 2 3 choose the stage, o g h the model drawing
  const MODEL_KEYS = { o: 'solid', g: 'ghost', h: 'hidden' };
  const typing = (t) => t.tagName === 'SELECT' || t.tagName === 'TEXTAREA' || (t.tagName === 'INPUT' && t.type !== 'range' && t.type !== 'checkbox');
  window.addEventListener('keydown', (e) => {
    touch();
    if (typing(e.target) || e.ctrlKey || e.metaKey || e.altKey || $('#report').open) return;
    const k = e.key.toLowerCase();
    if (k === ' ') { e.preventDefault(); togglePlay(); }
    else if (['1', '2', '3'].includes(k)) { if (stageOK(+k)) setState({ stage: +k }); }
    else if (MODEL_KEYS[k]) modelMode(MODEL_KEYS[k]);
  });
  window.addEventListener('keyup', (e) => { if (e.key === ' ' && !typing(e.target) && !$('#report').open) e.preventDefault(); });
  // any click or wheel anywhere hands the page back from the tour (the tour button toggles by itself)
  window.addEventListener('pointerdown', (e) => { if (!(e.target.closest && e.target.closest('#btn-tour, #tour-chip'))) touch(); }, true);
  window.addEventListener('wheel', () => touch(), { capture: true, passive: true });

  // ---------- report dialog ----------
  function reportHTML() {
    if (!REP) return '<p class="muted">No report yet.</p>';
    const mark = { ok: '<span class="pass">pass</span>', failed_validation: '<span class="miss">MISSED</span>', missing_data: 'no data', not_run: 'not run', not_available: 'n/a' };
    let h = `<p>${REP.wording}</p>`;
    h += REP.research_only_components.length ? '<p>Research-only components used: ' + REP.research_only_components.map((c) => `${c.component} (${c.constraint})`).join('; ') + '.</p>' : '<p>Research-only components used: none.</p>';
    for (const [si, s] of REP.steps.entries()) {
      h += `<h3 style="margin-top:14px">${s.step} · ${s.title} — ${s.status.replace('_', ' ')}</h3>`;
      if (s.gates.length) h += '<table><tr><th>Gate</th><th>Result</th><th>Value</th><th>Threshold</th><th>Blocking</th><th>Detail</th></tr>' + s.gates.map((g, gi) => `<tr><td>${g.title}</td><td>${mark[g.status]}</td><td>${g.value == null ? '–' : typeof g.value === 'number' ? asHeld(g.value, `report.json#steps.${si}.gates.${gi}.value`) : g.value}${g.unit && g.value != null ? ' ' + g.unit : ''}</td><td>${g.threshold == null ? '–' : g.threshold}</td><td>${g.blocking ? 'yes' : 'no'}</td><td>${g.detail || ''}</td></tr>`).join('') + '</table>';
      if (s.notes.length) h += '<ul>' + s.notes.map((n) => `<li>${n}</li>`).join('') + '</ul>';
    }
    if (D.explain) h += D.explain.replace(/^## (.*)$/gm, '<h3 style="margin-top:14px">$1</h3>').replace(/^\s*- (.*)$/gm, '<div style="margin:3px 0 3px 12px">• $1</div>').replace(/\*\*(.*?)\*\*/g, '<b>$1</b>').replace(/`(.*?)`/g, '<code>$1</code>');
    return h;
  }

  // ---------- guided tour: a pure function of time, so a film can be captured frame by frame ----------
  const ease = (x) => x * x * (3 - 2 * x), ramp = (t, a, b) => ease(Math.max(0, Math.min(1, (t - a) / (b - a))));
  const TOUR = [
    [0, 6, 'The kinematic model: bars as long as the links, bearings on the fitted axes', { model: 'solid', sk: 0, ax: 0, paths: 0 }],
    [6, 10, 'Skeleton: joint centres estimated from the videos', { model: 'hidden', sk: 1, ax: 0, paths: 0, stage: hasMotion ? 2 : 1 }],
    [10, 16, 'Joint axes and observed ranges, coloured by provenance', { model: 'ghost', sk: 1, ax: 1, paths: 0, sel: 1 }],
    [16, 23, 'Foot paths and contact pads of the fitted model', { model: 'solid', sk: 0, ax: 0, paths: 1 }],
    [23, 28, 'The robot shell is a later stage: this drawing is the model, nothing more', { model: 'solid', sk: 0, ax: 0, paths: 0 }],
  ];
  const TOUR_END = 28;
  // the joint the tour inspects: the first joint of the kinematic graph that carries a foot
  const tourJoint = (() => {
    if (!hasKin) return null;
    const carries = (link) => feet.some((f) => f in KG.links.find((l) => l.id === link).points_m) || KG.joints.some((j) => j.parent === link && carries(j.child));
    return (KG.joints.find((j) => carries(j.child)) || KG.joints[0]).id;
  })();
  const selKey = (x) => (x ? x.kind + '|' + x.id : '');
  function tourSeek(t) {
    t = Math.max(0, Math.min(TOUR_END, t));
    const step = TOUR.find((s) => t >= s[0] && t < s[1]) || TOUR[TOUR.length - 1], o = step[3], before = TOUR[Math.max(0, TOUR.indexOf(step) - 1)][3];
    const kinStage = hasKin ? 3 : hasMotion ? 2 : 1;
    S.stage = o.stage || kinStage; S.compare = false; S.model = o.model; S.isolate = false;
    const inspect = o.sel && tourJoint && S.stage === 3 && t >= step[0] + 1 && t < step[1] - 0.6 ? { kind: 'joint', id: tourJoint } : null;
    const reselect = selKey(S.selected) !== selKey(inspect); S.selected = inspect;
    trans = null; tourOpacity = lerp(MODEL_OPACITY[before.model], MODEL_OPACITY[o.model], ramp(t, step[0], step[0] + 0.7));
    Object.assign(S.layers, { model: true, body: false, skeleton: !!o.sk, kinematic: !!(o.ax || o.paths), axes: !!o.ax, ranges: !!o.ax, paths: !!o.paths, contacts: !!o.paths, videos: true });
    S.caption = step[2]; S.playing = true; S.phase = (t * S.speed / period) % 1;
    orbit.az = 2.2 + t * 0.16; orbit.el = 0.22 + 0.1 * Math.sin(t * 0.25);
    syncUI(); syncVideos(true); if (reselect) showSelection(); else { liveSelection(); drawCurves(); } render();
  }
  // the running tour loops until any click, wheel or key; 30 s without input starts it again
  let tourT = null, lastInput = performance.now();
  function tourOn(on) { tourT = on ? 0 : null; $('#btn-tour').classList.toggle('on', on); const chip = $('#tour-chip'); chip.classList.add('show'); if (on) $('#right').scrollTop = 0; chip.classList.toggle('idle', !on); chip.lastElementChild.textContent = on ? 'auto tour · click to take over' : '▶ resume tour'; }
  function touch() { lastInput = performance.now(); if (tourT != null) { tourOn(false); tourOpacity = null; S.caption = ''; syncUI(); render(); } }
  $('#btn-tour').onclick = $('#tour-chip').onclick = () => { if (tourT != null) { touch(); return; } tourOn(true); };

  // ---------- loop ----------
  let last = performance.now();
  function tick(now) {
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    if (tourT != null) { tourT = (tourT + dt) % TOUR_END; tourSeek(tourT); }
    else {
      if (!window.__noIdleTour && now - lastInput > 25000 && S.playing) tourOn(true);
      if (trans && performance.now() - trans.t0 >= TRANS_MS) { trans = null; if (!S.playing) render(); }
      if (trans && !S.playing) render();
      if (S.playing) { liveSelection(); S.phase = (S.phase + dt * S.speed / period) % 1; $('#phase').value = S.phase; $('#phase-out').textContent = `phase ${S.phase.toFixed(3)}` + (GAIT ? ` · ${(S.phase * period).toFixed(3)} s` : ''); syncVideos(false); drawCurves(); render(); }
    }
    requestAnimationFrame(tick);
  }

  applyTheme(S.theme); buildKin(); buildPicker(); buildParts(); summary(); panels(); $('#report-body').innerHTML = reportHTML(); resize(); syncUI(); showSelection(); syncVideos(true); render();
  window.viewer = { ready: true, hash: D.hash, setState, getState: () => JSON.parse(JSON.stringify(S)), tourSeek, tourDuration: TOUR_END, render,
    select: (kind, id) => { S.selected = kind ? { kind, id } : null; showSelection(); render(); },
    coordinates: shownAngles,   // coordinate id -> angle in the pose on screen, degrees (locks and drags included)
    release: () => setState({ locks: {} }),
    drawn: () => JSON.parse(JSON.stringify(drawn)),   // what the model drawing holds: bar lengths and bearing axes, for the checker
    ids: { joints: KG ? KG.joints.map((j) => j.id) : [], links: linkIds, keypoints: names, unobserved: [...unobserved],
      coordinates: KG ? KG.joints.filter((j) => !unobserved.has(j.id)).flatMap((j) => j.coordinates.map((c) => c.id)) : [] } };
  if (!window.__noIdleTour) tourOn(true);   // the page runs itself until someone takes over
  requestAnimationFrame(tick);
})();
