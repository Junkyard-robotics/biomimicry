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
      for (const c of def.coords) {
        let a0 = c.trajectory_deg[i], a1 = c.trajectory_deg[j];
        if (a1 - a0 > 180) a1 -= 360; else if (a0 - a1 > 180) a1 += 360;
        let ang = lerp(a0, a1, t);
        if (useDrag) { if (S.locks[c.id] != null) ang = S.locks[c.id]; else if (drag[c.id] != null) ang = drag[c.id]; }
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
  const bodyMeshes = [], covers = {};
  if (D.glb.body) for (const n of parseGLB(D.glb.body)) {
    const mat = new T.MeshStandardMaterial({ color: 0x6f7b8c, roughness: 0.75, metalness: 0.0, transparent: true });
    const mesh = new T.Mesh(n.geometry, mat); mesh.castShadow = true; mesh.userData = { kind: 'link', id: n.extras.link };
    linkGroup[n.extras.link].add(mesh); bodyMeshes.push(mesh); pickable.push(mesh);
  }
  if (D.glb.shell && SH) {
    const meta = Object.fromEntries(SH.covers.map((c) => [c.node, c]));
    for (const n of parseGLB(D.glb.shell)) {
      const c = meta[n.name]; if (!c) continue;
      const mat = new T.MeshStandardMaterial({ color: new T.Color(n.color[0], n.color[1], n.color[2]), roughness: n.rough, metalness: n.metal, transparent: true });
      const mesh = new T.Mesh(n.geometry, mat); mesh.castShadow = true; mesh.receiveShadow = true; mesh.userData = { kind: 'cover', id: c.id };
      const edges = new T.LineSegments(new T.EdgesGeometry(n.geometry, 28), new T.LineBasicMaterial({ color: 0x7d8087, transparent: true, opacity: 0.55 }));
      mesh.add(edges);
      linkGroup[c.link].add(mesh); pickable.push(mesh);
      covers[c.id] = { mesh, edges, cover: c, explode: V(c.explode), base: mat.color.clone(), rank: 0 };
    }
    // staged explode: the covers leave first, then the housings (the stage each part carries in shell.json)
    for (const c of Object.values(covers)) c.rank = c.cover.stage === 1 ? 0 : 1;
  }
  const STAGGER = 0.6;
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
  const UP = new T.Vector3(0, 1, 0);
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
  // a ring on each joint that has a locked coordinate (a view state; drawn over the shell)
  const LOCKCOL = 0xff4d8d, lockRings = {}, ringGeo = new T.TorusGeometry(1, 0.16, 8, 28);
  if (hasKin) for (const jt of KG.joints) {
    const ring = new T.Mesh(ringGeo, new T.MeshBasicMaterial({ color: LOCKCOL, depthTest: false, transparent: true }));
    ring.scale.setScalar(Lref * 0.036); ring.renderOrder = 10; ring.visible = false; scene.add(ring); lockRings[jt.id] = ring;
  }
  function buildKin() {
    for (const o of [...axisObjs, ...fanObjs, ...pathObjs, ...contactObjs, ...Object.values(jointBalls)]) { kin.remove(o.obj || o); }
    axisObjs.length = fanObjs.length = pathObjs.length = contactObjs.length = 0;
    if (!hasKin) return;
    for (const jt of KG.joints) {
      const def = jointDef(jt);
      const ball = jointBalls[jt.id] || new T.Mesh(ballGeo, new T.MeshStandardMaterial({ color: ACCENT, roughness: 0.4 }));
      ball.scale.setScalar(Lref * 0.022); ball.userData = { kind: 'joint', id: jt.id }; kin.add(ball);
      if (!jointBalls[jt.id]) { jointBalls[jt.id] = ball; pickable.push(ball); }
      const child = KG.links.find((l) => l.id === jt.child);
      const tip = child.tip_m ? V(child.tip_m) : new T.Vector3(0, 0, -0.1 * Lref);
      def.coords.forEach((c, ci) => {
        const mat = new T.MeshStandardMaterial({ color: PCOL[c.provenance], roughness: 0.4, transparent: true, opacity: 0.35 + 0.65 * c.confidence });
        const obj = new T.Mesh(stickGeo, mat);
        axisObjs.push({ obj, joint: jt.id, ci, r: Lref * (0.004 + 0.008 * c.confidence), len: Lref * 0.16 }); kin.add(obj);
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
        const fan = new T.Mesh(g, new T.MeshBasicMaterial({ color: PCOL[c.provenance], transparent: true, opacity: 0.28, side: T.DoubleSide, depthWrite: false }));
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
    layers: { videos: true, body: false, skeleton: true, kinematic: true, axes: true, ranges: true, paths: true, contacts: true, shell: true },
    shell: 'on', explode: 0, isolate: false, overlaps: true, selected: null, caption: '', locks: {}, theme: 'light' };   // locks: coordinate id -> angle held in the view, degrees
  // display-only easing of the shell: opacity and explode amount blend after a click and between tour beats
  const SHELL_OPACITY = { on: 1, ghost: 0.16, exploded: 1, hidden: 0 };
  const shown = { op: 1, ex: 0 };
  let trans = null, tourOpacity = null;
  const easeFrom = () => { trans = { t0: performance.now(), op: shown.op, ex: shown.ex }; };
  const TRANS_MS = 380;
  const STAGES = [[1, 'Geometry'], [2, 'Motion'], [3, 'Kinematics']];
  const stageOK = (s) => s === 1 || (s === 2 && hasMotion) || (s === 3 && hasKin);

  function applyPose(stage, phase) {
    const pose = poseFor(stage, phase);
    for (const id of linkIds) { const g = linkGroup[id], l = pose.links[id]; if (!l) { g.visible = false; continue; } g.visible = true; g.position.copy(l.p); g.quaternion.copy(l.q); }
    const centre = pose.links[rootLink.id].p;
    for (const n of names) if (pose.kps[n]) balls[n].position.copy(pose.kps[n]);
    const L = S.layers, sel = S.selected, selCover = sel && sel.kind === 'cover' ? covers[sel.id] : null;
    const selJoint = sel && sel.kind === 'joint' && hasKin ? KG.joints.find((j) => j.id === sel.id) : null;
    const selLink = sel ? (selCover ? selCover.cover.link : sel.kind === 'link' ? sel.id : selJoint ? selJoint.child : null) : null;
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
    // shell opacity and explode amount: the mode sets the target, a click or a tour beat eases towards it
    let op = tourOpacity != null ? tourOpacity : SHELL_OPACITY[S.shell], ex = S.shell === 'exploded' ? S.explode : 0;
    if (trans) { const e = ease(Math.min(1, (performance.now() - trans.t0) / TRANS_MS)); op = lerp(trans.op, op, e); ex = lerp(trans.ex, ex, e); }
    shown.op = op; shown.ex = ex;
    skel.visible = L.skeleton || (L.shell && ex > 0.62);   // third stage of the explode: the skeleton inside
    const planted = GAIT && stage >= 2 ? sampleAt(phase, K)[0] : -1;
    for (const c of Object.values(covers)) {
      const m = c.mesh, faded = iso && c.cover.link !== selLink, o = op * (faded ? 0.12 : 1);
      m.visible = L.shell && op > 0.004;
      m.position.copy(c.explode).multiplyScalar(Math.max(0, Math.min(1, ex * (1 + STAGGER) - STAGGER * c.rank)));
      m.material.opacity = o; m.material.depthWrite = o > 0.99; c.edges.material.opacity = (op < 0.99 ? 0.35 + 0.2 * op : 0.55) * (faded ? 0.2 : 1);
      const clash = S.overlaps && stage === 3 && c.cover.overlaps.length > 0;
      m.material.color.copy(c.base); m.material.emissive.setHex(c === selCover ? 0x553311 : sel && sel.kind === 'link' && c.cover.link === selLink ? 0x2e1c0a : 0x000000);
      if (c.cover.kind === 'foot_pad' && planted >= 0 && GAIT.contact[c.cover.effector] && GAIT.contact[c.cover.effector][planted] === 1) { m.material.color.setHex(ACCENT); m.material.emissive.setHex(0x8a3500); }
      c.edges.material.color.setHex(clash ? ACCENT : TH.edge); if (clash) { c.edges.material.opacity = faded ? 0.3 : 1; m.material.color.lerp(new T.Color(ACCENT), 0.22); }
    }
    for (const jt of hasKin ? KG.joints : []) {
      const ring = lockRings[jt.id];
      ring.visible = stage === 3 && jointDef(jt).coords.some((c) => S.locks[c.id] != null);
      if (ring.visible) { ring.position.copy(pose.links[jt.child].p); ring.quaternion.copy(camera.quaternion); }
    }
    kin.visible = L.kinematic && stage === 3 && hasKin;
    if (kin.visible) {
      for (const jt of KG.joints) { jointBalls[jt.id].position.copy(pose.links[jt.child].p); jointBalls[jt.id].material.color.setHex(sel && sel.kind === 'joint' && sel.id === jt.id ? 0xffffff : ACCENT); }
      for (const a of axisObjs) {
        const info = pose.axes[a.joint][a.ci]; a.obj.visible = L.axes && !!info; if (!info) continue;
        const o = pose.links[KG.joints.find((j) => j.id === a.joint).child].p, d = info.axis.clone().applyQuaternion(info.frame).multiplyScalar(a.len);
        stick(a.obj, o.clone().sub(d), o.clone().add(d), a.r);
      }
      for (const f of fanObjs) {
        const info = pose.axes[f.joint][f.ci]; f.obj.visible = L.ranges && !!info; if (!info) continue;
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
      if (SH) {
        h += `<dt>Shell parts</dt><dd>${SH.covers.length} ${badge('designed')}</dd>`;
        if (SH.smallest_gap_m != null) h += `<dt>Smallest gap</dt><dd>${num(SH.smallest_gap_m, 1, 'mm', 'shell.json#smallest_gap_m', 1000)}</dd>`;
        const touching = SH.covers.filter((c) => c.overlaps.length).length;
        h += `<dt>Parts that touch</dt><dd>${touching}</dd>`;
      }
      h += '</dl>';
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
  // ---------- part list: every shell part by group, click to select and isolate ----------
  const GROUPS = [['Covers', (c) => c.stage === 1 && c.kind !== 'foot_pad'], ['Housings and actuators', (c) => c.stage !== 1 && c.kind !== 'foot_pad'], ['Foot pads', (c) => c.kind === 'foot_pad']];
  function buildParts() {
    const box = $('#parts'); box.innerHTML = '';
    if (!SH) { box.innerHTML = '<p class="muted">No shell in this project.</p>'; return; }
    for (const [label, test] of GROUPS) {
      const list = SH.covers.filter(test); if (!list.length) continue;
      box.append(el('h3', '', `${label} · ${list.length}`)); box.lastChild.style.margin = '6px 6px 3px';
      for (const c of list) {
        const row = el('div', 'part' + (c.overlaps.length ? ' touch' : ''), `<i class="sw"></i><span class="n">${nice(c.id)}</span><span class="c">${nice(c.link)}</span>`);
        row.dataset.id = c.id; row.title = c.overlaps.length ? 'touches ' + c.overlaps.join(', ') : c.id;
        row.onclick = () => { touch(); const same = S.selected && S.selected.kind === 'cover' && S.selected.id === c.id; setState(same ? { selected: null, isolate: false } : { selected: { kind: 'cover', id: c.id }, isolate: true }); };
        box.append(row);
      }
    }
    $('#parts-all').onclick = () => { touch(); setState({ selected: null, isolate: false }); };
  }
  function syncParts() {
    const id = S.selected && S.selected.kind === 'cover' ? S.selected.id : null;
    document.querySelectorAll('#parts .part').forEach((r) => r.classList.toggle('on', r.dataset.id === id));
    const ex = S.shell === 'exploded' ? S.explode : 0;
    $('#explode-stage').textContent = ex <= 0 ? '' : ex < 0.38 ? 'stage 1 · covers lift off' : ex < 0.62 ? 'stage 2 · housings and actuators' : 'stage 3 · the skeleton inside';
  }
  function showSelection() {
    const box = $('#sel-body'), s = S.selected;
    live = []; showLocks(); syncParts(); $('#pick').value = s ? s.kind + '|' + s.id : '';
    if (!s) { box.innerHTML = '<p class="muted">Click a joint, a link, a keypoint or a cover, or choose one in the list.</p>'; drawCurves(); return; }
    let h = '';
    if (s.kind === 'joint') {
      const ji = KG.joints.findIndex((j) => j.id === s.id), jt = KG.joints[ji], src = `kinematic_graph.json#joints.${ji}`;
      const shown = alt[jt.id] || jt.type, def = jointDef(jt);
      h += `<h3>Joint</h3><dl><dt>Id</dt><dd>${jt.id}</dd><dt>Type</dt><dd>${shown}${shown !== jt.type ? ' <span class="tag">alternative</span>' : ''} ${badge(jt.provenance)}</dd>`;
      h += `<dt>Confidence</dt><dd>${num(jt.confidence, 2, '', src + '.confidence')}${conf(jt.confidence)}</dd>`;
      h += `<dt>Leftover rotation</dt><dd>${num(jt.residual_deg, 2, '°', src + '.residual_deg')}</dd>`;
      if (jt.margin != null) h += `<dt>Score gap to next</dt><dd>${num(jt.margin, 1, '', src + '.margin')}</dd>`;
      h += '</dl>';
      def.coords.forEach((c, ci) => {
        const cs = alt[jt.id] ? `${src}.candidates.${jt.candidates.findIndex((x) => x.model === alt[jt.id])}.coordinates.${ci}` : `${src}.coordinates.${ci}`;
        const r = (v, d, u, p) => num(v, d, u, cs + p), locked = S.locks[c.id] != null, i = sampleAt(S.phase, K)[0];
        h += `<h3 style="margin-top:12px">Axis ${ci} ${badge(c.provenance)}${locked ? ' <span class="tag locked">locked</span>' : ''}</h3><dl>`;
        h += `<dt>In the parent frame</dt><dd>${c.axis_parent.map((v, k) => r(v, 2, '', '.axis_parent.' + k)).join(', ')}</dd>`;
        h += `<dt>Fitted angle at the cursor</dt><dd data-live="${ci}" data-cs="${cs}">${r(c.trajectory_deg[i], 1, '°', '.trajectory_deg.' + i)}</dd>`;
        h += `<dt>Observed range</dt><dd>${r(c.observed_range_deg[0], 1, '', '.observed_range_deg.0')} … ${r(c.observed_range_deg[1], 1, '°', '.observed_range_deg.1')}</dd>`;
        h += `<dt>Confidence</dt><dd>${r(c.confidence, 2, '', '.confidence')}${conf(c.confidence)}</dd>`;
        if (c.axis_spread_deg != null) h += `<dt>Axis spread (resampled cycles)</dt><dd>${r(c.axis_spread_deg, 1, '°', '.axis_spread_deg')}</dd>`;
        h += `</dl><div class="row"><label class="grow">drag <input type="range" data-drag="${c.id}" min="${c.observed_range_deg[0]}" max="${c.observed_range_deg[1]}" step="0.1" value="${locked ? S.locks[c.id] : drag[c.id] != null ? drag[c.id] : c.trajectory_deg[i]}"></label><label class="lock${locked ? ' on' : ''}" title="Hold this coordinate in the view while the cycle plays"><input type="checkbox" data-lock="${c.id}" ${locked ? 'checked' : ''}> lock</label></div>`;
      });
      h += `<p class="muted" style="font-size:11px;margin:6px 0 0">Observed ranges are what this cycle shows, not joint limits. A lock holds a coordinate where it is while the cycle plays on the others; it changes the view, not the model.</p>`;
      h += `<p class="reason">${jt.reason}.</p>`;
      for (const a of KG.ambiguities.filter((a) => a.joint === jt.id)) h += `<div class="amb"><b>${a.reason.replace(/_/g, ' ')}</b> (${a.parameter}): ${a.detail}</div>`;
      const others = jt.candidates.filter((c) => c.score < 1e8);
      if (others.length > 1) {
        h += `<label class="row">show as <select id="alt">${others.map((c) => `<option value="${c.model}" ${c.model === shown ? 'selected' : ''}>${c.model}${c.model === jt.type ? ' (chosen)' : ''} · leftover ${c.residual_deg.toFixed(1)}°</option>`).join('')}</select></label>`;
      }
    } else if (s.kind === 'link' || s.kind === 'cover') {
      const cover = s.kind === 'cover' ? covers[s.id].cover : null;
      const id = cover ? cover.link : s.id, li = SK.links.findIndex((l) => l.id === id), l = SK.links[li], src = `skeleton.json#links.${li}`;
      if (cover) {
        h += `<h3>Cover <span class="tag concept">concept</span></h3><dl><dt>Id</dt><dd>${cover.id}</dd><dt>Kind</dt><dd>${cover.kind.replace('_', ' ')} ${badge(cover.provenance)}</dd><dt>Bound to link</dt><dd>${cover.link}</dd>`;
        const cv = `shell.json#covers.${SH.covers.indexOf(cover)}.trimmed_m`;
        if (cover.stage === 1 && cover.kind !== 'trunk') h += `<dt>Cut back at the joints</dt><dd>${num(cover.trimmed_m[0], 0, '', cv + '.0', 1000)} / ${num(cover.trimmed_m[1], 0, 'mm', cv + '.1', 1000)}</dd>`;
        h += `</dl><div class="note">Concept cover: it carries no mass and has no collision role. It is not part of the kinematic model.</div>`;
        if (cover.overlaps.length) h += `<div class="amb"><b>overlaps</b> over the fitted motion with: ${cover.overlaps.join(', ')}</div>`;
      }
      h += `<h3 style="margin-top:12px">Link</h3><dl><dt>Id</dt><dd>${l.id}</dd>`;
      if (l.length_m) h += `<dt>Length</dt><dd>${qn(l.length_m, 3, 'm', src + '.length_m')}${conf(l.length_m.confidence)}</dd>`;
      h += `<dt>Segment radius</dt><dd>${qn(l.radius_m, 3, 'm', src + '.radius_m')}${conf(l.radius_m.confidence)}</dd></dl>`;
      if (l.radius_m.note) h += `<p class="muted" style="font-size:11px">${l.radius_m.note}</p>`;
      if (KG) {
        const gi = KG.links.findIndex((x) => x.id === id);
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
    const range = {}; for (const jt of hasKin ? KG.joints : []) for (const c of jointDef(jt).coords) range[c.id] = c.observed_range_deg;
    for (const [id, v] of Object.entries(want || {})) {
      if (!(id in now) || v == null || v === false || (v !== true && !isFinite(+v))) continue;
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
    $('#pick').innerHTML = '<option value="">nothing selected</option>' + group('Joints', 'joint', KG ? KG.joints.map((j) => j.id) : []) + group('Links', 'link', linkIds) + group('Covers', 'cover', Object.keys(covers)) + group('Keypoints', 'keypoint', names);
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
    if (jt) {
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
    document.querySelectorAll('#shell-modes button').forEach((b) => b.classList.toggle('on', b.dataset.mode === S.shell));
    document.querySelectorAll('#layers input').forEach((i) => { i.checked = S.layers[i.dataset.layer]; });
    $('#explode').value = S.explode; $('#isolate').checked = S.isolate; $('#overlaps').checked = S.overlaps; $('#compare').checked = S.compare; $('#compare-stage').value = S.compareStage;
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
    if ('theme' in patch) applyTheme(S.theme);
    trans = null;
    if ('locks' in patch) setLocks(patch.locks);   // after the phase, so that `true` holds the angle shown at that phase
    tourOpacity = null;
    syncUI(); syncVideos(true); showSelection(); render();
  }
  // a change made by hand eases the shell from what is on screen; scripted changes (setState) apply at once
  function eased(patch) { const from = { op: shown.op, ex: shown.ex }; setState(patch); trans = Object.assign({ t0: performance.now() }, from); render(); }
  const shellMode = (m) => eased({ shell: m, explode: m === 'exploded' && S.explode === 0 ? 0.6 : S.explode });
  const togglePlay = () => { for (const k of Object.keys(drag)) delete drag[k]; setState({ playing: !S.playing }); };
  STAGES.forEach(([n, label]) => { const b = el('button', '', `${n} · ${label}`); b.dataset.stage = n; b.disabled = !stageOK(n); b.onclick = () => { touch(); setState({ stage: n }); }; $('#stages').append(b);
    const o = el('option', '', `${n} · ${label}`); o.value = n; o.disabled = !stageOK(n); $('#compare-stage').append(o); });
  [['on', 'On'], ['hidden', 'Hidden'], ['ghost', 'Ghost'], ['exploded', 'Exploded']].forEach(([m, label]) => { const b = el('button', '', label); b.dataset.mode = m; b.onclick = () => { touch(); shellMode(m); }; $('#shell-modes').append(b); });
  [['videos', 'Source videos', 0], ['body', 'Body segments', 0], ['skeleton', 'Skeleton', 0], ['kinematic', 'Kinematic model', 0], ['axes', 'joint axes', 1], ['ranges', 'observed ranges', 1], ['paths', 'foot paths', 1], ['contacts', 'contacts', 1], ['shell', 'Robot shell', 0]]
    .forEach(([k, label, sub]) => { const l = el('label', sub ? 'sub' : '', `<input type="checkbox" data-layer="${k}"> ${label}`); l.firstChild.onchange = (e) => { touch(); setState({ layers: { [k]: e.target.checked } }); }; $('#layers').append(l); });
  $('#legend').innerHTML = [['observed', 'seen in filmed media'], ['measured', 'physical measurement'], ['inferred', 'computed from observations'], ['synthetic', 'AI-generated, rendered or template'], ['designed', 'concept geometry']]
    .map(([p, t]) => `<div>${badge(p)}<span>${t}</span></div>`).join('');
  $('#explode').oninput = (e) => { touch(); setState({ explode: +e.target.value, shell: 'exploded' }); };
  $('#isolate').onchange = (e) => { touch(); setState({ isolate: e.target.checked }); };
  $('#overlaps').onchange = (e) => { touch(); setState({ overlaps: e.target.checked }); };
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
      const hit = ray.intersectObjects(pickable.filter((o) => { let v = true; for (let p = o; p; p = p.parent) v = v && p.visible; return v && !(o.userData.kind === 'cover' && S.shell === 'ghost'); }), false)[0];
      S.selected = hit ? { kind: hit.object.userData.kind, id: hit.object.userData.id } : null; showSelection(); render();
    }
    down = null;
  });
  canvas.addEventListener('wheel', (e) => { e.preventDefault(); touch(); orbit.dist = Math.max(Lref * 1.2, Math.min(Lref * 14, orbit.dist * Math.exp(e.deltaY * 0.001))); if (!S.playing) render(); }, { passive: false });
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  window.addEventListener('resize', () => { resize(); render(); });
  // keyboard: space plays or pauses, 1 2 3 choose the stage, o h g e the shell mode
  const SHELL_KEYS = { o: 'on', h: 'hidden', g: 'ghost', e: 'exploded' };
  const typing = (t) => t.tagName === 'SELECT' || t.tagName === 'TEXTAREA' || (t.tagName === 'INPUT' && t.type !== 'range' && t.type !== 'checkbox');
  window.addEventListener('keydown', (e) => {
    touch();
    if (typing(e.target) || e.ctrlKey || e.metaKey || e.altKey || $('#report').open) return;
    const k = e.key.toLowerCase();
    if (k === ' ') { e.preventDefault(); togglePlay(); }
    else if (['1', '2', '3'].includes(k)) { if (stageOK(+k)) setState({ stage: +k }); }
    else if (SHELL_KEYS[k]) shellMode(SHELL_KEYS[k]);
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
    [0, 5, 'The robot shell, bound to the fitted model', { stage: hasKin ? 3 : hasMotion ? 2 : 1, shell: 'on', k: 0, sk: 0, ax: 0, paths: 0 }],
    [5, 9, 'Ghost: the model inside the shell', { shell: 'ghost', k: 0, sk: 1, ax: 0, paths: 0 }],
    [9, 14, 'Taken apart: covers, then housings, then the skeleton', { shell: 'exploded', k: 1, sk: 1, ax: 0, paths: 0 }],
    [14, 18, 'Skeleton: joint centres estimated from the videos', { shell: 'hidden', k: 0, sk: 1, ax: 0, paths: 0, stage: hasMotion ? 2 : 1 }],
    [18, 23, 'Joint axes and observed ranges, coloured by provenance', { shell: 'hidden', k: 0, sk: 1, ax: 1, paths: 0, sel: 1 }],
    [23, 28, 'Foot paths and contacts of the fitted model', { shell: 'ghost', k: 0, sk: 1, ax: 0, paths: 1 }],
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
    S.stage = o.stage || kinStage; S.compare = false; S.shell = o.shell; S.isolate = false;
    const inspect = o.sel && tourJoint && S.stage === 3 && t >= step[0] + 1 && t < step[1] - 0.6 ? { kind: 'joint', id: tourJoint } : null;
    const reselect = selKey(S.selected) !== selKey(inspect); S.selected = inspect;
    trans = null; tourOpacity = lerp(SHELL_OPACITY[before.shell], SHELL_OPACITY[o.shell], ramp(t, step[0], step[0] + 0.7));
    S.explode = step[2].startsWith('Taken apart') ? 0.9 * ramp(t, step[0], step[0] + 1.5) * (1 - ramp(t, step[1] - 1, step[1])) : 0;
    Object.assign(S.layers, { shell: true, body: false, skeleton: !!o.sk, kinematic: !!(o.ax || o.paths), axes: !!o.ax, ranges: !!o.ax, paths: !!o.paths, contacts: !!o.paths, videos: true });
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
    ids: { joints: KG ? KG.joints.map((j) => j.id) : [], covers: Object.keys(covers), links: linkIds, keypoints: names, coordinates: KG ? KG.joints.flatMap((j) => j.coordinates.map((c) => c.id)) : [] } };
  if (!window.__noIdleTour) tourOn(true);   // the page runs itself until someone takes over
  requestAnimationFrame(tick);
})();
