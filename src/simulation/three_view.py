"""Cinematic Three.js solar-system viewer (bloom, planets, belt, trails, follow-camera)."""
import json
import numpy as np

TEMPLATE = r"""
<style>
 #wrap{position:relative;width:100%;height:__H__px;background:#01030a;border-radius:16px;overflow:hidden;font:13px system-ui;color:#cfe8ff}
 .panel{position:absolute;background:rgba(10,20,40,.55);backdrop-filter:blur(8px);border:1px solid rgba(120,180,255,.25);border-radius:12px;padding:10px 14px}
 .lbl{color:#bcd9ff;font:11px system-ui;text-shadow:0 0 4px #000;pointer-events:none;padding:0 4px}
 select,button,input{background:#0d1f45;color:#cfe8ff;border:1px solid #2a5ca8;border-radius:6px}
</style>
<div id="wrap">
 <div id="info" class="panel" style="top:12px;left:12px;max-width:300px">Click an asteroid for details.<br>Drag = rotate · wheel = zoom · right-drag = pan</div>
 <div id="hud" class="panel" style="top:12px;right:12px;text-align:right"></div>
 <div class="panel" style="bottom:12px;left:12px;right:12px;display:flex;gap:14px;align-items:center;flex-wrap:wrap">
  <button id="pp">pause</button>
  <span>Speed <input id="spd" type="range" min="0" max="12" step="0.1" value="2"></span>
  <input id="scrub" type="range" min="0" max="1" step="1" value="0" style="flex:1;min-width:140px">
  <span>Follow <select id="follow"><option value="free">Free</option><option value="sun">Sun</option><option value="earth">Earth</option></select></span>
  <label><input id="tOrb" type="checkbox" checked> orbits</label>
  <label><input id="tBelt" type="checkbox" checked> belt</label>
  <label><input id="tLbl" type="checkbox" checked> labels</label>
  <b id="clock"></b>
 </div>
</div>
<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}</script>
<script type="module">
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {EffectComposer} from 'three/addons/postprocessing/EffectComposer.js';
import {RenderPass} from 'three/addons/postprocessing/RenderPass.js';
import {UnrealBloomPass} from 'three/addons/postprocessing/UnrealBloomPass.js';
import {OutputPass} from 'three/addons/postprocessing/OutputPass.js';
import {CSS2DRenderer, CSS2DObject} from 'three/addons/renderers/CSS2DRenderer.js';
const D = __DATA__;
const wrap=document.getElementById('wrap'), W=wrap.clientWidth, H=wrap.clientHeight;
const scene=new THREE.Scene(); const cam=new THREE.PerspectiveCamera(50,W/H,0.001,2000); cam.position.set(3.2,2.4,3.8);
const ren=new THREE.WebGLRenderer({antialias:true}); ren.setSize(W,H); ren.setPixelRatio(Math.min(devicePixelRatio,2)); wrap.prepend(ren.domElement);
const lr=new CSS2DRenderer(); lr.setSize(W,H); Object.assign(lr.domElement.style,{position:'absolute',top:0,left:0,pointerEvents:'none'}); wrap.prepend(lr.domElement);
const ctl=new OrbitControls(cam,ren.domElement); ctl.enableDamping=true; ctl.maxDistance=60;
const comp=new EffectComposer(ren); comp.addPass(new RenderPass(scene,cam));
comp.addPass(new UnrealBloomPass(new THREE.Vector2(W,H),0.9,0.6,0.15)); comp.addPass(new OutputPass());
const P=p=>new THREE.Vector3(p[0],p[2],-p[1]);
function label(txt,obj,dy=0.03){const d=document.createElement('div');d.className='lbl';d.textContent=txt;const l=new CSS2DObject(d);l.position.set(0,dy,0);obj.add(l);labels.push(d);}
const labels=[], orbitLines=[];
// stars (two depth layers)
for(const [n,r,s] of [[2500,500,.9],[1200,300,1.5]]){const g=new THREE.BufferGeometry(),a=[];
 for(let i=0;i<n;i++){const v=new THREE.Vector3().randomDirection().multiplyScalar(r*(.6+Math.random()*.4));a.push(v.x,v.y,v.z);}
 g.setAttribute('position',new THREE.Float32BufferAttribute(a,3));
 scene.add(new THREE.Points(g,new THREE.PointsMaterial({color:0xcfe0ff,size:s,sizeAttenuation:false,transparent:true,opacity:.85})));}
// sun with glow sprite
const sun=new THREE.Mesh(new THREE.SphereGeometry(.06,48,48),new THREE.MeshBasicMaterial({color:0xffe08a})); scene.add(sun); label('Sun',sun,.09);
function glowTex(){const c=document.createElement('canvas');c.width=c.height=256;const x=c.getContext('2d'),g=x.createRadialGradient(128,128,0,128,128,128);
 g.addColorStop(0,'rgba(255,230,150,1)');g.addColorStop(.25,'rgba(255,170,60,.45)');g.addColorStop(1,'rgba(255,120,0,0)');x.fillStyle=g;x.fillRect(0,0,256,256);return new THREE.CanvasTexture(c);}
const spr=new THREE.Sprite(new THREE.SpriteMaterial({map:glowTex(),blending:THREE.AdditiveBlending,depthWrite:false})); spr.scale.setScalar(.6); sun.add(spr);
scene.add(new THREE.PointLight(0xfff2d0,4,0,0)); scene.add(new THREE.AmbientLight(0x1a2a50,.9));
function line(pts,color,op=.6){const l=new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts.map(P)),new THREE.LineBasicMaterial({color,transparent:true,opacity:op}));orbitLines.push(l);scene.add(l);return l;}
// earth: texture + clouds + fresnel atmosphere
const earthMat=new THREE.MeshStandardMaterial({color:0x2a6fd8,roughness:.85});
new THREE.TextureLoader().load('https://threejs.org/examples/textures/planets/earth_atmos_2048.jpg',t=>{earthMat.map=t;earthMat.color.set(0xffffff);earthMat.needsUpdate=true;});
const earth=new THREE.Mesh(new THREE.SphereGeometry(.025,48,48),earthMat); scene.add(earth); label('Earth',earth,.045);
const cloudMat=new THREE.MeshStandardMaterial({transparent:true,opacity:.5,depthWrite:false,color:0xffffff});
new THREE.TextureLoader().load('https://threejs.org/examples/textures/planets/earth_clouds_1024.png',t=>{cloudMat.alphaMap=t;cloudMat.needsUpdate=true;});
const clouds=new THREE.Mesh(new THREE.SphereGeometry(.0256,48,48),cloudMat); earth.add(clouds);
earth.add(new THREE.Mesh(new THREE.SphereGeometry(.03,48,48),new THREE.ShaderMaterial({transparent:true,side:THREE.BackSide,blending:THREE.AdditiveBlending,depthWrite:false,
 vertexShader:'varying vec3 n;void main(){n=normalize(normalMatrix*normal);gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
 fragmentShader:'varying vec3 n;void main(){float i=pow(.75-dot(n,vec3(0,0,1.)),3.);gl_FragColor=vec4(.3,.6,1.,1.)*i;}'})));
line(D.earth_orbit,0x4aa8ff,.55);
// planets
const planets=D.planets.map(p=>{const m=new THREE.Mesh(new THREE.SphereGeometry(p.radius,24,24),new THREE.MeshStandardMaterial({color:p.color,roughness:.9}));scene.add(m);label(p.name,m,p.radius+.02);line(p.path,p.color,.25);return {m,p};});
// main belt particles (2.1-3.3 AU), visual only
const beltG=new THREE.BufferGeometry(),bp=[];
for(let i=0;i<6000;i++){const r=2.1+Math.random()*1.2,t=Math.random()*6.283,y=(Math.random()-.5)*.25*Math.random();bp.push(r*Math.cos(t),y,r*Math.sin(t));}
beltG.setAttribute('position',new THREE.Float32BufferAttribute(bp,3));
const belt=new THREE.Points(beltG,new THREE.PointsMaterial({color:0x8896b0,size:1.4,sizeAttenuation:false,transparent:true,opacity:.55})); scene.add(belt);
// asteroids: marker, orbit, trail, peri/apo, closest approach
const TR=140, N=D.earth_track.length, bodies=[], pick=[];
D.bodies.forEach(b=>{
 line(b.path,b.color,.85);
 const m=new THREE.Mesh(new THREE.IcosahedronGeometry(.016,1),new THREE.MeshStandardMaterial({color:b.color,emissive:b.color,emissiveIntensity:.8,flatShading:true})); m.userData=b; scene.add(m); pick.push(m); label(b.name,m,.04);
 const tg=new THREE.BufferGeometry(); tg.setAttribute('position',new THREE.BufferAttribute(new Float32Array(TR*3),3));
 const col=new Float32Array(TR*3),c=new THREE.Color(b.color); for(let i=0;i<TR;i++){const f=i/TR;col[i*3]=c.r*f;col[i*3+1]=c.g*f;col[i*3+2]=c.b*f;}
 tg.setAttribute('color',new THREE.BufferAttribute(col,3));
 const trail=new THREE.Line(tg,new THREE.LineBasicMaterial({vertexColors:true,transparent:true,blending:THREE.AdditiveBlending})); scene.add(trail);
 [[b.peri,0x00ffcc],[b.apo,0xff66cc]].forEach(([p,c])=>{if(!p)return;const k=new THREE.Mesh(new THREE.SphereGeometry(.007,8,8),new THREE.MeshBasicMaterial({color:c}));k.position.copy(P(p));scene.add(k);});
 let best=1e9,bi=0; for(let k=0;k<N;k++){const d=P(b.track[k%b.track.length]).distanceTo(P(D.earth_track[k])); if(d<best){best=d;bi=k;}}
 const ca=new THREE.Mesh(new THREE.RingGeometry(.02,.026,32),new THREE.MeshBasicMaterial({color:0xffffff,side:THREE.DoubleSide,transparent:true,opacity:.8})); ca.position.copy(P(b.track[bi%b.track.length])); ca.lookAt(cam.position); scene.add(ca);
 bodies.push({m,b,trail,ca,best,bi,hist:[]});
 const o=document.createElement('option'); o.value=b.name; o.textContent=b.name; document.getElementById('follow').appendChild(o);
});
// interaction
let sel=bodies[0]||null; const ray=new THREE.Raycaster(),mouse=new THREE.Vector2();
function show(b){document.getElementById('info').innerHTML=`<b>${b.name}</b><br>a=${b.a.toFixed(3)} AU · e=${b.e.toFixed(3)} · i=${b.i.toFixed(2)}°<br>q=${b.q.toFixed(3)} AU · Q=${b.Q.toFixed(3)} AU<br>${b.note||''}`;}
if(sel) show(sel.b);
ren.domElement.addEventListener('click',ev=>{const r=ren.domElement.getBoundingClientRect();mouse.set(((ev.clientX-r.left)/r.width)*2-1,-((ev.clientY-r.top)/r.height)*2+1);ray.setFromCamera(mouse,cam);
 const h=ray.intersectObjects(pick)[0]; if(h){sel=bodies.find(x=>x.m===h.object);show(sel.b);}});
const $=id=>document.getElementById(id), spd=$('spd'), scrub=$('scrub'), fol=$('follow'); scrub.max=N-1;
let idx=0,paused=false; $('pp').onclick=e=>{paused=!paused;e.target.textContent=paused?'play':'pause';};
scrub.oninput=()=>{idx=parseFloat(scrub.value);};
$('tOrb').onchange=e=>orbitLines.forEach(l=>l.visible=e.target.checked);
$('tBelt').onchange=e=>belt.visible=e.target.checked;
$('tLbl').onchange=e=>labels.forEach(l=>l.style.display=e.target.checked?'':'none');
function followPos(){const v=fol.value; if(v==='sun')return new THREE.Vector3(); if(v==='earth')return earth.position.clone();
 const b=bodies.find(x=>x.b.name===v); return b?b.m.position.clone():null;}
const lastT=new THREE.Vector3();
function frame(){requestAnimationFrame(frame);
 if(!paused){idx=(idx+parseFloat(spd.value)*0.25)%N; scrub.value=idx;}
 const k=Math.floor(idx);
 earth.position.copy(P(D.earth_track[k])); earth.rotation.y+=.01; clouds.rotation.y+=.0004; sun.rotation.y+=.002;
 planets.forEach(({m,p})=>m.position.copy(P(p.track[k])));
 belt.rotation.y+=.00015*parseFloat(spd.value);
 bodies.forEach(o=>{o.m.position.copy(P(o.b.track[k%o.b.track.length])); o.m.rotation.x+=.03; o.m.rotation.y+=.02; o.ca.lookAt(cam.position);
  const a=o.trail.geometry.attributes.position; o.hist.push(o.m.position.x,o.m.position.y,o.m.position.z); if(o.hist.length>TR*3)o.hist.splice(0,3);
  for(let i=0;i<TR;i++){const j=Math.max(0,(o.hist.length/3-TR)+i); const s=Math.min(Math.max(Math.floor(j),0),o.hist.length/3-1)*3; a.setXYZ(i,o.hist[s]??0,o.hist[s+1]??0,o.hist[s+2]??0);} a.needsUpdate=true;});
 const t=followPos(); if(t){const d=t.clone().sub(ctl.target); ctl.target.add(d); cam.position.add(d);}
 if(sel){const d=sel.m.position.distanceTo(earth.position); $('hud').innerHTML=`<b>${sel.b.name}</b><br>Distance to Earth: ${d.toFixed(4)} AU<br>(${(d*389.17).toFixed(1)} lunar distances)<br>Closest in view: ${sel.best.toFixed(4)} AU @ ${D.dates[sel.bi]}`;}
 $('clock').textContent=D.dates[k]; spr.scale.setScalar(.6+.03*Math.sin(performance.now()/500));
 ctl.update(); comp.render(); lr.render(scene,cam);}
frame();
</script>
"""


def _l(x):
    if x is None: return None
    x = np.asarray(x, float)
    return np.round(x, 5).tolist()


def build_html(earth_orbit, earth_track, dates, bodies, planets=(), height=680):
    data = {"earth_orbit": _l(earth_orbit), "earth_track": _l(earth_track), "dates": dates,
            "planets": [{**p, "path": _l(p["path"]), "track": _l(p["track"])} for p in planets],
            "bodies": [{**b, "path": _l(b["path"]), "track": _l(b["track"]), "peri": _l(b.get("peri")), "apo": _l(b.get("apo"))} for b in bodies]}
    return TEMPLATE.replace("__DATA__", json.dumps(data)).replace("__H__", str(height))