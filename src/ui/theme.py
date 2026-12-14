"""ASTRA design system: cinematic background, cursor-reactive stars, glassmorphism."""
import streamlit as st
import streamlit.components.v1 as components

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Inter:wght@300;400;600&display=swap');
html, body { background: radial-gradient(ellipse at 20% 0%, #0b1a3d 0%, #050b1f 45%, #01030a 100%) fixed !important; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] { background: transparent !important; position: relative; z-index: 1; }
header[data-testid="stHeader"], #MainMenu, footer { display: none !important; }
html, body, [class*="css"] { font-family: 'Inter', sans-serif; color: #dbe9ff; }
h1,h2,h3 { font-family: 'Orbitron', sans-serif !important; letter-spacing: .06em; color: #e8f3ff; }
.block-container { padding-top: 1rem; max-width: 1400px; animation: fadeIn .6s ease; }
@keyframes fadeIn { from { opacity: 0; transform: translateY(10px);} to { opacity: 1; transform: none;} }
.glass { background: rgba(14, 28, 60, .45); border: 1px solid rgba(110,170,255,.22); border-radius: 18px; padding: 18px 20px;
  backdrop-filter: blur(14px); box-shadow: 0 8px 32px rgba(0,0,0,.35); transition: transform .25s, border-color .25s, box-shadow .25s; }
.glass:hover { transform: translateY(-3px); border-color: rgba(60,210,255,.6); box-shadow: 0 12px 40px rgba(30,150,255,.25); }
.brand { font-family: 'Orbitron'; font-weight: 900; font-size: 1.6rem; letter-spacing: .3em;
  background: linear-gradient(90deg,#5ad1ff,#8f7bff); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.hero { text-align: center; padding: 40px 10px 10px; position: relative; }
.hero h1 { font-size: 5.2rem; margin: 0; font-weight: 900; letter-spacing: .35em;
  background: linear-gradient(90deg,#5ad1ff,#9a8bff 60%,#5ad1ff); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.hero .tag { letter-spacing: .5em; color: #7fb4ff; font-size: .8rem; }
.earth { width: 260px; height: 260px; border-radius: 50%; margin: 24px auto; position: relative;
  background: radial-gradient(circle at 32% 30%, #5cc8ff 0%, #1a63c9 35%, #0a2a66 65%, #020817 100%);
  box-shadow: 0 0 80px 10px rgba(60,160,255,.45), inset -40px -30px 80px rgba(0,0,0,.85); animation: spin 40s linear infinite; }
.earth::after { content:''; position:absolute; inset:-10px; border-radius:50%; box-shadow: 0 0 40px 6px rgba(120,200,255,.35); }
.earth::before { content:''; position:absolute; inset:0; border-radius:50%; opacity:.5;
  background: radial-gradient(ellipse 25% 14% at 30% 45%, #2e8b57 0, transparent 100%), radial-gradient(ellipse 18% 22% at 60% 60%, #3a9a62 0, transparent 100%), radial-gradient(ellipse 14% 9% at 55% 30%, #d9e8f5 0, transparent 100%); }
@keyframes spin { from { filter: hue-rotate(0deg);} to { filter: hue-rotate(8deg);} }
div[data-testid="stMetric"] { background: rgba(14,28,60,.45); border: 1px solid rgba(110,170,255,.22); border-radius: 16px; padding: 14px 18px; backdrop-filter: blur(12px); }
div[data-testid="stMetricValue"] { font-family: 'Orbitron'; color: #5ad1ff; }
/* top navigation (radio rendered as pill bar) */
div[role="radiogroup"][aria-label="nav"] , div.st-key-nav div[role="radiogroup"] { gap: 6px; justify-content: center; flex-wrap: wrap; }
div.st-key-nav label { background: rgba(14,28,60,.5); border: 1px solid rgba(110,170,255,.25); padding: 6px 18px; border-radius: 999px; transition: all .25s; cursor: pointer; }
div.st-key-nav label:hover { border-color: #3cd2ff; box-shadow: 0 0 16px rgba(60,210,255,.4); }
div.st-key-nav label:has(input:checked) { background: linear-gradient(90deg,#1666d8,#6a4bff); border-color: transparent; }
div.st-key-nav label > div:first-child { display: none; }
.stButton > button { background: rgba(20,60,130,.55); color: #e8f3ff; border: 1px solid rgba(110,170,255,.4); border-radius: 12px; transition: all .25s; }
.stButton > button:hover { border-color: #3cd2ff; box-shadow: 0 0 18px rgba(60,210,255,.45); transform: translateY(-1px); }
section[data-testid="stSidebar"] { background: rgba(6,12,30,.7) !important; backdrop-filter: blur(14px); border-right: 1px solid rgba(110,170,255,.18); }
.warn { border-left: 4px solid #ff9d2e; background: rgba(255,157,46,.08); padding: 10px 14px; border-radius: 8px; font-size: .9rem; }
.ok { color:#37e6a0 } .bad { color:#ff5d8f }
</style>
"""

STARS_JS = """
<script>
(function(){
 const P = window.parent, D = P.document;
 if (P.__astraRAF) P.cancelAnimationFrame(P.__astraRAF);
 const old = D.getElementById('astra-stars'); if (old) old.remove();
 const c = D.createElement('canvas'); c.id = 'astra-stars';
 c.style.cssText = 'position:fixed;inset:0;width:100vw;height:100vh;z-index:0;pointer-events:none';
 D.body.prepend(c); const x = c.getContext('2d');
 let W, H; const resize = () => { W = c.width = P.innerWidth; H = c.height = P.innerHeight; }; resize(); P.addEventListener('resize', resize);
 const S = Array.from({length: 260}, () => ({x: Math.random(), y: Math.random(), z: Math.random() * 0.9 + 0.1, p: Math.random() * 6}));
 let mx = 0, my = 0, tx = 0, ty = 0;
 D.addEventListener('mousemove', e => { tx = (e.clientX / W - .5); ty = (e.clientY / H - .5); });
 (function loop(t) {
   mx += (tx - mx) * .05; my += (ty - my) * .05; x.clearRect(0, 0, W, H);
   for (const s of S) {
     s.y += 0.00006 * s.z; if (s.y > 1) s.y = 0;
     const px = ((s.x + mx * -0.03 * s.z) % 1 + 1) % 1 * W, py = (s.y + my * -0.03 * s.z) * H;
     const a = .4 + .6 * Math.abs(Math.sin(t / 900 + s.p));
     x.fillStyle = `rgba(${170 + 60 * s.z},${200 + 40 * s.z},255,${a * s.z})`; x.beginPath(); x.arc(px, py, s.z * 1.5, 0, 6.283); x.fill();
   }
   P.__astraRAF = P.requestAnimationFrame(loop);
 })(0);
})();
</script>
"""


def apply_theme():
    st.markdown(CSS, unsafe_allow_html=True)
    components.html(STARS_JS, height=0)


def glass(html: str):
    st.markdown(f'<div class="glass">{html}</div>', unsafe_allow_html=True)


def disclaimer(text):
    st.markdown(f'<div class="warn"> {text}</div>', unsafe_allow_html=True)
