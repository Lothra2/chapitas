"""Step: the picture of the place for the game's menu, public/assets/stage/honor/foto.webp (800 x 450).

It is a screenshot of the game itself (with its people, its glow and its film), without the buttons, taken from CAMS_DEV["foto"]:

    npx vite --port 5182                                      the game, in the root of the project
    python3 foto.py [http://localhost:5182] [--png file]      takes the picture (previews/foto.png) and writes foto.webp

The menu crops it: phones show the middle 550 pixels, tablets a flat strip, and the name of the place covers the upper third.  So the goal,
the porticos of the stand and the lamps are composed inside the middle, below that line.
"""
import cfg
from cfg import *
import json, subprocess, sys
from PIL import Image, ImageEnhance

JS = r"""
import { createRequire } from 'node:module'; const { chromium } = createRequire(import.meta.url)('playwright');
const [U, out, cam] = [process.argv[2], process.argv[3], JSON.parse(process.argv[4])];
const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const p = await (await b.newContext({ viewport: { width: 1200, height: 675 }, deviceScaleFactor: 1.5 })).newPage();
await p.goto(`${U}/?gl=1&q=alto&fijo=1&intro=0&lugar=honor&obra=1`);
await p.waitForFunction(() => window.__chapitas && window.__frames > 0, null, { timeout: 300000 });
await p.evaluate(async (c) => {
  const { gfx, game } = window.__chapitas; gfx.dynamicRes = false; game.settings.seenHelp = true;
  const frame = game.frame.bind(game), render = gfx.render.bind(gfx); gfx.render = () => {}; game.frame = () => {};
  game.start('cpu', { ...game.settings, innings: 5, difficulty: 'normal', lugar: 'honor' }, { seed: 6 }); game.clearTimers(); game.match.half = 0; game.sideKey = ''; game.nextPitch();
  for (let i = 0; i < 150; i++) frame(1 / 60);
  const st = document.createElement('style'); st.textContent = '#ui, #ui * { visibility: hidden !important; }'; document.head.appendChild(st);
  for (const a of game.world.fielders) { const g = a.group ?? a.root; if (Math.hypot(g.position.x - c.pos[0], g.position.z - c.pos[2]) < 9) g.visible = false; }      // nobody out of focus in front of the lens
  const cam = gfx.camera;
  for (let i = 0; i < 24; i++) {
    cam.position.set(...c.pos); cam.fov = c.vfov; cam.lookAt(...c.look); cam.updateProjectionMatrix(); cam.updateMatrixWorld(true);
    gfx.scene.updateMatrixWorld(true); render(1 / 60); await new Promise((r) => setTimeout(r, 0));
  }
}, cam);
await p.waitForTimeout(400); await p.screenshot({ path: out }); await b.close();
"""


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    png = os.path.join(PREV, "foto.png")
    if "--png" in sys.argv:
        png = sys.argv[sys.argv.index("--png") + 1]
    else:
        js = os.path.join(WORK, "foto.mjs")
        with open(js, "w") as f:
            f.write(JS)
        root = subprocess.run(["npm", "root", "-g"], capture_output=True, text=True).stdout.strip()
        c = CAMS_DEV["foto"]
        subprocess.run(["node", js, a[0] if a else "http://localhost:5182", png, json.dumps(dict(pos=c["pos"], look=c["look"], vfov=c["vfov"]))],
                       check=True, env=dict(os.environ, NODE_PATH=root))
    im = Image.open(png).convert("RGB")
    w, h = im.size
    if abs(w / h - 16 / 9) > 0.01:
        cw = min(w, int(round(h * 16 / 9))); ch = int(round(cw * 9 / 16)); im = im.crop(((w - cw) // 2, (h - ch) // 2, (w - cw) // 2 + cw, (h - ch) // 2 + ch))
    dst = os.path.join(OUT_STAGE, "foto.webp"); tmp = dst + ".tmp.webp"
    im = ImageEnhance.Color(ImageEnhance.Contrast(im.resize((800, 450), Image.LANCZOS)).enhance(1.1)).enhance(1.05)      # it is seen very small
    im.save(tmp, "WEBP", quality=86, method=6)
    os.replace(tmp, dst)
    print("wrote", dst, os.path.getsize(dst), "bytes")


if __name__ == "__main__":
    main()
