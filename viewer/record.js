// 3D 화면의 주행을 GIF(또는 mp4)로 녹화한다. README 의 영상을 다시 만들 때 쓴다 (python viewer/build.py --media 가 부른다).
//
//   node viewer/record.js "viewer/road_view.html?run=learn_tracked_hill12_bo" docs/media/learning_hill12.gif
//   node viewer/record.js runs/learn_my_road_bo.html my_road.gif --cam 1 --speed 2
//   node viewer/record.js viewer/road_view.html road_maker.jpg [--el savebox]     화면 그림 한 장 (.png 나 .jpg, --el 이면 그 칸만)
//
// 필요한 것: Node.js, playwright (npm i playwright && npx playwright install chromium), ffmpeg.
// 옵션 (기본값)
//   --cam 0        0 둘러보기(고정 카메라), 1 뒤따라가기, 2 조종석, 3 바로 위
//   --speed 4      재생 배속            --fps 12        초당 장 수          --size 720x405   크기 [px]
//   --yaw --pit --dist --tx --tz        둘러보기 카메라의 방향 [rad], 거리 [m], 보는 점 [m] (주지 않으면 화면의 기본값)
//   --exaggerate 1 높이 과장 배수       --no-lines      계획선과 예측 구간을 숨긴다
//   --caption "글|글" 아래에 넣을 설명 (| 로 나눈다, html 가능)   --hold 1.5   마지막 장면을 멈춰 두는 시간 [s]
//   --from 0 --to 끝                    녹화할 구간 [s] (주행 시각)
//   --frames 폴더  GIF 대신 png 를 이 폴더에 쓴다 (장면을 고를 때)
const { chromium } = require('playwright');
const { spawn } = require('child_process');
const path = require('path');
const fs = require('fs');

const argv = process.argv.slice(2), pos = [], opt = {};
for (let i = 0; i < argv.length; i++) {
  if (!argv[i].startsWith('--')) pos.push(argv[i]);
  else if (argv[i] === '--no-lines') opt.lines = false;
  else opt[argv[i].slice(2)] = argv[++i];
}
if (pos.length < 2 && !opt.frames) { console.error('쓰는 법: node viewer/record.js <화면.html[?run=이름]> <나올 파일.gif|.mp4> [옵션]'); process.exit(1); }
const num = (k, d) => (opt[k] === undefined ? d : +opt[k]);
const [W, H] = (opt.size || '720x405').split('x').map(Number), fps = num('fps', 12), speed = num('speed', 4), hold = num('hold', 1.5);
const still = /\.(png|jpe?g)$/i.test(pos[1] || '');
const [file, query] = pos[0].split('?'), url = /^https?:/.test(pos[0]) ? pos[0] : 'file://' + path.resolve(file) + (query ? '?' + query : '');

(async () => {
  const browser = await chromium.launch({ args: ['--use-gl=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const page = await browser.newPage({ viewport: { width: W, height: H }, deviceScaleFactor: still ? 2 : 1 });
  page.on('pageerror', e => console.error('화면 오류:', e.message));
  await page.goto(url);
  if (still) {                                                       // 화면 그림 한 장
    await page.waitForFunction(() => window.roadViewer && window.roadViewer.length > 0, null, { timeout: 30000 });
    await page.addStyleTag({ content: '#msg{display:none!important}' });
    await page.waitForTimeout(1200);
    const el = opt.el ? page.locator('#' + opt.el) : null;
    if (el) await el.scrollIntoViewIfNeeded();
    await (el || page).screenshot({ path: pos[1], ...(/\.jpe?g$/i.test(pos[1]) ? { type: 'jpeg', quality: 88 } : {}) });
    console.log(pos[1], (fs.statSync(pos[1]).size / 1e6).toFixed(2) + ' MB');
    await browser.close();
    return;
  }
  await page.waitForFunction(() => window.roadViewer && window.roadViewer.duration > 0, null, { timeout: 30000 })
    .catch(() => { throw new Error('주행 기록이 없는 화면이다. runs/ 의 결과 html 이나 road_view.html?run=이름 을 준다.'); });
  await page.addStyleTag({ content: '#app{display:block!important;height:100vh}#prof,#side,#cams,#msg,#wait,#read{display:none!important}#view{height:100vh!important;min-height:0!important}' +
    '#cap{position:fixed;left:0;right:0;bottom:0;padding:7px 12px;background:#1f1912d9;color:#fff;font:600 15px/1.35 "Gothic A1","Malgun Gothic",sans-serif;display:flex;gap:6px 18px;flex-wrap:wrap;align-items:center}' +
    '#cap i{display:inline-block;width:14px;height:14px;border-radius:3px;margin-right:6px;vertical-align:-2px}#cap b{margin-left:auto;font-variant-numeric:tabular-nums}' });
  await page.evaluate(o => {
    const v = window.roadViewer; v.play(false);
    const ex = document.getElementById('ex'); ex.value = o.ex; ex.dispatchEvent(new Event('input'));
    v.cam(o.cam); v.lines(o.lines); v.orbit(o.orbit);
    const c = document.createElement('div'); c.id = 'cap'; c.innerHTML = o.caption.split('|').map(x => `<span>${x.trim()}</span>`).join('') + '<b id="capt"></b>'; document.body.append(c);
  }, { cam: num('cam', 0), lines: opt.lines !== false, ex: num('exaggerate', 1), caption: opt.caption || '',
       orbit: Object.fromEntries(['yaw', 'pit', 'dist', 'tx', 'tz'].filter(k => opt[k] !== undefined).map(k => [k, +opt[k]])) });
  await page.waitForTimeout(700);                                    // 글꼴과 크기 변경이 자리 잡을 때까지
  const T = await page.evaluate(() => window.roadViewer.duration), t0 = num('from', 0), t1 = Math.min(num('to', T), T);
  const n = Math.floor((t1 - t0) * fps / speed) + 1, extra = Math.round(hold * fps);
  let ff = null, done = null;
  if (opt.frames) fs.mkdirSync(opt.frames, { recursive: true });
  else {
    const out = pos[1], gif = /\.gif$/i.test(out);
    ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(fps), '-i', '-',
      ...(gif ? ['-vf', 'split[a][b];[a]palettegen=max_colors=160:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle', '-loop', '0']
              : ['-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22', '-movflags', '+faststart']), out], { stdio: ['pipe', 'inherit', 'inherit'] });
    ff.on('error', () => { console.error('ffmpeg 를 실행하지 못했다. ffmpeg 를 설치하고 PATH 에 넣는다.'); process.exit(1); });
    done = new Promise(r => ff.on('close', r));
  }
  let last = null;
  for (let i = 0; i < n; i++) {
    const t = Math.min(t0 + i * speed / fps, t1);
    await page.evaluate(tm => { window.roadViewer.seek(tm); document.getElementById('capt').textContent = tm.toFixed(1) + ' s'; }, t);
    last = await page.screenshot({ type: 'png' });
    if (opt.frames) fs.writeFileSync(path.join(opt.frames, `f${String(i).padStart(4, '0')}.png`), last);
    else ff.stdin.write(last);
  }
  if (ff) { for (let i = 0; i < extra; i++) ff.stdin.write(last); ff.stdin.end(); await done; console.log(pos[1], (fs.statSync(pos[1]).size / 1e6).toFixed(1) + ' MB,', n + extra, '장'); }
  await browser.close();
})().catch(e => { console.error(e.message); process.exit(1); });
