"""Finite real host + two Chrome contexts; isolated ports and frame names."""
import os,re,subprocess,threading,queue,time,argparse
from pathlib import Path
from playwright.sync_api import sync_playwright
parser=argparse.ArgumentParser();parser.add_argument('--device',choices=['cpu','cuda'],default='cpu');args=parser.parse_args()
root=Path(__file__).resolve().parents[1];out=root/('handshake_runs/desktop_lan/runtime-'+args.device);out.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,MUJOCO_GL='egl',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
cmd=['nice','-n','15','/home/al/.venvs/fab-l/bin/python','-u','-m','handshake.physical_live','--backend','sonic','--policy-device',args.device,'--navigation','--physics-dt','.004','--scene','/home/al/.cache/g1-world/assets/scenes/procthor-10k-train/train_3_ceiling.xml','--desktop-players','2','--desktop-only','--lan-port','18771','--port','18562','--control-port','18563','--frame-name','g1_lan_check','--status-file',str(out/'status.json'),'--seconds','22']
p=subprocess.Popen(cmd,cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
lines=[];ready=queue.Queue()
def read():
    for line in p.stdout:
        lines.append(line)
        if 'LAN (' in line and '127.0.0.1' in line:ready.put(line.split(': ',1)[1].strip())
threading.Thread(target=read,daemon=True).start()
try:
    url=ready.get(timeout=40)
    with sync_playwright() as pw:
        b=pw.chromium.launch(headless=True,executable_path='/usr/bin/google-chrome',args=['--no-sandbox','--disable-gpu'])
        pages=[b.new_context().new_page() for _ in range(2)]
        for i,page in enumerate(pages):
            page.goto(url,wait_until='domcontentloaded');page.click('#enter')
            page.wait_for_function("document.getElementById('video').naturalWidth===960",timeout=12000)
            page.screenshot(path=str(out/f'player{i+1}.png'))
        pages[0].click('#video');pages[0].keyboard.down('KeyW');pages[0].wait_for_timeout(1200)
        pages[0].keyboard.press('KeyV');pages[0].wait_for_timeout(600);pages[0].screenshot(path=str(out/'player1_fpv.png'))
        pages[0].keyboard.press('Escape')
        assert 'Игрок 1' in pages[0].inner_text('#status')
        assert 'Игрок 2' in pages[1].inner_text('#status')
        b.close()
    code=p.wait(timeout=40)
    (out/'server.log').write_text(''.join(re.sub(r'/#[A-Za-z0-9_-]+','/#[JOIN_TOKEN]',line) for line in lines))
    assert code==0, ''.join(lines[-5:])
    print('PASS: actual physical_live + 2 browsers + own MJPEG views + W/V/Esc; finite '+args.device+' scene, no NPCs')
finally:
    if p.poll() is None:p.terminate();p.wait(timeout=15)
