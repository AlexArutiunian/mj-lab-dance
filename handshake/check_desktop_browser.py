"""Two browser contexts against mocked video; no MuJoCo or policy inference."""
import io,json,time,threading,shutil
from pathlib import Path
from .desktop_lan import Lobby,LanServer
from PIL import Image
from playwright.sync_api import sync_playwright
l=Lobby(2);s=LanServer(l,'127.0.0.1',0);s.start()
stop=threading.Event()
images=[]
for color in ['#246b87','#87552c']:
    buf=io.BytesIO();Image.new('RGB',(960,540),color).save(buf,format='JPEG');images.append(buf.getvalue())
def frames():
    while not stop.wait(.1):
        for i,jpeg in enumerate(images):l.publish(i,jpeg,dict(hz=50,realtime_factor=1,paused=False,speed=.7))
threading.Thread(target=frames,daemon=True).start()
out=(Path(__file__).resolve().parents[1]/'handshake_runs/desktop_lan');out.mkdir(parents=True,exist_ok=True)
try:
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True,executable_path=shutil.which('google-chrome'),args=['--no-sandbox','--disable-gpu'])
        pages=[browser.new_context().new_page() for _ in range(2)]
        for i,p in enumerate(pages):
            p.goto(f'http://127.0.0.1:{s.server.server_port}/#{l.token}')
            p.click('#enter');p.wait_for_function("document.getElementById('join').style.display==='none'")
            image=Image.new('RGB',(960,540),['#246b87','#87552c'][i]);buf=io.BytesIO();image.save(buf,format='JPEG')
            l.publish(i,buf.getvalue(),dict(hz=50,realtime_factor=1,paused=False,speed=.7))
            p.wait_for_function("document.getElementById('video').naturalWidth===960")
        pages[0].click('#video');pages[0].keyboard.down('KeyW');pages[0].wait_for_timeout(200)
        assert l.command(0)['keys']=={'KeyW'}
        assert not l.command(1)['keys']
        pages[0].keyboard.press('KeyV');pages[0].wait_for_timeout(150)
        assert l.command(0)['view']=='first'
        pages[0].keyboard.press('KeyR');pages[0].wait_for_timeout(150)
        assert l.command(0)['reset']
        pages[0].keyboard.press('Escape');pages[0].wait_for_timeout(150)
        assert not l.command(0)['keys']
        pages[1].click('#video');pages[1].keyboard.down('KeyS');pages[1].wait_for_timeout(150)
        assert l.command(1)['keys']=={'KeyS'} and not l.command(0)['keys']
        pages[1].keyboard.press('Escape')
        for i,p in enumerate(pages):
            assert p.locator('header').bounding_box()['y']>=0
            p.screenshot(path=str(out/f'browser_player{i+1}.png'))
        pages[0].reload(wait_until='domcontentloaded');pages[0].click('#enter');pages[0].wait_for_timeout(200)
        assert 'Игрок 1' in pages[0].inner_text('#status')
        browser.close()
    print('PASS: two isolated browsers, JPEG, W/S, V, R, Esc, reload/rejoin')
finally:stop.set();s.close()
