"""Browser acceptance against a running check_unified_world fixture (no cloud)."""
import json,time
from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1];log=root/'handshake_runs/unified_world/server.log';url=None
for _ in range(150):
 if log.exists():
  for line in log.read_text().splitlines():
   if line.startswith('UNIFIED_URL='):url=line.split('=',1)[1]
 if url:break
 time.sleep(.2)
if not url:raise RuntimeError('No unified host URL')
with sync_playwright() as pw:
 browser=pw.chromium.launch(headless=True,executable_path='/usr/bin/google-chrome',args=['--no-sandbox','--disable-gpu'])
 pages=[browser.new_context().new_page() for _ in range(2)]
 for i,page in enumerate(pages):
  page.goto(url,wait_until='domcontentloaded');page.click('#enter');page.wait_for_function("document.getElementById('video').naturalWidth===960",timeout=15000)
 page=pages[0];page.click('#npc-open')
 page.wait_for_function("document.getElementById('npc-status').textContent.includes('walker_blue')",timeout=12000)
 page.click('#npc-talk');page.wait_for_function("document.getElementById('npc-log').textContent.includes('NPC:')",timeout=5000)
 other=pages[1].evaluate("fetch('/npc/state').then(r=>r.json())")
 assert other['busy'] and not other['own_session'] and other['world']['focus'] is None
 page.fill('#npc-text','Где находится спортзал?');page.click('#npc-form button')
 page.wait_for_function("document.getElementById('npc-log').textContent.split('NPC:').length>=3",timeout=10000)
 assert 'Сервис NPC недоступен' not in page.inner_text('#npc-log')
 page.screenshot(path=str(root/'handshake_runs/unified_world/pc1_npc_dialogue.png'))
 page.click('#npc-close');page.wait_for_function("document.getElementById('npc-panel').hidden===true")
 other=pages[1].evaluate("fetch('/npc/state').then(r=>r.json())")
 assert not other['busy']
 gallery=browser.new_page();gallery.on('dialog',lambda dialog:dialog.accept())
 gallery.goto('http://127.0.0.1:18792/');gallery.wait_for_selector('article')
 assert gallery.locator('article').count()==28
 gallery.select_option('#actor','moves_dancer_b');gallery.locator('article').filter(has_text='J_Dance17_Shuffle').get_by_role('button').click()
 gallery.wait_for_function("document.getElementById('state').textContent.includes('Запущено: J_Dance17_Shuffle')",timeout=8000)
 gallery.select_option('#actor','moves_karate');assert gallery.locator('article').count()==27
 gallery.select_option('#actor','omni_acrobat');assert gallery.locator('article').count()==1
 gallery.screenshot(path=str(root/'handshake_runs/unified_world/skills_gallery.png'))
 pages[1].screenshot(path=str(root/'handshake_runs/unified_world/pc2_view.png'))
 browser.close()
print('PASS: 2 actual browser players, own PC1 NPC focus/dialogue; PC2 cannot take session; gallery switches physical dancer; Omni catalogue entry; no cloud')
