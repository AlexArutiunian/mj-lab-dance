import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from .npc_voice_server import App, handler_for


def test_world_menu_and_rejections_explain_supported_npc_range_focus_and_pause():
    class World:
        view = dict(connected=True, focus=None, eligible=[])
        def snapshot(self, observer='quest'):
            return self.view
        def can_talk(self, npc, observer='quest'):
            return self.view.get('focus') == npc and npc in self.view.get('eligible', [])
    world = World()
    app = App(world=world)
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler_for(app))
    server.expected_host = f'127.0.0.1:{server.server_port}'
    base = 'http://'+server.expected_host
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    def rejected(npc):
        request = Request(base+'/api/talk', json.dumps({'npc': npc}).encode(), headers={'Origin': base})
        with pytest.raises(HTTPError) as error:
            urlopen(request, timeout=2)
        return json.load(error.value)['error']
    try:
        with urlopen(base+'/api/state') as response:
            assert set(json.load(response)['personas']) == {'walker_blue', 'walker_amber'}
        assert 'не выбран в мире' in rejected('bartender')
        assert '3 м' in rejected('walker_blue')
        world.view['eligible'] = ['walker_blue']
        assert '1 секунды' in rejected('walker_blue')
        world.view['connected'] = False
        assert 'связи с миром' in rejected('walker_blue')
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
