"""CPU-only network/ownership and shared-world physics regression tests."""
import json
import math
from pathlib import Path
import threading
import unittest
import urllib.error
import urllib.request
from .desktop_lan import Lobby,LanServer

class LobbyTest(unittest.TestCase):
    def setUp(self):
        self.now=0.;self.lobby=Lobby(2,clock=lambda:self.now)
    def test_isolation_stale_and_reuse(self):
        a,ka=self.lobby.join(self.lobby.token);b,kb=self.lobby.join(self.lobby.token)
        self.lobby.input(ka,dict(seq=0,keys=['KeyW'],yaw=0))
        self.lobby.input(kb,dict(seq=0,keys=['KeyS'],yaw=1))
        self.assertEqual(self.lobby.command(a)['keys'],{'KeyW'})
        self.assertEqual(self.lobby.command(b)['keys'],{'KeyS'})
        with self.assertRaises(OverflowError):self.lobby.join(self.lobby.token)
        self.now=.4
        self.assertFalse(self.lobby.command(a)['active']);self.assertFalse(self.lobby.command(a)['keys'])
        self.now=61
        c,kc=self.lobby.join(self.lobby.token)
        self.assertEqual(a,c);self.assertNotEqual(ka,kc)
        with self.assertRaises(PermissionError):self.lobby.input(ka,dict(seq=1))
    def test_validation_ordering_reset(self):
        i,key=self.lobby.join(self.lobby.token)
        with self.assertRaises(PermissionError):self.lobby.join('bad')
        for patch in (dict(yaw=float('nan')),dict(keys=['bogus']),dict(seq=True),dict(reset=1)):
            with self.assertRaises(ValueError):self.lobby.input(key,dict(dict(seq=1),**patch))
        self.lobby.input(key,dict(seq=5,keys=['KeyW'],reset=True))
        self.lobby.input(key,dict(seq=4,keys=['KeyS']))
        self.assertEqual(self.lobby.command(i)['keys'],{'KeyW'})
        # Reset is consumed once by physics, never network.
        self.lobby.input(key,dict(seq=6,reset=True))
        self.assertTrue(self.lobby.command(i)['reset']);self.assertFalse(self.lobby.command(i)['reset'])
    def test_http_two_clients_and_mjpeg(self):
        server=LanServer(self.lobby,host='127.0.0.1',port=0);server.start()
        base='http://127.0.0.1:'+str(server.server.server_port)
        def request(path,data,cookie=''):
            req=urllib.request.Request(base+path,data=json.dumps(data).encode(),headers={'Content-Type':'application/json','Cookie':cookie})
            return urllib.request.urlopen(req,timeout=3)
        try:
            cookies=[]
            for i in range(2):
                with request('/join',dict(token=self.lobby.token)) as r:
                    cookies.append(r.headers['Set-Cookie'].split(';')[0]);self.assertEqual(json.load(r)['player'],i+1)
            with request('/input',dict(seq=10,keys=['KeyW']),cookies[0]) as r:self.assertEqual(json.load(r)['player'],1)
            with request('/join',dict(token=self.lobby.token),cookies[0]) as r:self.assertEqual(json.load(r)['seq'],11)
            self.lobby.publish(0,b'fake-jpeg',dict(hz=50))
            req=urllib.request.Request(base+'/video?cache=1',headers={'Cookie':cookies[0]})
            with urllib.request.urlopen(req,timeout=3) as r:
                self.assertIn(b'fake-jpeg',r.readline()+r.readline()+r.readline()+r.readline()+r.read(9))
            req=urllib.request.Request(base+'/input',data=b'{}',headers={'Origin':'http://evil.example','Cookie':cookies[0]})
            with self.assertRaises(urllib.error.HTTPError):urllib.request.urlopen(req,timeout=3)
        finally:server.close()

class PhysicsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        from .sonic_tracker import SonicTracker
        from .desktop_players import Players
        cls.hero=SonicTracker(scene=Path('/home/al/.cache/g1-world/assets/scenes/procthor-10k-train/train_3_ceiling.xml'),desktop_players=2,physics_dt=.004)
        cls.lobby=Lobby(2);cls.hero.players=Players(cls.hero,cls.lobby,asynchronous=False)
    @classmethod
    def tearDownClass(cls):cls.hero.players.close()
    def test_explicit_reset_preserves_every_other_dof_and_time(self):
        import numpy as np
        h=self.hero;p=h.players;row=p.rows[0];c=row['controller']
        h.data.qpos[c.root_q]+=.4
        before=h.data.qpos.copy();vel=h.data.qvel.copy();t=h.data.time
        p.reset_one(row)
        owned=np.r_[np.arange(c.root_q,c.root_q+7),c.body_q]
        mask=np.ones(h.model.nq,bool);mask[owned]=False
        np.testing.assert_array_equal(before[mask],h.data.qpos[mask]);self.assertEqual(t,h.data.time)
        maskv=np.ones(h.model.nv,bool);maskv[c.root_v:c.root_v+6]=False;maskv[c.body_v]=False
        np.testing.assert_array_equal(vel[maskv],h.data.qvel[maskv])
    def test_single_world_step_and_shared_weights(self):
        import numpy as np
        from .sonic_navigation import Navigation
        h=self.hero;p=h.players
        h.reset(np.r_[0,0,.78,1,0,0,0,h.default])
        self.assertIs(p.rows[0]['controller'].encoder,p.rows[1]['controller'].encoder)
        self.assertIsNot(p.rows[0]['controller'].history,p.rows[1]['controller'].history)
        n=Navigation(p.planner,asynchronous=False);n.enter(np.r_[h.data.qpos[:7],h.data.qpos[h.body_q]],0);n.mode=1
        try:
            start=h.data.time
            for k in range(100):
                n.tick(np.r_[h.data.qpos[:7],h.data.qpos[h.body_q]],h.data.time,0,h.dt)
                h.step(n,h.data.time)
            self.assertAlmostEqual(h.data.time-start,2.,places=8)
            self.assertTrue(np.isfinite(h.data.qpos).all());self.assertEqual(int(h.data.warning.number.sum()),0)
            for row in p.rows:self.assertGreater(p.pose(row)[2],.5)
        finally:n.close()
    def test_reference_loss_advances_one_world_without_hero_inference(self):
        h=self.hero;before=h.data.time;frames=h.frames
        infer_count=len(h.timings)
        h.step_hold()
        self.assertAlmostEqual(h.data.time-before,.02,places=8)
        self.assertEqual(h.frames,frames+1)
        self.assertEqual(len(h.timings),infer_count)

    def test_idle_reference_skips_planner_and_join_does_not_move_robot(self):
        import numpy as np
        h=self.hero;p=h.players
        h.reset(np.r_[0,0,.78,1,0,0,0,h.default])
        p.prepare(h.data.time)
        assert all(not row['navigation_started'] for row in p.rows)
        assert all(row['nav'].active is None for row in p.rows)
        before=h.data.qpos.copy();vel=h.data.qvel.copy()
        self.lobby.join(self.lobby.token)
        p.prepare(h.data.time)
        assert p.rows[0]['navigation_started'] and not p.rows[1]['navigation_started']
        np.testing.assert_array_equal(h.data.qpos,before);np.testing.assert_array_equal(h.data.qvel,vel)

if __name__=='__main__':unittest.main()
