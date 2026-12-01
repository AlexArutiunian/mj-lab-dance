import json,time,numpy as np
from unittest.mock import MagicMock
from handshake.sonic_navigation import Navigation,Plan
from handshake.npc_gestures import LocalGestureReference
b=Navigation(MagicMock(),asynchronous=False);q=np.r_[0,0,.78,1,0,0,0,np.zeros(29)];b.hold=q;b.active=Plan(0,np.repeat(q[None],44,axis=0));names=[f'j{i}' for i in range(29)];names[:4]=['left_shoulder_pitch_joint','right_shoulder_pitch_joint','left_elbow_joint','right_elbow_joint'];r=LocalGestureReference(b,names,[(-2,2)]*29);times=np.arange(10)*.02+.1
results={}
for name,fn in [('scalar_10',lambda:[r.at(float(t)) for t in times]),('vector_10',lambda:r.at_many(times))]:
 durations=[]
 for i in range(600):
  start=time.perf_counter();fn();durations.append((time.perf_counter()-start)*1000)
 results[name]={'median_ms':float(np.median(durations[50:])),'p95_ms':float(np.percentile(durations[50:],95))}
print(json.dumps(results));b.close()
