import test from 'node:test';
import assert from 'node:assert/strict';
import {relative6,observation,actor,validate} from '../src/boxing-core.js';
test('identity orientation, row-major first two columns',()=>assert.deepEqual(relative6([1,0,0,0],[1,0,0,0]),[1,0,0,1,0,0]));
test('90 deg yaw maps into correct first two columns',()=>{const r=relative6([1,0,0,0],[Math.SQRT1_2,0,0,Math.SQRT1_2]);for(const [i,x] of [0,-1,1,0,0,0].entries())assert.ok(Math.abs(r[i]-x)<1e-12);});
test('actor and observation contract',()=>{const zero=Array(29).fill(0),frame={q:zero,dq:zero},o=observation(frame,[1,0,0,0],[1,0,0,0],[0,0,0],zero,zero,zero,zero);assert.equal(o.length,154);const b={mean:Array(154).fill(0),std:Array(154).fill(1),layers:[{out:29,w:Array(29*154).fill(0),b:Array(29).fill(1)}]};assert.equal(actor(b,o)[28],1);assert.throws(()=>validate({}));});
