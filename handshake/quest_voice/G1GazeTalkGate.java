package com.oculus.xrsamples.xrbodyfaceeyesocial;

/** The world already applies one second of dwell; open once per focus encounter. */
public final class G1GazeTalkGate {
    private String attempted="";
    private long absent=-1;
    public boolean update(String focus,long now,boolean available) {
        if(focus.isEmpty()) {
            if(absent<0)absent=now;
            if(now-absent>=1500)attempted="";
            return false;
        }
        absent=-1;
        if(!available || focus.equals(attempted))return false;
        attempted=focus;
        return true;
    }
    public void block(String focus) { attempted=focus; absent=-1; }
}
