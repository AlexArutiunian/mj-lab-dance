package com.oculus.xrsamples.xrbodyfaceeyesocial;

/** Sample-clock endpointing. No network, Android objects or retained microphone audio. */
public final class G1VoiceTurnDetector {
    public static final int NONE=0, START=1, FINISH=2;
    private double noise=.0015;
    private int onset, silence, duration, voiced;
    private boolean active;
    public boolean active() { return active; }
    public int accept(double rms, int millis, boolean playback, boolean echo) {
        double threshold=Math.max(playback ? .015 : .006, noise*(playback ? 4.5 : 3.));
        boolean voice=!echo && rms>=threshold;
        if (!active) {
            if (!playback && !voice) noise=.98*noise+.02*Math.min(rms,.02);
            onset=voice ? onset+millis : 0;
            if (onset < (playback ? 200 : 120)) return NONE;
            active=true; duration=onset; voiced=onset; silence=0; onset=0;
            return START;
        }
        duration+=millis;
        if (voice) { silence=0; voiced+=millis; } else silence+=millis;
        if (silence>=3000 || duration>=30000) {
            reset();
            return FINISH;
        }
        return NONE;
    }
    public void reset() { active=false; onset=silence=duration=voiced=0; }
    public static double rms(byte[] pcm,int count) {
        double sum=0,squares=0;
        int n=count/2;
        for(int i=0;i+1<count;i+=2) {
            int value=(short)((pcm[i]&255)|(pcm[i+1]<<8));
            sum+=value; squares+=(double)value*value;
        }
        return n==0 ? 0 : Math.sqrt(Math.max(0,squares/n-(sum/n)*(sum/n)))/32768.;
    }
}
