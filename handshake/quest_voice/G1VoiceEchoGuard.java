package com.oculus.xrsamples.xrbodyfaceeyesocial;

/** Extra echo rejection against the actual PCM output, alongside Android AEC. */
public final class G1VoiceEchoGuard {
    private final short[] reference;
    public G1VoiceEchoGuard(byte[] pcm,int offset,int count,int channels,int rate) {
        int frames=count/(2*channels);
        reference=new short[(int)((long)frames*16000/rate)];
        for(int i=0;i<reference.length;i++) {
            int frame=(int)((long)i*rate/16000), sum=0;
            for(int c=0;c<channels;c++) {
                int p=offset+2*(frame*channels+c);
                sum+=(short)((pcm[p]&255)|(pcm[p+1]<<8));
            }
            reference[i]=(short)(sum/channels);
        }
    }
    public boolean matches(byte[] mic,int count,long headSamples) {
        int n=count/2;
        if(n<80)return false;
        double energy=0;
        for(int j=0;j<n;j+=4) {
            int x=(short)((mic[2*j]&255)|(mic[2*j+1]<<8)); energy+=(double)x*x;
        }
        if(energy<1)return false;
        for(int delay=0;delay<=5120;delay+=32) {
            long start=headSamples-n-delay;
            if(start<0 || start+n>reference.length)continue;
            double dot=0,refEnergy=0;
            for(int j=0;j<n;j+=4) {
                int x=(short)((mic[2*j]&255)|(mic[2*j+1]<<8)), y=reference[(int)start+j];
                dot+=(double)x*y;refEnergy+=(double)y*y;
            }
            if(refEnergy>0 && dot*dot>.45*energy*refEnergy)return true;
        }
        return false;
    }
}
