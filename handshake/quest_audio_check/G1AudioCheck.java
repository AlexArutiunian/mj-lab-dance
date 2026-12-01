import android.media.AudioTrack;
import android.media.AudioAttributes;
import android.media.AudioFormat;
public class G1AudioCheck {
 public static void main(String[] args) throws Exception {
  int rate=48000;byte[] pcm=new byte[rate*2];
  for(int i=0;i<rate;i++){short value=(short)(5000*Math.sin(2*Math.PI*880*i/rate));pcm[i*2]=(byte)value;pcm[i*2+1]=(byte)(value>>8);}
  AudioTrack track=new AudioTrack.Builder().setAudioAttributes(new AudioAttributes.Builder()
    .setUsage(AudioAttributes.USAGE_GAME).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
    .setAllowedCapturePolicy(AudioAttributes.ALLOW_CAPTURE_BY_ALL).build())
    .setAudioFormat(new AudioFormat.Builder().setSampleRate(rate).setEncoding(AudioFormat.ENCODING_PCM_16BIT)
      .setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build())
    .setBufferSizeInBytes(pcm.length).setTransferMode(AudioTrack.MODE_STATIC).build();
  track.write(pcm,0,pcm.length);track.play();Thread.sleep(1500);track.stop();track.release();System.exit(0);
 }
}
