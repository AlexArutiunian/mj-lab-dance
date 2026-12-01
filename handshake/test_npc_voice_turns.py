"""Exercise the Java code shipped in the APK with a deterministic PCM/sample clock."""
from pathlib import Path
import shutil
import subprocess
import pytest


def test_java_turn_endpoint_barge_in_and_output_echo(tmp_path):
    if not shutil.which('javac'):
        pytest.skip('javac unavailable')
    root=Path(__file__).with_name('quest_voice')
    harness=tmp_path/'VoiceTest.java'
    harness.write_text('''
import com.oculus.xrsamples.xrbodyfaceeyesocial.G1VoiceTurnDetector;
import com.oculus.xrsamples.xrbodyfaceeyesocial.G1VoiceEchoGuard;
import com.oculus.xrsamples.xrbodyfaceeyesocial.G1GazeTalkGate;
public class VoiceTest {
 static void check(boolean b,String label) { if(!b)throw new AssertionError(label); }
 public static void main(String[] args) {
  G1GazeTalkGate g=new G1GazeTalkGate();
  check(g.update("npc",0,true),"gaze starts once");
  check(!g.update("npc",500,true),"held gaze must not repeat");
  g.block("npc");check(!g.update("npc",1000,true),"END must not instantly reopen");
  g.update("",1100,true);g.update("",2600,true);
  check(g.update("npc",2700,true),"new gaze encounter can reopen");
  check(!g.update("other",2800,false),"do not open while another conversation active");
  check(g.update("other",2900,true),"new NPC after session ends");
  G1VoiceTurnDetector d=new G1VoiceTurnDetector();
  for(int i=0;i<1000;i++)check(d.accept(.001,20,false,false)==0,"silence must never submit");
  check(d.accept(.1,20,false,false)==0,"spike");
  check(d.accept(0,20,false,false)==0,"spike stops");
  for(int i=0;i<5;i++)check(d.accept(.05,20,false,false)==0,"onset hysteresis");
  check(d.accept(.05,20,false,false)==1,"speech starts");
  for(int i=0;i<149;i++)check(d.accept(0,20,false,false)==0,"wait full 3 seconds");
  check(d.accept(0,20,false,false)==2,"3 seconds sends once");
  for(int i=0;i<200;i++)check(d.accept(0,20,false,false)==0,"no duplicate send");
  for(int i=0;i<200;i++)check(d.accept(.2,20,true,true)==0,"NPC output echo must not trigger");
  for(int i=0;i<9;i++)check(d.accept(.06,20,true,false)==0,"barge onset guard");
  check(d.accept(.06,20,true,false)==1,"real voice barges during playback");
  for(int i=0;i<100;i++)d.accept(0,20,false,false);
  check(d.accept(.05,20,false,false)==0 && d.active(),"short pause continues same turn");
  for(int i=0;i<149;i++)check(d.accept(0,20,false,false)==0,"pause resets after speech");
  check(d.accept(0,20,false,false)==2,"end after renewed pause");
  d.reset(); int starts=0,ends=0;
  for(int i=0;i<1500;i++){int e=d.accept(.05,20,false,false);if(e==1)starts++;if(e==2)ends++;}
  check(starts==1&&ends==1,"bounded 30 second utterance");
  java.util.Random random=new java.util.Random(1);
  byte[] reference=new byte[32000];
  for(int i=0;i<16000;i++){short v=(short)(random.nextInt(24000)-12000);reference[i*2]=(byte)v;reference[i*2+1]=(byte)(v>>8);}
  G1VoiceEchoGuard echo=new G1VoiceEchoGuard(reference,0,reference.length,1,16000);
  byte[] mic=new byte[640];int head=10000,delay=1600;
  for(int i=0;i<320;i++){int p=2*(head-320-delay+i);short v=(short)((reference[p]&255)|(reference[p+1]<<8));v/=3;mic[2*i]=(byte)v;mic[2*i+1]=(byte)(v>>8);}
  check(echo.matches(mic,mic.length,head),"scaled delayed output rejected");
  random.nextBytes(mic);
  check(!echo.matches(mic,mic.length,head),"independent voice not mistaken for echo");
  check(G1VoiceTurnDetector.rms(new byte[640],640)==0,"PCM silence");
  System.out.println("Voice endpoint / barge / echo tests passed");
 }
}
''')
    subprocess.run(['javac','-d',str(tmp_path),str(root/'G1VoiceTurnDetector.java'),str(root/'G1VoiceEchoGuard.java'),str(root/'G1GazeTalkGate.java'),str(harness)],check=True,capture_output=True,text=True)
    result=subprocess.run(['java','-cp',str(tmp_path),'VoiceTest'],capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
