"""Apply native NPC voice to an existing dashboard SDK copy, idempotently.

This changes only the supplied SDK, never installs/launches an APK.
"""
import argparse
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def prepare(sdk):
    sample = sdk/'Samples/XrSamples/XrBodyFaceEyeSocial'
    main = sample/'Src/main.cpp'
    text = main.read_text()
    if 'G1MapDistrictIndex' not in text:
        raise ValueError('Apply native_quest_dashboard.patch before the voice overlay')
    # Keep every existing dashboard control; point generated includes at this checkout.
    import re
    text = re.sub(r'#include "[^"\n]+/handshake/([^"\n]+)"', lambda m: '#include "'+str(ROOT/'handshake'/m[1])+'"', text)
    if 'G1NpcVoiceBridge g1NpcVoice_' not in text:
        text = text.replace('#include "XrApp.h"', '#include "XrApp.h"\n#include "'+str(ROOT/'handshake/quest_npc_voice.h')+'"')
        text = text.replace('    G1HandUi g1HandUi_;', '''    G1HandUi g1HandUi_;
    G1NpcVoiceBridge g1NpcVoice_;
    std::array<OVRFW::VRMenuObject*,4> g1NpcButtons_{};
    OVRFW::VRMenuObject* g1NpcStatus_=nullptr;
    double g1NpcNextStatus_=0;
''')
        text = text.replace('        InitG1BodyUdp();', '        InitG1BodyUdp();\n        g1NpcVoice_.Start(context);', 1)
        text = text.replace('        ShutdownG1BodyUdp();', '        g1NpcVoice_.Stop();\n        ShutdownG1BodyUdp();', 1)
        text = text.replace('        g1MapPanel_.Update();', '''        g1MapPanel_.Update();
        if(g1NpcStatus_ && in.PredictedDisplayTime>=g1NpcNextStatus_){
            g1NpcNextStatus_=in.PredictedDisplayTime+.25;
            g1NpcStatus_->SetText(g1NpcVoice_.Status().c_str());
        }''', 1)
        text = text.replace('        // Movement arrows remain available separately;', '''        const char* voiceCaptions[]={"NPC TALK","RECORD / SEND","END TALK","BRAIN LOCAL/API"};
        const char* voiceActions[]={"talk","record","end","mode"};
        for(size_t i=0;i<g1NpcButtons_.size();++i){
            std::string action=voiceActions[i];
            auto* button=ui_.AddButton(voiceCaptions[i],{-.99f+float(i)*.66f,-.21f,-2.1f},{310,70},[this,action](){g1NpcVoice_.Action(action.c_str());});
            button->AddFlags(OVRFW::VRMENUOBJECT_HIT_ONLY_BOUNDS);
            button->SetVisible(false);g1NpcButtons_[i]=button;
        }
        g1NpcStatus_=ui_.AddLabel("NPC: local brain by default; API mode is paid",{0,-.43f,-2.1f},{1400,130});
        g1NpcStatus_->AddFlags(OVRFW::VRMENUOBJECT_DONT_HIT_ALL);
        // Movement arrows remain available separately;''', 1)
        text = text.replace('        g1Paused_=paused;g1ResumeCountdown_', '''        if(paused)g1NpcVoice_.Action("end");
        for(auto* button:g1NpcButtons_)if(button)button->SetVisible(!paused);
        g1Paused_=paused;g1ResumeCountdown_''', 1)
        text = text.replace(':target==g1PauseChip_;', ':target==g1PauseChip_ || std::find(g1NpcButtons_.begin(),g1NpcButtons_.end(),target)!=g1NpcButtons_.end();', 1)
    if 'g1NpcAim' not in text:
        text = text.replace('        g1FpvPanel_.Start(fpv,ui_.GetGuiSys(),1600,900);', '''        g1FpvPanel_.Start(fpv,ui_.GetGuiSys(),1600,900);
        auto* g1NpcAim=ui_.AddLabel("+",{0.f,1.15f,-2.08f},{35,35});
        g1NpcAim->AddFlags(OVRFW::VRMENUOBJECT_DONT_HIT_ALL);
''', 1)
    text = text.replace('"RECORD / SEND"', '"SEND NOW"')
    main.write_text(text)
    java = sample/'java'
    java.mkdir(exist_ok=True)
    for name in ('G1NpcVoice.java','G1VoiceTurnDetector.java','G1VoiceEchoGuard.java','G1GazeTalkGate.java'):
        shutil.copyfile(ROOT/'handshake/quest_voice'/name, java/name)
    activity = java/'MainActivity.java'
    source = activity.read_text()
    if 'g1NpcAction(String action)' not in source:
        source = source.replace('public class MainActivity extends android.app.NativeActivity {', '''public class MainActivity extends android.app.NativeActivity {
  private volatile G1NpcVoice g1Voice;
  public void g1NpcAction(String action) { if (g1Voice != null) g1Voice.action(action); }
  public String g1NpcStatus() { return g1Voice == null ? "NPC: initializing" : g1Voice.status(); }
  @Override protected void onPause() { if (g1Voice != null) g1Voice.end(); super.onPause(); }
  @Override protected void onDestroy() { if (g1Voice != null) g1Voice.close(); super.onDestroy(); }
''')
        source = source.replace('    super.onCreate(savedInstanceState);', '    super.onCreate(savedInstanceState);\n    g1Voice = new G1NpcVoice(this);', 1)
        source = source.replace('''    if (checkSelfPermission(PERMISSION_RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
      permissionsToRequest.add(PERMISSION_RECORD_AUDIO);
    }
''', '')
    source = source.replace('private G1NpcVoice g1Voice;', 'private volatile G1NpcVoice g1Voice;')
    activity.write_text(source)
    res = sample/'res/xml'
    res.mkdir(exist_ok=True)
    (res/'g1_npc_network.xml').write_text('''<?xml version="1.0" encoding="utf-8"?>
<network-security-config>
  <!-- The Java client admits only its paired private IPv4 endpoint. -->
  <base-config cleartextTrafficPermitted="true" />
</network-security-config>
''')
    manifest = sample/'Projects/Android/AndroidManifest.xml'
    content = manifest.read_text()
    if 'android:networkSecurityConfig=' not in content:
        content = content.replace('<application', '<application\n      android:networkSecurityConfig="@xml/g1_npc_network"', 1)
    manifest.write_text(content)
    if 'G1NpcVoiceBridge g1NpcVoice_' not in main.read_text() or 'g1NpcButtons_.end(),target)' not in main.read_text():
        raise ValueError('Dashboard layout changed; voice hook not applied completely')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdk', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.sdk)
    print('NPC voice overlay ready; no APK installed and no microphone opened')


if __name__ == '__main__':
    main()
