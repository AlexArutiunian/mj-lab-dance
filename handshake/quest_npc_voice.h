#pragma once
#include <string>
#include <jni.h>

// Render-thread JNI only reads a cached status / enqueues an action. Java owns
// microphone, playback and HTTP workers; nothing blocks OpenXR on inference.
class G1NpcVoiceBridge {
    JNIEnv* env_=nullptr;
    jobject activity_=nullptr;
    jmethodID action_=nullptr, status_=nullptr;
public:
    void Start(const xrJava* context) {
        env_=context->Env;
        activity_=env_->NewGlobalRef(context->ActivityObject);
        auto clazz=env_->GetObjectClass(activity_);
        action_=env_->GetMethodID(clazz,"g1NpcAction","(Ljava/lang/String;)V");
        status_=env_->GetMethodID(clazz,"g1NpcStatus","()Ljava/lang/String;");
        env_->DeleteLocalRef(clazz);
        if(env_->ExceptionCheck()){env_->ExceptionClear();action_=status_=nullptr;}
    }
    void Action(const char* name) {
        if(!env_ || !action_)return;
        auto text=env_->NewStringUTF(name);
        env_->CallVoidMethod(activity_,action_,text);
        env_->DeleteLocalRef(text);
        if(env_->ExceptionCheck())env_->ExceptionClear();
    }
    std::string Status() {
        if(!env_ || !status_)return "NPC: native voice unavailable";
        auto text=static_cast<jstring>(env_->CallObjectMethod(activity_,status_));
        if(env_->ExceptionCheck()){env_->ExceptionClear();return "NPC: voice unavailable";}
        if(!text)return "NPC: starting";
        const char* raw=env_->GetStringUTFChars(text,nullptr);
        std::string value=raw?raw:"NPC: starting";
        if(raw)env_->ReleaseStringUTFChars(text,raw);
        env_->DeleteLocalRef(text);
        return value;
    }
    void Stop() {
        Action("end");
        if(env_ && activity_)env_->DeleteGlobalRef(activity_);
        activity_=nullptr;env_=nullptr;
    }
};
