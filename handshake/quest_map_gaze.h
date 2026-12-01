#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "gaze_dwell.h"

// Exact district-tab and destination rectangles from the Leaflet viewport.
inline int G1MapDistrictIndex(uint32_t id){return id>=1000 && id<=1003 ? int(id-1000) : -1;}
struct G1MapTarget {
    uint32_t id;
    float left,top,right,bottom,goalX,goalY;
    char caption[24];
};
static_assert(sizeof(G1MapTarget)==52,"Map metadata wire layout");

class G1MapGaze {
    std::array<G1MapTarget,16> targets_{};
    uint32_t count_=0;
    double received_=-1e9;
    int hovered_=-1;
    uint32_t previousId_=0;
    bool chosen_=false;
    G1MapTarget selected_{};
    G1GazeDwell dwell_;
public:
    bool Receive(const void* data,size_t length,double now) {
        if(length<8 || std::memcmp(data,"G1MA",4))return false;
        uint32_t count;std::memcpy(&count,static_cast<const char*>(data)+4,4);
        if(count>targets_.size() || length!=8+count*sizeof(G1MapTarget))return false;
        std::array<G1MapTarget,16> next{};
        if(count)std::memcpy(next.data(),static_cast<const char*>(data)+8,count*sizeof(G1MapTarget));
        for(uint32_t i=0;i<count;++i){
            auto& t=next[i];
            if(!t.id || !std::isfinite(t.left)||!std::isfinite(t.top)||!std::isfinite(t.right)||!std::isfinite(t.bottom)||!std::isfinite(t.goalX)||!std::isfinite(t.goalY))return false;
            if(t.left<0||t.top<0||t.right>1||t.bottom>1||t.right<=t.left||t.bottom<=t.top)return false;
            t.caption[23]=0;
        }
        targets_=next;count_=count;received_=now;return true;
    }
    bool Step(std::array<float,3> origin,std::array<float,3> direction,double now,float dt,bool paused) {
        hovered_=-1;
        if(chosen_)return false; // A confirmed goal requires explicit cancellation.
        int hit=-1;
        if(paused && now-received_<2 && now>=received_ && std::abs(direction[2])>1e-6f){
            float distance=-origin[2]/direction[2];
            if(distance>0 && distance<10){
                float u=.5f+(origin[0]+distance*direction[0])/1.8f;
                float v=.5f-(origin[1]+distance*direction[1])/2.2f;
                for(uint32_t i=0;i<count_;++i){
                    const auto& t=targets_[i];
                    if(u>=t.left&&u<=t.right&&v>=t.top&&v<=t.bottom){hit=int(i);break;}
                }
            }
        }
        hovered_=hit;
        uint32_t id=hit<0?0:targets_[hit].id;
        if(id!=previousId_){dwell_.Reset();previousId_=id;}
        if(hit<0){dwell_.Reset();return false;}
        bool fired=dwell_.Step(&targets_[hit],dt,1.2f);
        if(fired){chosen_=true;selected_=targets_[hit];}
        return fired;
    }
    const G1MapTarget* Hovered()const{return hovered_<0?nullptr:&targets_[hovered_];}
    const G1MapTarget* Selected()const{return chosen_?&selected_:nullptr;}
    void ClearSelection(){chosen_=false;selected_={};hovered_=-1;previousId_=0;dwell_.Reset();}
    bool Chosen()const{return chosen_;}
    float Progress()const{return dwell_.Progress(1.2f);}
};
