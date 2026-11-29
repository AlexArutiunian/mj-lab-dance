#pragma once
#include <algorithm>
// One activation after a stable gaze; looking away rearms the selection.
class G1GazeDwell {
    const void* target_=nullptr;
    float held_=0;
    bool fired_=false;
public:
    void Reset(){target_=nullptr;held_=0;fired_=false;}
    bool Step(const void* target,float dt,float threshold){
        if(!target){Reset();return false;}
        if(target!=target_){target_=target;held_=0;fired_=false;}
        held_+=std::max(0.f,std::min(dt,.05f));
        if(!fired_ && held_>=threshold){fired_=true;return true;}
        return false;
    }
    float Progress(float threshold)const{return std::min(1.f,held_/threshold);}
};
