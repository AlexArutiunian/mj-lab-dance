#include "../quest_map_gaze.h"
#include <cassert>
#include <limits>
#include <vector>

std::vector<unsigned char> packet(G1MapTarget target){
    std::vector<unsigned char> out(8+sizeof(target));std::memcpy(out.data(),"G1MA",4);
    uint32_t count=1;std::memcpy(out.data()+4,&count,4);std::memcpy(out.data()+8,&target,sizeof(target));return out;
}
int main(){
    G1MapTarget target{1,.4f,.4f,.6f,.6f,-6.5f,4.f,"CAFE ENTRY"};
    auto data=packet(target);G1MapGaze gaze;assert(gaze.Receive(data.data(),data.size(),10));
    int fired=0;
    for(int i=0;i<32;++i)fired+=gaze.Step({0,0,2},{0,0,-1},10+i*.05,.05,true);
    assert(fired==1);assert(gaze.Selected()->goalX==-6.5f);assert(gaze.Chosen());
    assert(!gaze.Step({0,0,2},{0,0,-1},11.7,.05,false));assert(!gaze.Hovered());
    assert(!gaze.Step({0,0,2},{0,0,-1},12.1,.05,true));assert(!gaze.Hovered());
    assert(gaze.Chosen() && gaze.Selected()->goalX==-6.5f);
    auto second=target;second.id=2;second.goalX=-10;std::strcpy(second.caption,"GYM ENTRY");
    auto secondData=packet(second);assert(gaze.Receive(secondData.data(),secondData.size(),13));
    for(int i=0;i<30;++i)assert(!gaze.Step({0,0,2},{0,0,-1},13+i*.05,.05,true));
    assert(gaze.Selected()->id==1); // Looking away, pausing and metadata refresh cannot replace it.
    gaze.ClearSelection();assert(!gaze.Chosen() && !gaze.Selected());
    assert(gaze.Receive(secondData.data(),secondData.size(),15));
    fired=0;for(int i=0;i<30;++i)fired+=gaze.Step({0,0,2},{0,0,-1},15+i*.05,.05,true);
    assert(fired==1 && gaze.Selected()->id==2);
    target.goalX=std::numeric_limits<float>::quiet_NaN();data=packet(target);assert(!gaze.Receive(data.data(),data.size(),13));
    data[0]='X';assert(!gaze.Receive(data.data(),data.size(),13));
    assert(G1MapDistrictIndex(1)==-1 && G1MapDistrictIndex(15)==-1);
    assert(G1MapDistrictIndex(999)==-1 && G1MapDistrictIndex(1004)==-1);
    for(uint32_t id=1000;id<=1003;++id){
        gaze.ClearSelection();
        G1MapTarget region{id,.4f,.4f,.6f,.6f,0,0,"MAP REGION"};
        auto bytes=packet(region);assert(gaze.Receive(bytes.data(),bytes.size(),20));
        int hits=0;for(int i=0;i<30;++i)hits+=gaze.Step({0,0,2},{0,0,-1},20+i*.05,.05,true);
        assert(hits==1 && G1MapDistrictIndex(gaze.Selected()->id)==int(id-1000));
        gaze.ClearSelection();assert(!gaze.Chosen());
    }
}
