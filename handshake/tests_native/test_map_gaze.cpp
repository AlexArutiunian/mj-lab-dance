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
    assert(fired==1);assert(gaze.Hovered()->goalX==-6.5f);assert(gaze.Chosen());
    assert(!gaze.Step({0,0,2},{0,0,-1},11.7,.05,false));assert(!gaze.Hovered());
    assert(!gaze.Step({0,0,2},{0,0,-1},12.1,.05,true));assert(!gaze.Hovered());
    target.goalX=std::numeric_limits<float>::quiet_NaN();data=packet(target);assert(!gaze.Receive(data.data(),data.size(),13));
    data[0]='X';assert(!gaze.Receive(data.data(),data.size(),13));
}
