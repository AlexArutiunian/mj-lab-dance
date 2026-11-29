#include "../gaze_dwell.h"
#include <cassert>
int main(){
 G1GazeDwell dwell;int a=0,b=0;int activations=0;
 for(int i=0;i<100;++i)activations+=dwell.Step(&a,.01f,.75f);
 assert(activations==1);
 for(int i=0;i<100;++i)assert(!dwell.Step(&a,.01f,.75f));
 dwell.Step(nullptr,.01f,.75f);
 for(int i=0;i<50;++i)assert(!dwell.Step((i%2)?&a:&b,.02f,.75f));
 activations=0;
 for(int i=0;i<100;++i)activations+=dwell.Step(&b,.01f,.75f);
 assert(activations==1);
 dwell.Reset();assert(!dwell.Step(&a,-5,.75f));assert(!dwell.Step(&a,5,.75f));
}
