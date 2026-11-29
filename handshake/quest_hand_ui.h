#pragma once
// OpenXR's tracked aim pose and index pinch drive the existing TinyUI buttons.
class G1HandUi {
    PFN_xrCreateHandTrackerEXT create_=nullptr;
    PFN_xrDestroyHandTrackerEXT destroy_=nullptr;
    PFN_xrLocateHandJointsEXT locate_=nullptr;
    XrHandTrackerEXT hands_[2]={XR_NULL_HANDLE,XR_NULL_HANDLE};
    bool pressed_[2]={false,false};
public:
    int activeCount=0,aimCount=0,pinchCount=0;
    void Start(XrInstance instance,XrSession session) {
        xrGetInstanceProcAddr(instance,"xrCreateHandTrackerEXT",(PFN_xrVoidFunction*)&create_);
        xrGetInstanceProcAddr(instance,"xrDestroyHandTrackerEXT",(PFN_xrVoidFunction*)&destroy_);
        xrGetInstanceProcAddr(instance,"xrLocateHandJointsEXT",(PFN_xrVoidFunction*)&locate_);
        if(!create_ || !destroy_ || !locate_)return;
        for(int i=0;i<2;i++) {
            XrHandTrackerCreateInfoEXT info{XR_TYPE_HAND_TRACKER_CREATE_INFO_EXT};
            info.hand=i==0?XR_HAND_LEFT_EXT:XR_HAND_RIGHT_EXT;
            info.handJointSet=XR_HAND_JOINT_SET_DEFAULT_EXT;
            create_(session,&info,&hands_[i]);
        }
    }
    void Update(XrSpace space,XrTime time,OVRFW::TinyUI& ui) {
        activeCount=aimCount=pinchCount=0;
        if(!locate_)return;
        for(int index=0;index<2;++index) {
            auto hand=hands_[index];
            if(hand==XR_NULL_HANDLE)continue;
            XrHandJointLocationEXT joints[XR_HAND_JOINT_COUNT_EXT]{};
            XrHandTrackingAimStateFB aim{XR_TYPE_HAND_TRACKING_AIM_STATE_FB};
            XrHandJointLocationsEXT locations{XR_TYPE_HAND_JOINT_LOCATIONS_EXT};
            locations.next=&aim;locations.jointCount=XR_HAND_JOINT_COUNT_EXT;locations.jointLocations=joints;
            XrHandJointsLocateInfoEXT info{XR_TYPE_HAND_JOINTS_LOCATE_INFO_EXT};info.baseSpace=space;info.time=time;
            if(XR_SUCCEEDED(locate_(hand,&info,&locations)) && locations.isActive) {
                activeCount++;
                if(aim.status&XR_HAND_TRACKING_AIM_VALID_BIT_FB) {
                    aimCount++;
                    const auto& thumb=joints[XR_HAND_JOINT_THUMB_TIP_EXT];
                    const auto& finger=joints[XR_HAND_JOINT_INDEX_TIP_EXT];
                    const bool tipsValid=(thumb.locationFlags&XR_SPACE_LOCATION_POSITION_VALID_BIT) &&
                                         (finger.locationFlags&XR_SPACE_LOCATION_POSITION_VALID_BIT);
                    const float distance=tipsValid?(FromXrVector3f(thumb.pose.position)-FromXrVector3f(finger.pose.position)).Length():1.f;
                    const bool systemGesture=aim.status&XR_HAND_TRACKING_AIM_SYSTEM_GESTURE_BIT_FB;
                    const bool metaPinch=aim.status&XR_HAND_TRACKING_AIM_INDEX_PINCHING_BIT_FB;
                    const bool wasPressed=pressed_[index];
                    pressed_[index]=!systemGesture && (metaPinch ||
                        aim.pinchStrengthIndex>(pressed_[index]?.55f:.8f) ||
                        distance<(pressed_[index]?.028f:.018f));
                    if(wasPressed!=pressed_[index])
                        __android_log_print(ANDROID_LOG_INFO,"G1Pinch","hand=%d pressed=%d flags=%llu strength=%.2f tips_mm=%.1f",
                            index,int(pressed_[index]),(unsigned long long)aim.status,aim.pinchStrengthIndex,distance*1000.f);
                    pinchCount+=pressed_[index]?1:0;
                    ui.AddHitTestRay(FromXrPosef(aim.aimPose),pressed_[index],100+index);
                } else pressed_[index]=false;
            } else pressed_[index]=false;
        }
    }
    void Stop() {
        for(auto& hand:hands_){if(hand!=XR_NULL_HANDLE && destroy_)destroy_(hand);hand=XR_NULL_HANDLE;}
    }
};
