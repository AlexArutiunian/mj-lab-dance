#pragma once
#include <GLES3/gl3.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#include <atomic>
#include <thread>
#include <mutex>
#include <vector>
#include <cstring>
#include <cerrno>
#include <chrono>
#include <android/log.h>
#include <netinet/tcp.h>
#include "stb_image.h"
#include "GUI/VRMenuObject.h"

// Fixed 1280x720 RGB dashboard, latest complete frame only. This video channel
// does not modify or replace the existing G1BT body-tracking sender.
class G1VideoPanel {
    const size_t Width,Height,Bytes;
    const uint16_t port_;
    static constexpr size_t Chunk=1200;
    int socket_=-1;
    int controlSocket_=-1;
    int usbControl_=-1;
    std::atomic<uint32_t> host_{0};
    std::atomic<bool> running_{false};
    std::thread receiver_;
    std::mutex mutex_;
    std::vector<unsigned char> latest_;
    GLuint texture_=0;
    uint64_t uploaded_=0;
    uint32_t latestSequence_=0;
    std::atomic<uint32_t> uploadedSequence_{0},appFrames_{0};
    std::atomic<int64_t> lastUploadMs_{0};
    static int64_t NowMs(){return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();}
    OVRFW::VRMenuObject* panel_=nullptr;
    bool ReadAll(int client,unsigned char* data,size_t size) {
        size_t offset=0;
        auto progress=NowMs();
        while(running_ && offset<size) {
            auto n=recv(client,data+offset,size-offset,0);
            if(n>0){offset+=n;progress=NowMs();}
            else if(n<0 && errno==EINTR)continue;
            else if(n<0 && (errno==EAGAIN || errno==EWOULDBLOCK)){
                // Drop a blackholed peer so a new sender can be accepted.
                if(NowMs()-progress>2500)return false;
            }
            else return false;
        }
        return offset==size;
    }
    void ReceiveTcp() {
        while(running_) {
            int client=accept(socket_,nullptr,nullptr);
            if(client<0)continue;
            sockaddr_in peer{};socklen_t peerSize=sizeof(peer);
            if(getpeername(client,reinterpret_cast<sockaddr*>(&peer),&peerSize)==0)host_=peer.sin_addr.s_addr;
            int noDelay=1;setsockopt(client,IPPROTO_TCP,TCP_NODELAY,&noDelay,sizeof(noDelay));
            timeval timeout{0,100000};setsockopt(client,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));
            unsigned char header[16];std::vector<unsigned char> image(Bytes);
            while(running_ && ReadAll(client,header,16)) {
                uint32_t id,total,flags;std::memcpy(&id,header+4,4);std::memcpy(&flags,header+8,4);std::memcpy(&total,header+12,4);
                if(std::memcmp(header,"G1JP",4) || total<32 || total>2*1024*1024)break;
                std::vector<unsigned char> encoded(total);
                if(!ReadAll(client,encoded.data(),total))break;
                int width=0,height=0,channels=0;
                auto* decoded=stbi_load_from_memory(encoded.data(),total,&width,&height,&channels,3);
                if(!decoded || width!=int(Width) || height!=int(Height)){if(decoded)stbi_image_free(decoded);break;}
                {std::lock_guard<std::mutex> lock(mutex_);latest_.assign(decoded,decoded+Bytes);latestSequence_=id;}
                stbi_image_free(decoded);
                unsigned char ack[20]={'G','1','O','K',0,0,0,0};std::memcpy(ack+4,&id,4);
                size_t ackSize=8;
                if(flags&1) {
                    std::memcpy(ack,"G1ST",4);ackSize=20;
                    uint32_t displayed=uploadedSequence_.load(),ticks=appFrames_.load();
                    uint32_t age=lastUploadMs_?uint32_t(std::min<int64_t>(NowMs()-lastUploadMs_,0xfffffffe)):0xffffffff;
                    std::memcpy(ack+8,&displayed,4);std::memcpy(ack+12,&ticks,4);std::memcpy(ack+16,&age,4);
                }
                send(client,ack,ackSize,MSG_NOSIGNAL);
            }
            close(client);
        }
    }
    void Receive() {
        std::vector<unsigned char> image(Bytes), seen((Bytes+Chunk-1)/Chunk);
        uint32_t current=0;size_t received=0;unsigned char packet[1300];
        while(running_) {
            sockaddr_in peer{};socklen_t peerSize=sizeof(peer);
            const auto n=recvfrom(socket_,packet,sizeof(packet),0,reinterpret_cast<sockaddr*>(&peer),&peerSize);
            if(n<16 || std::memcmp(packet,"G1VI",4))continue;
            uint32_t id,offset,total;
            std::memcpy(&id,packet+4,4);std::memcpy(&offset,packet+8,4);std::memcpy(&total,packet+12,4);
            if(total!=Bytes || offset%Chunk || offset>=Bytes || size_t(n-16)!=std::min(Chunk,Bytes-offset))continue;
            if(id!=current) {
                if(id<current && current-id<10000)continue;
                current=id;received=0;std::fill(seen.begin(),seen.end(),0);
            }
            if(!seen[offset/Chunk]){seen[offset/Chunk]=1;received+=n-16;std::memcpy(image.data()+offset,packet+16,n-16);}
            if(received==Bytes){
                {std::lock_guard<std::mutex> lock(mutex_);latest_=image;}
                unsigned char ack[8]={'G','1','O','K',0,0,0,0};std::memcpy(ack+4,&id,4);
                sendto(socket_,ack,8,0,reinterpret_cast<sockaddr*>(&peer),peerSize);
                received=0;
            }
        }
    }
public:
    G1VideoPanel(size_t width=1280,size_t height=720,uint16_t port=10082)
        :Width(width),Height(height),Bytes(width*height*3),port_(port){}
    bool UsbSend(const void* data,size_t length) {
        if(ntohl(host_.load())!=INADDR_LOOPBACK)return false;
        if(usbControl_<0) {
            usbControl_=socket(AF_INET,SOCK_STREAM,0);
            sockaddr_in address{};address.sin_family=AF_INET;address.sin_port=htons(10085);
            address.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
            if(connect(usbControl_,reinterpret_cast<sockaddr*>(&address),sizeof(address))<0) {
                close(usbControl_);usbControl_=-1;return false;
            }
            int enabled=1;setsockopt(usbControl_,IPPROTO_TCP,TCP_NODELAY,&enabled,sizeof(enabled));
            timeval timeout{0,20000};setsockopt(usbControl_,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof(timeout));
        }
        size_t offset=0;
        while(offset<length) {
            const auto sent=send(usbControl_,static_cast<const unsigned char*>(data)+offset,length-offset,MSG_NOSIGNAL);
            if(sent<=0){close(usbControl_);usbControl_=-1;return false;}
            offset+=size_t(sent);
        }
        return true;
    }
    void Control(uint32_t view,float yaw,float pitch,float zoom) {
        if(controlSocket_<0 || !host_)return;
        unsigned char packet[20]={'G','1','V','C'};
        std::memcpy(packet+4,&view,4);std::memcpy(packet+8,&yaw,4);
        std::memcpy(packet+12,&pitch,4);std::memcpy(packet+16,&zoom,4);
        if(UsbSend(packet,sizeof(packet)))return;
        sockaddr_in address{};address.sin_family=AF_INET;address.sin_port=htons(view==2?10084:10083);address.sin_addr.s_addr=host_;
        for(int copy=0;copy<(view==2?3:1);++copy)
            sendto(controlSocket_,packet,sizeof(packet),MSG_DONTWAIT,reinterpret_cast<sockaddr*>(&address),sizeof(address));
    }
    void Start(OVRFW::VRMenuObject* panel,OVRFW::OvrGuiSys& gui,float panelWidth=1200,float panelHeight=675) {
        controlSocket_=socket(AF_INET,SOCK_DGRAM,0);
        panel_=panel;
        glGenTextures(1,&texture_);glBindTexture(GL_TEXTURE_2D,texture_);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
        std::vector<unsigned char> black(Bytes,30);
        glTexImage2D(GL_TEXTURE_2D,0,GL_RGB,Width,Height,0,GL_RGB,GL_UNSIGNED_BYTE,black.data());
        // RegenerateSurfaceGeometry(false) updates vertices only, leaving the
        // nine-slice index buffer intact. Free and rebuild the entire surface.
        panel_->GetSurface(0).Free();
        OVRFW::VRMenuSurfaceParms parameters("G1 live video");
        parameters.ImageTexId[0]=texture_;
        parameters.ImageWidth[0]=Width;parameters.ImageHeight[0]=Height;
        parameters.TextureTypes[0]=OVRFW::SURFACE_TEXTURE_DIFFUSE;
        parameters.Dims=OVR::Vector2f(panelWidth,panelHeight);
        panel_->CreateFromSurfaceParms(gui,0,parameters);
        panel_->SetSurfaceColor(0,OVR::Vector4f(1,1,1,1));
        panel_->SetColor(OVR::Vector4f(1,1,1,1));
        panel_->SetText("Waiting for live MuJoCo frames");
        socket_=socket(AF_INET,SOCK_STREAM,0);
        int reuse=1;setsockopt(socket_,SOL_SOCKET,SO_REUSEADDR,&reuse,sizeof(reuse));
        int size=4*1024*1024;setsockopt(socket_,SOL_SOCKET,SO_RCVBUF,&size,sizeof(size));
        timeval timeout{0,100000};setsockopt(socket_,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));
        sockaddr_in address{};address.sin_family=AF_INET;address.sin_port=htons(port_);address.sin_addr.s_addr=INADDR_ANY;
        if(bind(socket_,reinterpret_cast<sockaddr*>(&address),sizeof(address))!=0){close(socket_);socket_=-1;return;}
        listen(socket_,1);
        running_=true;receiver_=std::thread([this]{ReceiveTcp();});
    }
    void Update() {
        ++appFrames_;
        std::vector<unsigned char> frame;
        uint32_t sequence=0;
        {std::lock_guard<std::mutex> lock(mutex_);frame.swap(latest_);sequence=latestSequence_;}
        if(frame.empty() || !texture_)return;
        glBindTexture(GL_TEXTURE_2D,texture_);glPixelStorei(GL_UNPACK_ALIGNMENT,1);
        glPixelStorei(GL_UNPACK_ROW_LENGTH,0);
        glPixelStorei(GL_UNPACK_SKIP_ROWS,0);glPixelStorei(GL_UNPACK_SKIP_PIXELS,0);
        glTexSubImage2D(GL_TEXTURE_2D,0,0,0,Width,Height,GL_RGB,GL_UNSIGNED_BYTE,frame.data());
        const auto error=glGetError();
        if(!error){uploadedSequence_=sequence;lastUploadMs_=NowMs();}
        if(panel_->GetSurface(0).GetTexture(0).GetTexture().texture!=texture_)
            panel_->SetSurfaceTexture(0,0,OVRFW::SURFACE_TEXTURE_DIFFUSE,texture_,Width,Height);
        uploaded_++;
        if(uploaded_==1 || uploaded_%60==0) {
            __android_log_print(ANDROID_LOG_INFO,"G1Video","uploaded=%llu gl_error=%u texture=%u",
                (unsigned long long)uploaded_,(unsigned)error,(unsigned)texture_);
            panel_->SetText(error ? "MuJoCo texture upload error" : "");
        }
    }
    void Stop() {
        running_=false;if(receiver_.joinable())receiver_.join();
        if(socket_>=0){close(socket_);socket_=-1;}
        if(controlSocket_>=0){close(controlSocket_);controlSocket_=-1;}
        if(usbControl_>=0){close(usbControl_);usbControl_=-1;}
        host_=0;
        if(texture_){glDeleteTextures(1,&texture_);texture_=0;}
    }
    ~G1VideoPanel(){Stop();}
};
