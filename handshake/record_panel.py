"""Lightweight recording panel with antialiased text even on bitmap-only Tk."""
import time
import tkinter as tk
from PIL import Image, ImageDraw, ImageFont, ImageTk


class RecordPanel:
    def __init__(self):
        self.root=tk.Tk();self.root.title('Захват движения · D415 + Quest')
        self.root.geometry('660x370');self.root.minsize(580,340)
        self.action=None;self.saved=tk.StringVar(value='После остановки здесь появится путь к записи')
        self.canvas=tk.Canvas(self.root,bg='#101820',highlightthickness=0)
        self.canvas.pack(fill='both',expand=True);self.canvas.bind('<Button-1>',self.click)
        self.root.protocol('WM_DELETE_WINDOW',lambda:self.request('quit'))
        self.fonts={};self.buttons=[];self.last_draw=0;self.last_key=None
        self.message_cache=None;self.lines_cache=[]

    def font(self,size,bold=False):
        key=(size,bold)
        if key not in self.fonts:
            name='DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
            self.fonts[key]=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/'+name,size)
        return self.fonts[key]

    def request(self,action):self.action=action

    def click(self,event):
        for rect,action,enabled in self.buttons:
            x,y,x2,y2=rect
            if enabled and x<=event.x<=x2 and y<=event.y<=y2:self.request(action)

    def update(self,recording,count,seconds,quest_ok,saving=False):
        self.root.update_idletasks()
        width=self.canvas.winfo_width();height=self.canvas.winfo_height()
        key=(recording,count,round(seconds,1),quest_ok,saving,self.saved.get(),width,height)
        if key!=self.last_key and time.monotonic()-self.last_draw>=.1:
            self.last_key=key
            self.last_draw=time.monotonic()
            w=max(580,self.canvas.winfo_width());h=max(340,self.canvas.winfo_height())
            image=Image.new('RGB',(w,h),'#101820');d=ImageDraw.Draw(image)
            def text(x,y,value,size=14,color='#f1f5f9',bold=False):
                d.text((x,y),value,font=self.font(size,bold),fill=color)
            text(26,18,'MOTION CAPTURE',12,'#8fa6ba',True)
            text(26,42,'D415 + Quest',25,bold=True)
            accent='#ff6570' if recording else ('#f2c66d' if saving else '#66d4b2')
            d.ellipse((28,96,38,106),fill=accent)
            text(48,87,'Идёт запись' if recording else ('Сохранение…' if saving else 'Готов к записи'),17,accent,True)
            text(26,124,f'{seconds:06.1f} сек',30,bold=True)
            text(230,139,f'{count} кадров',15,'#9cb0c2')
            text(26,174,'Quest подключён' if quest_ok else 'Quest: ожидание tracking',13,
                 '#66d4b2' if quest_ok else '#f2c66d')
            mid=w//2;self.buttons=[]
            for rect,label,action,enabled in [
                ((26,207,mid-7,260),'Начать запись','start',not recording and not saving),
                ((mid+7,207,w-26,260),'Стоп и сохранить','stop',recording)]:
                fill=('#267b67' if action=='start' else '#a33f4c') if enabled else '#1c2935'
                d.rounded_rectangle(rect,radius=9,fill=fill)
                tw=d.textlength(label,font=self.font(15,True))
                text((rect[0]+rect[2]-tw)/2,223,label,15,'#ffffff' if enabled else '#667b8c',True)
                self.buttons.append((rect,action,enabled))
            cache_key=(self.saved.get(),w)
            if cache_key!=self.message_cache:
                self.message_cache=cache_key;lines=[];line=''
                for char in self.saved.get():
                    if d.textlength(line+char,font=self.font(11))>w-52:
                        lines.append(line);line=''
                    line+=char
                lines.append(line);self.lines_cache=lines
            lines=self.lines_cache
            for i,line in enumerate(lines[:4]):text(26,279+i*17,line,11,'#91a8bb')
            self.photo=ImageTk.PhotoImage(image)
            self.canvas.delete('all');self.canvas.create_image(0,0,anchor='nw',image=self.photo)
        self.root.update();action=self.action;self.action=None
        return action

    def close(self):self.root.destroy()
