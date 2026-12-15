"""Draw figures from the derived Val indices, using ReportLab's standard PDF fonts."""
from pathlib import Path
import math
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.lib.colors import HexColor

d = Path(__file__).resolve().parents[1]
ink='#172F42';teal='#006966';amber='#AF4A1A';grey='#485F6F';white='#FFFFFF';line='#CEDBE0';mint='#E7F4F1';sand='#FAEFE6';cold='#EDF3F6'
def start(filename,h):
    global c,H
    H=h
    c=Canvas(str(d/'figures'/filename),pagesize=(510,h),invariant=1)
    c.setTitle(filename.removesuffix('.pdf'));c.setAuthor('Zeyu Gu')
def txt(x,y,s,size=9,f='a',cl=ink,anchor=0,mw=0):
    f={"a":"Helvetica","b":"Helvetica-Bold"}[f]
    width=pdfmetrics.stringWidth(s,f,size)
    if mw and width>mw:print('width',s,width,mw)
    start=x-width*anchor
    assert start>=-0.1 and start+width<=510.1
    c.setFillColor(HexColor(cl));c.setFont(f,size);c.drawString(start,H-y,s)
def ln(x,y,x1,y1,cl=line,lw=.75):
    c.setStrokeColor(HexColor(cl));c.setLineWidth(lw);c.line(x,H-y,x1,H-y1)
def arrow(x,y,x1,y1,cl=grey):
    ln(x,y,x1,y1,cl,1)
    a=math.atan2(y1-y,x1-x)
    for sign in (-1,1):ln(x1,y1,x1-4*math.cos(a+sign*.55),y1-4*math.sin(a+sign*.55),cl,1)
def box(x,y,b,tt,desc,cl=cold,ft=ink):
    c.setFillColor(HexColor(cl));c.roundRect(x,H-y-35,b,35,3,stroke=0,fill=1)
    txt(x+b/2,y+14,tt,9.4,'b',ft,.5,b-4);txt(x+b/2,y+26,desc,8.4,'a',ft,.5,b-5)

def render(indices, results, summarize, dates):
    start('pipeline.pdf',164)
    for x,t in [(2,'01    AVAILABLE INPUTS'),(152,'02    MODULES'),(338,'03    PORTFOLIO')]:
        txt(x,10,t,8.4,'b',grey)
    for j,(a,b,e,f,col,ft) in enumerate([
        ('Ranked candidates','Prices and filings','V    FinRobot valuation','Screen and refill the top ten',mint,teal),
        ('Market state','SPY history and prior action','R    FinRL allocation','PPO or A2C, five seeds',cold,ink),
        ('Federal Reserve headlines','Seven calendar days','G    Sentiment adjustment','FinGPT-inspired GPT-2 scores',sand,amber)]):
        y=20+49*j
        box(2,y,133,a,b);box(152,y,145,e,f,col,ft)
        arrow(135,y+17.5,151,y+17.5)
    ln(313,86.5,313,135.5,grey,1);ln(297,135.5,313,135.5,grey,1);ln(297,86.5,313,86.5,grey,1)
    ln(313,86.5,322,86.5,grey,1);ln(322,86.5,322,46,grey,1);arrow(322,46,337,46)
    arrow(297,37.5,337,37.5)
    box(338,20,170,'Target weights','Stock mix and exposure budget',ink,white)
    arrow(423,55,423,68)
    box(338,69,170,'Weekly opening trades','Whole shares and execution rules')
    arrow(423,104,423,117)
    box(338,118,170,'Daily closing NAV','Transaction costs included')
    c.showPage();c.save()
    start('drawdowns.pdf',185)
    for j,(title,color,offset) in enumerate([('Filter off',amber,315),('Filter on',teal,413)]):
        if j==0:c.setDash(4,1.6)
        ln(offset,9,offset+17,9,color,1.5);c.setDash()
        txt(offset+22,12,title,9,'b',color)
    txt(1,12,'Drawdown from running peak (%)',9,'b',ink)
    for j,a in enumerate(['PPO','A2C']):
        left=24+256*j;wd=225;topY=38;bottom=159
        txt(left,29,a,10,'b',ink)
        for depth in range(0,41,10):
            yy=topY+depth*(bottom-topY)/40
            ln(left,yy,left+wd,yy,grey if depth==0 else line,.6)
            txt(left-5,yy+3,str(depth),8.2,'a',grey,1)
        off = summarize(indices[f'original_{a}_010'])
        xt = left + wd * dates.index(off['trough']) / 500
        xr = left + wd * dates.index(off['recovery']) / 500
        c.setDash(1.6,1.6);ln(xt,topY,xt,bottom,'#94A9B4',.7);c.setDash()
        txt(xt,29,'12 Oct 2022',8.1,'a',grey,.5)
        txt(xr,29,'26 Dec 2023',8.1,'a',amber,1)
        ln(xr,31,xr,topY-2,amber,.75)
        for flag,color in [(0,amber),(1,teal)]:
            v=indices[f'original_{a}_{flag}10']
            depths=summarize(v)['daily']
            path=c.beginPath()
            for i,dd in enumerate(depths):
                x=left+i*wd/(len(v)-1);y=topY+dd*(bottom-topY)/40
                (path.moveTo if i==0 else path.lineTo)(x,H-y)
            c.setLineWidth(1.1 if flag==0 else 1.0);c.setStrokeColor(HexColor(color))
            if flag==0:c.setDash(3.3,1.4)
            c.drawPath(path);c.setDash()
            c.setFillColor(HexColor(color))
            low=topY+max(depths)*(bottom-topY)/40
            c.circle(xt,H-low,1.7,stroke=0,fill=1)
            if flag==0:
                c.circle(xr,H-topY,1.7,stroke=0,fill=1)
            else:
                c.rect(x-1.5,H-y-1.5,3.0,3.0,stroke=0,fill=1)
        for label,i,anchor in [('Jan 2022',0,0),('Jul',124,.5),('Jan 2023',251,.5),('Jul',375,.5),('Dec 2023',500,1)]:
            txt(left+wd*i/500,173,label,8.0,'a',grey,anchor)
    c.showPage();c.save()

    # The preference plots use equal units and identical vertical scales.
    start('preference.pdf',310)
    txt(4,19,'Score change from screening',17,'b')
    for j,(label,left) in enumerate([('Original',293),('Conversion',397)]):
        if j:c.setDash(6,4)
        ln(left,14,left+21,14,grey,2.2);c.setDash()
        txt(left+26,19,label,15,'a',grey)
    for j,(algo,col) in enumerate([('PPO',teal),('A2C',amber)]):
        left=35+j*253; wd=207
        xx=lambda x:left+wd*x/3
        yy=lambda y:57+(5-y)*23
        txt(left,47,algo,17,'b',col)
        for y in [-3,-2,-1,0,1,2,3,4,5]:
            ln(left,yy(y),left+wd,yy(y),ink if y==0 else line,1.5 if y==0 else 1)
            txt(left-7,yy(y)+5,str(y),15,'a',grey,1)
        for x in range(4):
            ln(xx(x),yy(-3),xx(x),yy(-3)+4,grey,1)
            txt(xx(x),yy(-3)+21,str(x),15,'a',grey,.5)
        for s,scenario in enumerate(('original','conversion')):
            delta,saved,price=results[scenario,algo]
            if s:c.setDash(7,4)
            ln(xx(0),yy(delta),xx(3),yy(delta+3*saved),grey if s else col,2.4 if s else 3.5)
            c.setDash()
            c.setLineWidth(1.6);c.setStrokeColor(HexColor(grey if s else col))
            c.setFillColor(HexColor(white if s else col))
            c.circle(xx(price),H-yy(0),4.0,stroke=1,fill=1)
    txt(255,307,'Return points per point of drawdown avoided',16,'a',ink,.5)
    c.showPage();c.save()
