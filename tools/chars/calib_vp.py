import cv2, numpy as np, sys
W='/home/user/chapitas/tools/chars/work'
for vid in ['2753','2754','2755','2756']:
    im=cv2.imread(f'{W}/frames/{vid}/f_0000.jpg'); im=cv2.resize(im,(1080,1920),interpolation=cv2.INTER_AREA)
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); g=cv2.GaussianBlur(g,(5,5),0)
    e=cv2.Canny(g,40,120)
    lines=cv2.HoughLinesP(e,1,np.pi/720,threshold=120,minLineLength=500,maxLineGap=25)
    L=[]
    if lines is not None:
        for x1,y1,x2,y2 in np.array(lines).reshape(-1,4):
            dx,dy=x2-x1,y2-y1
            if abs(dy)>0 and abs(dx/dy)<0.12:
                if y1>y2: x1,y1,x2,y2=x2,y2,x1,y1
                L.append((x1,y1,x2,y2))
    L=np.array(L,float)
    # merge near-duplicate lines by x at y=960
    xs=L[:,0]+(960-L[:,1])*(L[:,2]-L[:,0])/(L[:,3]-L[:,1])
    order=np.argsort(xs); groups=[]
    for i in order:
        if groups and abs(xs[i]-groups[-1][-1][0])<12: groups[-1].append((xs[i],i))
        else: groups.append([(xs[i],i)])
    sel=[]
    for gr in groups:
        idx=max(gr,key=lambda t: L[t[1],3]-L[t[1],1])[1]; sel.append(idx)
    L=L[sel]
    # vanishing point: each line gives a*x+b*y=c ; least squares intersection
    A=[];B=[]
    for x1,y1,x2,y2 in L:
        n=np.array([y2-y1,-(x2-x1)]); n/=np.linalg.norm(n); A.append(n); B.append(n@np.array([x1,y1]))
        slope=(x2-x1)/(y2-y1)
        print(vid,'line x@960=%.1f slope dx/dy=%.5f len=%.0f'%(x1+(960-y1)*slope, slope, y2-y1))
    A=np.array(A);B=np.array(B)
    vp=np.linalg.lstsq(A,B,rcond=None)[0]
    print(vid,'VP',vp,'n lines',len(L))
    # slope model: dx/dy = (x - vx)/(y-vy) ~ at y=960: slope = (x-vx)/(960-vy) -> linear fit slope vs x
    xs=L[:,0]+(960-L[:,1])*(L[:,2]-L[:,0])/(L[:,3]-L[:,1]); sl=(L[:,2]-L[:,0])/(L[:,3]-L[:,1])
    p=np.polyfit(xs,sl,1); print(vid,'slope fit: slope = %.6f*x + %.5f  -> vx=%.1f vy=%.1f'%(p[0],p[1],-p[1]/p[0],960-1/p[0]))
    out=im.copy()
    for x1,y1,x2,y2 in L.astype(int): cv2.line(out,(x1,y1),(x2,y2),(0,0,255),2)
    cv2.imwrite(f'{W}/test/vp_{vid}.jpg',cv2.resize(out,(540,960)))
