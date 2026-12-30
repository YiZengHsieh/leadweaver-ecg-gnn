import sys; sys.path.insert(0,'/home/user/work/code')
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
plt.rcParams.update({'pdf.fonttype': 42, 'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','font.size':9})
z=np.load('/home/user/work/out/xhat/sr_Set12_05.npz'); x=z['x'].astype(float)
from witness import audit,ops,data
xh=z['Real-ESRGAN'].astype(float); pr=data.fit_prior(); op,s=data.task('sr',x.shape); S=data.prior_spectrum(x.shape,*pr); A=audit.Auditor(op,S,s*5**.5); C=A.claims(xh)
r=A.W(z['y2'].astype(float))
fig=plt.figure(figsize=(7.16,2.75)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,100); ax.set_ylim(0,38.4); ax.axis('off')
B='#1f4e79'; O='#b85c00'; G='#2e7d4f'
def box(X,Y,w,h,t,c,fs=8.2,fc='white'):
    ax.add_patch(FancyBboxPatch((X,Y),w,h,boxstyle='round,pad=0.15,rounding_size=0.8',ec=c,fc=fc,lw=1.1)); ax.text(X+w/2,Y+h/2,t,ha='center',va='center',fontsize=fs)
def arr(a,b,c='k'): ax.annotate('',b,a,arrowprops=dict(arrowstyle='-|>',lw=1.1,color=c,shrinkA=0,shrinkB=0))
def im(X,Y,w,a,t,v=None):
    q=fig.add_axes([X/100,Y/38.4,w/100,w/38.4]); vv=dict(vmin=0,vmax=1) if v is None else dict(vmin=-v,vmax=v); q.imshow(a,cmap='gray',**vv); q.set_xticks([]); q.set_yticks([])
    ax.text(X+w/2,Y-1.3,t,ha='center',va='center',fontsize=7.6)
im(.8,15.5,9,z['y'],'measurement $y$'); arr((10,20),(12.6,20)); box(12.7,16.2,8.6,7.6,'thinning\n(5)',B)
arr((17,24),(17,29.5),B); arr((17,29.5),(22.8,29.5),B); arr((17,16),(17,8.5),O); arr((17,8.5),(22.8,8.5),O)
im(23,25.5,8.6,z['y1'],'$y_1$'); im(23,4.4,8.6,z['y2'],'$y_2$ (withheld)')
arr((31.8,29.5),(34.3,29.5),B); box(34.5,25.6,11.5,7.8,'black-box\nrestorer $\\mathcal{R}$',B,fc='#eef3f8'); arr((46.2,29.5),(48.4,29.5),B)
im(48.6,25.2,9,xh,'$\\hat{x}$'); arr((57.8,29.5),(60.2,29.5),B); d=ops.apply_spec(xh,A.D[1]); im(60.4,25.2,9,d,'claims $v_b=w_i\\odot D_j\\hat{x}$',.12)
arr((69.6,29.5),(72,29.5),B); box(72.2,24.6,16.3,9.8,'fixed before $y_2$ is used:\n$n_b,\\ s_b,\\ \\ell_b,\\ m_b$\n(7), (8), (11), (13)',B,7.8,'#eef3f8')
arr((31.8,8.5),(34.3,8.5),O); box(34.5,4.6,11.5,7.8,'linear filter\n$W$',O,fc='#fbf1e6'); arr((46.2,8.5),(48.4,8.5),O); im(48.6,4.2,9,r,'$Wy_2$')
arr((57.8,8.5),(60.2,8.5),O); im(60.4,4.2,9,ops.apply_spec(r,A.D[1]),'$D_jWy_2$',.12); arr((69.6,8.5),(72,8.5),O)
box(72.2,4.6,12.2,7.8,'$T_b=\\langle v_b,D_jWy_2\\rangle$',O,7.8,'#fbf1e6'); arr((64.9,22.4),(64.9,18.4),B); ax.plot([64.9,78.3],[18.4,18.4],color=B,lw=1.1); arr((78.3,18.4),(78.3,12.7),B); ax.text(71.5,19.4,'claimed detail',fontsize=7,ha='center',color=B)
arr((84.6,8.5),(87.3,8.5)); arr((93,24.4),(93,19.2)); ax.plot([88.7,93],[29.5,29.5],color='k',lw=1.1); ax.plot([93,93],[29.5,24],color='k',lw=1.1)
box(87.5,4.6,11.6,14.4,'tests (12),\nFDR rule\n\ncertified\nrefuted\nundecided',G,8,'#eaf4ee')
fig.savefig('/home/user/work/paper/figures/architecture.pdf',dpi=200); plt.close()
fig=plt.figure(figsize=(3.5,3.3)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,70); ax.set_ylim(0,66); ax.axis('off')
def dia(X,Y,w,h,t,c): ax.add_patch(Polygon([(X-w/2,Y),(X,Y+h/2),(X+w/2,Y),(X,Y-h/2)],ec=c,fc='white',lw=1.1)); ax.text(X,Y,t,ha='center',va='center',fontsize=7.8)
box(12,60,26,5,'claim $v_b$ from $\\hat{x}=\\mathcal{R}(y_1)$',B,7.8); arr((25,59.8),(25,55.6)); dia(25,50.5,38,10,'detail RMS $\\geq r_{\\min}$ ?',B); arr((44,50.5),(52,50.5)); box(52.2,48,15.5,5,'no claim','gray',7.8); ax.text(48,51.3,'no',fontsize=7)
arr((25,45.4),(25,41.6)); ax.text(26,43,'yes',fontsize=7); dia(25,36,40,11,'planned margin\n$n_b>0$ and $m_b\\geq m_0$ ?',B); arr((45,36),(52,36)); ax.text(47.5,36.8,'no',fontsize=7); box(52.2,33,15.5,6,'undecided\n(blind)','gray',7.8)
arr((25,30.4),(25,26.6)); ax.text(26,28,'yes',fontsize=7); box(6,20.4,38,6,'open $y_2$: $T_b$, $p_b^+$, $p_b^-$, FDR rule',O,7.8,'#fbf1e6')
for X,t,c in ((11,'certified\n$p^+$ rejected',G),(33,'refuted\n$p^-$ rejected','#a02020'),(58,'undecided\n(neither)','gray')):
    ax.plot([25,X],[16,16],color='k',lw=1.1); arr((X,16),(X,11.2)); box(X-9.5,4,19,7,t,c,7.8)
ax.plot([25,25],[20.2,16],color='k',lw=1.1); fig.savefig('/home/user/work/paper/figures/flowchart.pdf')
