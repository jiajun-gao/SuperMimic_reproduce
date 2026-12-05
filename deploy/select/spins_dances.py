"""Find big-amplitude candidates: fast spins (yaw) and long / energetic dances. Policy lr25gj5b it319k."""
import json, numpy as np, csv
from load import load
D='/work/hdd/bjdf/jgao15/supermimic_official/data/bones_seed_packed'
names=json.load(open(f'{D}/motion_names.json')); idx={n:i for i,n in enumerate(names)}
ends=np.load(f'{D}/motion_ends.npy'); starts=np.concatenate([[0],ends[:-1]])
q=np.load(f'{D}/root_quat_w.npy',mmap_mode='r'); jv=np.load(f'{D}/joint_vel.npy',mmap_mode='r')
d=load()
pool=[r for r in d if r['in_train']=='True' and r['group']=='keep' and not r['failed'] and r['style']=='neutral' and r['props']=='0'
      and r['z0']>=0.70 and r['zmin']>=0.45 and max(r['extent_x'],r['extent_y'])<=5]
out=[]
for r in pool:
    i=idx[r['name']]; s,e=starts[i],ends[i]
    qq=np.asarray(q[s:e],dtype=np.float64); w,x,y,z=qq.T
    yaw=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
    span=np.degrees(yaw.max()-yaw.min())
    def win(n):  # max |yaw change| within n frames
        if len(yaw)<=n: return np.degrees(abs(yaw[-1]-yaw[0]))
        return np.degrees(np.abs(yaw[n:]-yaw[:-n]).max())
    if span<300 and r['category']!='Dancing' and 'danc' not in r['base']: continue
    j=np.asarray(jv[s:e]); js=np.linalg.norm(j,axis=1)
    out.append(dict(r, yaw_span=round(span), yaw_1s=round(win(50)), yaw_2s=round(win(100)),
        jspeed_mean=round(float(js.mean()),2), qd_max=round(float(np.abs(j).max()),1)))
keys=list(out[0].keys())
with open('big_moves.csv','w',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=keys); wr.writeheader(); wr.writerows(out)
print(len(out))
