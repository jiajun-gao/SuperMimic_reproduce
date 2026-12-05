"""Per-clip features for deployment candidate selection (all 142,218 packed clips).
Root-only features from the packed arrays + eval result (lr25gj5b it319k) + metadata + unwanted group."""
import json, csv, re, numpy as np
D='/work/hdd/bjdf/jgao15/supermimic_official/data/bones_seed_packed'
H='/u/jgao15/smo_eval'
names=json.load(open(f'{D}/motion_names.json'))
ends=np.load(f'{D}/motion_ends.npy'); starts=np.concatenate([[0],ends[:-1]])
rp=np.load(f'{D}/root_pos_w.npy'); lv=np.load(f'{D}/root_lin_vel_w.npy'); av=np.load(f'{D}/root_ang_vel_w.npy')
q=np.load(f'{D}/root_quat_w.npy')
# projected gravity tilt: angle between body z and world z = acos(1-2(x^2+y^2)) for wxyz
tilt=np.arccos(np.clip(1-2*(q[:,1]**2+q[:,2]**2),-1,1)).astype(np.float32); del q
hs=np.linalg.norm(lv[:,:2],axis=1)
def seg_reduce(a,f): return f.reduceat(a,starts)
xmin=seg_reduce(rp[:,0],np.minimum); xmax=seg_reduce(rp[:,0],np.maximum)
ymin=seg_reduce(rp[:,1],np.minimum); ymax=seg_reduce(rp[:,1],np.maximum)
zmin=seg_reduce(rp[:,2],np.minimum); zmax=seg_reduce(rp[:,2],np.maximum)
step=np.linalg.norm(np.diff(rp[:,:2],axis=0,prepend=rp[:1,:2]),axis=1); step[starts]=0
path=np.add.reduceat(step,starts)
vmax=seg_reduce(hs,np.maximum); vzmax=seg_reduce(np.abs(lv[:,2]),np.maximum)
wz=seg_reduce(np.abs(av[:,2]),np.maximum); wxy=seg_reduce(np.linalg.norm(av[:,:2],axis=1),np.maximum)
tiltmax=seg_reduce(tilt,np.maximum)
z0=rp[starts,2]
res={c['name']:c for c in json.load(open(f'{H}/boneseed_lr25gj5b_it319k/results.json'))['clips']}
meta={r['filename']:r for r in csv.DictReader(open(f'{H}/bones_meta/seed_metadata_v004.csv'))}
grp={r['filename']:(r['group'],r['in_train']) for r in csv.DictReader(open(f'{H}/bones_meta/unwanted_clips.csv'))}
cols=['name','base','dur_s','norm_return','failed','body_pos_term','in_train','group','package','category','movement','body_position',
      'style','props','hmove','vmove','extent_x','extent_y','path_m','vmax','vzmax','wz_max','wxy_max','tilt_max_deg','zmin','zmax','z0','desc']
with open(f'{H}/deploy/select/features.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(cols)
    for i,n in enumerate(names):
        r=res[n]; m=meta.get(n.removesuffix('_M')) or meta.get(n) or {}
        g,it=grp.get(n,('?','?'))
        w.writerow([n,re.sub(r'__A\d+(_M)?$','',n),round((ends[i]-starts[i])/50,2),round(r['norm_return'],4),r['failed'],round(r['terms']['motion_body_pos'],4),it,g,
            m.get('package'),m.get('category'),m.get('content_type_of_movement','').strip(),m.get('content_body_position','').strip(),m.get('content_uniform_style'),m.get('content_props'),
            m.get('content_horizontal_move'),m.get('content_vertical_move'),
            round(xmax[i]-xmin[i],2),round(ymax[i]-ymin[i],2),round(path[i],2),round(vmax[i],2),round(vzmax[i],2),round(wz[i],2),round(wxy[i],2),
            round(np.degrees(tiltmax[i]),1),round(zmin[i],3),round(zmax[i],3),round(z0[i],3),m.get('content_natural_desc_1','')])
print('done',len(names))
