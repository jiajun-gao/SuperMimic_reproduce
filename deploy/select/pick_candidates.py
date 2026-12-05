"""Pick one best clip per motion family for real-G1 deployment (policy lr25gj5b it319k)."""
import re, json, csv, numpy as np
from load import load
D='/work/hdd/bjdf/jgao15/supermimic_official/data/bones_seed_packed'
FAM=[  # (group, family, regex on base, min duration s)
 ('Upper body','Wave hello',r'^wave(_\d+)?$|^casual_greeting',4),
 ('Upper body','Salute',r'^salute',4),
 ('Upper body','Clap (enthusiastic)',r'^clap_enthusiastic',4),
 ('Upper body','Shrug "don\'t know"',r'^don_t_know',4),
 ('Upper body','Thinking / chin stroke',r'^thinking|^nod_in_thought',5),
 ('Upper body','Point forward / up',r'^point_(forwards|upwards)',4),
 ('Upper body','Flex biceps',r'^show_bicep_\d|^flex_on_em',4),
 ('Upper body','Hands up (surrender)',r'^surrender_loop',4),
 ('Upper body','"Calm down" / stop gesture',r'^calm_down|^dont_come_any_closer',4),
 ('Upper body','Cheering / triumph',r'^crowd_cheer|^m_cheering_stadium|^triumph_two',4),
 ('Upper body','Check wristwatch',r'^checking_time',4),
 ('Upper body','Look through binoculars',r'^looking_by_binoculars',5),
 ('Upper body','Catch a mosquito',r'^mosquito_catch_both',4),
 ('Upper body','Drink from a mug (mimed)',r'^drinking_standing_mug',6),
 ('Upper body','See/hear/speak no evil',r'^no_(see|hear|speak)',4),
 ('Idle / balance','Idle, hands behind back',r'^idle_hands_on_back_loop',8),
 ('Idle / balance','Idle, arms crossed',r'^crossed_arms_idle_R?_?\d|^crossed_arms_idle$',8),
 ('Idle / balance','Stand on one leg',r'^idle_one_foot_(left|right)|^one_leg_idle',4),
 ('Idle / balance','Look around',r'^looking_around(_horizontally)?_\d|^neutral_looking_around',6),
 ('Whole body','Forward-bend stretch',r'^body_stretch_[1-4]_\d',5),
 ('Whole body','Warm-up (hips / chest)',r'^warm_up_(hips|chest|core)',8),
 ('Whole body','Bow',r'^(polite|courtly|knightly)_bow',4),
 ('Whole body','Touch toes (body check)',r'^body_check',8),
 ('Whole body','Reach down to floor',r'^(neutral|Neutral|Trusting)_stoop_down|^reaching_down',4),
 ('Whole body','Reach up high',r'^reaching_up',4),
 ('Whole body','Squat',r'^squat_\d',6),
 ('Whole body','Forward lunge',r'^forward_lunge',6),
 ('Whole body','Kick trash can (mimed)',r'^(neutral|Neutral|Relaxed)_kick_trash',4),
 ('Dance','Hip-hop bounce',r'^dance_hiphop_bounce(_R_\d|_\d|$)',6),
 ('Dance','Hip-hop 2-step',r'^dance_hiphop_2_step(_R_\d|_\d|$)',6),
 ('Dance','Floss',r'^dance_hiphop_floss',5),
 ('Dance','Salsa step',r'^dance_latino_salsa_step',6),
 ('Dance','Retro disco finger',r'^dance_retro_disco_finger',6),
 ('Dance','Vogue poses',r'^dance_vouge_vouge_pose',6),
 ('Dance','Country / cowboy sequence',r'^dance_western_cowboy_sequence',6),
 ('Dance','YMCA',r'^victory_dance_ymca',6),
 ('Dance','Robot dance',r'^victory_dance_robot_dance',6),
 ('Dance','Chicken dance',r'^victory_dance_chicken_dance',6),
 ('Dance','Moonwalk',r'^moonwalk',4,0.8),
 ('Dance','Choreographed routine (long)',r'^dancing_routine_[12]',20),
 ('Locomotion','Walk forward (start → stop)',r'^walk_ff_(start|stop)_\d{3}$|^walk_forward_(start|stop)',5,2),
 ('Locomotion','Walk backward',r'^walk_backward_(loop|stop)',5,2),
 ('Locomotion','Side-step walk',r'^walk_sideway_090|^Sideway_Walk',4,1.5),
 ('Locomotion','Walk on an arc',r'^walk_arc_cw_(loop|stop)_\d',5,2),
 ('Locomotion','Turn in place',r'^idle_turn_\d{3}_R_long|^step_rotate_idle|^Step_Rotate_Reaction',4),
 ('Locomotion','Walk, hands behind back',r'^walk_hands_on_back_(loop|stop)',6,2),
 ('Locomotion','Walk while talking',r'^walking_talking',8,2),
 ('Locomotion','Random-direction walk (long)',r'^walking_random_direction',20,5),
 ('Locomotion','Jog start / stop',r'^jog_ff_(start|stop)_\d{3}$|^jog_forward_(start|loop|stop)',4,2),
 ('Locomotion','Jog backward',r'^jog_backward_(loop|stop)',4,2),
 ('Dynamic','Small jump in place',r'^jump_and_land_light|^neutral_jump_ff|^jump_\d',3),
 ('Dynamic','Jump for joy',r'^jump_for_joy',3),
 ('Dynamic','Quarter-turn jump',r'^turn_jump_0090',3),
 ('Dynamic','Jumping jacks / exercise',r'^exercise_[12]_\d',4),
]
d=load()
names=json.load(open(f'{D}/motion_names.json')); idx={n:i for i,n in enumerate(names)}
ends=np.load(f'{D}/motion_ends.npy'); starts=np.concatenate([[0],ends[:-1]])
rp=np.load(f'{D}/root_pos_w.npy',mmap_mode='r'); lv=np.load(f'{D}/root_lin_vel_w.npy',mmap_mode='r'); jv=np.load(f'{D}/joint_vel.npy',mmap_mode='r')
jn=json.load(open(f'{D}/joint_names.json'))
deployed=set(open('/u/jgao15/smo_eval/deploy/names.txt').read().split()+open('/u/jgao15/smo_eval/deploy/names2.txt').read().split())
pool=[r for r in d if r['in_train']=='True' and r['group']=='keep' and not r['failed'] and r['style']=='neutral' and r['props']=='0'
      and r['z0']>=0.70 and max(r['extent_x'],r['extent_y'])<=5 and r['vmax']<=2.5 and r['vzmax']<=1.6 and r['zmin']>=0.38]
def tier(r):
    ext=max(r['extent_x'],r['extent_y'])
    q=r.get('_jm'); q=0 if q is None else q.max()
    if q>30: return 3
    if ext<=1.0 and q<=20 and r['vmax']<=0.8 and r['vzmax']<=0.5 and r['zmin']>=0.65 and r['tilt_max_deg']<=30: return 1
    if ext<=4.0 and r['vmax']<=1.6 and r['vzmax']<=1.0 and r['zmin']>=0.55 and r['tilt_max_deg']<=45: return 2
    return 3
out=[]
for g,fam,rx,mind,*mp in FAM:
    c=[r for r in pool if re.search(rx,r['base']) and r['path_m']>=(mp[0] if mp else 0)]
    if not c: print('NO MATCH',fam); continue
    cc=[r for r in c if r['dur_s']>=mind] or c
    # best tracking; among near-ties (within 0.005) prefer lower tier, then longer (cap 60 s)
    top=max(r['norm_return'] for r in cc)
    near=[r for r in cc if r['norm_return']>=top-0.005]
    def qd(r):
        i=idx[r['name']]; return np.abs(np.asarray(jv[starts[i]:ends[i]])).max(0)
    near=sorted(near,key=lambda r:-r['norm_return'])[:40]
    for r in near: r['_jm']=qd(r)
    b=min(near,key=lambda r:(tier(r),r['_jm'].max()>20,-min(r['dur_s'],60)))
    i=idx[b['name']]; s,e=starts[i],ends[i]
    jm=b['_jm']; k=int(jm.argmax())
    v_end=float(np.linalg.norm(lv[e-1,:2]))
    out.append(dict(group=g,family=fam,clip=b['name'],tier=tier(b),dur_s=b['dur_s'],norm_return=b['norm_return'],
        n_variants=len(c),footprint_m=f"{b['extent_x']:.1f}x{b['extent_y']:.1f}",path_m=b['path_m'],root_vmax=b['vmax'],root_vzmax=b['vzmax'],
        pelvis_zmin=b['zmin'],tilt_max_deg=b['tilt_max_deg'],end_speed=round(v_end,2),
        qd_max=round(float(jm[k]),1),qd_max_joint=jn[k].replace('_joint',''),category=b['category'],already_deployed=b['name'] in deployed,desc=b['desc']))
with open('candidates.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
json.dump(out,open('candidates.json','w'),indent=1)
for o in out: print(f"T{o['tier']} {o['group'][:10]:10s} {o['family'][:28]:28s} {o['clip'][:48]:48s} {o['dur_s']:5.1f}s ret={o['norm_return']:.3f} fp={o['footprint_m']:7s} v={o['root_vmax']:.1f} vz={o['root_vzmax']:.1f} z={o['pelvis_zmin']:.2f} tilt={o['tilt_max_deg']:.0f} vend={o['end_speed']} qd={o['qd_max']}({o['qd_max_joint']}) n={o['n_variants']}")
