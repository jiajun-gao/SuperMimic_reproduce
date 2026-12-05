import csv
NUM={'dur_s','norm_return','body_pos_term','extent_x','extent_y','path_m','vmax','vzmax','wz_max','wxy_max','tilt_max_deg','zmin','zmax','z0'}
def load():
    rows=[]
    for r in csv.DictReader(open('/u/jgao15/smo_eval/deploy/select/features.csv')):
        for k in NUM: r[k]=float(r[k])
        r['failed']=r['failed']=='True'
        rows.append(r)
    return rows
