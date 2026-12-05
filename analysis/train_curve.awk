# Averages the per-10-iteration log blocks into windows of N blocks. Prints JSON rows.
/Learning iteration/ { blk++ }
/Mean reward:/ { mr += $3; nmr++ }
/Mean episode length:/ { el += $4 }
/error_body_pos:/ { bp += $2 }
/error_anchor_pos:/ { ap2 += $2 }
/Termination\/anchor_pos:/ { fa += $2 }
/Termination\/anchor_ori:/ { fo += $2 }
/Termination\/motion_end:/ { me += $2 }
/Termination\/time_out:/ { to += $2 }
/Time elapsed:/ { split($3, t, ":"); h = t[1] + t[2]/60 + t[3]/3600;
  if (blk % N == 0 && nmr > 0) {
    printf "%s{\"it\":%d,\"h\":%.3f,\"rps\":%.4f,\"body\":%.4f,\"root\":%.4f,\"fall\":%.4f}", (c++ ? "," : "["), blk*10, h, mr/el, bp/nmr, ap2/nmr, (fa+fo)/(fa+fo+me+to);
    mr=el=bp=ap2=fa=fo=me=to=nmr=0 } }
END { print "]" }
