"""Group BONES-SEED clips into 'unwanted for a humanoid' categories using the official
metadata (seed_metadata_v004.csv) and report counts in our training set + eval difficulty.

usage: python3 classify_unwanted.py [--dump]   (writes unwanted_groups.json, unwanted_clips.csv)
"""
import csv, json, re, sys, collections as C

META = '/u/jgao15/smo_eval/bones_meta/seed_metadata_v004.csv'
TRAIN = '/work/hdd/bjdf/jgao15/supermimic_official/data/bones_seed_filtered/motion_names.json'
EVAL = '/u/jgao15/smo_eval/boneseed_lr25gj5b_it319k/results.json'
FPS = 120  # metadata frame rate

# (key, tier, label, name regex on content_name, optional metadata test). First match wins.
G = [
  ('death', 'remove', 'Dying, convulsing, burning, fainting, falling down',
   r'postmortem|convuls|toxic_gas|^burning_|faint|fall_down|run_fall|fall_spin|fall_from|extreme_repentance', None),
  ('bodily', 'remove', 'Bodily functions and illness (puke, sneeze, itch, yawn, ...)',
   r'puke|vomit|sneez|cough|step_in_shit|itching|scratch|yawn|pick_nose|clearing_ear|wip_swet|burp(?!ee)', None),
  ('smoke', 'remove', 'Smoking and drinking from a bottle',
   r'smoking|cigarette|lighter_light|drinking_bottle|drunk', None),
  ('emotion', 'remove', 'Distress acting (screaming, praying, panic, rage, crying, freezing)',
   r'scream|freezing_cold|pray|panic|(^|_)rage|cry_|_cry|heartening_cry|fear|shudder|desperate|tantrum', None),
  ('violence', 'remove', 'Fighting, threatening, rude or sexualised moves',
   r'punch|ib_dodge|ib_combat|threaten|hit_shoulder_180_aggres|slap|strangl|middle_finger|swear|kiss_my_ass|strip_shake|twerk', None),
  ('fantasy', 'remove', 'Fantasy and animal mimicry (spells, wings, flying, zombie)',
   r'spell|flap_wings|flying_|superman|zombie|reanimated|three_wise_monkeys|swimming', None),
  ('instrument', 'remove', 'Playing a musical instrument (no instrument in sim)',
   r'playing_(recorder|transverse_flute|guitar|violin|piano|drum)',
   lambda r: 'playing instrument' in r['content_type_of_movement']),
  ('crutch', 'remove', 'Crutches, dog leash, petting animals (prop or animal missing)',
   r'crutch|walk_the_dog|walk_big_dog|big_dog|clean_up_after_dog|petting_', None),
  ('injured', 'review', 'Injured or elderly style (limping, guarding torso)',
   r'injured|(^|_)old_',
   lambda r: r['content_uniform_style'].startswith(('injured', 'old'))),
  ('lying', 'review', 'Lying, planking, push-ups, sitting on the floor',
   r'push_up|plank|burpee|dozing|lying|sit_up',
   lambda r: re.search(r'lying|planking|sitting on floor', r['content_body_position'])),
  ('crawl', 'review', 'Crawling and on all fours',
   r'crawl|all_fours|hands_and_knees',
   lambda r: re.search(r'crawling|all fours', r['content_body_position'])),
  ('kneel', 'review', 'Kneeling',
   r'kneel', lambda r: r['content_body_position'].strip() == 'kneeling'),
  ('acro', 'review', 'Acrobatics (handstands, flips, rolls, cartwheels, dives)',
   r'handstand|flip_|backflip|cartwheel|somersault|shoulder_roll|safety_roll|side_roll|monkey_jump|hero_landing|kip_up|aerial',
   lambda r: re.search(r'handstand|flipping', r['content_body_position'])),
]
RX = [(k, t, l, re.compile(p), f) for k, t, l, p, f in G]


def classify(r):
  n = r['content_name'].lower()
  for k, t, l, rx, f in RX:
    if rx.search(n) or (f is not None and f(r)):
      return k
  return 'keep'


def main():
  rows = list(csv.DictReader(open(META, newline='')))
  train = set(json.load(open(TRAIN)))
  ev = {c['name']: c for c in json.load(open(EVAL))['clips']}
  out, per = [], C.defaultdict(list)
  for r in rows:
    g = classify(r)
    out.append((r['filename'], g, r['filename'] in train))
    if r['filename'] in train:
      per[g].append(r)
  tot_n = sum(len(v) for v in per.values())
  tot_h = sum(int(r['move_duration_frames']) for v in per.values() for r in v) / FPS / 3600
  base = lambda r: re.sub(r'_M$', '', r['content_name'])
  summary = []
  for k, t, l, _, _ in G + [('keep', 'keep', 'Everything else', None, None)]:
    rs = per[k]
    h = sum(int(r['move_duration_frames']) for r in rs) / FPS / 3600
    e = [ev[r['filename']] for r in rs if r['filename'] in ev]
    w = sum(c['full_steps'] for c in e) or 1
    summary.append(dict(
      key=k, tier=t, label=l, clips=len(rs), clip_pct=100 * len(rs) / tot_n, hours=h, hour_pct=100 * h / tot_h,
      names=len({base(r) for r in rs}),
      eval_return=sum(c['norm_return'] for c in e) / max(len(e), 1),
      eval_return_pooled=sum(c['norm_return'] * c['full_steps'] for c in e) / w,
      eval_falls=sum(c['failed'] for c in e),
      top=C.Counter(base(r) for r in rs).most_common(12),
      all_names=sorted({base(r) for r in rs}) if k != 'keep' else []))
  json.dump(dict(train_clips=tot_n, train_hours=tot_h, groups=summary),
            open('/u/jgao15/smo_eval/bones_meta/unwanted_groups.json', 'w'), indent=1)
  with open('/u/jgao15/smo_eval/bones_meta/unwanted_clips.csv', 'w', newline='') as f:
    wr = csv.writer(f); wr.writerow(['filename', 'group', 'in_train']); wr.writerows(out)
  print(f'train {tot_n} clips {tot_h:.1f} h')
  for s in summary:
    print(f"{s['key']:10s} {s['tier']:6s} {s['clips']:6d} ({s['clip_pct']:4.1f}%) {s['hours']:6.1f} h ({s['hour_pct']:4.1f}%) "
          f"names {s['names']:4d}  ret {s['eval_return']:.3f}  falls {s['eval_falls']:3d}  | {s['label']}")
  if '--dump' in sys.argv:
    for s in summary[:-1]:
      print(f"\n## {s['key']}: " + ', '.join(s['all_names']))


main()
