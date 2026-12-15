import json,glob,sys,os
d=sys.argv[1]
same=0; both_err=0; bad=[]
for f in sorted(glob.glob(d+'/*.oracle.json')):
    n=os.path.basename(f)[:-12]
    o=json.load(open(f)); mf=f'{d}/{n}.mine.json'
    if not os.path.exists(mf): bad.append((n,'no mine')); continue
    m=json.load(open(mf))
    if 'error' in o and 'error' in m: both_err+=1; continue
    if 'error' in o: bad.append((n,'oracle refuses, mine ok: '+o['error'][-100:].replace('\n',' '))); continue
    if 'error' in m: bad.append((n,'mine refuses: '+m['error'][:150]+' | oracle ok')); continue
    if o['prompt']!=m['prompt']:
        a,b=o['prompt'],m['prompt']
        i=next((k for k in range(min(len(a),len(b))) if a[k]!=b[k]),min(len(a),len(b)))
        bad.append((n,'PROMPT differs at %d: oracle %r mine %r'%(i,a[max(0,i-30):i+40],b[max(0,i-30):i+40]))); continue
    if o['ids']!=m['ids']:
        a,b=o['ids'],m['ids']
        i=next((k for k in range(min(len(a),len(b))) if a[k]!=b[k]),min(len(a),len(b)))
        bad.append((n,'IDS differ at %d (prompt equal): %s vs %s'%(i,a[i-2:i+3],b[i-2:i+3]))); continue
    same+=1
print('identical prompt+ids: %d, both refuse: %d, mismatches: %d'%(same,both_err,len(bad)))
for n,w in bad: print(' ',n,w)
