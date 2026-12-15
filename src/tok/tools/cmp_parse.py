import json,glob,sys,os
d=sys.argv[1]
same=0; bad=[]
for f in sorted(glob.glob(d+'/*.oracle.json')):
    n=os.path.basename(f)[:-12]
    o=json.load(open(f))['final']; m=json.load(open(f'{d}/{n}.mine.json'))
    if 'error' in m: bad.append((n,'mine error '+m['error'])); continue
    orc=(o.get('reasoning_content') or '', o.get('content') or '')
    oc=[(t['function']['name'],t['function']['arguments']) for t in o.get('tool_calls',[])]
    mc=[(t['name'],json.dumps(t['arguments'],ensure_ascii=False,separators=(',',':'))) for t in m['tool_calls']]
    diffs=[]
    if orc[0]!=m['reasoning']: diffs.append('reasoning %r vs %r'%(orc[0],m['reasoning']))
    if orc[1]!=m['content']: diffs.append('content %r vs %r'%(orc[1],m['content']))
    # compare calls semantically: names and parsed args
    def norm(a):
        try: return json.loads(a)
        except Exception: return 'UNPARSEABLE:'+a
    if [(a,norm(b)) for a,b in oc]!=[(a,norm(b)) for a,b in mc]: diffs.append('calls %r vs %r'%(oc,mc))
    if diffs: bad.append((n,' | '.join(diffs)))
    else: same+=1
print('same: %d, different: %d (oracle vs mine)'%(same,len(bad)))
for n,w in bad: print(' ',n,w[:400])
