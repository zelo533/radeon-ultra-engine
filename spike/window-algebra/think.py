# Speed of a thinking-text round with the model's own draft block (MTP), as a function of the first row a, the added row r, the hand-over g and the
# draft chain cost. T = tokens per round for chain depth 1..4, from the measured conditional acceptance of one thinking text (docs/FINDINGS.md section 5.4).
# a, r, g in microseconds; output: tokens per second of the model, best chain depth. Pure arithmetic, no input files.
T=[1.69,2.08,2.28,2.37]   # tokens per round, MTP depth 1..4, thinking (FINDINGS 5.4)
def speed(a,r,g,dsc=1.0,chain=(113,139)):
    best=(0,0)
    for d in range(1,5):
        cost=a+r*d+(chain[0]+chain[1]*d)*dsc+g
        s=T[d-1]/(cost/1e6)
        best=max(best,(s,d))
    return best
print('today a=4035 r=646 g=200', speed(4035,646,200))
print('rows: a x r  (mtp chain as today, g=200)  -> speed(depth)')
for a in [4035,3600,3200,2860,2500]:
    print(a,[ (r,)+tuple(round(x) if i==0 else x for i,x in enumerate(speed(a,r,200))) for r in [646,500,400,300,200]])
print('g=100, chain x0.7')
for a in [4035,3600,3200,2860,2500]:
    print(a,[ (r,)+tuple(round(x) if i==0 else x for i,x in enumerate(speed(a,r,100,0.7))) for r in [646,500,400,300,200]])
