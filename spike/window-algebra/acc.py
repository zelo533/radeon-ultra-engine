# thinking text, the model's own draft block (MTP): tokens per round and speed against a shift of the conditional acceptance at every depth.
# Measured conditional acceptance by depth on one thinking text: .688 .621 .602 .581 (the engine's own drafting trace). Cost model: first row a = 4035 us,
# added row r = 646 us, draft chain 113 + 139 us per depth, hand-over g = 200 us (all measured on the tested card; see docs/FINDINGS.md section 5.2).
def T(cond,d):
    t=1.0; c=1.0
    for i in range(d): c*=cond[i]; t+=c
    return t
base=[.688,.621,.602,.581]
def best(a,r,g,cond,chain=(113,139),cs=1.0):
    b=(0,0)
    for d in range(1,5):
        cost=a+r*d+(chain[0]+chain[1]*d)*cs+g
        b=max(b,(T(cond,d)/cost*1e6,d))
    return b
print("delta  T(3)  speed(today costs)   speed(a=3600)  speed(a=3200,r=500,chain*0.7,g=100)")
for dl in (0,0.03,0.05,0.08,0.10,0.15):
    c=[min(0.97,x+dl) for x in base]
    print(f"+{dl:.2f}  {T(c,3):.2f}  {best(4035,646,200,c)[0]:6.0f} {best(3600,646,200,c)[0]:6.0f}  {best(3200,500,100,c,cs=0.7)[0]:6.0f}")
