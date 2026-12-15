import struct, numpy as np
TYPES={0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',29:'IQ1_M',30:'BF16'}
BS={'F32':(1,4),'F16':(1,2),'BF16':(1,2),'Q8_0':(32,34),'Q4_K':(256,144),'Q5_K':(256,176),'Q6_K':(256,210),'IQ4_XS':(256,136),'IQ3_S':(256,110),'IQ3_XXS':(256,98),'IQ2_XXS':(256,66),'IQ2_XS':(256,74),'IQ2_S':(256,82),'IQ1_M':(256,56)}
def parse(path):
    f=open(path,'rb'); 
    def u(fmt):
        n=struct.calcsize(fmt); return struct.unpack(fmt,f.read(n))
    assert f.read(4)==b'GGUF'
    ver,=u('<I'); nt,nk=u('<QQ')
    def rstr():
        n,=u('<Q'); return f.read(n).decode('utf8','replace')
    def rval(t):
        if t==8: return rstr()
        if t==9:
            et,=u('<I'); n,=u('<Q')
            if et==8:
                return [rstr() for _ in range(n)]
            sz={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[et]
            if n<=64: return [rval(et) for _ in range(n)]
            f.seek(n*sz,1); return ('skipped',n)
        fm={0:'<B',1:'<b',2:'<H',3:'<h',4:'<I',5:'<i',6:'<f',7:'<?',10:'<Q',11:'<q',12:'<d'}[t]
        return u(fm)[0]
    kv={}
    for _ in range(nk):
        k=rstr(); t,=u('<I'); kv[k]=rval(t)
    ts=[]
    for _ in range(nt):
        n=rstr(); nd,=u('<I'); dims=u('<'+'Q'*nd); ty,=u('<I'); off,=u('<Q'); ts.append((n,dims,TYPES[ty],off))
    pos=f.tell(); al=kv.get('general.alignment',32); ds=(pos+al-1)//al*al
    return kv,[(n,d,t,ds+o) for n,d,t,o in ts]
def nbytes(dims,t):
    ne=1
    for d in dims: ne*=d
    be,bb=BS[t]; return ne//be*bb, ne
