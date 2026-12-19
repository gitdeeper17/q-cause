import re,sys
def proc(txt):
    L=txt.split("\n"); out=[]; i=0
    while i<len(L):
        if L[i].startswith("|") and i+1<len(L) and re.match(r"^\|[\s:|-]+\|$",L[i+1]):
            j=i
            while j<len(L) and L[j].startswith("|"): j+=1
            rows=[[c.strip() for c in l.strip().strip("|").split("|")] for k,l in enumerate(L[i:j]) if k!=1]
            n=len(rows[0]); w=[]
            for c in range(n):
                m=max(len(r[c]) if c<len(r) else 0 for r in rows)
                w.append(min(max(m,4),48) if not 9<=m<=12 else 16)
            out.append(L[i]); out.append("|"+"|".join("-"*x for x in w)+"|")
            out.extend(L[i+2:j]); i=j
        else: out.append(L[i]); i+=1
    return "\n".join(out)
for f in sys.argv[1:]:
    t=proc(open(f).read()); open(f,"w").write(t)
