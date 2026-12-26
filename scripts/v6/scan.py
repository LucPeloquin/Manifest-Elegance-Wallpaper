import render_v6 as V
n=0
for m in range(720):
  h=m//60; mi=m%60
  L=V.layers(h*30+mi*0.5, mi*6)
  res=[int(((a>0.3)&(V.glass==0)&(V.R.rad>24)).sum()) for c,a in L]
  if any(res):
    n+=1
    print(h,mi,res)
print('count',n)
