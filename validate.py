from simulate import *
D=json.loads((P/'designs.json').read_text()); rows=list(csv.DictReader(open(P/'metrics.csv'))); report=[]
for m in MS:
 for name,d in D[str(m)]['designs'].items():
  r,a,b=[np.asarray(d[k]) for k in ['r','a','b']]
  assert np.max(np.abs(np.linalg.norm(r,axis=1)-1))<1e-10
  assert abs(a.sum()-1)<1e-10 and np.linalg.norm(b.sum(axis=0))<1e-10
  assert np.min(a-np.linalg.norm(b,axis=1))>-1e-10
  assert minangle(r)>=.85*minangle(code(m))-1e-7
  e,I,c,W=metrics(r,a,b,TEST); row=next(x for x in rows if int(x['M'])==m and x['method']==name)
  assert abs(float(row['mean_SER'])-e.mean())<1e-10
  assert abs(float(row['mean_MI'])-I.mean())<1e-10
  if row['continuous_worst_SER']:
   assert e.max()<=float(row['continuous_worst_SER'])+1e-10
   assert c.min()>=float(row['continuous_min_symbol'])-1e-10
  if row['info_lower']:assert float(row['nominal_MI'])<=float(row['info_lower'])+1e-10<=float(row['holevo'])+1e-10
  report.append(f'PASS M={m:2d} {name}: state norms, POVM feasibility, separation, reproduced metrics, applicable bounds')
print('\n'.join(report));print('All 30 design checks passed.')
