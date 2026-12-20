"""Export group moments only. No player, game or time identifiers."""
import numpy as np
import csv
from pathlib import Path
root=Path(__file__).resolve().parents[1]
d=np.load(root/'results/pair_audit.npz')
f=np.load(root/'results/derived.npz')
player=f['a'][d['game_index'], d['slots'][:,0]%10,0]
v=d['stats']
q=d['quartile']
n=d['counts']
m=np.minimum(n[:,1:5],n[:,5:])
with (root/'moments.csv').open('w',encoding='utf-8',newline='') as fp:
    writer=csv.writer(fp,lineterminator='\n')
    writer.writerow(['group','metric_index','games','players','pairs','sum_A','sum_B','sum_n2','sum_nD','sum_D2'])
    for tag,mask,ok in [('可比对位',m>=3,m.max(1)>=3),('四路齐全',m>=2,m.min(1)>=2)]:
        for k in range(1,5):
            take=ok&(q==k)
            keep=mask[take]
            def avg(arr):
                return (arr[take]*keep[:,:,None]).sum(1)/keep.sum(1)[:,None]
            a,b=avg(v[:,1:5]),avg(v[:,5:])
            ids,inv,cnt=np.unique(player[take],return_inverse=True,return_counts=True)
            delta=np.zeros((len(ids),9))
            np.add.at(delta,inv.ravel(),a-b)
            for j,col in enumerate(delta.T):
                writer.writerow([tag+'Q'+str(k),j,len(a),len(ids),keep.sum(),a[:,j].sum(),b[:,j].sum(),cnt@cnt,cnt@col,col@col])
