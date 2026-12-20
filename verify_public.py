"""Reconstruct summary statistics from aggregate moments, standard library only."""
import csv
from pathlib import Path
from math import sqrt
root=Path(__file__).resolve().parent
def rows(name):
    with (root/name).open(encoding='utf-8-sig',newline='') as fp:
        return list(csv.reader(fp))[1:]
def check(ok, label):
    if not ok:
        raise ValueError(label)
observed=rows('moments.csv')
expected=rows('expected/quartiles.csv')
check(len(observed)==len(expected)==72,'row count')
games=pairs=0
for i,(row,ref) in enumerate(zip(observed,expected)):
    group,j,n,g,p,*values=row
    check([group,n,g,p]==ref[:4] and int(j)==i%9,ref[:5])
    n,g,p=map(int,(n,g,p))
    a,b,nn,nd,dd=map(float,values)
    diff=(a-b)/n
    se=sqrt(g/(g-1)*(dd-2*diff*nd+diff*diff*nn))/n
    for actual,want in zip([a/n,b/n,diff,diff-1.96*se,diff+1.96*se],ref[5:]):
        check(abs(actual-float(want))<1e-6,(group,j,actual,want))
    if group.startswith('可比') and j=='0':
        games+=n
        pairs+=p
        print(group, n, p, round(diff,4))
check((games,pairs)==(65892,119959),'totals')
lines=(root/'expected/streaks.md').read_text('utf8').splitlines()
streaks=[s.split('|') for s in lines if s.startswith('|') and s.split('|')[1].isdigit()]
check(len(streaks)==10,'streak count')
for row in streaks:
    wins,total=map(int,row[2].split('/'))
    check(f'{wins/total:.2%}'==row[4],row)
print('PASS: 72 summary rows, 65,892 games, 119,959 pairs, 10 streak rates')
