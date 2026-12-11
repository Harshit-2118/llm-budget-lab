"""Rebuild the README plot; optional matplotlib dependency, no model calls."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
def main():
    with (ROOT/'results/lab08/method_epoch_means.csv').open() as f:rows=list(csv.DictReader(f))
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.5));colors={'random':'#4779b3','lexical':'#d27c32','semantic':'#338b76'}
    for method,color in colors.items():
        rr=[r for r in rows if r['method']==method]
        a.plot([int(r['epoch']) for r in rr],[100*float(r['development_macro']) for r in rr],marker='o',label=method.capitalize(),color=color)
    a.set(title='Development: same 385 queries',xlabel='Training passes',ylabel='Macro accuracy (%)',xticks=[1,2,4],ylim=[45,80]);a.grid(alpha=.18);a.legend(frameon=False)
    for i,(method,color) in enumerate(colors.items()):
        rr=[r for r in rows if r['method']==method]
        for j,e in enumerate((1,4)):
            score=100*float(next(r['probe_macro'] for r in rr if int(r['epoch'])==e));x=i+(j-.5)*.34
            b.bar(x,score,width=.32,color=color,alpha=.45 if e==1 else 1.,hatch='//' if e==1 else None)
            b.text(x,score+.65,f'{score:.2f}',ha='center',fontsize=8)
    b.set(title='Historical probe: fixed epoch 1 / 4 endpoints',ylabel='Macro accuracy (%)',xticks=range(3),xticklabels=['Random','Lexical','Semantic'],ylim=[0,82]);b.grid(axis='y',alpha=.15)
    fig.suptitle('Stateful LoRA continuation on BANKING77',fontsize=15)
    fig.text(.02,.015,'Block 1 only; mean of two optimizer seeds. Hatched bars: epoch 1; solid: epoch 4.\nFour passes use four times cumulative exposure. Reused exploratory probe; no confidence intervals.',fontsize=8)
    fig.tight_layout(rect=[0,.11,1,.93]);(ROOT/'assets').mkdir(exist_ok=True)
    fig.savefig(ROOT/'assets/continuation_results.png',dpi=160);fig.savefig(ROOT/'assets/continuation_results.svg');plt.close(fig)
    print('Rebuilt README plot from saved CSV.')
if __name__=='__main__':main()
