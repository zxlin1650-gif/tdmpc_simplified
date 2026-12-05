"""Build documentation from existing data; never train or evaluate a policy."""
import csv
import hashlib
import importlib.metadata
import json
import platform
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
DOCS = PROJECT / 'docs'
FIG = DOCS / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
DATA = {}
for run in (PROJECT / 'runs').iterdir():
    if run.is_dir():
        DATA[run.name] = {f.name: f.read_text(encoding='utf-8') for f in run.glob('*.csv')}



def rows(run, file):
    return list(csv.DictReader(DATA[run][file].splitlines()))


def stats(run, file):
    r = rows(run, file)
    p = [float(x['planner_return']) for x in r]
    b = [float(x['random_return']) for x in r]
    assert all(int(x['planner_length']) == int(x['random_length']) == 200 for x in r)
    return dict(n=len(r), mean=statistics.mean(p), std=statistics.pstdev(p),
                random=statistics.mean(b), random_std=statistics.pstdev(b),
                diff=statistics.mean([x-y for x, y in zip(p,b)]),
                wins=sum(x>y for x,y in zip(p,b)), median=statistics.median(p))


def savefig(fig, name):
    fig.savefig(FIG / (name+'.png'), dpi=180, bbox_inches='tight')
    fig.savefig(FIG / (name+'.svg'), bbox_inches='tight')
    plt.close(fig)


plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'svg.fonttype': 'none'})

# Static training diagram: exports without requiring a Mermaid renderer.
fig, ax = plt.subplots(figsize=(16, 11))
ax.set(xlim=(0,16), ylim=(0,11)); ax.axis('off')
def box(x,y,w,h,text,color='#e8f0fe'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.07',
                              facecolor=color,edgecolor='#62748b',linewidth=1.2))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=10)
def arrow(a,b,label=None,dashed=False):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=14,
                               color='#475569',linestyle='--' if dashed else '-',
                               connectionstyle='arc3,rad=0'))
    if label:
        ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+0.12,label,ha='center',fontsize=9,
                bbox=dict(facecolor='white',edgecolor='none',pad=1))
ax.text(8,10.65,'Training data flow and gradient boundaries',ha='center',fontsize=19,weight='bold')
box(.3,8.85,3.8,1.05,'Real environment interaction\nrandom warm-up, then MPC')
box(5.3,8.85,4,1.05,'CPU replay buffer\n(o, a, r, next o, term, trunc)')
box(10.5,8.85,5.1,1.05,'Contiguous minibatch\nB=64, Htrain=3; never cross reset')
arrow((4.1,9.37),(5.3,9.37)); arrow((9.3,9.37),(10.5,9.37))
box(.3,6.6,6.5,1.45,'ONLINE branch: gradients enabled\nz0 = encoder(o0)\nrecursive dynamics + actions -> predicted z1 ... z3','#e5f4ec')
box(9.2,6.6,6.4,1.45,'TARGET branch: torch.no_grad()\nencode REAL o1 ... o3\n32 candidate actions / next state -> max target Q','#fff0d6')
arrow((11.8,8.85),(6.0,8.05),'o0 and actions')
arrow((13.2,8.85),(13.2,8.05),'real next observations')
box(.3,4.2,4.6,1.25,'Reward predictions\nR(predicted z_t, a_t)\ntarget: real reward r_t','#e5f4ec')
box(5.7,4.2,4.6,1.25,'Latent consistency\npredicted z_(t+1)\ntarget: encoded real o_(t+1)','#e5f4ec')
box(11.0,4.2,4.6,1.25,'Q predictions: Q(predicted z_t, a_t)\nTD target: r + gamma*(1-term)\n* max target Q(real next latent, a)','#e5f4ec')
arrow((2.5,6.6),(2.5,5.45)); arrow((5.5,6.6),(7.7,5.45)); arrow((6.3,6.6),(12.0,5.45))
arrow((10,6.6),(8.7,5.45),dashed=True); arrow((13.5,6.6),(13.5,5.45),dashed=True)
box(4.0,2.1,8.0,1.1,'L = 2 * latent MSE + reward MSE + 0.1 * Q MSE\nBackward through ONLINE networks; clip gradient norm to 10','#e5f4ec')
for x in [2.6,8,13.3]: arrow((x,4.2),(8+(x-8)*.45,3.2))
box(.3,.35,6.5,.95,'Adam updates online encoder / dynamics / reward / Q','#e5f4ec')
box(9.2,.35,6.4,.95,'EMA target update after optimizer step\ntarget <- 0.99 * target + 0.01 * online','#fff0d6')
arrow((6.0,2.1),(4,1.3)); arrow((6.8,.82),(9.2,.82),'parameter copy only',True)
ax.text(8,-.12,'Solid arrows: data / loss flow. Dashed arrows: detached targets or EMA; no target gradients.\nTarget dynamics and reward copies exist in code but are unused in current training targets.',ha='center',fontsize=9)
savefig(fig,'training_flow')

# Verify datasets and checkpoint metadata.
final=[]; checks=[]; sources={}
for seed in range(3):
    run=f'lr1e-4_seed{seed}'
    rr=rows(run,'final_cpu_seed30000_n30.csv')
    assert [int(r['seed']) for r in rr] == list(range(30000,30030))
    assert all(np.isfinite(float(r[k])) for r in rr for k in ['planner_return','random_return','difference'])
    assert all(abs(float(r['planner_return'])-float(r['random_return'])-float(r['difference']))<1e-7 for r in rr)
    if seed: assert [r['random_return'] for r in rr] == reference_random
    reference_random=[r['random_return'] for r in rr]
    ev = [r for r in rows(run, 'eval.csv') if r['agent']=='planner']
    best = max(ev, key=lambda r: float(r['mean_return']))
    final.append(dict(seed=seed,step=int(best['step']),**stats(run,'final_cpu_seed30000_n30.csv')))

mean=statistics.mean(x['mean'] for x in final)
sd=statistics.stdev(x['mean'] for x in final)
assert abs(mean-(-268.59))<.01 and abs(sd-90.39)<.01

# Training and selection curves for all completed full runs.
colors=['#2563eb','#d97706','#059669']
fig,axes=plt.subplots(2,2,figsize=(13,9))
for seed,c in enumerate(colors):
    run=f'lr1e-4_seed{seed}'
    ev=[r for r in rows(run,'eval.csv') if r['agent']=='planner']
    x=np.array([float(r['step']) for r in ev]); y=np.array([float(r['mean_return']) for r in ev])
    axes[0,0].plot(x,y,'o-',label=f'seed {seed}',color=c)
    tr=rows(run,'train.csv'); x=[float(r['step']) for r in tr]
    for ax,key in zip([axes[0,1],axes[1,0],axes[1,1]],['consistency','reward','q']):
        ax.plot(x,[float(r[key]) for r in tr],color=c,label=f'seed {seed}',alpha=.85)
for ax,title in zip(axes.flat,['Selection evaluation (3 episodes / checkpoint)', 'Latent consistency MSE','Reward MSE','Q MSE']):
    ax.set(title=title,xlabel='Environment steps'); ax.grid(alpha=.2); ax.legend()
axes[0,0].set_ylabel('Undiscounted episode return')
axes[1,0].set_yscale('symlog',linthresh=.1)
axes[1,0].set_title('Reward MSE (symlog scale)')
fig.suptitle('Learning rate 1e-4: three training seeds; losses are logged minibatches',fontsize=14)
fig.tight_layout(); savefig(fig,'training_curves')

fig,axes=plt.subplots(1,2,figsize=(13,4.8))
ax=axes[0]; vals=[final[0]['random']]+[r['mean'] for r in final]
errs=[final[0]['random_std']]+[r['std'] for r in final]
ax.bar(range(4),vals,yerr=errs,capsize=5,color=['#94a3b8']+colors)
ax.set_xticks(range(4),['Random','Train seed 0','Train seed 1','Train seed 2'])
ax.set(title='Final CPU test: mean +/- episode SD (ddof=0)',ylabel='Episode return')
ax.grid(axis='y',alpha=.2)
for i,r in enumerate(final):
    rr=rows(f'lr1e-4_seed{i}','final_cpu_seed30000_n30.csv')
    axes[1].plot(range(30000,30030),[float(x['planner_return'])-float(x['random_return']) for x in rr],'.-',color=colors[i],label=f'seed {i}')
axes[1].axhline(0,color='gray',linestyle='--'); axes[1].set(title='Paired improvement over the same random baseline',xlabel='Evaluation seed',ylabel='Planner return - random return')
axes[1].ticklabel_format(useOffset=False,style='plain',axis='x'); axes[1].legend(); axes[1].grid(alpha=.2)
fig.tight_layout(); savefig(fig,'final_evaluation')

fig,axes=plt.subplots(1,2,figsize=(12,4.8))
for lr,run,c in [('3e-4','seed0','#dc2626'),('1e-4','lr1e-4_seed0','#2563eb')]:
    ev=[r for r in rows(run,'eval.csv') if r['agent']=='planner']
    axes[0].plot([float(r['step']) for r in ev],[float(r['mean_return']) for r in ev],'o-',label=lr,color=c)
axes[0].set(title='Learning-rate comparison: training seed 0',xlabel='Environment steps',ylabel='Selection episode return'); axes[0].legend(); axes[0].grid(alpha=.2)
xx=np.arange(2)
for offset,suffix,label,c in [(-.18,'test','Terminal Q on','#2563eb'),(.18,'no_terminal','Terminal Q off','#d97706')]:
    files=['best_test_seed20000_n10.csv','last_test_seed20000_n10.csv'] if suffix=='test' else ['best_no_terminal_seed20000_n10.csv','last_no_terminal_seed20000_n10.csv']
    ss=[stats('seed0',f) for f in files]
    axes[1].bar(xx+offset,[r['mean'] for r in ss],width=.36,yerr=[r['std'] for r in ss],capsize=4,label=label,color=c)
axes[1].set_xticks(xx,['Best (6k)','Last (20k)']); axes[1].set(title='Diagnostic Q ablation: lr=3e-4, seed 0',ylabel='Return; error bars = episode SD'); axes[1].legend(); axes[1].grid(axis='y',alpha=.2)
fig.tight_layout(); savefig(fig,'diagnostic_experiments')


print("Figures regenerated from existing logs:", FIG)
