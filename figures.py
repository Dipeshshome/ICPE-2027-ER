"""Regenerate the paper's four figures from the result tables.

FIGURE NUMBERING. The stems below match the manuscript's figure numbers:
fig3 is the uncertainty figure and fig4 is the strategies figure, which is the
order the body text has always used ("Figure 3 reports a one-at-a-time
sensitivity", "Figure 4 estimates them against the twelve-step tool loop").
An earlier version of this package emitted fig3_strategies and
fig4_uncertainty, i.e. the reverse, and the manuscript's \includegraphics
paths were crossed relative to their captions as a result.
"""
import os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
from figstyle import apply_figure_style

SRC=['E_decode','E_prefill','E_host','E_idle','E_tool','E_facility']
LAB=['Decode','Prefill (context re-ingestion)','Host CPU/DRAM/chassis',
     'Reserved-but-idle accelerator','Tool execution','Facility overhead (PUE)']
COL=['#1f4e79','#4c92c3','#9ecae1','#d9822b','#8c6bb1','#bdbdbd']
ORD=['Single turn','Chain of thought','Extended thinking','Self-consistency 8',
     'Multi-agent (2x3)','ReAct loop (12)','Reflexion (24)']
OPCOL={'A':'#1f4e79','B':'#4c92c3','C':'#2e8b57','D':'#d9822b'}

def _save(fig, outdir, stem):
    fig.savefig(f"{outdir}/{stem}.pdf", bbox_inches='tight')
    fig.savefig(f"{outdir}/{stem}.png", dpi=200, bbox_inches='tight')
    plt.close(fig)

def fig1(outdir, res, OPS, OPLBL):
    n=len(OPS)
    fig,axes=plt.subplots(1,n,figsize=(7.1,3.1),gridspec_kw={'wspace':0.16})
    for ax,op in zip(axes,OPS):
        d=res[res.op==op].set_index('pattern').loc[ORD]
        sh=100*d[SRC].div(d.E_attempt,axis=0); y=np.arange(len(d)); left=np.zeros(len(d))
        for c,lab,col in zip(SRC,LAB,COL):
            ax.barh(y,sh[c],left=left,color=col,edgecolor='white',height=0.68,
                    label=lab if op==OPS[0] else None)
            left+=sh[c].values
        ax.set_yticks(y)
        ax.set_yticklabels([p.replace(' (','\n(') for p in d.index] if op==OPS[0] else [])
        ax.invert_yaxis(); ax.set_xlim(0,100)
        ax.axhline(3.5,color='0.35',lw=0.8,ls=(0,(3,2)))
        ax.set_xlabel('')
        ax.set_title(f'OP-{op}\n{OPLBL[op]}',fontsize=6.2,linespacing=1.3)
        ax.set_xticks([0,50,100]); ax.tick_params(axis='x',labelsize=5.5)
        for i,(v,m) in enumerate(zip(d.E_attempt/1000,d.x_single)):
            ax.text(99,i-0.30,f"{v:.1f} kJ  {m:.0f}\u00d7",ha='right',va='center',
                    fontsize=6,color='0.15')
    axes[len(OPS)//2].set_xlabel('Share of estimated energy per attempt (%)')
    axes[0].legend(loc='upper center',bbox_to_anchor=(1.1,-0.28),ncol=3,frameon=False,
                   fontsize=6,handlelength=1.1,columnspacing=1.0,handletextpad=0.4)
    fig.suptitle('At the concurrency the per-token energies were fitted at, decode leads every '
                 'pattern;\nthe agent-specific sources lead only on dedicated capacity',
                 fontsize=7.6,x=0.02,ha='left',y=1.10)
    _save(fig,outdir,'fig1_decomposition')

def fig2(outdir, scal, expo, OPS):
    Ss=np.arange(1,41)
    e1=scal[(scal.op=='A')&(scal.steps==1)].E.iloc[0]/1000
    fig,ax=plt.subplots(2,1,figsize=(3.4,3.8),sharex=True,
                        gridspec_kw={'height_ratios':[1.3,1],'hspace':0.12})
    for op in OPS:
        s=scal[scal.op==op]
        ax[0].plot(s.steps,s.E/1000,color=OPCOL[op],lw=1.6)
        ax[1].plot(s.steps,100*s.prefill_share,color=OPCOL[op],lw=1.6)
    ax[0].plot(Ss,e1*Ss,color='0.55',lw=0.9,ls=(0,(1.5,1.5)))
    ax[0].set_ylabel('Estimated energy\nper attempt (kJ)')
    ax[0].set_title('Keeping the transcript cached --- on or off the accelerator ---\n'
                    'keeps growth near-linear; evicting it does not',fontsize=7.5)
    ax[0].set_xlim(1,40)
    ytop=float(scal.E.max()/1000)*1.08; ax[0].set_ylim(0,ytop)
    for j,op in enumerate(OPS):
        ax[0].text(39,ytop*(0.97-0.085*j),f'OP-{op}  exponent {expo[op]:.2f}',
                   color=OPCOL[op],fontsize=5.8,ha='right',va='top')
    ax[0].annotate('linear in steps',xy=(16,e1*16),xytext=(3,ytop*0.86),color='0.45',
                   fontsize=6,ha='left',va='center',
                   arrowprops=dict(arrowstyle='-',color='0.6',lw=0.7))
    ax[1].set_xlabel('Sequential LLM calls in the trajectory')
    ax[1].set_ylabel('Prefill share of\nenergy (%)'); ax[1].set_xlim(1,40)
    ptop=float(100*scal.prefill_share.max())*1.15; ax[1].set_ylim(0,ptop)
    ax[1].text(39,ptop*0.97,'OP-B  re-prefills every step',color=OPCOL['B'],
               fontsize=5.8,ha='right',va='top')
    ax[1].text(39,ptop*0.42,'OP-A / OP-C / OP-D\ncache absorbs it',color=OPCOL['A'],
               fontsize=5.8,ha='right',va='top')
    _save(fig,outdir,'fig2_scaling')

def fig3(outdir, sens, mc_all, q_all, gr, conc, B_star, pi_ref=125.0, t_ref=2.0):
    """Uncertainty: OAT | Monte Carlo | (pi,t) region | concurrency crossover."""
    r=q_all[2]/q_all[0]
    fig,ax=plt.subplots(1,4,figsize=(7.4,2.5),
                        gridspec_kw={'width_ratios':[1.55,1,1,1],'wspace':0.72})
    tt=sens.iloc[::-1].reset_index(drop=True); base=sens.base.iloc[0]/1000
    for i,row in tt.iterrows():
        c='#b2182b' if 'unanchored' in row.parameter else '#4c92c3'
        ax[0].barh(i,(row.high-row.low)/1000,left=row.low/1000,color=c,height=0.6)
    ax[0].axvline(base,color='0.25',lw=1.0)
    ax[0].set_yticks(range(len(tt)))
    ax[0].set_yticklabels(tt.parameter,fontsize=5.4)
    ax[0].set_xscale('log'); ax[0].set_xlabel('Energy per successful task (kJ)')
    ax[0].set_title('One-at-a-time, over the\nranges Table 3 declares',fontsize=7.2)
    ax[0].xaxis.set_major_locator(FixedLocator([10,30,100,300]))
    ax[0].xaxis.set_minor_locator(NullLocator())
    ax[0].set_xticklabels(['10','30','100','300'])

    ax[1].hist(mc_all/1000,bins=np.logspace(np.log10(mc_all.min()/1000),
                                            np.log10(mc_all.max()/1000),44),
               color='#9ecae1',edgecolor='white',lw=0.3)
    for v,c in ((q_all[0]/1000,'#2f7cb0'),(q_all[1]/1000,'#1f4e79'),(q_all[2]/1000,'#2f7cb0')):
        ax[1].axvline(v,color=c,lw=1.1,ls=(0,(3,2)))
    ax[1].set_xscale('log'); ax[1].set_xlabel('Energy per successful task (kJ)')
    ax[1].set_ylabel('Parameter draws')
    ax[1].set_title(f'All twelve parameters:\na {r:.1f}x interval',fontsize=7.2)
    ax[1].xaxis.set_major_locator(FixedLocator([20,50,100,200]))
    ax[1].xaxis.set_minor_locator(NullLocator())
    ax[1].set_xticklabels(['20','50','100','200'],fontsize=5.4)
    yl=ax[1].get_ylim()[1]
    ax[1].text(q_all[0]/1000*0.9,yl*0.98,f'p5\n{q_all[0]/1000:.0f}',fontsize=5.8,
               ha='right',va='top',color='#2f7cb0')
    ax[1].text(q_all[2]/1000*1.1,yl*0.98,f'p95\n{q_all[2]/1000:.0f}',fontsize=5.8,
               ha='left',va='top',color='#2f7cb0')

    g=gr[gr.op=='A'].pivot(index='pi',columns='t',values='margin')
    X,Y=np.meshgrid(g.columns.values,g.index.values)
    hold=100*(gr[gr.op=='A'].margin>0).mean()
    ax[2].contourf(X,Y,g.values,levels=[-1e4,0,1e4],colors=['#f4c9c2','#cfe3f2'])
    ax[2].contour(X,Y,g.values,levels=[0],colors='#b2182b',linewidths=1.2)
    ax[2].set_xscale('log'); ax[2].set_xlabel('Stall per step (s)')
    ax[2].set_ylabel('Idle power (W)')
    ax[2].set_title(f'Ordering holds in {hold:.0f}% of\nthe declared box (OP-A)',fontsize=7.2)
    ax[2].xaxis.set_major_locator(FixedLocator([0.5,1,2,5,10]))
    ax[2].xaxis.set_minor_locator(NullLocator())
    ax[2].set_xticklabels(['0.5','1','2','5','10'])
    ax[2].plot([t_ref],[pi_ref],marker='o',ms=5,mfc='white',mec='#1f4e79',mew=1.4)
    ax[2].text(t_ref*1.15,pi_ref,'reference',fontsize=5.8,va='center',color='#1f4e79')

    a=conc[conc.op=='A'].sort_values('B')
    ax[3].plot(a.B,a.agent_pct,color='#d9822b',lw=1.6,label='agent-specific (C2+C5)')
    ax[3].plot(a.B,a.decode_pct,color='#1f4e79',lw=1.6,label='decode')
    ax[3].set_xscale('log'); ax[3].set_xlabel('Concurrent requests $B$')
    ax[3].set_ylabel('Share of energy (%)')
    ax[3].set_title(f'Agent sources lead only\nbelow about B={B_star+1}',
                    fontsize=7.2)
    ax[3].xaxis.set_major_locator(FixedLocator([1,2,4,8,16,32,64]))
    ax[3].xaxis.set_minor_locator(NullLocator())
    ax[3].set_xticklabels(['1','2','4','8','16','32','64'],fontsize=5.4)
    ax[3].axvline(16,color='0.35',lw=0.9,ls=(0,(3,2)))
    ax[3].text(16*1.15,ax[3].get_ylim()[1]*0.95,'calibration\nbatch',fontsize=5.6,
               color='0.35',va='top')
    ax[3].legend(loc='lower right',frameon=False,fontsize=5.6,handlelength=1.1)
    _save(fig,outdir,'fig3_uncertainty')

def fig4(outdir, strat, bed, sum_alone, indep_null, delivered):
    fig,ax=plt.subplots(1,2,figsize=(7.1,2.8),
                        gridspec_kw={'width_ratios':[1.35,1],'wspace':0.46})
    ys=np.arange(len(strat))
    cols=['#9ecae1' if inc else '#d6d6d6' for inc in strat.in_cumulative]
    ax[0].barh(ys,strat.saving_alone_pct,color=cols,height=0.62,label='applied alone')
    cu=strat.saving_cumulative_pct
    ax[0].plot(cu[cu.notna()],ys[cu.notna().values],color='#1f4e79',marker='o',ms=3.4,
               lw=1.4,label='cumulative, in order')
    ax[0].axvline(indep_null,color='#b2182b',lw=1.0,ls=(0,(3,2)))
    ax[0].set_yticks(ys); ax[0].set_yticklabels(strat.strategy,fontsize=5.8)
    ax[0].invert_yaxis()
    ax[0].set_xlabel('Reduction in estimated energy per attempt (%)')
    _dir = 'sublinearly' if delivered < indep_null else 'slightly better than independence'
    ax[0].set_title(f'Composition against the independence null ({indep_null:.0f}%):\n'
                    f'{_dir}, {delivered:.0f}% delivered',fontsize=7.2)
    ax[0].set_xlim(min(0,float(strat.saving_alone_pct.min())*1.2),100)
    ax[0].legend(loc='center right',bbox_to_anchor=(1.0,0.32),frameon=False,
                 fontsize=6,handlelength=1.3)
    for i,v in enumerate(strat.saving_alone_pct):
        ax[0].text(v+1.5,i-0.17,f"{v:.0f}",fontsize=6,color='0.35',va='center')
    ax[0].text(indep_null-1.5,len(strat)-0.4,'independent-\nmultiplicative null',
               fontsize=5.8,color='#b2182b',va='bottom',ha='right')
    bb=bed[bed.op=='A'].set_index('pattern').loc[[p for p in ORD if p!='Single turn']]
    yb=np.arange(len(bb))
    ax[1].barh(yb,bb.k_x,color='#4c92c3',height=0.6)
    ax[1].set_yticks(yb)
    ax[1].set_yticklabels([p.replace(' (','\n(') for p in bb.index],fontsize=6)
    ax[1].invert_yaxis(); ax[1].set_xscale('log')
    ax[1].xaxis.set_major_locator(FixedLocator([1,3,10,30]))
    ax[1].xaxis.set_minor_locator(NullLocator()); ax[1].set_xticklabels(['1','3','10','30'])
    ax[1].axvline(1.0,color='#b2182b',lw=1.0,ls=(0,(3,2)))
    ax[1].set_xlabel('Required gain in task success to break even ($\\times$)')
    ax[1].set_title('A pattern costing $k\\times$ a single turn pays off only\n'
                    'if it raises success by $>k\\times$',fontsize=7.2)
    for i,v in enumerate(bb.k_x):
        ax[1].text(v*1.08,i,f"{v:.0f}\u00d7",va='center',fontsize=6,color='0.2')
    ax[1].set_xlim(0.8,70)
    _save(fig,outdir,'fig4_strategies')



# ---------------------------------------------------------------------------
def fig5(outdir):
    """The measurement campaign: what was measured, and what it refuted."""
    import measured, pandas as pd
    md = measured.metadata()
    d2, d3 = measured.run_frame("run2"), measured.run_frame("run3")
    f2, f3 = measured.fit_run("run2"), measured.fit_run("run3")
    fz = measured.frozen_predictor_test()
    idle = measured.idle_frame()
    ip = measured.idle_power()

    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.35))

    # (a) the six-point regression, both sessions, against the frozen line
    n = np.linspace(0, 540, 50)
    for d, f, c, lab in ((d2, f2, '#1f4e79', 'session 1'), (d3, f3, '#4a90c4', 'session 2')):
        ax[0].scatter(d.output_tokens, d.energy_j, s=7, color=c, alpha=.55,
                      linewidths=0, zorder=3)
        ax[0].plot(n, f["F_j"] + f["m_j_per_token"]*n, color=c, lw=1.2, zorder=4,
                   label=f'{lab}: {f["F_j"]:.0f} J + {f["m_j_per_token"]:.2f} n')
    ax[0].plot(n, fz["F_frozen_j"] + fz["m_frozen_j_per_token"]*n, color='#c0392b',
               lw=1.2, ls='--', zorder=4,
               label=f'pilot (dtype=auto): {fz["F_frozen_j"]:.0f} J + '
                     f'{fz["m_frozen_j_per_token"]:.2f} n')
    ax[0].set_xlabel('Output tokens $n$'); ax[0].set_ylabel('Device energy (J)')
    ax[0].set_title('Slope replicates; intercept differs across a\n'
                    'precision change (pilot: auto; here: FP16)', fontsize=7.2)
    ax[0].legend(fontsize=5.4, frameon=False, loc='upper left')
    ax[0].set_xlim(0, 540)

    # (b) the idle trace: the paper's one previously unanchored power term
    t = idle.t_rel_s.values  # recorded timestamps: the declared 0.2 s
                             # nominal rate is 0.247 s in practice
    ax[1].plot(t, idle.power_w, color='#1f4e79', lw=.9)
    ax[1].axhline(ip["mean_w"], color='#c0392b', lw=.9, ls='--')
    ax[1].text(t.max()*.03, ip["mean_w"] + .22,
               f'{ip["mean_w"]:.2f} $\\pm$ {ip["sd_w"]:.2f} W  '
               f'({100*ip["fraction_of_tdp"]:.1f}% of TDP)',
               fontsize=5.8, color='#c0392b')
    ax[1].set_xlabel('Time (s)'); ax[1].set_ylabel('Board power (W)')
    ax[1].set_title('Idle draw, model resident, no work issued', fontsize=7.2)
    ax[1].set_ylim(ip["mean_w"] - 1.2, ip["mean_w"] + 1.2)

    # (c) the confound check: mean power is flat across the swept factor
    g = pd.concat([d2.assign(s=1), d3.assign(s=2)]).groupby(['s', 'output_tokens'])
    mp = g.mean_power_w.mean().unstack(0)
    for s_, c, lab in ((1, '#1f4e79', 'session 1'), (2, '#4a90c4', 'session 2')):
        ax[2].plot(mp.index, mp[s_], marker='o', ms=3, lw=1, color=c, label=lab)
    ax[2].axhline(measured.T4_TDP_W, color='#999999', lw=.8, ls=':')
    ax[2].text(70, measured.T4_TDP_W - 2.2, 'board TDP 70 W', fontsize=5.6, color='#666666')
    ax[2].set_ylim(60, 72)
    ax[2].set_xlabel('Output tokens $n$'); ax[2].set_ylabel('Mean board power (W)')
    ax[2].set_title('Power is flat, so energy tracks duration', fontsize=7.2)
    ax[2].legend(fontsize=5.6, frameon=False, loc='lower right')

    fig.suptitle('Measured on a Tesla T4 with '
                 f'{md["model_id"]}, batch 1, {md["context_tokens"]}-token prompt; '
                 'device boundary (B1) only', fontsize=7.6, y=1.02)
    fig.tight_layout()
    _save(fig, outdir, 'fig5_measurement')


def make_all(outdir, res, scal, strat, sens, mc_all, q_all, gr, bed, expo,
             conc, OPS, OPLBL, pi_ref=125.0, t_ref=2.0):
    apply_figure_style(sizes=(8,7,6))
    import matplotlib as mpl
    mpl.rcParams.update({'xtick.labelsize':6,'ytick.labelsize':6})
    a=conc[conc.op=='A']; h=a[a.agent_pct>a.decode_pct]
    B_star=int(h.B.max()) if len(h) else 0
    f=strat.loc[strat.in_cumulative,'saving_alone_pct'].values/100.0
    sum_alone=100*f.sum(); indep=100*(1-np.prod(1-f))
    delivered=float(strat.saving_cumulative_pct.dropna().iloc[-1])
    fig1(outdir,res,OPS,OPLBL); fig2(outdir,scal,expo,OPS)
    fig3(outdir,sens,mc_all,q_all,gr,conc,B_star,pi_ref=pi_ref,t_ref=t_ref)
    fig5(outdir)
    fig4(outdir,strat,bed,sum_alone,indep,delivered)
