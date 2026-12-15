"""Post-hoc plots and idealized DEV NAV oracle; no model or backtest invocation.
Usage: python build_evaluation.py /path/to/Assignment2_KevinMa_km4189.zip
"""
import argparse, io, zipfile
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = argparse.ArgumentParser(); p.add_argument('archive', type=Path); args=p.parse_args()
out=Path(__file__).resolve().parent; (out/'figures').mkdir(exist_ok=True)
with zipfile.ZipFile(args.archive) as z:
    def read_csv(suffix):
        name=next(n for n in z.namelist() if n.replace('\\','/').endswith('/output/'+suffix) or n.replace('\\','/')=='output/'+suffix)
        return pd.read_csv(io.BytesIO(z.read(name)))
    def nav(period, run):
        df=read_csv(f'{period}_{run}/equity.csv'); return pd.Series(df.equity.to_numpy(),index=pd.to_datetime(df.iloc[:,0])).sort_index()
    fig, axes=plt.subplots(2,3,figsize=(7.1,3.7),sharex='col',layout='constrained')
    for k, period in enumerate(['dev','val','test']):
        for run, name, style, color in [('A_selection','Selection only','-','#454545'),('C_timing_student','Hybrid timing','--','#17658c')]:
            v=nav(period,run); w=v/v.iloc[0]; dd=(v/v.cummax()-1)*100
            axes[0,k].plot(w.index,w,style,color=color,lw=1.15,label=name)
            axes[1,k].plot(dd.index,dd,style,color=color,lw=1.05)
        axes[0,k].set_title({'dev':'DEV (2017–21)','val':'VAL (2022–23)','test':'TEST (2024–26)'}[period],fontsize=9)
        for ax in axes[:,k]:
            ax.grid(alpha=.2); ax.tick_params(labelsize=7); ax.spines[['top','right']].set_visible(False)
        import matplotlib.dates as mdates
        axes[1,k].xaxis.set_major_locator(mdates.YearLocator(2 if period=='dev' else 1)); axes[1,k].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    axes[0,0].set_ylabel('Normalized NAV',fontsize=8); axes[1,0].set_ylabel('Drawdown (%)',fontsize=8)
    axes[0,0].legend(loc='upper left',fontsize=6.8,frameon=False)
    fig.savefig(out/'figures'/'portfolio_nav_drawdown.png',dpi=400,bbox_inches='tight'); plt.close(fig)
    v=nav('dev','A_selection'); iso=v.index.isocalendar(); endpoints=v.groupby([iso.year.to_numpy(),iso.week.to_numpy()]).last(); endpoints.index=v.groupby([iso.year.to_numpy(),iso.week.to_numpy()]).apply(lambda s:s.index[-1]).to_numpy()
    endpoints=pd.concat([v.iloc[:1],endpoints]); endpoints=endpoints[~endpoints.index.duplicated(keep='first')]; r=endpoints.pct_change().dropna(); oracle=(1+r.clip(lower=0)).cumprod(); full=(1+r).cumprod(); pd.DataFrame({'reference_weekly_return':r,'oracle_exposure':(r>0).astype(int),'oracle_wealth':oracle,'reference_wealth':full}).to_csv(out/'oracle_dev.csv',index_label='interval_end')
    print('intervals',len(r),'oracle return pct',(oracle.iloc[-1]-1)*100,'reference return pct',(full.iloc[-1]-1)*100)
