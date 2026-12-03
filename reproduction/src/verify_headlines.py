"""Independent, score-level reproduction. Does not fit models or generate predictions."""
from pathlib import Path
from itertools import combinations
import hashlib,json
import numpy as np
import pandas as pd
from scipy.stats import kendalltau
import statsmodels.formula.api as smf
import statsmodels.api as sm
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'data'; R=ROOT/'reference'; OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
ctx=['target_short','split','seed']; key=ctx+['descriptor_family','model']
v=pd.read_csv(D/'versioned_scores_7200.csv'); assert len(v)==7200 and not v[key].duplicated().any()
assert v.metric_cell_origin.value_counts().to_dict()=={'OCT06_HISTORICAL_D1_D5':6000,'H1_ACCEPTED_CORRECTED_D6':1200}
mask=v.descriptor_family.str.startswith('D6_'); assert mask.sum()==1200
for k in ['rmse','mae','r2','spearman_rho','rmse_over_target_std','rmse_over_target_iqr','mae_over_target_mad']:
    assert np.allclose(v.loc[~mask,k+'_published_candidate'],v.loc[~mask,k+'_historical'],rtol=0,atol=1e-12,equal_nan=True)
    assert np.allclose(v.loc[mask,k+'_published_candidate'],v.loc[mask,k+'_h1_corrected'],rtol=0,atol=1e-12,equal_nan=True)
# Historical ANOVA: normalize within the historical grid, not the updated one.
h=v[key].copy();h['rmse']=v.rmse_historical;h['mae']=v.mae_historical
h['norm']=h.rmse/h.groupby('target_short').rmse.transform('mean')
a=sm.stats.anova_lm(smf.ols('norm ~ C(target_short) + C(split) + C(descriptor_family) + C(model) + C(descriptor_family):C(model)',data=h).fit(),typ=2)
a['fraction']=a.sum_sq/a.sum_sq.sum(); ref=pd.read_csv(R/'Figure_3_variance_decomposition_numeric_data.csv').set_index('component')
assert np.allclose(a.fraction,ref.variance_fraction_eta2.reindex(a.index),rtol=0,atol=1e-10)
# Reproduce all five historical alternative normalization panels.
robust={"target_mean_normalized_rmse":h.norm,"target_mean_normalized_mae":h.mae/h.groupby("target_short").mae.transform("mean"),"test_std_normalized_rmse":v.rmse_over_target_std_historical,"test_iqr_normalized_rmse":v.rmse_over_target_iqr_historical,"test_mad_normalized_mae":v.mae_over_target_mad_historical}
ref_rob=pd.read_csv(R/"Figure_3b_metric_robustness_numeric_data.csv")
rob_rows=[]
for name,values in robust.items():
    z=h[key].copy();z["score"]=values
    aa=sm.stats.anova_lm(smf.ols("score ~ C(target_short) + C(split) + C(descriptor_family) + C(model) + C(descriptor_family):C(model)",data=z).fit(),typ=2)
    f=aa.sum_sq/aa.sum_sq.sum();rr=ref_rob[ref_rob.metric==name].set_index("component").variance_fraction_eta2.reindex(f.index)
    assert np.allclose(f,rr,atol=1e-10,rtol=0),(name,f,rr)
    rob_rows.extend((name,k,float(x)) for k,x in f.items())
pd.DataFrame(rob_rows,columns=["metric","component","fraction"]).to_csv(OUT/"historical_robustness_recomputed.csv",index=False)
# Use raw RMSE scores. Only the six-descriptor vectors use the explicit constant threshold, as in H3.
g=v[key].copy(); g['rmse']=v.rmse_published_candidate;g['norm']=g.rmse/g.groupby('target_short').rmse.transform('mean')
mr=[];dr=[]
for c,s in g.groupby(ctx):
    q=s.pivot(index='descriptor_family',columns='model',values='rmse');assert q.shape==(6,10) and q.notna().all().all()
    for i,j in combinations(q.index,2):
        x=q.loc[i].to_numpy();y=q.loc[j].to_numpy();mr.append((*c,i,j,kendalltau(x,y,variant='b').statistic))
    for i,j in combinations(q.columns,2):
        x=q[i].to_numpy().copy();y=q[j].to_numpy().copy()
        if np.ptp(x)<1e-12:x[:]=x.mean()
        if np.ptp(y)<1e-12:y[:]=y.mean()
        dr.append((*c,i,j,kendalltau(x,y,variant='b').statistic))
md=pd.DataFrame(mr,columns=ctx+['descriptor_family_1','descriptor_family_2','kendall_tau_model_rankings']);dd=pd.DataFrame(dr,columns=ctx+['model_1','model_2','kendall_tau_descriptor_rankings'])
def compare_pairs(new,oldfile,pair,value):
    old=pd.read_csv(R/oldfile)
    def canon(x):
        z=x.copy();x1=z[pair[0]].copy();x2=z[pair[1]].copy();z[pair[0]]=np.where(x1<x2,x1,x2);z[pair[1]]=np.where(x1<x2,x2,x1);return z.set_index(ctx+pair)[value].sort_index()
    x,y=canon(new),canon(old);assert x.index.equals(y.index);assert np.allclose(x,y,atol=1e-12,rtol=0,equal_nan=True)
compare_pairs(md,'F4_S11_MODEL_KENDALL_1800.csv',['descriptor_family_1','descriptor_family_2'],'kendall_tau_model_rankings')
compare_pairs(dd,'F4_S12_DESCRIPTOR_KENDALL_5400_NA.csv',['model_1','model_2'],'kendall_tau_descriptor_rankings')
m=md.kendall_tau_model_rankings;d=dd.kendall_tau_descriptor_rankings;assert len(m)==1800 and m.notna().all() and len(d)==5400 and d.isna().sum()==1080
wm=g.sort_values(['rmse','model'],kind='mergesort').groupby(ctx+['descriptor_family']).first();wd=g.sort_values(['rmse','descriptor_family'],kind='mergesort').groupby(ctx+['model']).first();assert len(wm)==720 and len(wd)==1200
assert (wm.model=='RandomForest').sum()==554 and (wd.descriptor_family.str.startswith('D5_')).sum()==819
p=pd.read_csv(D/'historical_pairwise_overlap.csv.gz'); assert len(p)==637200
s=pd.read_csv(D/'historical_screening_7200.csv');assert len(s)==7200
fold=pd.read_csv(R/'D6_fold_diagnostics_30.csv'); n=fold.d6_selected_features.str.split(';').str.len();assert len(fold)==30 and n.value_counts().to_dict()=={8:29,9:1}; assert fold.loc[n==9,'seed'].iat[0]==42 and fold.loc[n==9,'split'].iat[0]=='topology_grouped'
source=ROOT/'src/mof_representation_audit_pipeline_h1_v001.py';sha=hashlib.sha256(source.read_bytes()).hexdigest();assert sha=='26b859b6075537b045d0d401667781e5d10df7d1708682233f246ab9df73b29b'
heat=g.groupby(['target_short','descriptor_family','model']).norm.mean();
res={'historical_robustness_cells_verified':len(rob_rows),'historical_rows':len(h),'updated_rows':len(g),'historical_type2_fractions':a.fraction.to_dict(),'historical_target_mean_normalized_rmse':h.groupby('target_short').norm.mean().to_dict(),'updated_target_mean_normalized_rmse':g.groupby('target_short').norm.mean().to_dict(),'model_tau_mean':float(m.mean()),'model_tau_median':float(m.median()),'model_tau_count':len(m),'descriptor_tau_count':len(d),'descriptor_tau_undefined':int(d.isna().sum()),'descriptor_tau_defined':int(d.notna().sum()),'RF_RMSE_wins':int((wm.model=='RandomForest').sum()),'D5_RMSE_wins':int(wd.descriptor_family.str.startswith('D5_').sum()),'historical_mean_cross_pipeline_jaccard':float(p.jaccard_overlap.mean()),'historical_mean_oracle_top5_jaccard':float(s.top_5pct_jaccard_vs_true_top.mean()),'pairwise_overlap_rows':len(p),'fig2_cells':len(heat),'fig2_values_outside_0p4_1p6':int(((heat<.4)|(heat>1.6)).sum()),'fig2_min':float(heat.min()),'fig2_max':float(heat.max()),'D6_eight_feature_contexts':int((n==8).sum()),'D6_nine_feature_contexts':int((n==9).sum()),'training_script_sha256':sha,'scope':'Score-level reproduction only; no model fitting, no material-level historical shortlist reconstruction.'}
assert round(res['historical_mean_cross_pipeline_jaccard'],3)==.312 and round(res['historical_mean_oracle_top5_jaccard'],3)==.291
(OUT/'headline_verification.json').write_text(json.dumps(res,indent=2)+'\n');a.to_csv(OUT/'historical_anova_recomputed.csv');md.to_csv(OUT/'model_tau_recomputed.csv',index=False);dd.to_csv(OUT/'descriptor_tau_recomputed.csv',index=False)
print(json.dumps(res,indent=2))
