"""Copy original figure assets and generate compact tables from archived metrics."""
from pathlib import Path
import shutil
import pandas as pd
from PIL import Image

here = Path(__file__).resolve().parent
root = here.parents[1]
template = Path('D:/OneDrive/B_Master/BKU_Master/261_CO5177_Programming foundation for DA and Viz_Le Thanh Sach/CO5177_DataVisualization_Assignment/reports')
(here/'images').mkdir(exist_ok=True)
shutil.copy2(template/'assets/hcmut-logo.png', here/'images/hcmut-logo.png')
for source, dest in [
 ('explain-4/plots/bar_grouped_gbdt.png','importance.png'),
 ('explain-4/plots/waterfall_gbdt_gbdt_neg_logistic_pos_0_row47.png','waterfall.png'),
 ('reproduce_shap_v2-6/plots/figure3.png','reproduction.png'),
 ('analysis-7/plots/dependence.png','dependence.png')]:
    shutil.copy2(root/'results'/source, here/'images'/dest)
im = Image.open(here/'images/dependence.png')
w, h = im.size
im.crop((0, 0, w//2, h)).save(here/'images/dependence-top.png')
im.crop((w//2, 0, w, h)).save(here/'images/dependence-bottom.png')

models = [('L1','tuning_logistic_l1-3'),('L2','tuning_logistic_l2-3'),('Elastic Net','tuning_logistic_elasticnet-3'),('GBDT','tuning_gbdt-3'),('EBM GAM*','tuning_ebm_gam-7'),('EBM GA2M*','tuning_ebm_ga2m-7')]
rows=[]
for label, folder in models:
    df=pd.read_csv(root/'results'/folder/'test_metrics.csv')
    vals=[]
    for m in ['roc_auc','average_precision','f1','log_loss']:
        std=df[m].std(ddof=1)
        mant, exp=f'{std:.1e}'.split('e')
        vals.append(r'\makecell{' + f'{df[m].mean():.5f}' + r'\\{\scriptsize $\pm ' + mant + r'\times10^{' + str(int(exp)) + r'}$}}')
    rows.append(label+' & '+' & '.join(vals)+r' \\')
(here/'performance.tex').write_text('\n'.join(rows),encoding='utf-8')
rows=[]
for label,folder in models:
    df=pd.read_csv(root/'results'/folder/'test_metrics.csv'); r=df.iloc[0]
    desc = '81 hệ số + 1 intercept' if 'n_coef' in df else (f'{int(r.n_trees)} cây; {int(r.n_nodes)} nút' if 'n_trees' in df else f'{int(r.n_terms)} term; {int(r.n_term_scores)} điểm term')
    rows.append(f'{label} & {df.tuning_seconds.mean():.1f} & {df.refit_seconds.mean():.1f} & {desc}'+r' \\')
(here/'cost.tex').write_text('\n'.join(rows),encoding='utf-8')
print('Prepared logo, archived figures, and generated tables.')
