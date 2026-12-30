"""Collect paired test results in CSV and Markdown without rerunning the models."""
from server_guard import server_only
if __name__ == "__main__":
    server_only()
from pathlib import Path
import argparse,csv,json,statistics as st
from math import isclose

HOME=Path(__file__).resolve().parent
PAPER={'PEMS04':{24:(31.36,19.07,12.44),36:(32.52,19.78,12.92),48:(33.23,20.27,13.35)},
       'PEMS08':{24:(25.31,14.73,9.84),36:(26.51,15.48,10.38),48:(27.49,16.35,10.98)}}

def read(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))

def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def bykey(rows,*names):
    return {tuple(row[n] for n in names):row for row in rows}

def collect(full_dir,unique_dir,split):
    info=json.loads((full_dir/'config.json').read_text())
    ds,h=info['dataset'],info['steps']
    meta=dict(dataset=ds,steps=h,seed=info['seed'],split=split)
    path=full_dir/split
    metrics=bykey(read(path/'metrics.csv'),'method','group')
    def get(group='all',method='model',key='MAE'):
        return float(metrics[method,group][key])
    api=read(path/'api.csv')[0]
    for k in ('MAE','RMSE','MAPE'):
        assert isclose(get(key=k),float(api[k]),rel_tol=1e-5)
    groups=['all','strict','others','trajectory']
    models=['model','drop_strict','downweight','strict_lookup','lag_week']
    rand=['random_'+str(i) for i in range(1,6)]
    day=bykey([v for v in read(path/'blocks.csv') if v['full']=='1'],'method','group','block')
    block_ids=[blk for m,g,blk in day if m=='model' and g=='others']
    steps=bykey(read(path/'horizons.csv'),'method','group','h')
    context=bykey(read(path/'contexts.csv'),'group','condition')
    train_log=read(full_dir/'epochs.csv')
    assert api['best_epoch']==min(train_log,key=lambda v:float(v['val_huber']))['epoch']
    r=dict(**meta,n_train=info['train_windows'],n_val=info['valid_windows'],n_test=int(api['windows']),
          params=info['n_params'],num_nodes=info['config']['num_nodes'],n_strict=len(info['strict']),
          distinct=info['trajectories'],epoch=len(train_log),best=int(api['best_epoch']),
          elapsed=sum(float(x['seconds']) for x in train_log),paper_MAE=PAPER[ds][h][1],
          MAE=get(),RMSE=get(key='RMSE'),MAPE=get(key='MAPE'),with_zero=get(key='MAE_with_zero'),
          strict=get('strict'),others=get('others'),group_weighted=get('trajectory'),
          strict_label_weight=get('strict',key='valid_weight')/get(key='valid_weight'),
          all_minus_others=get()-get('others'),pct_below_others=100*(1-get()/get('others')),
          group_minus_all=get('trajectory')-get(),lookup=get('all','strict_lookup'),lag_strict=get('strict','lag_week'),
          n_blocks=len(block_ids))
    assert isclose(r['MAE'],r['strict_label_weight']*r['strict']+(1-r['strict_label_weight'])*r['others'],abs_tol=1e-6)
    for q in ('past_match','future_match','future_other'):
        c=context['all',q]
        r[q+'_window_pct']=100*int(c['windows'])/int(c['total_windows'])
        r[q+'_MAE']=float(c['MAE'])
    r['retention']=100*int(context['strict','future_match']['windows'])/int(context['strict','future_match']['total_windows'])
    for method in ('drop_strict','downweight'):
        r[method+'_dMAE']=get('others',method)-get('others')
        r[method+'_shift']=get('others',method,'mean_abs_shift')
        r[method+'_days_improve']=sum(float(day[method,'others',t]['dMAE'])<0 for t in block_ids)
    contrast=[get('others',m)-get('others') for m in rand]
    r.update(random_dMAE=st.mean(contrast),random_min=min(contrast),random_max=max(contrast),
             random_shift=st.mean(get('others',m,'mean_abs_shift') for m in rand))
    for field in ('unique_best','unique_stop','unique_MAE','unique_others','unique_strict','unique_group_weighted','unique_dMAE','unique_days_improve'):
        r[field]=''
    if unique_dir and (unique_dir/split/'metrics.csv').exists():
        cmp=bykey(read(unique_dir/split/'metrics.csv'),'method','group')
        ulog=read(unique_dir/'epochs.csv')
        assert cmp['model','others']['best_epoch']==min(ulog,key=lambda v:float(v['val_huber']))['epoch']
        for k in groups:
            assert cmp['model',k]['valid_weight']==metrics['model',k]['valid_weight']
        uday=bykey(read(unique_dir/split/'blocks.csv'),'method','group','block')
        r.update(unique_best=int(cmp['model','others']['best_epoch']),unique_stop=len(ulog),
                 unique_MAE=float(cmp['model','all']['MAE']),unique_others=float(cmp['model','others']['MAE']),
                 unique_strict=float(cmp['model','strict']['MAE']),unique_group_weighted=float(cmp['model','trajectory']['MAE']),
                 unique_days_improve=sum(float(uday['model','others',t]['MAE'])<float(day['model','others',t]['MAE']) for t in block_ids))
        r['unique_dMAE']=r['unique_others']-r['others']
    curves=[]
    for j in map(str,range(1,h+1)):
        def val(g,m='model'):
            return float(steps[m,g,j]['MAE'])
        curves.append(dict(**meta,h=int(j),minutes=5*int(j),all=val('all'),strict=val('strict'),others=val('others'),
            drop_dMAE=val('others','drop_strict')-val('others'),
            random_dMAE=st.mean(val('others',m) for m in rand)-val('others')))
    return r,curves

def markdown(rows):
    a=['# VisiFold 在 PEMS04、PEMS08 上的复现与重复数据对照','',
       '主指标为原始流量的全窗 MAE，忽略零标签。R 表示仅用训练期定义的严格重复组，U 表示其余站点。所有差异均在同一时间边界和同一预测窗口上计算。','',
       '## 官方模型','',
       '| 数据 | 步数 | 种子 | 最优轮 / 停止轮 | 测试窗 | 论文 MAE | 本地 MAE | RMSE | MAPE |',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x in rows:
        a.append('| {dataset} | {steps} | {seed} | {best} / {epoch} | {n_test} | {paper_MAE:.2f} | {MAE:.3f} | {RMSE:.3f} | {MAPE:.2f}% |'.format(**x))
    a+=['','[原文表 II、VIII](https://arxiv.org/html/2603.11816v1)给出全窗对照。按[固定版官方配置](https://github.com/PlanckChang/VisiFold/blob/cc035f7e803ca793b132bec3a834e8e2b39a9f99/model/config.yaml)训练。PEMS08 的 24 步遮挡率按代码使用 0.3，论文表 VIII 为 0.2。','',
        '## 评分中重复轨迹的影响','',
        '| 数据 | 步数 | R 站点 | R 有效标签权重 | R 的 MAE | U 的 MAE | 全体比 U 低 | 不同轨迹等权 MAE |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for x in rows:
        a.append('| {dataset} | {steps} | {n_strict} / {num_nodes} | {strict_label_weight:.2%} | {strict:.3f} | {others:.3f} | {pct_below_others:.2f}% | {group_weighted:.3f} |'.format(**x))
    a+=['','全体 MAE 是 R 和 U 误差按非零标签数量加权的平均值。最后一列中，训练轨迹相同的 m 个站点各按 1/m 计权。改变评分只说明样本构成对指标的影响，不能说明删掉重复数据后模型会进步。','',
        '## 推理时屏蔽信息来源','',
        '冻结原模型，保持 U 站点的自身输入和预测目标不变。下表为相对于原始 U 的 MAE 差，正数表示误差增加。随机对照共 5 组，每次移除同等数量的 U 来源，保留每个查询自身。','',
        '| 数据 | 步数 | 屏蔽 R | 随机移除均值 [最小, 最大] | 按轨迹降权 | 屏蔽 R 后预测值平均绝对改变量 |',
        '|---|---:|---:|---:|---:|---:|']
    for x in rows:
        a.append('| {dataset} | {steps} | {drop_strict_dMAE:+.4f} | {random_dMAE:+.4f} [{random_min:+.4f}, {random_max:+.4f}] | {downweight_dMAE:+.4f} | {drop_strict_shift:.4f} |'.format(**x))
    paired=[x for x in rows if x['unique_best']!='']
    if paired:
        a+=['','## 改变重复轨迹训练权重','',
            '同种子重训，按上游的验证损失选择最佳轮次。对每个可见站点的监督损失乘以 1/m，在批内重新归一化。所有站点仍参与跨站交互。两次早停时刻可不同。','',
            '| 数据 | 步数 | 重训最优轮 / 停止轮 | 重训全体 | 重训 R | 重训 U | U 变化量 | U 改善的完整 24 小时块 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
        for x in paired:
            a.append('| {dataset} | {steps} | {unique_best} / {unique_stop} | {unique_MAE:.3f} | {unique_strict:.3f} | {unique_others:.3f} | {unique_dMAE:+.4f} | {unique_days_improve} / {n_blocks} |'.format(**x))
    a+=['','## 每个站点窗口与上周的匹配情况','',
        '| 数据 | 步数 | R 目标仍匹配 | 全部目标匹配 | 匹配 MAE | 不匹配 MAE | 仅对 R 查训练周表后的全体 MAE |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for x in rows:
        a.append('| {dataset} | {steps} | {retention:.2f}% | {future_match_window_pct:.2f}% | {future_match_MAE:.3f} | {future_other_MAE:.3f} | {lookup:.3f} |'.format(**x))
    a+=['','“目标匹配”仅作事后描述，判定时比较该站整个目标窗的流量、占有率与速度是否逐项等于上周。查表对照只对训练期已经识别的 R 站应用训练段最后一周模板，完全不改变 U。','',
        '## 解释边界','',
        '这份结果不能证明各站点发生过插补，也不能将 U 当成真实观测标签。输入与目标窗重叠，不能把每个窗口视作独立重复试验。随机来源对照只匹配数量。训练权重对照同时受优化过程和早停轮次影响。优先查看逐目标日、逐步和逐站结果，跨站点难度差异也可能来自流量水平或路段本身。','',
        '[汇总数据](summary.csv) · [逐步曲线数据](by_step.csv) · [实验口径](../PROTOCOL.md)']
    return '\n'.join(a)+'\n'

def main(args):
    out=args.report
    out.mkdir(parents=True,exist_ok=True)
    schedules=sorted(args.runs.glob('*_full'))
    results=[]; curves=[]
    for base in schedules:
        if not (base/'test'/'metrics.csv').exists():continue
        other=base.with_name(base.name[:-4]+'unique')
        row,ss=collect(base,other,'test')
        results.append(row);curves.extend(ss)
    if not results:raise RuntimeError('No completed test evaluations found')
    write(out/'summary.csv',results)
    write(out/'by_step.csv',curves)
    (out/'RESULTS.md').write_text(markdown(results))
    print(markdown(results))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--runs',type=Path,default=HOME/'runs')
    p.add_argument('--report',type=Path,default=HOME/'results')
    main(p.parse_args())
