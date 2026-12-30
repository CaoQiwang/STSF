"""Aggregate only completed trials. Keep VisiFold reference rows separate from the new run count."""
from shared import *
import fcntl
from audit import audit_rows

KEYS=('MAE','RMSE','MAPE','R','U','trajectory')

def collect():
    status=OUT/'control/current'
    current=status.read_text().strip() if status.is_file() else ''
    rows=[];expected=[]
    for h in HORIZONS:
        scheduled=MODELS+('VisiFold',) if h==96 else MODELS
        for m in scheduled:
            for ds in DATASETS:
                p=runpath(ds,h,m)
                tag=f'{ds}_{h}_{m}'
                if (p/'result.json').is_file():
                    state='done'
                    result=json.loads((p/'result.json').read_text())
                    assert (result['dataset'],result['H'],result['model'])==(ds,h,m)
                    rows.append(result)
                elif (OUT/'control'/f'{tag}.fail').exists():
                    state='failed'
                elif tag==current:
                    state='running'
                else:
                    state='pending'
                expected.append(dict(dataset=ds,H=h,model=m,state=state))
    return rows,expected

def comparison(rows):
    result=[]
    for ds in DATASETS:
        old=read(PREV/'results'/f'{ds}_official.csv')
        for h in HORIZONS:
            for a in old:
                if h==96 or int(a['steps'])!=h or a['split']!='test' or int(a['seed'])!=SEED:continue
                vals=[float(a[x]) for x in ('MAE','RMSE','MAPE','strict','others','group_weighted')]
                result.append(dict(dataset=ds,H=h,model='VisiFold',seed=SEED,windows=int(a['n_test']),
                    best_epoch=int(a['best']),epochs=int(a['epoch']),**dict(zip(KEYS,vals))))
            for r in rows:
                if (r['dataset'],r['H'])!=(ds,h):continue
                tag=r['model']
                selection=json.loads((runpath(ds,h,tag)/'selected.json').read_text())
                result.append(dict(dataset=ds,H=h,model=tag,seed=SEED,windows=r['windows'],
                    best_epoch=r['best_epoch'] or '',epochs=selection.get('epochs',''),**{k:r[k] for k in KEYS}))
    return result

def render(rows,expected,combined):
    failed=[a for a in expected if a['state']=='failed']
    running=[a for a in expected if a['state']=='running']
    cap=[a for a in combined if a['model']!='VisiFold' and a['epochs']==60 and a['best_epoch']>=58]
    def label(a):return f"{a['dataset']} {a['H']} 步 {a['model']}"
    stamp=datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    md=['# PEMS04 和 PEMS08 基线对比','',f'截至北京时间 {stamp}，已完成 **{len(rows)} / {len(expected)}** 组，失败 {len(failed)} 组。本轮包含 42 组基线和 2 组 VisiFold 96 步实验。另列 4 组已有的 VisiFold 24、48 步结果。','']
    if running:md+=[f'记录更新时正在运行 {label(running[0])}。','']
    if failed:md+=['以下任务未计入结果，请查看对应日志。','',*['- '+label(a) for a in failed],'']
    md+=['[预测结果总表](PEMS_COMPARISON.md) · [对照表 CSV](comparison.csv) · [逐项状态](tasks.csv) · [新实验汇总](summary.csv) · [分组指标](metrics.csv) · [逐步误差](horizons.csv) · [一致性核对](audit.csv) · [实验说明](../../../base/visifold_benchmark/README.md)','',
        '按时间顺序 60% / 20% / 20% 划分，每段内独立滑窗，步幅 1。输入、输出等长。表中每项误差覆盖所有预测步和所有测试窗口。MAE 和 RMSE 为原尺度，MAPE 为百分数。仅测试指标屏蔽零标签。','',
        '神经模型按验证集 Huber 损失选轮次，种子为 42。新增神经基线最多训练 60 轮，连续 10 轮未改善则早停。VisiFold 沿用原训练预算。表中的轮次为最佳轮 / 实际轮数。','',
        'R 列为训练期从第 8 天起三通道逐点等于上周的站点 MAE，U 列为其余站点 MAE。轨迹等权 MAE 让训练期轨迹完全相同的一组站点合计占一份权重。','']
    if cap:md+=['以下组合在最后三轮才取到最低验证损失，仍可能受轮数上限影响。','',*['- '+label(a) for a in cap],'']
    for ds in DATASETS:
        for h in HORIZONS:
            md+=[f'## {ds} · {h} → {h}','','| 模型 | 测试窗 | 轮次 | MAE | RMSE | MAPE (%) | R | U | 轨迹等权 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
            for r in combined:
                if (r['dataset'],r['H'])!=(ds,h):continue
                name={'STGCN':'STGCN（多步头）','ARIMA':'ARIMA(1,1,1)','VisiFold':'VisiFold（已复现）'}.get(r['model'],r['model'])
                ep=f"{r['best_epoch']}/{r['epochs']}" if r['best_epoch'] else '—'
                md.append(f"| {name} | {r['windows']} | {ep} | "+' | '.join(f"{r[x]:.3f}" for x in KEYS)+' |')
            if h==96:md+=['','VisiFold 的 96 步实验从头训练，沿用对应数据集的 48 步超参数。旧探索组跳过了前 2,020 个训练起点，其分数未计入本表。']
            md+=['']
    return '\n'.join(md)+'\n'

def overview(expected,combined):
    """Single wide Markdown table. Keep the ongoing queue visible without inventing scores."""
    stamp=datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
    states={(t['dataset'],t['H'],t['model']):t['state'] for t in expected}
    results={(r['dataset'],r['H'],r['model']):r for r in combined}
    labels={'pending':'排队中','running':'训练中','failed':'失败'}
    done=sum(s=='done' for s in states.values())
    counts='、'.join(f"{list(states.values()).count(s)} 组{lab}" for s,lab in labels.items() if s in states.values())
    suffix=f'。另有{counts}' if counts else ''
    md=['# PEMS04 与 PEMS08 预测结果总表','',
        f'截至北京时间 {stamp}，**{done} / {len(expected)}** 组实验已完成并通过核对{suffix}。本轮包含 42 组基线和 2 组 VisiFold 96 步实验，另列 4 组已有的 VisiFold 24、48 步结果。','',
        '各指标均为完整预测窗口的测试误差，越低越好。**粗体**表示同一数据集、同一步长下已完成实验的最低值。','',
        '| 预测步数 | 模型 | PEMS04 MAE | PEMS04 RMSE | PEMS04 MAPE (%) | PEMS08 MAE | PEMS08 RMSE | PEMS08 MAPE (%) |',
        '|:---:|:---|---:|---:|---:|---:|---:|---:|']
    for h in HORIZONS:
        for m in MODELS+('VisiFold',):
            fields=[f'**{h}**' if m==MODELS[0] else str(h),'ARIMA(1,1,1)' if m=='ARIMA' else m]
            for ds in DATASETS:
                key=(ds,h,m)
                r=results.get(key)
                if r is None:
                    fields.extend([labels.get(states.get(key),'无记录'),'—','—'])
                    continue
                peers=[x for x in combined if (x['dataset'],x['H'])==(ds,h)]
                for col in KEYS[:3]:
                    score=f'{r[col]:.3f}'
                    fields.append(f'**{score}**' if r[col]==min(x[col] for x in peers) else score)
            md.append('| '+' | '.join(fields)+' |')
    md+=['','**读表说明**','',
        '- 每步为 5 分钟，输入与预测等长。24、48、96 步分别对应 2、4、8 小时。',
        '- 数据按时间顺序划分为 60% 训练、20% 验证、20% 测试。MAE 和 RMSE 使用原始流量单位，MAPE 使用百分数，三项均忽略零流量标签。',
        '- 种子为 42。STGCN 使用直接多步输出头。新增神经基线最多训练 60 轮，VisiFold 沿用各自的训练预算。',
        '- VisiFold 的 96 步实验沿用各数据集的 48 步超参数，使用全部训练起点从头训练。旧探索组少用 2,020 个起点，未纳入本表。','',
        '[完整指标 CSV](comparison.csv) · [分组结果与训练轮次](REPORT.md) · [任务进度](tasks.csv) · [实验协议](../../../base/visifold_benchmark/README.md)']
    return '\n'.join(md)+'\n'

def generate(*, release=False):
    prepare()
    with (OUT/'control/report.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        rows,expected=collect()
        verified=audit_rows(rows)
        combined=comparison(rows)
        target=OUT/'results'
        csv_out(target/'summary.csv',rows)
        csv_out(target/'tasks.csv',expected)
        csv_out(target/'comparison.csv',combined)
        if rows:
            for suffix in ('metrics','horizons'):
                data=[]
                for r in rows:data+=read(runpath(r['dataset'],r['H'],r['model'])/(suffix+'.csv'))
                csv_out(target/(suffix+'.csv'),data)
        tmp=target/'REPORT.part'
        tmp.write_text(render(rows,expected,combined))
        os.replace(tmp,target/'REPORT.md')
        tmp=target/'PEMS_COMPARISON.part'
        tmp.write_text(overview(expected,combined))
        os.replace(tmp,target/'PEMS_COMPARISON.md')
        log('REPORT',len(rows),len(expected))
        if release and (OUT/'control'/'cleanup_after_test.enabled').is_file():
            from cleanup import cleanup
            try:
                cleanup(verified,apply=True)
            except OSError as err:
                log('Checkpoint cleanup deferred',err)

if __name__=='__main__':
    # The queue calls this after the training process exits and creates its done marker.
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--report-only',action='store_true',help='Skip checkpoint cleanup')
    generate(release=not parser.parse_args().report_only)
