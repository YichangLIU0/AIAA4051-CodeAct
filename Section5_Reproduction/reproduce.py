# 第五章复算入口。校验输入，读取逐题记录，统计成功率和成本，生成配对分析及回放结果。
from pathlib import Path
import csv,json,hashlib,collections,sys
from feedback import visible_feedback
from replay import replay
import numpy as np

if not __debug__:
    raise RuntimeError("Run without Python -O to enable validation")
root=Path(__file__).resolve().parent
out=root/'results'
out.mkdir(exist_ok=True)
def read(f):
    return json.loads(f.read_bytes())
def save(name,rows):
    with (out/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

for line in (root/'SHA256SUMS').read_text().splitlines():
    sha,name=line.split('  ',1)
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha,name
print('Input checksums OK',flush=True)
# 这里的 D 是主 DEV 数据集的缩写。论文方法 D 复用 B，不新增运行记录。
E,D,L,S='main_EVAL','main_DEV','ablation_DEV','extended_DEV'
C='C_REF'
# 这些是报告中的正确数，用来核对复算结果。每条记录的正确性来自 offline_score.json。
expected={E:{'A':57,'B':66,C:71},D:{'A':10,'B':42,C:41},
          L:{'B':39,C:42,C+'_SINGLE_LINE':39,C+'_UNNUMBERED':42,C+'_NO_SHORTER_RULE':42},
          S:{'B':36,C:38}}
runs={}
tr={}
configs={}
with (root/'index.csv').open() as f:
    for row in csv.DictReader(f):
        g,m,i=row['study'],row['method'],int(row['repeat'])
        path=root/row['path']
        base=path.parents[1]
        if base not in configs:
            configs[base]=read(base/'runtime_settings.json')
        settings=configs[base]
        seed=settings['model']['seed']
        temp=settings['backend_options']['vllm']['temperature']
        assert (seed,temp)==((4050+i,.7) if g==S else (4051,0))
        if g==S: assert row['job']=='991437'
        p=read(path/'prediction.json')
        o=read(path/'offline_score.json')
        t=p['task_id']
        # 同一题会在不同实验、方法和轮次中重复出现，用四个字段共同标识一次运行。
        k=g,m,i,t
        assert k not in runs and m in expected[g] and t==o['task_id'] and p['condition']==m
        trace=list(map(json.loads,(path/'trajectory.jsonl').read_bytes().splitlines()))
        assert len(trace)==p['model_calls'],k
        # 把各轮 API 用量相加，核对单题总量，失败任务消耗的 token 也计入成本。
        for field,key in [('input_tokens','prompt_tokens'),('output_tokens','completion_tokens')]:
            assert p[field]==sum(x['api']['usage'][key] for x in trace),k
        tr[k]=trace
        runs[k]=dict(**row,seed=seed,temperature=temp,task=t,category=t.split('/')[0],
                     correct=int(o['success']),answer=o['prediction'],reference=o['reference_answer'],
                     tokens=p['input_tokens']+p['output_tokens'],
                     **{h:p[h] for h in ['input_tokens','output_tokens','model_calls','tool_calls','wall_seconds','end_reason']})
assert len(runs)==691
save('runs',list(runs.values()))
def subset(g,m,i=None):
    return [v for (study,method,r,t),v in runs.items() if g==study and method==m and (i is None or i==r)]
def stats(rows):
    n=len(rows)
    sums={k:sum(r[k] for r in rows) for k in ['correct','tokens','input_tokens','output_tokens','model_calls','tool_calls','wall_seconds']}
    return dict(n=n,**sums,accuracy_pct=100*sums['correct']/n,tokens_per_success=sums['tokens']/sums['correct'] if sums['correct'] else '',
                **{'mean_'+k:x/n for k,x in sums.items() if k!='correct'})
summary=[]; categories=[]; totals={}
for g,methods in expected.items():
    for m,correct in methods.items():
        rows=subset(g,m)
        s=totals[g,m]=stats(rows)
        assert s['correct']==correct,(g,m,s)
        summary.append(dict(study=g,method=m,repeat='all',**s))
        for i in range(1,2 if g==D and m=='A' else 4):
            part=subset(g,m,i)
            assert {x['task'] for x in part}=={x['task'] for x in subset(E if g==E else D,'B',1)}
            summary.append(dict(study=g,method=m,repeat=i,**stats(part)))
        for cat in sorted(set(x['category'] for x in rows)):
            categories.append(dict(study=g,method=m,category=cat,**stats([x for x in rows if x['category']==cat])))
save('summary',summary)
save('categories',categories)
def change(x,y):return 100*(y/x-1)
# 比较 B 和 C 时，先汇总所有运行的 token，再计算 100 × (1 − C/B)。逐题百分比的平均值可能不同。
def compare(x,y):
    return dict(saved=x['tokens']-y['tokens'],savings_pct=-change(x['tokens'],y['tokens']),
                gain_pp=y['accuracy_pct']-x['accuracy_pct'],time_change_pct=change(x['mean_wall_seconds'],y['mean_wall_seconds']),
                tokens_per_success_change_pct=change(x['tokens_per_success'],y['tokens_per_success']))
report={}
for g,pct in zip([E,D,L,S],[15.25,18.81,21.06,13.95]):
    x,y=totals[g,'B'],totals[g,C]
    result=report[g]=compare(x,y)
    assert round(result['savings_pct'],2)==pct
    print(g,x['tokens'],y['tokens'],round(result['savings_pct'],2),flush=True)
report['EVAL A to B']=compare(totals[E,'A'],totals[E,'B'])
report['input_share_pct']=100*(totals[E,'B']['input_tokens']-totals[E,C]['input_tokens'])/report[E]['saved']
report['ablation_change_pct']={m:change(totals[L,C]['tokens'],totals[L,m]['tokens']) for m in expected[L]}
report['component_per_repeat']={m:{k:v/3 for k,v in totals[L,m].items() if k in ('correct','tokens','input_tokens','output_tokens','model_calls','tool_calls','wall_seconds')} for m in expected[L]}
extended=[]
for i in range(1,4):
    x,y=[stats(subset(S,m,i)) for m in ('B',C)]
    extended.append(dict(seed=4050+i,B_correct=x['correct'],C_correct=y['correct'],B_tokens=x['tokens'],C_tokens=y['tokens'],**compare(x,y)))
save('extended',extended)
assert [(r['B_tokens'],r['C_tokens']) for r in extended]==[(172181,142502),(189255,157969),(176197,162146)]
tasks=sorted({x['task'] for x in subset(E,C)})
def vec(m,k):return np.array([sum(r[k] for r in subset(E,m) if r['task']==t) for t in tasks])
b,c=[vec(m,'tokens') for m in ('B',C)]
delta=vec(C,'correct')-vec('B','correct')
# 以题目为单位有放回抽样 10,000 次。每次抽取 27 题，每题保留 B 和 C 的三轮配对记录。
ix=np.random.default_rng(4051).integers(0,27,(10000,27))
report['bootstrap_95']={'accuracy_pp':np.percentile(100*delta[ix].sum(1)/81,[2.5,97.5]).tolist(),
    'savings_pct':np.percentile(100*(1-c[ix].sum(1)/b[ix].sum(1)),[2.5,97.5]).tolist()}
# 逐次移除一道题的三轮数据，剩余 78 次运行，用于检查结论是否过度依赖单道题。
save('tasks',[dict(task=t,B=b[j],C=c[j],saved_pct=100*(1-c[j]/b[j]),extra_success=delta[j],
                   leave_out_savings_pct=100*(1-(sum(c)-c[j])/(sum(b)-b[j])),leave_out_gain_pp=100*(sum(delta)-delta[j])/78) for j,t in enumerate(tasks)])
report['cost_lower_equal_higher']=[int(sum(q)) for q in (c<b,c==b,c>b)]
report['category_contributions']={}
for cat in set(t.split('/')[0] for t in tasks):
    saved=int(sum(b[j]-c[j] for j,t in enumerate(tasks) if t.split('/')[0]==cat))
    report['category_contributions'][cat]=[saved,100*saved/int(sum(b-c))]

def fb(x):
    return x.get('model_visible_feedback') or ''
def act(x):
    return x['parsed']['type'],x['parsed']['content'].strip()
def first(a,b,fn):
    return next((i for i,(x,y) in enumerate(zip(a,b),1) if fn(x)!=fn(y)),None)
def codes(a):
    return [act(x) for x in a if act(x)[0]=='action']
changes=[]
for m,(feedback,code) in {'B':(30,21),C+'_SINGLE_LINE':(18,12),C+'_UNNUMBERED':(30,12),C+'_NO_SHORTER_RULE':(27,6)}.items():
    stat=collections.Counter()
    for x in subset(L,m):
        i,t=int(x['repeat']),x['task']
        a,b=tr[L,C,i,t],tr[L,m,i,t]
        j=first(a,b,fb)
        if j:
            assert list(map(act,a[:j]))==list(map(act,b[:j]))
            assert a[j-1]['original_feedback']==b[j-1]['original_feedback']
            stat.update(feedback=1,next_action=int(act(a[j])!=act(b[j])),later_code=int(codes(a[j:])!=codes(b[j:])))
    assert (stat['feedback'],stat['next_action'],stat['later_code'])==(feedback,0,code)
    changes.append(dict(variant=m,**stat))
save('behavior',changes)
# 按题目与轮次配对，记录反馈和动作首次分歧的位置。时间先后本身不能证明因果关系。
pairs=[]; cases=[]; multi=[]
for x in subset(E,'B'):
    i,t=int(x['repeat']),x['task']
    y=runs[E,C,i,t]
    a,b=tr[E,'B',i,t],tr[E,C,i,t]
    if any('[Python output lines ' in fb(j) for j in b):
        multi.append(t)
    pair=dict(task=t,repeat=i,B_correct=x['correct'],C_correct=y['correct'],B_answer=x['answer'],C_answer=y['answer'],
              B_tokens=x['tokens'],C_tokens=y['tokens'],first_feedback=first(a,b,fb),first_action=first(a,b,act),
              B_path=x['path'],C_path=y['path'])
    pairs.append(pair)
    if (int(Path(x['path']).parent.name[-2:]),i) in [(11,1),(9,3),(16,3),(26,1),(25,1),(1,1)]:
        cases.append(pair)
assert len(cases)==6 and len(multi)==33 and all(t.startswith('web_browsing/') for t in multi)
save('cases',cases)
save('pairs',pairs)
report['multiline_runs']=len(multi)
report['pair_success_BC']=dict(collections.Counter(str(p['B_correct'])+str(p['C_correct']) for p in pairs))
sessions=[]
for base in configs:
    if (base/'gpu.txt').is_file():
        log=(base/'server.log').read_text(encoding='utf8',errors='replace')
        gpu=(base/'gpu.txt').read_text()
        assert 'A40' in gpu and '7.99 GiB' in log and '30.96 GiB' in log
        sessions.append(base.relative_to(root).as_posix())
assert len(sessions)==6
report['sessions_A40_load_7.99_KV_available_30.96_GiB']=sessions
report['fixed_action_replay']=replay(root,((configs[(root/v['path']).parents[1]],tr[k]) for k,v in runs.items() if k[:2]==(E,C)))
(out/'metrics.json').write_text(json.dumps(report,indent=2,sort_keys=True),encoding='utf8')
print('Verified 691 runs and 532 prompts. Results in',out)
