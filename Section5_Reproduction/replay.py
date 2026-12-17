# 固定 C_REF 的动作序列，重建 B 和 C_REF 的模型输入，估算仅改变反馈格式能节省多少输入 token。
import re
from collections import Counter
from tokenizers import Tokenizer
from jinja2 import Environment
from feedback import visible_feedback

def replay(root, records):
    p=root/'tokenizer'
    tok=Tokenizer.from_file(str(p/'tokenizer.json'))
    tmpl=Environment(trim_blocks=True,lstrip_blocks=True).from_string((p/'chat_template.jinja').read_text(encoding='utf8'))
    def nt(s):
        return len(tok.encode(s,add_special_tokens=False).ids)
    def prompt(messages):
        return nt(tmpl.render(messages=messages,enable_thinking=False,add_generation_prompt=True))
    count=Counter()
    for settings,trajectory in records:
        # 每题单独记录有差异的消息位置，值依次为实际 C 反馈与重建的 B 反馈。
        history={}
        for j in trajectory:
            msg=j['model_input']
            assert all(msg[i]['content']==pair[0] for i,pair in history.items())
            n=prompt(msg)
            # 用相同聊天模板和分词器重算输入长度，必须与该轮 API 返回的用量一致。
            assert n==j['api']['usage']['prompt_tokens']
            # 仅替换历史反馈，保留 C 实际生成的全部动作。因此这里无法推断 B 会选择什么动作。
            alt=[dict(m,content=history[i][1]) if i in history else m for i,m in enumerate(msg)]
            count.update(c=n,b=prompt(alt),calls=1)
            if 'original_feedback' not in j:
                continue
            orig,events=j['original_feedback'],j['tool_calls']
            b,c=[visible_feedback(orig,events,k,settings) for k in ('B','C_REF')]
            assert c==j['model_visible_feedback']
            if events:
                count.update(bfb=nt(b),cfb=nt(c),messages=1,changed=int(c!=b))
            for i,e in enumerate(events,1):
                if e['status']!='returned':
                    continue
                count['returns']+=1
                m=re.search(r'^\['+str(i)+r'\] .*? \[returned\] -> (\[Python output lines? [0-9-]+\])',c,re.M)
                val=e['return_value']
                marker=settings['truncation_marker']
                lines=orig[:-len(marker)].split('\n')[:-1] if orig.endswith(marker) else orig.split('\n')
                candidates=[]
                for candidate in ([repr(val),val] if isinstance(val,str) else [repr(val)]):
                    ll=candidate.split('\n')
                    for start in range(len(lines)-len(ll)+1):
                        end=start+len(ll)
                        if lines[start:end]==ll:
                            candidates.append('[Python output '+(f'line {end}' if len(ll)==1 else f'lines {start+1}-{end}')+']')
                            break
                # 单独计算被字符规则拦下的引用要用多少 token，检查字符更短与 token 更少是否一致。
                if candidates and not m:
                    marker=min(candidates,key=len)
                    assert len(marker)>=len(repr(val))
                    diff=nt(marker)-nt(repr(val))
                    count.update(blocked=1,more=int(diff>0),same=int(diff==0),less=int(diff<0))
                if m:
                    diff=nt(repr(val))-nt(m[1])
                    count.update(markers=1,diff=diff,increase=int(diff<0),equal=int(diff==0))
            if b!=c:
                # 当前输入后先追加模型回复，再追加反馈，所以反馈的位置是 len(msg) + 1。
                history[len(msg)+1]=(c,b)
    assert (count['calls'],count['b'],count['c'],count['markers'],count['returns'])==(532,903788,810385,241,558)
    assert (count['messages'],count['bfb'],count['cfb'],count['blocked'],count['more'],count['same'],count['less'])==(424,78578,57458,155,125,16,14)
    # 反馈单独分词与整段提示词分词的分母不同。两项都不包含模型生成成本。
    count['feedback_savings_pct']=100*(1-count['cfb']/count['bfb'])
    count['prompt_savings_pct']=100*(1-count['c']/count['b'])
    count['mean_marker_savings']=count['diff']/count['markers']
    return dict(count)
