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
        history={}
        for j in trajectory:
            msg=j['model_input']
            assert all(msg[i]['content']==pair[0] for i,pair in history.items())
            n=prompt(msg)
            assert n==j['api']['usage']['prompt_tokens']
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
                if candidates and not m:
                    marker=min(candidates,key=len)
                    assert len(marker)>=len(repr(val))
                    diff=nt(marker)-nt(repr(val))
                    count.update(blocked=1,more=int(diff>0),same=int(diff==0),less=int(diff<0))
                if m:
                    diff=nt(repr(val))-nt(m[1])
                    count.update(markers=1,diff=diff,increase=int(diff<0),equal=int(diff==0))
            if b!=c:
                history[len(msg)+1]=(c,b)
    assert (count['calls'],count['b'],count['c'],count['markers'],count['returns'])==(532,903788,810385,241,558)
    assert (count['messages'],count['bfb'],count['cfb'],count['blocked'],count['more'],count['same'],count['less'])==(424,78578,57458,155,125,16,14)
    count['feedback_savings_pct']=100*(1-count['cfb']/count['bfb'])
    count['prompt_savings_pct']=100*(1-count['c']/count['b'])
    count['mean_marker_savings']=count['diff']/count['markers']
    return dict(count)
