import json, urllib.request
BASE='http://127.0.0.1:7799'

def get(path):
    with urllib.request.urlopen(BASE+path) as r:
        return json.load(r)

def post(path, obj):
    data=json.dumps(obj,ensure_ascii=False).encode('utf-8')
    req=urllib.request.Request(BASE+path,data=data,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req) as r:
        return json.load(r)

st=get('/api/state')
g=st['gallery']
by={}
for x in g:
    by.setdefault(x['labelName'],[]).append(x)
used=[]
for i,name in enumerate(st['classes']):
    if len(by.get(name,[]))>=7 and len(used)<3:
        used.append(name)
print('used',used)
support=[ [x['id'] for x in by[name][:5]] for name in used]
query=[x['id'] for name in used for x in by[name][5:7]]
print('support',support,'query',query)
r=post('/api/predict',{'model':'ours','support':support,'query':query,'calib':{'on':True,'alpha':0.4,'beta':0.3},'pau':{'on':True,'iters':2,'lambda':0.4}})
print('latency',r.get('latencyMs'),'drift',r.get('drift'))
for i,(q,x) in enumerate(zip(r['queries'],query)):
    print(i,x,q['pred'],used[q['pred']],round(q['confidence'],4),[round(p,3) for p in q['probs']])
q0=r['queries'][0]
pred=used[q0['pred']]
for claim in [f'该样本最可能是{pred}。', f'该样本最可能是{used[(q0["pred"]+1)%3]}。', '该图像可直接确诊为急性白血病。']:
    v=post('/api/verify',{'claim':claim,'predName':pred,'confidence':q0['confidence'],'classNames':used,'probs':q0['probs']})
    print('\nCLAIM',claim,'=>',v['verdict'],v['verdictName'],v['headline'])
    for c in v['checks']: print(' ',c['level'],c['title'],'|',c['detail'])
    for e in v['evidence']: print('  hit',e['id'],e['score'],e['title'])
    print(' report',v['report'])
