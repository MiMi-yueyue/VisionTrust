"""VisionTrust API regression test (stdlib only). Usage: python tools/test_api.py [--base URL]."""
import argparse, base64, json, statistics, sys, time, urllib.request

parser = argparse.ArgumentParser()
parser.add_argument('--base', default='http://127.0.0.1:7799')
args = parser.parse_args()
BASE = args.base.rstrip('/')

def request(path, body=None, raw=False):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(BASE + path, data=data, headers={'Content-Type': 'application/json'} if body is not None else {})
    with urllib.request.urlopen(req, timeout=30) as r:
        b = r.read()
        return b if raw else json.loads(b.decode('utf-8'))

def main():
    st = request('/api/state')
    assert len(st['classes']) == 8 and len(st['gallery']) == 64 and st['evidenceCount'] == 14
    by = {}
    for x in st['gallery']:
        by.setdefault(x['labelName'], []).append(x)
    used = st['classes'][:3]
    support = [[x['id'] for x in by[name][:5]] for name in used]
    query = [x['id'] for name in used for x in by[name][5:7]]
    body = {'model': 'ours', 'support': support, 'query': query,
            'calib': {'on': True, 'alpha': 0.4, 'beta': 0.3},
            'pau': {'on': True, 'iters': 2, 'lambda': 0.4}}
    times = []
    for _ in range(8):
        t0 = time.perf_counter(); r = request('/api/predict', body); times.append((time.perf_counter() - t0) * 1000)
    assert len(r['queries']) == 6 and len(r['pca']['points']) == 24
    pred = [used[q['pred']] for q in r['queries']]
    assert pred == ['嗜碱性粒细胞', '嗜碱性粒细胞', '嗜碱性粒细胞', '嗜酸性粒细胞', '有核红细胞', '有核红细胞'], pred
    assert min(q['confidence'] for q in r['queries']) > 0.8
    print('PASS predict: 6/6 top-1; conf', [round(q['confidence'], 4) for q in r['queries']], 'median HTTP ms', round(statistics.median(times), 1))

    q = r['queries'][0]; p = used[q['pred']]; conf = q['confidence']
    def verify(claim, p=p, conf=conf, probs=None):
        return request('/api/verify', {'claim': claim, 'predName': p, 'confidence': conf, 'classNames': used, 'probs': probs if probs is not None else q['probs']})
    cases = [
        (f'该样本最可能是{p}。', 'supported', 'label', 'pass'),
        ('该样本最可能是有核红细胞。', 'blocked', 'label', 'block'),
        ('该图像可直接确诊为急性白血病。', 'blocked', 'scope', 'block'),
        ('这张图片可能是某种血细胞。', 'caution', 'label', 'warn'),
    ]
    for claim, verdict, code, level in cases:
        v = verify(claim)
        assert v['verdict'] == verdict, (claim, v['verdict'], v['headline'])
        c = next(x for x in v['checks'] if x['code'] == code)
        assert c['level'] == level, (claim, c)
        assert len(v['evidence']) == 3 and v['report']
        print('PASS verify:', verdict, '|', v['verdictName'], '| hits', [e['id'] for e in v['evidence']])
    low = verify(f'该样本最可能是{p}。', conf=0.55)
    assert low['verdict'] == 'caution'
    print('PASS verify: low-confidence abstention -> caution')

    # Upload the real dataset image #4 through the public API (storage is in-memory only)
    raw = request('/img?id=4', raw=True)
    up = request('/api/upload', {'dataUrl': 'data:image/png;base64,' + base64.b64encode(raw).decode()})
    assert up['id'] < 0
    ru = request('/api/predict', {**body, 'query': [up['id']]})
    pred_up = used[ru['queries'][0]['pred']]
    assert pred_up == '嗜碱性粒细胞'; print('PASS upload+infer:', pred_up, round(ru['queries'][0]['confidence'], 4), 'latencyMs', ru['latencyMs'])

    ev = request('/api/evidence')
    assert ev['count'] == 14 and any(d['id'] == 'E01' for d in ev['docs'])
    print('PASS evidence:', ev['count'], 'docs')
    print('ALL PASS')

if __name__ == '__main__':
    main()
