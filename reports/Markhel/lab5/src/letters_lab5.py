from pathlib import Path
import argparse
import hashlib
import json
import re
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
LETTERS = ('М', 'А', 'Р')
H_VAR, LR, MMAX, EE, MAX_EPOCHS, TAU = 3, 0.20, 10, 0.05, 5000, 0.6
SEEDS = (1, 2, 3, 4, 5)


def read_dataset(path, mode='personal'):
    """Строгий формат: CLASS c SAMPLE n + 7 строк из пяти #/.. Метаданные начинаются с ;.
    personal: классы 1–3, номера 1–10; peer: номера 1–2; unknown: CLASS 0 SAMPLE 1.
    """
    lines = [(i + 1, s.strip()) for i, s in enumerate(
        Path(path).read_text(encoding='utf-8-sig').splitlines())
        if s.strip() and not s.lstrip().startswith(';')]
    X, labels, ids = [], [], []
    pos = 0
    while pos < len(lines):
        line, text = lines[pos]
        match = re.fullmatch(r'CLASS\s+([0-3])\s+SAMPLE\s+(\d+)', text)
        if not match:
            raise ValueError(f'{path}, строка {line}: нужен CLASS c SAMPLE n.')
        cls, number = map(int, match.groups())
        grid = lines[pos + 1:pos + 8]
        if len(grid) != 7 or any(not re.fullmatch(r'[.#]{5}', s) for _, s in grid):
            raise ValueError(f'{path}, объект {cls}/{number}: нужны 7 строк по 5 # или .; ? означает незаполненный шаблон.')
        if (cls, number) in ids:
            raise ValueError(f'Повтор заголовка {cls}/{number}.')
        X.append([int(ch == '#') for _, row in grid for ch in row])
        labels.append(cls - 1)
        ids.append((cls, number))
        pos += 8
    expected = {(c, n) for c in (1, 2, 3) for n in range(1, 11 if mode == 'personal' else 3)}
    if mode == 'unknown':
        expected = {(0, 1)}
    if set(ids) != expected:
        raise ValueError(f'{path}: неверный состав. Нет: {sorted(expected-set(ids))}; лишние: {sorted(set(ids)-expected)}')
    order = sorted(range(len(ids)), key=lambda i: ids[i])
    return np.array(X, float)[order], np.array(labels, int)[order], [ids[i] for i in order]


def quality(X, labels):
    """Хэмминг в клетках; уникальные неупорядоченные пары, без диагонали."""
    distance = np.sum(X[:, None, :] != X[None, :, :], axis=2)
    intra = {}
    for c in range(3):
        idx = np.flatnonzero(labels == c)
        a = distance[np.ix_(idx, idx)]
        intra[LETTERS[c]] = float(a[np.triu_indices(len(idx), 1)].mean())
    inter = {}
    for a in range(3):
        for b in range(a + 1, 3):
            inter[LETTERS[a] + '/' + LETTERS[b]] = float(distance[np.ix_(labels == a, labels == b)].mean())
    return {'Nfill': int(X.sum()), 'intra': intra, 'inter': inter,
            'intra_mean': float(np.mean(list(intra.values()))),
            'inter_mean': float(np.mean(list(inter.values()))),
            'duplicates': [[int(i), int(j)] for i in range(len(X)) for j in range(i+1, len(X)) if distance[i,j] == 0]}


def one_hot(labels):
    out = np.zeros((len(labels), 3))
    out[np.arange(len(labels)), labels] = 1.
    return out


def sigmoid(z):
    # Устойчивая формула без переполнения экспоненты.
    z = np.asarray(z, float)
    return np.exp(-np.logaddexp(0., -z))


def softmax(z):
    z = np.asarray(z, float)
    ex = np.exp(z - np.max(z, axis=-1, keepdims=True))
    return ex / np.sum(ex, axis=-1, keepdims=True)


def init_net(h, seed):
    rng = np.random.default_rng(seed)
    return {'W1': rng.uniform(-.5, .5, (35, h)), 'b1': rng.uniform(-.5, .5, h),
            'W2': rng.uniform(-.5, .5, (h, 3)), 'b2': rng.uniform(-.5, .5, 3)}


def forward(net, X):
    hidden = sigmoid(np.asarray(X) @ net['W1'] + net['b1'])
    logits = hidden @ net['W2'] + net['b2']
    return hidden, logits, softmax(logits)


def cross_entropy(logits, targets):
    """CE через log-sum-exp: не обрезает большие ошибки уверенно неверного ответа."""
    z = logits - np.max(logits, axis=-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    return float(-np.mean(np.sum(targets * logp, axis=-1)))


def backward(net, x, target):
    """Возвращает настоящие производные dE/dθ. Все вычислены по старым весам."""
    h, _, prob = forward(net, x)
    dz = prob - target
    dh = (net['W2'] @ dz) * h * (1.-h)
    return {'W1': np.outer(x, dh), 'b1': dh,
            'W2': np.outer(h, dz), 'b2': dz}


def numerical_gradient(net, x, target, step=1e-5):
    grads = {}
    for key, value in net.items():
        g = np.zeros_like(value)
        for idx in np.ndindex(value.shape):
            old = value[idx]
            value[idx] = old + step
            plus = cross_entropy(forward(net, x)[1], target)
            value[idx] = old - step
            minus = cross_entropy(forward(net, x)[1], target)
            value[idx] = old
            g[idx] = (plus - minus) / (2*step)
        grads[key] = g
    return grads


def gradient_audit():
    """Независимый учебный вход; проверка всех 120 параметров базовой сети."""
    net = init_net(H_VAR, 17)
    x = np.random.default_rng(42).integers(0, 2, 35).astype(float)
    target = np.array([0., 1., 0.])
    a, n = backward(net, x, target), numerical_gradient(net, x, target)
    rows = {k: {'max_abs': float(np.max(np.abs(a[k]-n[k]))),
                'relative_l2': float(np.linalg.norm(a[k]-n[k]) / max(1e-12, np.linalg.norm(a[k])+np.linalg.norm(n[k])))} for k in net}
    worst = max(v['max_abs'] for v in rows.values())
    return {'test_input': x.astype(int).tolist(), 'target': target.tolist(),
            'seed': 17, 'step': 1e-5, 'groups': rows, 'max_abs': worst, 'passed': worst < 1e-7}


def train(X, labels, h, seed, max_epochs=MAX_EPOCHS):
    net = init_net(h, seed)
    rng = np.random.default_rng(seed)
    targets = one_hot(labels)
    history = []
    online_history = []
    for epoch in range(1, max_epochs+1):
        online = 0.
        for i in rng.permutation(len(X)):
            online += cross_entropy(forward(net, X[i])[1], targets[i])
            grads = backward(net, X[i], targets[i])
            for k in net:
                net[k] -= LR * grads[k]
        # Es измеряется заново после эпохи при одних и тех же итоговых весах.
        es = cross_entropy(forward(net, X)[1], targets)
        history.append(es)
        online_history.append(online/len(X))
        if not np.isfinite(es):
            raise ArithmeticError('Обучение дало нечисловую ошибку.')
        if es <= EE:
            break
    return net, {'H': h, 'seed': seed, 'epochs': epoch, 'Es': es,
                 'converged': es <= EE, 'parameters': 39*h+3,
                 'history': history, 'online_ce': online_history}


def confusion(labels, pred):
    mat = np.zeros((3, 3), int)
    for truth, guess in zip(labels, pred):
        mat[truth, guess] += 1
    return mat


def evaluate(net, X, labels=None, ids=None):
    prob = forward(net, X)[2]
    pred = np.argmax(prob, axis=1)
    conf = np.max(prob, axis=1)
    rejected = conf < TAU  # При равенстве 0.6 объект принимается.
    out = {'probabilities': prob.tolist(), 'pred': pred.tolist(), 'confidence': conf.tolist(),
           'rejected': int(rejected.sum()), 'rejected_indices': np.flatnonzero(rejected).tolist(),
           'coverage': float((~rejected).mean())}
    if ids is not None:
        out['ids'] = ids
    if labels is not None:
        correct = pred == labels
        out.update(accuracy=float(correct.mean()), labels=labels.tolist(),
                   confusion=confusion(labels, pred).tolist(),
                   confidence_correct=float(conf[correct].mean()) if correct.any() else None,
                   confidence_wrong=float(conf[~correct].mean()) if (~correct).any() else None,
                   rejected_would_be_correct=int((rejected & correct).sum()),
                   rejected_correct_share_all_correct=float((rejected & correct).sum()/correct.sum()) if correct.any() else None,
                   accepted_accuracy=float(correct[~rejected].mean()) if (~rejected).any() else None,
                   accuracy_with_rejection=float((correct & ~rejected).mean()),
                   mistakes=np.flatnonzero(~correct).tolist())
    else:
        # Для неизвестной буквы ни один из трёх известных классов не является верным.
        out['rejected_would_be_correct'] = 0
        out['unknown_detection_success'] = bool(rejected.all())
    return out


def corrupt(x, m, rng):
    y = np.array(x, copy=True)
    idx = rng.choice(35, size=m, replace=False)
    y[idx] = 1-y[idx]
    return y, idx


def noise_test(net, X, labels):
    rng = np.random.default_rng(2026)
    rows = []
    for m in range(MMAX+1):
        noisy = np.array([corrupt(x, m, rng)[0] for x in X for _ in range(50)])
        truth = np.repeat(labels, 50)
        correct = np.argmax(forward(net, noisy)[2], axis=1) == truth
        rows.append({'m':m, 'accuracy':float(correct.mean()),
                     'by_class':[float(correct[truth==c].mean()) for c in range(3)]})
    return {'rows': rows, 'first_below_80':next((r['m'] for r in rows if r['accuracy'] < .8), None),
            'first_by_class':[next((r['m'] for r in rows if r['by_class'][c]<.8), None) for c in range(3)],
            'trials_per_example':50, 'seed':2026}


def interpret_weights(net, X, labels):
    hidden = forward(net, X)[0]
    means = np.array([hidden[labels==c].mean(axis=0) for c in range(3)])
    out=[]
    for j in range(net['W1'].shape[1]):
        top=np.argsort(-np.abs(net['W1'][:,j]))[:5]
        # Softmax-инвариантный контраст: влияние активности нейрона относительно среднего логита.
        centered=net['W2'][j]-net['W2'][j].mean()
        out.append({'neuron':j+1,'mean_activity_by_class':means[:,j].tolist(),
                    'most_active_letter':LETTERS[int(np.argmax(means[:,j]))],
                    'output_weights':net['W2'][j].tolist(), 'centered_output_weights':centered.tolist(),
                    'promoted_letter':LETTERS[int(np.argmax(centered))],
                    'top_cells':[{'row':int(i//5+1),'column':int(i%5+1),'weight':float(net['W1'][i,j])} for i in top]})
    return out


def grid_text(x):
    return '\n'.join(''.join('#' if v else '.' for v in row) for row in np.asarray(x).reshape(7,5))


def demonstration(net, X, labels, ids, peer=None, unknown=None):
    samples=[]
    for split, numbers in [('train',(1,)),('test',(8,))]:
        for c in range(1,4):
            i=ids.index((c,numbers[0]))
            samples.append((f'{split}: {LETTERS[c-1]} №{numbers[0]}',X[i],int(labels[i]),0))
    rng=np.random.default_rng(19)
    for c,m in [(1,1),(2,3)]:
        x,idx=corrupt(X[ids.index((c,8))],m,rng)
        samples.append((f'искажённая {LETTERS[c-1]} №8; инверсии '+str((idx+1).tolist()),x,c-1,m))
    if unknown is not None:
        samples.append(('посторонняя буква',unknown[0][0],None,0))
    if peer is not None:
        for i in [0,2]:
            samples.append((f'чужой почерк: {LETTERS[peer[1][i]]} №1',peer[0][i],int(peer[1][i]),0))
    out=[]
    for name,x,truth,m in samples:
        e=evaluate(net,np.atleast_2d(x))
        out.append({'name':name,'grid':grid_text(x),'truth':truth,'changed':m,
                    'probabilities':e['probabilities'][0], 'prediction':LETTERS[e['pred'][0]],
                    'confidence':e['confidence'][0], 'decision':'не распознано' if e['rejected'] else LETTERS[e['pred'][0]]})
    return out


def make_plots(results, reps, base_net, X, labels, ids, outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    outdir.mkdir(parents=True,exist_ok=True)
    title=f'Мархель · вариант 6 · Nfill={results["quality"]["Nfill"]}'
    paths=[]
    def save(fig,name):
        fig.suptitle(title,fontsize=12)
        fig.tight_layout(rect=(0,0,1,.95));fig.savefig(outdir/name,dpi=160);plt.close(fig)
        paths.append(name)
    fig,ax=plt.subplots(figsize=(10,5))
    for h,rep in reps.items():
        ep=np.arange(1,len(rep['history'])+1)
        line=ax.plot(ep,rep['history'],label=f'H={h}: Es = CE после эпохи')[0]
        ax.plot(ep,rep['online_ce'],ls=':',alpha=.6,color=line.get_color(),label=f'H={h}: онлайн CE')
    ax.axhline(EE,color='black',ls='--',label='Ee = 0.05')
    ax.set(xlabel='Эпоха',ylabel='Средняя кросс-энтропия',yscale='log',title='Сходимость; seed 1 для всех H')
    ax.legend(fontsize=8);ax.grid(alpha=.3);save(fig,'01_convergence.png')
    fig,ax=plt.subplots(figsize=(9,5))
    for j,h in enumerate((2,3,6)):
        rows=[r for r in results['runs'] if r['H']==h]
        for r in rows:
            ax.scatter(r['seed']+(j-1)*.14,r['epochs'],marker='o' if r['converged'] else 'x',s=65,
                       color=f'C{j}',label=f'H={h}' if r['seed']==1 else None)
    ax.set(xlabel='seed (× — критерий не достигнут)',ylabel='Эпохи',title='Разброс по пяти запускам')
    ax.legend();ax.grid(alpha=.3);save(fig,'02_epochs.png')
    fig,ax=plt.subplots(figsize=(6,5));mat=np.array(results['base']['test']['confusion'])
    im=ax.imshow(mat,cmap='Blues',vmin=0);fig.colorbar(im,ax=ax,label='Число примеров')
    for i in range(3):
        for j in range(3):ax.text(j,i,str(mat[i,j]),ha='center',va='center')
    ax.set(xticks=range(3),yticks=range(3),xticklabels=LETTERS,yticklabels=LETTERS,
           xlabel='Предсказанный класс',ylabel='Истинный класс',title='Матрица ошибок на своём тесте')
    save(fig,'03_confusion.png')
    fig,ax=plt.subplots(figsize=(9,5));rows=results['noise']['rows'];m=[r['m'] for r in rows]
    ax.plot(m,[r['accuracy']*100 for r in rows],'o-',label='Все классы')
    for c in range(3):ax.plot(m,[r['by_class'][c]*100 for r in rows],'.--',label=LETTERS[c])
    ax.axhline(80,color='black',ls=':',label='80 %');ax.set(xlabel='Инвертировано клеток m',ylabel='Accuracy, %',
        title='50 зашумлений каждого тестового примера',xticks=m,ylim=(0,105));ax.legend();ax.grid(alpha=.3)
    save(fig,'04_noise.png')
    fig,axs=plt.subplots(1,H_VAR,figsize=(11,5));lim=float(np.max(np.abs(base_net['W1'])))
    for j,ax in enumerate(axs):
        im=ax.imshow(base_net['W1'][:,j].reshape(7,5),cmap='coolwarm',vmin=-lim,vmax=lim)
        ax.set(title=f'Нейрон {j+1}',xlabel='Столбец',ylabel='Строка',xticks=range(5),yticks=range(7),
               xticklabels=range(1,6),yticklabels=range(1,8));fig.colorbar(im,ax=ax,shrink=.8)
    save(fig,'05_weights.png')
    test_idx=[i for i,(_,n) in enumerate(ids) if n>=8]
    confidence=np.array(results['base']['test']['confidence']);least=np.argsort(confidence)[:3]
    fig,axs=plt.subplots(1,3,figsize=(12,5))
    for ax,k in zip(axs,least):
        i=test_idx[k];pr=results['base']['test']['probabilities'][k]
        ax.imshow(X[i].reshape(7,5),cmap='Greys',vmin=0,vmax=1)
        ax.set(title=f'{LETTERS[labels[i]]} №{ids[i][1]}\nМ {pr[0]:.4f}; А {pr[1]:.4f}; Р {pr[2]:.4f}',
               xticks=range(5),yticks=range(7),xticklabels=range(1,6),yticklabels=range(1,8),xlabel='Столбец',ylabel='Строка')
    save(fig,'06_uncertain.png')
    return paths


def run_all(dataset, outdir):
    X,labels,ids=read_dataset(dataset)
    q=quality(X,labels)
    if any(v<3 for v in q['intra'].values()):
        raise ValueError(f'Внутриклассовое расстояние меньше 3: {q["intra"]}. Нужны более разные рукописные экземпляры.')
    if q['duplicates']:
        raise ValueError('Найдены одинаковые сетки: '+str(q['duplicates'])+'. Проверьте ручную оцифровку.')
    mask=np.array([n<=7 for _,n in ids]);Xt,yt=X[mask],labels[mask];Xv,yv=X[~mask],labels[~mask]
    train_ids=[v for v,m in zip(ids,mask) if m];test_ids=[v for v,m in zip(ids,mask) if not m]
    outdir.mkdir(parents=True,exist_ok=True)
    results={'variant':6,'letters':LETTERS,'lr':LR,'Ee':EE,'tau':TAU,'quality':q,
             'dataset_sha256':hashlib.sha256(Path(dataset).read_bytes()).hexdigest(),
             'source_sha256': {},
             'gradient_audit':gradient_audit(),'runs':[],'missing':[]}
    if not results['gradient_audit']['passed']:raise ArithmeticError('Проверка градиентов не пройдена.')
    reps={};base_net=None
    for h in (2,3,6):
        for seed in SEEDS:
            net,row=train(Xt,yt,h,seed)
            row['train']=evaluate(net,Xt,yt,train_ids);row['test']=evaluate(net,Xv,yv,test_ids)
            results['runs'].append(row)
            if seed==1:
                reps[h]=row
                if h==H_VAR:base_net=net;results['base']=row
            print(f'H={h}, seed={seed}, эпох={row["epochs"]}, Es={row["Es"]:.6f}, test={row["test"]["accuracy"]:.3f}')
    # Базовая сеть заранее фиксирована seed=1; не выбирается по тестовым метрикам.
    peer=None;unknown=None
    for key,filename,mode in [('peer','peer.txt','peer'),('unknown','unknown.txt','unknown')]:
        path=ROOT/filename
        if path.exists():
            data=read_dataset(path,mode)
            results['source_sha256'][filename]=hashlib.sha256(path.read_bytes()).hexdigest()
            results[key]=evaluate(base_net,data[0],data[1] if key=='peer' else None,data[2])
            if key=='peer':peer=data
            else:unknown=data
        else:results['missing'].append(filename)
    results['noise']=noise_test(base_net,Xv,yv)
    results['weights']=interpret_weights(base_net,Xt,yt)
    results['demonstrations']=demonstration(base_net,X,labels,ids,peer,unknown)
    # Пары ошибок и координаты совпадающих закрашенных клеток: только фактические экземпляры.
    results['confusion_details']=[]
    for source,data,xx in [('test',results['base']['test'],Xv),('peer',results.get('peer'),peer[0] if peer else None)]:
        if data is None:continue
        for k in data['mistakes']:
            true=data['labels'][k];pred=data['pred'][k]
            peers=Xt[yt==pred];nearest=int(np.argmin(np.sum(peers!=xx[k],axis=1)))
            overlap=np.flatnonzero((xx[k]==1)&(peers[nearest]==1))
            results['confusion_details'].append({'source':source,'id':data['ids'][k],
                'true':LETTERS[true],'pred':LETTERS[pred],
                'overlap_cells':[[int(i//5+1),int(i%5+1)] for i in overlap]})
    results['figures']=make_plots(results,reps,base_net,X,labels,ids,outdir/'figures')
    np.savez(outdir/'base_model.npz',**base_net)
    (outdir/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    return results


def interactive(model_path):
    with np.load(model_path) as f:net={k:f[k] for k in f.files}
    print('Введите 7 строк по 5 символов #/.; q — выход.')
    while True:
        rows=[]
        try:
            for i in range(7):
                row=input(f'{i+1}> ').strip()
                if row.lower()=='q':return
                if not re.fullmatch(r'[.#]{5}',row):raise ValueError('Строка должна содержать ровно 5 # или .')
                rows.append(row)
        except EOFError:return
        except ValueError as e:print(e);continue
        x=np.array([int(c=='#') for row in rows for c in row])
        e=evaluate(net,x[None,:]);k=e['pred'][0]
        print('\n'.join(rows))
        print('; '.join(f'{c}: {p:.4f}' for c,p in zip(LETTERS,e['probabilities'][0])))
        print(f'Класс: {LETTERS[k]}; уверенность: {e["confidence"][0]:.4f}; решение: '+
              ('не распознано' if e['rejected'] else LETTERS[k]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true');parser.add_argument('--audit',action='store_true')
    parser.add_argument('--interactive',action='store_true');parser.add_argument('--dataset',type=Path,default=ROOT/'dataset.txt')
    args=parser.parse_args()
    out=ROOT/'results';out.mkdir(exist_ok=True)
    if args.audit:
        a=gradient_audit();(out/'gradient_audit.json').write_text(json.dumps(a,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(a,ensure_ascii=False,indent=2))
        if not a['passed']:raise SystemExit(1)
    if args.run:
        if not args.dataset.exists():parser.error('Нет dataset.txt. Сначала вручную оцифруйте личные буквы; см. ИНСТРУКЦИЯ.txt.')
        run_all(args.dataset,out)
    if args.interactive:
        if not (out/'base_model.npz').exists():parser.error('Сначала обучите сеть: --run.')
        interactive(out/'base_model.npz')
    if not any((args.audit,args.run,args.interactive)):parser.print_help()


if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    try:main()
    except (ValueError,ArithmeticError) as e:print('Ошибка:',e,file=sys.stderr);sys.exit(1)
