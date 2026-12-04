# ЛР №5. MLP 35-H-3, softmax + кросс-энтропия. Вариант 12: H=6, eta=0.05, m_max=10
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SURNAME, VAR = "Рашед", 12
H_VAR, ETA, M_MAX = 6, 0.05, 10
EE, MAX_EP, TAU = 0.05, 5000, 0.6
LETTERS = ['Р', 'А', 'Ш']

# ---------- данные ----------
def read_dataset(path):
    """Читает файл: заголовок '# class=k letter=X sample=n' + 7 строк по 5 символов."""
    X, Y, meta = [], [], []
    lines = [l.rstrip('\n') for l in open(path, encoding='utf-8') if l.strip()]
    i = 0
    while i < len(lines):
        h = lines[i].split()
        cls = int(h[1].split('=')[1]) - 1
        letter = h[2].split('=')[1]; smp = int(h[3].split('=')[1])
        grid = lines[i+1:i+8]
        X.append([1.0 if c == '#' else 0.0 for r in grid for c in r])
        Y.append(one_hot(cls, 3)); meta.append((cls, letter, smp)); i += 8
    return np.array(X), np.array(Y), meta

def one_hot(k, n):
    v = np.zeros(n); v[k] = 1.0; return v

def split(X, Y, meta):
    tr = [i for i, m in enumerate(meta) if m[2] <= 7]
    te = [i for i, m in enumerate(meta) if m[2] >= 8]
    return X[tr], Y[tr], X[te], Y[te], [meta[i] for i in te]

def hamming(a, b): return int(np.sum(a != b))

def dataset_quality(X, meta):
    cl = np.array([m[0] for m in meta]); intra, inter = [], []
    for i in range(len(X)):
        for j in range(i+1, len(X)):
            (intra if cl[i] == cl[j] else inter).append(hamming(X[i], X[j]))
    return int(X.sum()), float(np.mean(intra)), float(np.mean(inter))

# ---------- сеть ----------
def softmax(z):
    e = np.exp(z - z.max()); return e / e.sum()
def sigmoid(s): return 1.0 / (1.0 + np.exp(-s))

def init(H, rng):
    return dict(W1=rng.uniform(-0.5, 0.5, (H, 35)), b1=rng.uniform(-0.5, 0.5, H),
                W2=rng.uniform(-0.5, 0.5, (3, H)), b2=rng.uniform(-0.5, 0.5, 3))

def forward(P, x):
    h = sigmoid(P['W1'] @ x + P['b1']); p = softmax(P['W2'] @ h + P['b2']); return h, p

def loss(p, y): return float(-np.sum(y * np.log(p + 1e-12)))

def backward(P, x, y, h, p):
    d2 = p - y                                  # dE/ds2 для softmax+CE
    d1 = (P['W2'].T @ d2) * h * (1 - h)
    return dict(W1=np.outer(d1, x), b1=d1, W2=np.outer(d2, h), b2=d2)

def mean_ce(P, X, Y): return float(np.mean([loss(forward(P, x)[1], y) for x, y in zip(X, Y)]))

def train(X, Y, H, eta, rng, Xte=None, Yte=None):
    P = init(H, rng); hist = []; hist_te = []
    for ep in range(1, MAX_EP + 1):
        for k in rng.permutation(len(X)):
            h, p = forward(P, X[k]); g = backward(P, X[k], Y[k], h, p)
            for key in P: P[key] -= eta * g[key]
        Es = mean_ce(P, X, Y); hist.append(Es)
        if Xte is not None: hist_te.append(mean_ce(P, Xte, Yte))
        if Es <= EE: return P, ep, hist, hist_te, True
    return P, MAX_EP, hist, hist_te, False

def predict(P, X): return np.array([forward(P, x)[1] for x in X])
def accuracy(P, X, Y): return float(np.mean(predict(P, X).argmax(1) == Y.argmax(1)))

def confusion(P, X, Y):
    M = np.zeros((3, 3), int)
    for t, p in zip(Y.argmax(1), predict(P, X).argmax(1)): M[t, p] += 1
    return M

def num_grad_check(P, x, y, eps=1e-5):
    """Максимальная относительная ошибка аналитического градиента."""
    h, p = forward(P, x); g = backward(P, x, y, h, p); worst = 0.0
    for key in P:
        flat = P[key].reshape(-1); gf = g[key].reshape(-1)
        for i in range(flat.size):
            old = flat[i]
            flat[i] = old + eps; lp = loss(forward(P, x)[1], y)
            flat[i] = old - eps; lm = loss(forward(P, x)[1], y)
            flat[i] = old; num = (lp - lm) / (2 * eps)
            worst = max(worst, abs(num - gf[i]) / max(1e-8, abs(num) + abs(gf[i])))
    return worst

def add_noise(x, m, rng):
    z = x.copy(); idx = rng.choice(35, m, replace=False); z[idx] = 1 - z[idx]; return z

def show_grid(x): return '\n'.join(''.join('#' if v else '.' for v in x[r*5:(r+1)*5]) for r in range(7))

def classify(P, x, tau=TAU):
    """Режим функционирования."""
    _, p = forward(P, x); k = int(p.argmax())
    return p, k, float(p[k]), (LETTERS[k] if p[k] >= tau else 'не распознано')

# ---------- основной скрипт ----------
if __name__ == '__main__':
    X, Y, meta = read_dataset('dataset.txt')
    Xtr, Ytr, Xte, Yte, mte = split(X, Y, meta)
    Nfill, intra, inter = dataset_quality(X, meta)
    TT = f"{SURNAME}, вар. {VAR}, Nfill={Nfill}"
    print(f"Классы: {LETTERS}. Объектов: {len(X)} (train {len(Xtr)}, test {len(Xte)})")
    print(f"Nfill = {Nfill}; Хэмминг внутри класса = {intra:.2f}; между классами = {inter:.2f}"
          + ("  [ВНИМАНИЕ: <3, перепишите]" if intra < 3 else ""))

    # --- базовый эксперимент
    rng = np.random.default_rng(0)
    P, ep, hist, hist_te, ok = train(Xtr, Ytr, H_VAR, ETA, rng, Xte, Yte)
    Ctr, Cte = confusion(P, Xtr, Ytr), confusion(P, Xte, Yte)
    pt = predict(P, Xte); right = pt.argmax(1) == Yte.argmax(1)
    print(f"\nБАЗА: H={H_VAR}, eta={ETA}. Эпох: {ep}, сошлось: {ok}, Es={hist[-1]:.4f}")
    print(f"Acc train = {accuracy(P,Xtr,Ytr)*100:.1f}%, Acc test = {accuracy(P,Xte,Yte)*100:.1f}%")
    print("Матрица ошибок (train):\n", Ctr); print("Матрица ошибок (test):\n", Cte)
    cr = pt.max(1)[right].mean() if right.any() else float('nan')
    cw = pt.max(1)[~right].mean() if (~right).any() else float('nan')
    print(f"Средняя уверенность: верные {cr:.4f}; неверные {cw if (~right).any() else 'нет ошибок'}")
    print("Ошибочные тестовые экземпляры:", [(mte[i][1], mte[i][2]) for i in np.where(~right)[0]])
    print(f"Проверка градиента (макс. отн. ошибка): {num_grad_check(P, Xtr[0], Ytr[0]):.2e}")

    # --- исследование H
    Hs = [2, H_VAR, 2 * H_VAR]; study = {}
    print("\nИССЛЕДОВАНИЕ H (5 запусков):")
    for H in Hs:
        eps_, accs, fails, curves = [], [], 0, []
        for s in range(5):
            Pi, e, hh, _, o = train(Xtr, Ytr, H, ETA, np.random.default_rng(100 + s))
            eps_.append(e); accs.append(accuracy(Pi, Xte, Yte) * 100); fails += (not o); curves.append(hh)
        npar = 35 * H + H + 3 * H + 3; study[H] = (eps_, accs, curves)
        print(f"H={H:2d}: эпохи {np.mean(eps_):.0f} [{min(eps_)}-{max(eps_)}], acc_test {np.mean(accs):.1f}% "
              f"[{min(accs):.1f}-{max(accs):.1f}], не сошлось {fails}/5, параметров {npar}")

    # --- шум
    rng = np.random.default_rng(1); acc_m = []; acc_mc = []
    cte = Yte.argmax(1)
    for m in range(M_MAX + 1):
        hit = np.zeros(len(Xte))
        for i, x in enumerate(Xte):
            hit[i] = np.mean([forward(P, add_noise(x, m, rng))[1].argmax() == cte[i] for _ in range(50)])
        acc_m.append(hit.mean() * 100); acc_mc.append([hit[cte == c].mean() * 100 for c in range(3)])
    acc_mc = np.array(acc_mc)
    print("\nШУМ: m -> acc%, по классам", LETTERS)
    for m in range(M_MAX + 1): print(f"m={m:2d}: {acc_m[m]:5.1f}  {np.round(acc_mc[m],1)}")
    below = [m for m in range(M_MAX + 1) if acc_m[m] < 80]
    print("Наименьшее m с acc < 80%:", below[0] if below else f"не достигнуто при m<={M_MAX}")

    # --- карты весов
    print("\nКАРТЫ ВЕСОВ (нейрон: макс |w| (строка,столбец); v_kj по классам", LETTERS, ")")
    for j in range(H_VAR):
        w = P['W1'][j]; k = int(np.argmax(np.abs(w)))
        print(f"нейрон {j+1}: max|w|={w[k]:+.2f} в ({k//5+1},{k%5+1}); v={np.round(P['W2'][:,j],2)}")

    # --- неуверенные
    conf = pt.max(1); order = np.argsort(conf)[:3]
    print("\n3 САМЫХ НЕУВЕРЕННЫХ ТЕСТОВЫХ ПРИМЕРА:")
    for i in order:
        print(f"{mte[i][1]} #{mte[i][2]}: p={np.round(pt[i],4)}\n{show_grid(Xte[i])}")

    # --- чужой почерк и чужая буква
    Xf, Yf, mf = read_dataset('foreign_hand.txt'); Xa, _, ma = read_dataset('alien.txt')
    pf, pa = predict(P, Xf), predict(P, Xa)
    print(f"\nЧУЖОЙ ПОЧЕРК: acc = {accuracy(P,Xf,Yf)*100:.1f}%, матрица:\n", confusion(P, Xf, Yf))
    k = int(pa[0].argmax()); print(f"«ЧУЖАЯ» БУКВА (Н): класс {LETTERS[k]}, p={pa[0][k]:.4f}, p={np.round(pa[0],4)}")
    for name, pp, yy in [("тест", pt, Yte), ("чужой почерк", pf, Yf), ("чужая буква", pa, None)]:
        rej = pp.max(1) < TAU
        wc = int(np.sum(rej & (pp.argmax(1) == yy.argmax(1)))) if yy is not None else 0
        print(f"Порог τ={TAU}: {name}: отвергнуто {int(rej.sum())} из {len(pp)}, из них верных {wc}")

    # --- режим функционирования
    print("\nРЕЖИМ ФУНКЦИОНИРОВАНИЯ:")
    demo = [("train", Xtr[0]), ("train", Xtr[8]), ("train", Xtr[15]),
            ("test", Xte[0]), ("test", Xte[4]), ("test", Xte[8])]
    rr = np.random.default_rng(7)
    demo += [("искажён (m=3, Р)", add_noise(Xtr[0], 3, rr)), ("искажён (m=6, Ш)", add_noise(Xtr[14], 6, rr)),
             ("чужая буква Н", Xa[0]), ("чужой почерк", Xf[0]), ("чужой почерк", Xf[3])]
    for tag, x in demo:
        p, k, c, d = classify(P, x)
        print(f"--- {tag}\n{show_grid(x)}\np1={p[0]:.4f} p2={p[1]:.4f} p3={p[2]:.4f}; "
              f"класс {LETTERS[k]}; уверенность {c:.4f}; решение: {d}")

    # ---------- графики ----------
    plt.figure(figsize=(8, 5))
    for H, col in zip(Hs, ['tab:red', 'tab:blue', 'tab:green']):
        plt.plot(study[H][2][0], color=col, label=f"H={H}, Es (train CE)")
    plt.plot(hist_te, 'k--', label=f"CE на тесте (H={H_VAR}, база)")
    plt.yscale('log'); plt.axhline(EE, color='gray', ls=':'); plt.xlabel('эпоха'); plt.ylabel('CE')
    plt.title(f"Сходимость. {TT}"); plt.legend(); plt.grid(alpha=.3); plt.savefig('fig/conv.png', dpi=120, bbox_inches='tight'); plt.close()

    plt.figure(figsize=(6, 4))
    for i, H in enumerate(Hs): plt.scatter([i]*5, study[H][0], s=50)
    plt.xticks(range(3), [f"H={h}" for h in Hs]); plt.ylabel('число эпох'); plt.title(f"Эпохи по 5 запускам. {TT}", fontsize=9)
    plt.grid(alpha=.3); plt.savefig('fig/scatter.png', dpi=120, bbox_inches='tight'); plt.close()

    plt.figure(figsize=(4.5, 4)); plt.imshow(Cte, cmap='Blues')
    for i in range(3):
        for j in range(3): plt.text(j, i, Cte[i, j], ha='center', va='center', fontsize=14)
    plt.xticks(range(3), LETTERS); plt.yticks(range(3), LETTERS); plt.xlabel('предсказано'); plt.ylabel('истина')
    plt.title(f"Матрица ошибок (тест)\n{TT}", fontsize=9); plt.savefig('fig/conf.png', dpi=120, bbox_inches='tight'); plt.close()

    plt.figure(figsize=(7, 4.5)); plt.plot(range(M_MAX+1), acc_m, 'k-o', lw=2, label='общая')
    for c in range(3): plt.plot(range(M_MAX+1), acc_mc[:, c], '--', label=f"класс {LETTERS[c]}")
    plt.axhline(80, color='r', ls=':'); plt.xlabel('m (инвертировано клеток)'); plt.ylabel('accuracy, %')
    plt.title(f"Устойчивость к шуму. {TT}", fontsize=10); plt.legend(); plt.grid(alpha=.3)
    plt.savefig('fig/noise.png', dpi=120, bbox_inches='tight'); plt.close()

    fig, ax = plt.subplots(2, 3, figsize=(8, 6.5)); vmax = np.abs(P['W1']).max()
    for j, a in enumerate(ax.ravel()):
        a.imshow(P['W1'][j].reshape(7, 5), cmap='bwr', vmin=-vmax, vmax=vmax); a.set_title(f"нейрон {j+1}"); a.axis('off')
    fig.suptitle(f"Карты весов. {TT}", fontsize=10); plt.savefig('fig/weights.png', dpi=120, bbox_inches='tight'); plt.close()

    fig, ax = plt.subplots(1, 3, figsize=(8, 4))
    for a, i in zip(ax, order):
        a.imshow(Xte[i].reshape(7, 5), cmap='Greys'); a.axis('off')
        a.set_title(f"{mte[i][1]} #{mte[i][2]}\n" + ' '.join(f"{v:.2f}" for v in pt[i]), fontsize=8)
    fig.suptitle(f"Неуверенные примеры. {TT}", fontsize=10); plt.savefig('fig/uncertain.png', dpi=120, bbox_inches='tight'); plt.close()
