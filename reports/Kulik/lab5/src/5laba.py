import sys
import numpy as np
import matplotlib.pyplot as plt

SURNAME = "Кулик"
VARIANT = 7
LETTERS = ["К", "У", "Л"]

ROWS, COLS = 7, 5
N_IN = ROWS * COLS
N_OUT = len(LETTERS)

H_BASE = 5
ETA = 0.05
M_MAX = 6
EE = 0.05
MAX_EPOCHS = 5000
TAU = 0.6
N_RUNS = 5
N_NOISE = 50
TRAIN_LAST = 7


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.out = sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


def grid_to_vector(grid):
    if len(grid) != ROWS or any(len(r) != COLS for r in grid):
        raise ValueError(f"Нужно {ROWS} строк по {COLS} символов, получено: {grid}")
    if any(ch not in "#." for r in grid for ch in r):
        raise ValueError(f"Допустимы только '#' и '.', получено: {grid}")
    return np.array([float(ch == "#") for r in grid for ch in r])


def vector_to_grid(x):
    return ["".join("#" if x[r * COLS + c] > 0.5 else "." for c in range(COLS))
            for r in range(ROWS)]


def print_grid(x):
    print("\n".join(vector_to_grid(x)))


def read_dataset(path):
    with open(path, encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    step = ROWS + 1
    if len(lines) % step:
        raise ValueError(f"{path}: число строк не кратно {step}")
    X, cls, inst = [], [], []
    for pos in range(0, len(lines), step):
        c, k = (int(t) for t in lines[pos].split())
        X.append(grid_to_vector(lines[pos + 1:pos + step]))
        cls.append(c - 1)
        inst.append(k)
    return np.array(X), np.array(cls), np.array(inst)


def one_hot(labels, n):
    Y = np.zeros((len(labels), n))
    for i, c in enumerate(labels):
        Y[i, c] = 1.0
    return Y


def dataset_quality(X, labels):
    n_fill = int(X.sum())
    D = (X[:, None, :] != X[None, :, :]).sum(axis=2)
    iu = np.triu(np.ones(D.shape, dtype=bool), 1)
    same = labels[:, None] == labels[None, :]
    intra, inter = D[same & iu].mean(), D[~same & iu].mean()
    print(f"N_fill = {n_fill}")
    print(f"Среднее расстояние Хэмминга внутри классов: {intra:.3f}")
    print(f"Среднее расстояние Хэмминга между классами: {inter:.3f}")
    for c in range(N_OUT):
        sel = (labels[:, None] == c) & (labels[None, :] == c) & iu
        print(f"  внутри класса {LETTERS[c]}: {D[sel].mean():.3f}")
    for a in range(N_OUT):
        for b in range(a + 1, N_OUT):
            sel = (labels[:, None] == a) & (labels[None, :] == b)
            print(f"  между {LETTERS[a]} и {LETTERS[b]}: {D[sel].mean():.3f}")
    if intra < 3:
        print("ВНИМАНИЕ: внутриклассовое среднее < 3, экземпляры слишком похожи – перепишите их")
    return n_fill


def sigmoid(s):
    return 1.0 / (1.0 + np.exp(-s))


def softmax(z):
    e = np.exp(z - np.max(z))
    return e / np.sum(e)


class MLP:
    def __init__(self, n_hidden, rng):
        lim1 = np.sqrt(6.0 / (N_IN + n_hidden))
        lim2 = np.sqrt(6.0 / (n_hidden + N_OUT))
        self.W1 = rng.uniform(-lim1, lim1, (n_hidden, N_IN))
        self.T1 = np.zeros(n_hidden)
        self.W2 = rng.uniform(-lim2, lim2, (N_OUT, n_hidden))
        self.T2 = np.zeros(N_OUT)

    def params(self):
        return [self.W1, self.T1, self.W2, self.T2]

    def n_params(self):
        return int(sum(p.size for p in self.params()))

    def forward(self, x):
        h = sigmoid(self.W1 @ x - self.T1)
        return h, softmax(self.W2 @ h - self.T2)

    def backward(self, x, y, h, p):
        dz = p - y
        ds = (self.W2.T @ dz) * h * (1.0 - h)
        return [np.outer(ds, x), -ds, np.outer(dz, h), -dz]


def cross_entropy(p, y):
    return float(-np.sum(y * np.log(p + 1e-12)))


def probs(net, X):
    return np.array([net.forward(x)[1] for x in X])


def errors(net, X, Y):
    P = probs(net, X)
    return (float(np.mean(0.5 * np.sum((Y - P) ** 2, axis=1))),
            float(np.mean(-np.sum(Y * np.log(P + 1e-12), axis=1))))


def train(net, X, Y, rng):
    h_es, h_ce = [], []
    for epoch in range(1, MAX_EPOCHS + 1):
        for i in rng.permutation(len(X)):
            h, p = net.forward(X[i])
            for prm, g in zip(net.params(), net.backward(X[i], Y[i], h, p)):
                prm -= ETA * g
        es, ce = errors(net, X, Y)
        h_es.append(es)
        h_ce.append(ce)
        if es <= EE:
            return h_es, h_ce, epoch, True
    return h_es, h_ce, MAX_EPOCHS, False


def predict(net, X):
    return np.argmax(probs(net, X), axis=1)


def accuracy(true, pred):
    return float(np.mean(true == pred))


def confusion_matrix(true, pred):
    cm = np.zeros((N_OUT, N_OUT), dtype=int)
    for t, p in zip(true, pred):
        cm[t, p] += 1
    return cm


def confidence_stats(net, X, labels):
    P = probs(net, X)
    conf, ok = P.max(axis=1), np.argmax(P, axis=1) == labels
    return (conf[ok].mean() if ok.any() else float("nan"),
            conf[~ok].mean() if (~ok).any() else float("nan"))


def numeric_gradients(net, x, y, eps=1e-6):
    res = []
    for prm in net.params():
        g = np.zeros_like(prm)
        for k in range(prm.size):
            old = prm.flat[k]
            prm.flat[k] = old + eps
            lp = cross_entropy(net.forward(x)[1], y)
            prm.flat[k] = old - eps
            lm = cross_entropy(net.forward(x)[1], y)
            prm.flat[k] = old
            g.flat[k] = (lp - lm) / (2 * eps)
        res.append(g)
    return res


def check_gradients(net, x, y):
    h, p = net.forward(x)
    for name, a, n in zip(["W1", "T1", "W2", "T2"], net.backward(x, y, h, p),
                          numeric_gradients(net, x, y)):
        print(f"  {name}: max|аналитический - численный| = {np.max(np.abs(a - n)):.2e}")


def add_noise(x, m, rng):
    y = x.copy()
    idx = rng.choice(N_IN, size=m, replace=False)
    y[idx] = 1.0 - y[idx]
    return y


def noise_test(net, X, labels, rng):
    acc_all = np.zeros(M_MAX + 1)
    acc_cls = np.zeros((M_MAX + 1, N_OUT))
    for m in range(M_MAX + 1):
        share = np.zeros(len(X))
        for i, x in enumerate(X):
            hits = sum(int(np.argmax(net.forward(add_noise(x, m, rng))[1]) == labels[i])
                       for _ in range(N_NOISE))
            share[i] = hits / N_NOISE
        acc_all[m] = share.mean()
        for c in range(N_OUT):
            acc_cls[m, c] = share[labels == c].mean()
    return acc_all, acc_cls


def decide(p):
    return None if p.max() < TAU else int(np.argmax(p))


def reject_stats(net, X, labels, name):
    P = probs(net, X)
    rej = P.max(axis=1) < TAU
    ok = rej & (np.argmax(P, axis=1) == labels)
    print(f"{name}: отвергнуто {int(rej.sum())} из {len(X)}, "
          f"из них верно классифицировались бы {int(ok.sum())}")


def describe(net, x, title):
    _, p = net.forward(x)
    print(f"--- {title} ---")
    print_grid(x)
    print("Вероятности: " + ", ".join(f"p{k + 1} = {p[k]:.4f}" for k in range(N_OUT)))
    print(f"Класс: {LETTERS[int(np.argmax(p))]}, уверенность: {p.max():.4f}")
    d = decide(p)
    print("Решение: " + ("не распознано" if d is None else LETTERS[d]))


def functioning_mode(net):
    print(f"Введите {ROWS} строк по {COLS} символов (# и .):")
    grid = [input().strip() for _ in range(ROWS)]
    describe(net, grid_to_vector(grid), "Введённый пример")


def suffix(n_fill):
    return f"{SURNAME}, вариант {VARIANT}, N_fill = {n_fill}"


def plot_convergence(study, n_fill):
    plt.figure(figsize=(8, 5))
    for i, (h, runs) in enumerate(study.items()):
        es, ce = runs[0]["hist_es"], runs[0]["hist_ce"]
        ep = range(1, len(es) + 1)
        plt.semilogy(ep, es, color=f"C{i}", label=f"Es, H = {h}")
        plt.semilogy(ep, ce, color=f"C{i}", ls="--", label=f"CE, H = {h}")
    plt.axhline(EE, color="gray", ls=":")
    plt.xlabel("Эпоха"); plt.ylabel("Ошибка")
    plt.title("Сходимость\n" + suffix(n_fill))
    plt.legend(); plt.grid(True, which="both", alpha=0.3)
    plt.savefig("convergence.png", dpi=150, bbox_inches="tight"); plt.close()


def plot_epochs_scatter(study, n_fill):
    plt.figure(figsize=(6, 5))
    for i, (h, runs) in enumerate(study.items()):
        plt.scatter([i] * len(runs), [r["epochs"] for r in runs], s=50)
    plt.xticks(range(len(study)), [f"H = {h}" for h in study])
    plt.ylabel("Число эпох")
    plt.title("Разброс числа эпох по 5 запускам\n" + suffix(n_fill))
    plt.grid(True, alpha=0.3)
    plt.savefig("epochs_scatter.png", dpi=150, bbox_inches="tight"); plt.close()


def plot_confusion(cm, n_fill):
    plt.figure(figsize=(5, 4.5))
    plt.imshow(cm, cmap="Blues")
    for i in range(N_OUT):
        for j in range(N_OUT):
            plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.xticks(range(N_OUT), LETTERS); plt.yticks(range(N_OUT), LETTERS)
    plt.xlabel("Предсказанный класс"); plt.ylabel("Истинный класс")
    plt.title("Матрица ошибок (тест)\n" + suffix(n_fill))
    plt.savefig("confusion_test.png", dpi=150, bbox_inches="tight"); plt.close()


def plot_noise(acc_all, acc_cls, n_fill):
    ms = range(M_MAX + 1)
    plt.figure(figsize=(7, 5))
    plt.plot(ms, acc_all * 100, "k-o", lw=2.5, label="Все классы")
    for c in range(N_OUT):
        plt.plot(ms, acc_cls[:, c] * 100, "--o", label=f"Класс {LETTERS[c]}")
    plt.axhline(80, color="gray", ls=":")
    plt.xlabel("Число испорченных клеток m"); plt.ylabel("Accuracy, %")
    plt.title("Устойчивость к шуму\n" + suffix(n_fill))
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.savefig("noise_accuracy.png", dpi=150, bbox_inches="tight"); plt.close()


def plot_weight_maps(net, n_fill):
    h = net.W1.shape[0]
    vmax = np.abs(net.W1).max()
    fig, axes = plt.subplots(1, h, figsize=(2.8 * h, 4.2))
    for j, ax in enumerate(np.atleast_1d(axes)):
        im = ax.imshow(net.W1[j].reshape(ROWS, COLS), cmap="bwr", vmin=-vmax, vmax=vmax)
        ax.set_title(f"Нейрон {j + 1}")
        ax.set_xticks(range(COLS)); ax.set_xticklabels(range(1, COLS + 1))
        ax.set_yticks(range(ROWS)); ax.set_yticklabels(range(1, ROWS + 1))
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.suptitle("Карты весов скрытых нейронов\n" + suffix(n_fill))
    fig.savefig("weight_maps.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_uncertain(items, n_fill):
    fig, axes = plt.subplots(1, len(items), figsize=(3.5 * len(items), 4.8))
    for ax, (x, letter, inst, conf) in zip(np.atleast_1d(axes), items):
        ax.imshow(x.reshape(ROWS, COLS), cmap="Greys", vmin=0, vmax=1)
        ax.set_title(f"{letter} №{inst}, p_max = {conf:.3f}", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Самые неуверенные тестовые примеры\n" + suffix(n_fill), y=1.02)
    fig.savefig("uncertain.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def run_study(Xtr, Ytr, Xte, lte):
    study = {}
    for h in (2, H_BASE, 2 * H_BASE):
        study[h] = []
        for seed in range(21, 21 + N_RUNS):
            rng = np.random.default_rng(seed)
            net = MLP(h, rng)
            hist_es, hist_ce, epochs, reached = train(net, Xtr, Ytr, rng)
            study[h].append(dict(net=net, hist_es=hist_es, hist_ce=hist_ce, epochs=epochs,
                                 reached=reached, test_acc=accuracy(lte, predict(net, Xte))))
    return study


def main():
    sys.stdout = Tee("results.txt")
    X, labels, inst = read_dataset("dataset.txt")
    Y = one_hot(labels, N_OUT)
    tr, te = inst <= TRAIN_LAST, inst > TRAIN_LAST
    Xtr, Ytr, ltr = X[tr], Y[tr], labels[tr]
    Xte, lte, ite = X[te], labels[te], inst[te]

    print("Контроль качества датасета")
    n_fill = dataset_quality(X, labels)

    print("\nПроверка градиентов")
    check_gradients(MLP(H_BASE, np.random.default_rng(0)), Xtr[0], Ytr[0])

    study = run_study(Xtr, Ytr, Xte, lte)
    base = study[H_BASE][0]
    net = base["net"]
    pred_tr, pred_te = predict(net, Xtr), predict(net, Xte)

    print(f"\nБазовый эксперимент (H = {H_BASE}, eta = {ETA})")
    print(f"Эпох: {base['epochs']}, критерий достигнут: {base['reached']}")
    print(f"Итоговая Es: {base['hist_es'][-1]:.5f}")
    print(f"Accuracy обучающая: {accuracy(ltr, pred_tr):.4f}")
    print(f"Accuracy тестовая: {accuracy(lte, pred_te):.4f}")
    cm_tr, cm_te = confusion_matrix(ltr, pred_tr), confusion_matrix(lte, pred_te)
    print("Матрица ошибок (обучающая), строки – истина, столбцы – предсказание:")
    print(cm_tr)
    print("Матрица ошибок (тестовая):")
    print(cm_te)
    ok, bad = confidence_stats(net, Xte, lte)
    print(f"Средняя уверенность на верных тестовых: {ok:.4f}, на неверных: {bad:.4f}")
    for i in np.where(pred_te != lte)[0]:
        print(f"  ошибка на тесте: {LETTERS[lte[i]]} №{ite[i]} -> {LETTERS[pred_te[i]]}")

    print("\nИсследование скрытого слоя")
    print("H | эпохи: среднее [min-max] | test acc: среднее [min-max] | не достигли | параметров")
    for h, runs in study.items():
        ep = np.array([r["epochs"] for r in runs])
        ac = np.array([r["test_acc"] for r in runs])
        fails = sum(not r["reached"] for r in runs)
        print(f"{h} | {ep.mean():.1f} [{ep.min()}-{ep.max()}] | "
              f"{ac.mean():.4f} [{ac.min():.4f}-{ac.max():.4f}] | {fails} | "
              f"{runs[0]['net'].n_params()}")

    rng = np.random.default_rng(2026)
    print("\nУстойчивость к шуму")
    acc_all, acc_cls = noise_test(net, Xte, lte, rng)
    for m in range(M_MAX + 1):
        row = ", ".join(f"{LETTERS[c]}: {acc_cls[m, c]:.3f}" for c in range(N_OUT))
        print(f"m = {m}: accuracy = {acc_all[m]:.3f} ({row})")
    m80 = next((m for m in range(M_MAX + 1) if acc_all[m] < 0.8), None)
    print("Наименьшее m, при котором accuracy < 80 %: "
          + (str(m80) if m80 is not None else f"нет (до m = {M_MAX})"))
    print(f"Самая хрупкая буква: {LETTERS[int(np.argmin(acc_cls[1:].mean(axis=0)))]}")

    print("\nКарты весов")
    for j in range(H_BASE):
        letter = LETTERS[int(np.argmax(net.W2[:, j]))]
        top = np.argsort(-np.abs(net.W1[j]))[:3]
        cells = ", ".join(f"({k // COLS + 1}, {k % COLS + 1}): {net.W1[j, k]:+.2f}" for k in top)
        v = ", ".join(f"v{k + 1}{j + 1} = {net.W2[k, j]:+.2f}" for k in range(N_OUT))
        print(f"Нейрон {j + 1}: работает на {letter}; наибольшие |w| (строка, столбец): {cells}; {v}")

    print("\nСамые неуверенные тестовые примеры")
    P_te = probs(net, Xte)
    uncertain = []
    for i in np.argsort(P_te.max(axis=1))[:3]:
        print(f"Класс {LETTERS[lte[i]]}, экземпляр №{ite[i]}:")
        print_grid(Xte[i])
        print("Вероятности: " + ", ".join(f"{LETTERS[k]} = {P_te[i, k]:.4f}" for k in range(N_OUT)))
        uncertain.append((Xte[i], LETTERS[lte[i]], ite[i], P_te[i].max()))

    print("\nКросс-тест на чужом почерке")
    Xo, lo, _ = read_dataset("other.txt")
    print(f"Accuracy на чужом почерке: {accuracy(lo, predict(net, Xo)):.4f}")
    print(f"Accuracy на своём тесте: {accuracy(lte, pred_te):.4f}")
    print(confusion_matrix(lo, predict(net, Xo)))

    print("\n«Чужая» буква и порог отказа")
    Xf, lf, _ = read_dataset("foreign.txt")
    pf = net.forward(Xf[0])[1]
    print(f"Класс: {LETTERS[int(np.argmax(pf))]}, вероятность: {pf.max():.4f}")
    reject_stats(net, Xte, lte, "Тестовая выборка")
    reject_stats(net, Xo, lo, "Чужой почерк")
    reject_stats(net, Xf, lf, "«Чужая» буква")

    plot_convergence(study, n_fill)
    plot_epochs_scatter(study, n_fill)
    plot_confusion(cm_te, n_fill)
    plot_noise(acc_all, acc_cls, n_fill)
    plot_weight_maps(net, n_fill)
    plot_uncertain(uncertain, n_fill)

    print("\nРежим функционирования (демонстрация)")
    for c in range(N_OUT):
        describe(net, Xtr[ltr == c][1], f"Обучающий пример, класс {LETTERS[c]}")
    for c in range(N_OUT):
        describe(net, Xte[lte == c][0], f"Тестовый пример, класс {LETTERS[c]}")
    for src, m in ((Xte[lte == 0][1], 2), (Xte[lte == 2][1], 4)):
        describe(net, add_noise(src, m, rng), f"Искажённый пример, изменено клеток: {m}")
    describe(net, Xf[0], "«Чужая» буква")
    describe(net, Xo[0], "Чужой почерк, пример 1")
    describe(net, Xo[3], "Чужой почерк, пример 2")

    sys.stdout = sys.stdout.out if isinstance(sys.stdout, Tee) else sys.stdout
    functioning_mode(net)


if __name__ == "__main__":
    main()