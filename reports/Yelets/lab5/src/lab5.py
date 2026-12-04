from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

SURNAME, VARIANT = "Елец", 4
LETTERS = ("Е", "Л", "Ц")
H_BASE, LR, M_MAX = 6, 0.20, 6
EE, MAX_EPOCHS = 0.05, 5000
TAU = 0.6
SEEDS = (1, 2, 3, 4, 5)
N_NOISE = 50
W_INIT = 0.5

ROWS, COLS = 7, 5
N_IN, N_OUT = ROWS * COLS, len(LETTERS)

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "results"
OUT_DIR.mkdir(exist_ok=True)

def section(text):
    print(f"\n{text}")

def percent(v):
    return f"{100 * v:.1f}%"

def print_confusion(cm, pad=""):
    print(pad + "ответ:     " + "   ".join(LETTERS))
    for i in range(N_OUT):
        print(pad + f"истина {LETTERS[i]}:  " + "   ".join(str(v) for v in cm[i]))

def grid_to_vector(rows):
    return np.array([1.0 if c == "#" else 0.0 for r in rows for c in r])

def vector_to_grid(v):
    s = "".join("#" if t > 0.5 else "." for t in v)
    return [s[i:i + COLS] for i in range(0, N_IN, COLS)]

def print_grid(v, pad=""):
    for r in vector_to_grid(v):
        print(pad + r)

def read_dataset(path):
    txt = [t.strip() for t in Path(path).read_text(encoding="utf-8").splitlines() if t.strip()]
    step = ROWS + 1
    if len(txt) % step:
        raise ValueError(f"{path}: число строк не кратно {step}")
    X, labels, inst = [], [], []
    for k in range(0, len(txt), step):
        c, n = (int(s) for s in txt[k].split())
        body = txt[k + 1:k + step]
        if any(len(r) != COLS or set(r) - set("#.") for r in body):
            raise ValueError(f"{path}: ошибка в сетке объекта «{txt[k]}»")
        X.append(grid_to_vector(body))
        labels.append(c - 1)
        inst.append(n)
    return np.array(X), np.array(labels), np.array(inst)

def one_hot(labels):
    Y = np.zeros((len(labels), N_OUT))
    Y[np.arange(len(labels)), labels] = 1
    return Y

def dataset_quality(X, labels):
    D = (X[:, None, :] != X[None, :, :]).sum(-1)
    tri = np.triu(np.ones_like(D, bool), 1)
    same = labels[:, None] == labels[None, :]
    quality = {"n_fill": int(X.sum()), "intra": D[same & tri].mean(), "inter": D[~same & tri].mean(),
          "intra_cls": {}, "inter_cls": {}}
    for a in range(N_OUT):
        quality["intra_cls"][a] = D[(labels[:, None] == a) & (labels[None, :] == a) & tri].mean()
        for b in range(a + 1, N_OUT):
            quality["inter_cls"][(a, b)] = D[(labels[:, None] == a) & (labels[None, :] == b)].mean()
    return quality

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

class MLP:
    def __init__(self, hidden, seed):
        r = np.random.default_rng(seed)
        u = lambda *shape: r.uniform(-W_INIT, W_INIT, shape)
        self.params = {"W1": u(hidden, N_IN), "T1": u(hidden), "W2": u(N_OUT, hidden), "T2": u(N_OUT)}
        self.n_hidden = hidden

    def n_params(self):
        return sum(a.size for a in self.params.values())

    def forward(self, x):
        h = sigmoid(x @ self.params["W1"].T - self.params["T1"])
        return h, softmax(h @ self.params["W2"].T - self.params["T2"])

    def predict_proba(self, x):
        return self.forward(x)[1]

    def predict(self, x):
        return self.predict_proba(x).argmax(-1)

    def backward(self, x, y):
        h, p = self.forward(x)
        d_o = p - y
        d_h = (self.params["W2"].T @ d_o) * h * (1 - h)
        return {"W1": np.outer(d_h, x), "T1": -d_h, "W2": np.outer(d_o, h), "T2": -d_o}

    def train_step(self, x, y):
        for k, g in self.backward(x, y).items():
            self.params[k] -= LR * g

def cross_entropy(p, y):
    return -(y * np.log(p + 1e-12)).sum(-1)

def errors(net, X, Y):
    P = net.predict_proba(X)
    return float((0.5 * ((Y - P) ** 2).sum(1)).mean()), float(cross_entropy(P, Y).mean())

def train(net, X, Y, seed):
    r = np.random.default_rng(seed)
    hist_es, hist_ce = [], []
    for _ in range(MAX_EPOCHS):
        for i in r.permutation(len(X)):
            net.train_step(X[i], Y[i])
        es, ce = errors(net, X, Y)
        hist_es.append(es)
        hist_ce.append(ce)
        if es <= EE:
            return hist_es, hist_ce, True
    return hist_es, hist_ce, False

def check_gradients(net, x, y, h=1e-6):
    ana, worst = net.backward(x, y), 0.0
    for name, arr in net.params.items():
        flat = arr.reshape(-1)
        for k in range(flat.size):
            old = flat[k]
            flat[k] = old + h
            up = cross_entropy(net.predict_proba(x), y)
            flat[k] = old - h
            down = cross_entropy(net.predict_proba(x), y)
            flat[k] = old
            worst = max(worst, abs(ana[name].reshape(-1)[k] - (up - down) / (2 * h)))
    return worst

def accuracy(true, pred):
    return float(np.mean(true == pred))

def confusion_matrix(true, pred):
    cm = np.zeros((N_OUT, N_OUT), dtype=int)
    np.add.at(cm, (true, pred), 1)
    return cm

def add_noise(x, m, r):
    z = x.copy()
    k = r.choice(N_IN, m, replace=False)
    z[k] = 1 - z[k]
    return z

def noise_test(net, X, labels, r):
    total, by_cls = [], []
    for m in range(M_MAX + 1):
        hit = np.array([np.mean(net.predict(np.array([add_noise(x, m, r) for _ in range(N_NOISE)])) == t)
                        for x, t in zip(X, labels)])
        total.append(hit.mean())
        by_cls.append([hit[labels == c].mean() for c in range(N_OUT)])
    return np.array(total), np.array(by_cls)

def decide(p):
    return int(p.argmax()) if p.max() >= TAU else None

def reject_stats(net, X, labels):
    P = net.predict_proba(X)
    out = P.max(1) < TAU
    return int(out.sum()), int((out & (P.argmax(1) == labels)).sum())

def describe(net, x, label, truth=None):
    p = net.predict_proba(x)
    v = decide(p)
    print(f"\n{label}")
    print_grid(x)
    print("p1 = {:.4f}, p2 = {:.4f}, p3 = {:.4f}".format(*p))
    print(f"Буква: {LETTERS[p.argmax()]}, уверенность {p.max():.4f}, "
          f"итог: {'не распознано' if v is None else LETTERS[v]}" + (f" (на самом деле {truth})" if truth else ""))

def functioning_mode(net):
    print("\nРежим ввода: 7 строк по 5 символов (# и .), нажмите q для выхода.")
    while True:
        rows = []
        while len(rows) < ROWS:
            s = input(f"строка {len(rows) + 1}: ").strip()
            if s.lower() == "q":
                return
            if len(s) == COLS and not set(s) - set("#."):
                rows.append(s)
            else:
                print("Нужно ровно 5 символов (# или .)")
        describe(net, grid_to_vector(rows), "введённая сетка")

def title(text, n_fill):
    return f"{text}\n{SURNAME}, вариант {VARIANT}, N_fill = {n_fill}"

def save_fig(fig, name):
    fig.savefig(OUT_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)

def make_plots(n_fill, study, cm, noise, wnet, uncertain):
    f, ax = plt.subplots(figsize=(8, 5))
    for i, (h, runs) in enumerate(study.items()):
        es, ce = runs[0]["hist_es"], runs[0]["hist_ce"]
        ax.plot(range(1, len(es) + 1), es, c=f"C{i}", label=f"Es, H={h}")
        ax.plot(range(1, len(ce) + 1), ce, "--", c=f"C{i}", label=f"CE, H={h}")
    ax.axhline(EE, c="gray", ls=":", label="Ee")
    ax.set(yscale="log", xlabel="Эпоха", ylabel="Ошибка (лог. шкала)", title=title("Сходимость", n_fill))
    ax.grid(alpha=.3, which="both")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.legend(ncol=2, fontsize=8)
    save_fig(f, "convergence.png")

    f, ax = plt.subplots(figsize=(6.5, 5))
    for i, (h, runs) in enumerate(study.items()):
        ys = [len(r["hist_es"]) for r in runs]
        ax.scatter(i + np.linspace(-.1, .1, len(ys)), ys, s=55, c=f"C{i}")
    ax.set(xticks=range(len(study)), xticklabels=[f"H = {h}" for h in study], ylabel="Число эпох",
           title=title("Разброс числа эпох по 5 запускам", n_fill))
    ax.grid(alpha=.3, axis="y")
    save_fig(f, "epochs_scatter.png")

    f, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues", vmin=0)
    for i in range(N_OUT):
        for j in range(N_OUT):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=15,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(xticks=range(N_OUT), xticklabels=LETTERS, yticks=range(N_OUT), yticklabels=LETTERS,
           xlabel="Предсказанный класс", ylabel="Истинный класс")
    ax.set_title(title("Матрица ошибок (тест)", n_fill), fontsize=10)
    f.colorbar(im, ax=ax, fraction=.046)
    save_fig(f, "confusion_test.png")

    acc_all, acc_cls = noise
    f, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(range(M_MAX + 1), acc_all * 100, "k-o", lw=2.4, label="Все классы")
    for c in range(N_OUT):
        ax.plot(range(M_MAX + 1), acc_cls[:, c] * 100, "--s", ms=4, label=f"Буква {LETTERS[c]}")
    ax.axhline(80, c="gray", ls=":", label="80 %")
    ax.set(xlabel="Число инвертированных клеток m", ylabel="Accuracy, %", ylim=(-3, 103),
           title=title("Устойчивость к шуму", n_fill))
    ax.grid(alpha=.3)
    ax.legend()
    save_fig(f, "noise_accuracy.png")

    cols = 3
    f, axs = plt.subplots(-(-wnet.n_hidden // cols), cols, figsize=(9.5, 3.9 * -(-wnet.n_hidden // cols)), squeeze=False)
    lim = np.abs(wnet.params["W1"]).max()
    for j, ax in enumerate(axs.flat):
        if j >= wnet.n_hidden:
            ax.axis("off")
            continue
        im = ax.imshow(wnet.params["W1"][j].reshape(ROWS, COLS), cmap="bwr", vmin=-lim, vmax=lim)
        ax.set_title(f"Нейрон {j + 1} → {LETTERS[wnet.params['W2'][:, j].argmax()]}", fontsize=10)
        ax.set_xticks(range(COLS), range(1, COLS + 1))
        ax.set_yticks(range(ROWS), range(1, ROWS + 1))
    f.colorbar(im, ax=axs, shrink=.7)
    f.suptitle(title("Карты весов скрытых нейронов", n_fill), fontsize=11)
    save_fig(f, "weight_maps.png")

    f, axs = plt.subplots(1, len(uncertain), figsize=(3.4 * len(uncertain), 4.8))
    for ax, (x, name, pm) in zip(axs, uncertain):
        ax.imshow(x.reshape(ROWS, COLS), cmap="Greys", vmin=0, vmax=1)
        ax.set_xticks(np.arange(-.5, COLS), minor=True)
        ax.set_yticks(np.arange(-.5, ROWS), minor=True)
        ax.grid(which="minor", c="#999", lw=.5)
        ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
        ax.set_title(f"{name}\np_max = {pm:.3f}", fontsize=10)
    f.suptitle(title("Три самых неуверенных тестовых примера", n_fill), fontsize=11, y=1.08)
    save_fig(f, "uncertain_examples.png")


def main():
    X, labels, inst = read_dataset(BASE_DIR / "dataset.txt")
    quality = dataset_quality(X, labels)
    n_fill = quality["n_fill"]
    section("Датасет:")
    print("Объектов:", len(X), "(" + ", ".join(f"{LETTERS[c]} - {int((labels == c).sum())}" for c in range(N_OUT)) + ")")
    print("N_fill =", n_fill)
    print("Расстояние Хэмминга внутри букв:",
          ", ".join(f"{LETTERS[c]} {v:.2f}" for c, v in quality["intra_cls"].items()), f"(в среднем {quality['intra']:.2f})")
    print("Расстояние Хэмминга между буквами:",
          ", ".join(f"{LETTERS[a]}-{LETTERS[b]} {v:.2f}" for (a, b), v in quality["inter_cls"].items()), f"(в среднем {quality['inter']:.2f})")
    for c, v in quality["intra_cls"].items():
        if v < 3:
            print(f"Внимание: экземпляры буквы {LETTERS[c]} слишком похожи (меньше 3), их надо переписать")
    near = min(quality["inter_cls"], key=quality["inter_cls"].get)

    train_mask = inst <= 7
    Xtr, ltr = X[train_mask], labels[train_mask]
    Xte, lte, ite = X[~train_mask], labels[~train_mask], inst[~train_mask]
    Ytr = one_hot(ltr)
    print(f"Обучающих примеров: {len(Xtr)}, тестовых: {len(Xte)}")

    section("Проверка градиентов:")
    gap = check_gradients(MLP(H_BASE, 0), Xtr[0], Ytr[0])
    print(f"Наибольшее расхождение аналитического и численного градиента: {gap:.2e}")

    study = {}
    for h in (2, H_BASE, 2 * H_BASE):
        study[h] = []
        for seed in SEEDS:
            model = MLP(h, seed)
            hist_es, hist_ce, reached = train(model, Xtr, Ytr, seed)
            study[h].append({"net": model, "hist_es": hist_es, "hist_ce": hist_ce, "reached": reached,
                             "test_acc": accuracy(lte, model.predict(Xte))})

    base = study[H_BASE][0]
    net = base["net"]
    pred_tr, pred_te = net.predict(Xtr), net.predict(Xte)
    cm_tr, cm_te = confusion_matrix(ltr, pred_tr), confusion_matrix(lte, pred_te)
    section(f"Базовый эксперимент (H = {H_BASE}, seed = 1):")
    print(f"Эпох: {len(base['hist_es'])}, Es <= Ee: {'да' if base['reached'] else 'нет'}")
    print(f"Итоговая Es = {base['hist_es'][-1]:.5f}, кросс-энтропия = {base['hist_ce'][-1]:.5f}")
    print(f"Точность на обучающей выборке: {percent(accuracy(ltr, pred_tr))}, на тестовой: {percent(accuracy(lte, pred_te))}")
    print("Матрица ошибок, обучение:")
    print_confusion(cm_tr)
    print("Матрица ошибок, тест:")
    print_confusion(cm_te)
    P = net.predict_proba(Xte)
    right = P.argmax(1) == lte
    mr = P.max(1)[right].mean() if right.any() else float("nan")
    mw = P.max(1)[~right].mean() if (~right).any() else float("nan")
    print(f"Средняя уверенность на верных тестовых: {mr:.4f}, на неверных: "
          f"{'таких нет' if np.isnan(mw) else f'{mw:.4f}'}")
    wrong = []
    print("Тестовые примеры (вероятности Е / Л / Ц):")
    for i, p in enumerate(P):
        k = int(p.argmax())
        mark = ""
        if k != lte[i]:
            wrong.append(f"{LETTERS[lte[i]]}{ite[i]} принята за {LETTERS[k]}")
            mark = "<- ошибка"
        print(f"{LETTERS[lte[i]]}{ite[i]:<3d} {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}  -> {LETTERS[k]}{mark}")
    print("Ошибочно классифицированные тестовые экземпляры:", "; ".join(wrong) if wrong else "нет")

    section("Влияние числа скрытых нейронов:")
    for h, runs in study.items():
        ep = [len(r["hist_es"]) for r in runs]
        ac = [r["test_acc"] for r in runs]
        print(f"H = {h:<2d} параметров {runs[0]['net'].n_params():<3d}, эпох (в среднем {np.mean(ep):.1f}, "
              f"от {min(ep)} до {max(ep)}), точность на тесте (в среднем {percent(np.mean(ac))}, "
              f"от {percent(min(ac))} до {percent(max(ac))}), не достигли Ee - {sum(not r['reached'] for r in runs)}")

    section(f"Устойчивость к шуму ({N_NOISE} зашумлений на каждый тестовый пример):")
    rng = np.random.default_rng(2026)
    acc_all, acc_cls = noise_test(net, Xte, lte, rng)
    for m in range(M_MAX + 1):
        print(f"m = {m}: всего {percent(acc_all[m]):>6},  " + "  ".join(f"{LETTERS[c]} {percent(acc_cls[m, c]):>6}" for c in range(N_OUT)))
    below = np.where(acc_all < .8)[0]
    print("Точность впервые ниже 80% при m =", int(below[0]) if len(below) else "(не опускается до m_max)")
    fragile = int(acc_cls[1:].mean(0).argmin())
    print(f"Хуже всех к шуму устойчива буква {LETTERS[fragile]}")

    section("Скрытые нейроны базовой сети:")
    for j in range(H_BASE):
        v = net.params["W2"][:, j]
        top = np.argsort(-np.abs(net.params["W1"][j]))[:3]
        cells = ", ".join(f"({t // COLS + 1},{t % COLS + 1}), вес: {net.params['W1'][j, t]:+.2f}" for t in top)
        print(f"Нейрон {j + 1}: работает на {LETTERS[v.argmax()]} "
              f"(v: Е {v[0]:+.2f}, Л {v[1]:+.2f}, Ц {v[2]:+.2f}); самые большие веса (строка, столбец): {cells}")

    section("Три самых неуверенных тестовых примера:")
    uncertain = []
    for i in np.argsort(P.max(1))[:3]:
        nm = f"{LETTERS[lte[i]]}{ite[i]} -> {LETTERS[P[i].argmax()]}"
        print(f"{LETTERS[lte[i]]}{ite[i]}: " + ", ".join(f"{LETTERS[c]} {P[i, c]:.4f}" for c in range(N_OUT)))
        print_grid(Xte[i])
        print()
        uncertain.append((Xte[i], nm, P[i].max()))

    other = read_dataset(BASE_DIR / "other.txt") if (BASE_DIR / "other.txt").exists() else None
    foreign = read_dataset(BASE_DIR / "foreign.txt") if (BASE_DIR / "foreign.txt").exists() else None

    section("Чужой почерк:")
    if other:
        po = net.predict(other[0])
        a_o = accuracy(other[1], po)
        print(f"Точность на чужом почерке: {percent(a_o)} ({int(round(a_o * len(po)))} из {len(po)}); "
              f"на собственном тесте было {percent(accuracy(lte, pred_te))}")
        print_confusion(confusion_matrix(other[1], po))
        errs = [f"{LETTERS[t]}{n} принята за {LETTERS[p]}" for t, p, n in zip(other[1], po, other[2]) if t != p]
        print("Ошибки:", "; ".join(errs) if errs else "нет")
    else:
        print("Файл other.txt не найден, этот блок пропущен")

    section("Чужая буква:")
    if foreign:
        pf = net.predict_proba(foreign[0][0])
        print(f"Сеть решила, что это {LETTERS[pf.argmax()]}, вероятность {pf.max():.4f}")
    else:
        print("Файл foreign.txt не найден, этот блок пропущен")

    section(f"Порог отказа {TAU} (сколько примеров отвергнуто и сколько из них были бы верными):")
    r_n, r_ok = reject_stats(net, Xte, lte)
    print(f"Тестовая выборка: {r_n} из {len(Xte)} (верных {r_ok})")
    if other:
        o_n, o_ok = reject_stats(net, other[0], other[1])
        print(f"Чужой почерк: {o_n} из {len(other[0])} (верных {o_ok})")
    if foreign:
        print(f"Чужая буква: {int(pf.max() < TAU)} из 1 (верной классификации у неё нет)")

    make_plots(n_fill, study, cm_te, (acc_all, acc_cls), net, uncertain)

    section("Работа сети на примерах:")
    for c in range(N_OUT):
        describe(net, Xtr[ltr == c][0], f"Обучающий пример, буква {LETTERS[c]}:", LETTERS[c])
    for c in range(N_OUT):
        describe(net, Xte[lte == c][0], f"Тестовый пример, буква {LETTERS[c]}:", LETTERS[c])
    demo_rng = np.random.default_rng(7)
    for i, m in ((0, 2), (4, 5)):
        describe(net, add_noise(Xte[i], m, demo_rng),
                         f"Искажённый пример ({LETTERS[lte[i]]}), изменено клеток - {m}:", LETTERS[lte[i]])
    if foreign:
        describe(net, foreign[0][0], "Чужая буква:")
    if other:
        for k in (0, min(3, len(other[0]) - 1)):
            describe(net, other[0][k], f"Чужой почерк, пример {k + 1}:", LETTERS[other[1][k]])

    functioning_mode(net)

if __name__ == "__main__":
    main()