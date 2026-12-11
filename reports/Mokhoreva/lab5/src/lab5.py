import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

SURNAME, VARIANT = "Мохорева", 9
H_VAR, ETA, M_MAX = 4, 0.20, 10
EE, MAX_EPOCHS = 0.05, 5000
TAU = 0.6
ROWS, COLS = 7, 5
N_IN, N_OUT = ROWS * COLS, 3
LETTERS = {1: "М", 2: "О", 3: "Х"}
MIN_INTRA = 3.0
SEEDS = (1, 2, 3, 4, 5)
N_NOISE = 50
DATA_FILE, OTHER_FILE, FOREIGN_FILE = "dataset.txt", "other_hand.txt", "foreign.txt"

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "results"
OUT_DIR.mkdir(exist_ok=True)
L = [LETTERS[k] for k in range(1, N_OUT + 1)]    

def section(t):
    print(f"\n=== {t} ===")


def percent(v):
    return f"{100 * v:.1f}%"


def grid_to_vector(rows):
    return np.array([1 if ch == "#" else 0 for r in rows for ch in r], dtype=int)


def print_grid(v, pad=""):
    s = "".join("#" if t else "." for t in v)
    for i in range(0, N_IN, COLS):
        print(pad + s[i:i + COLS])


def title(t, n_fill):
    return f"{t}\n{SURNAME}, вариант {VARIANT}, N_fill = {n_fill}"


def save_fig(fig, name):
    fig.savefig(OUT_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def read_dataset(path):
    text = Path(path).read_text(encoding="utf-8").strip()
    X, labels, ids = [], [], []
    for block in text.split("\n\n"):
        lines = block.strip().split("\n")
        c, i = map(int, lines[0].split())
        grid = [ln.strip() for ln in lines[1:]]
        if len(grid) != ROWS or any(len(r) != COLS or set(r) - set("#.") for r in grid):
            raise ValueError(f"Объект {LETTERS[c]}, экз. {i}: нужно {ROWS}×{COLS} из '#'/'.'")
        X.append(grid_to_vector(grid))
        labels.append(c)
        ids.append(i)
    return np.array(X), np.array(labels), np.array(ids)


def hamming(A, B):
    return (A[:, None, :] != B[None, :, :]).sum(-1)


def dataset_quality(X, labels, ids):
    classes = sorted(set(labels.tolist()))
    n_fill = int(X.sum())
    D = hamming(X, X)
    tri = np.triu(np.ones_like(D, bool), 1)
    same = labels[:, None] == labels[None, :]

    print("Объектов:", len(X),
          "(" + ", ".join(f"{LETTERS[c]} — {int((labels == c).sum())}" for c in classes) + ")")
    print("N_fill =", n_fill)
    print("Клеток по классам:",
          ", ".join(f"{LETTERS[c]} {int(X[labels == c].sum())}" for c in classes))

    intra = {c: D[(labels[:, None] == c) & (labels[None, :] == c) & tri].mean() for c in classes}
    print("Расстояние Хэмминга внутри букв:",
          ", ".join(f"{LETTERS[c]} {v:.2f}" for c, v in intra.items()),
          f"(в среднем {D[same & tri].mean():.2f})")
    for c, v in intra.items():
        if v < MIN_INTRA:
            print(f"  Внимание: экземпляры буквы {LETTERS[c]} слишком похожи (< {MIN_INTRA})")

    inter = {(a, b): D[(labels[:, None] == a) & (labels[None, :] == b)].mean()
             for ai, a in enumerate(classes) for b in classes[ai + 1:]}
    print("Расстояние Хэмминга между буквами:",
          ", ".join(f"{LETTERS[a]}-{LETTERS[b]} {v:.2f}" for (a, b), v in inter.items()),
          f"(в среднем {np.mean(list(inter.values())):.2f})")

    dups = [(LETTERS[labels[i]], ids[i], LETTERS[labels[j]], ids[j])
            for i in range(len(X)) for j in range(i + 1, len(X)) if D[i, j] == 0]
    print("Дубликаты (расстояние 0):", dups or "нет")
    return n_fill


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def one_hot(labels):
    Y = np.zeros((len(labels), N_OUT))
    Y[np.arange(len(labels)), labels - 1] = 1.0
    return Y


def init_params(H, rng):
    return {"W1": rng.uniform(-.5, .5, (H, N_IN)), "b1": np.zeros(H),
            "W2": rng.uniform(-.5, .5, (N_OUT, H)), "b2": np.zeros(N_OUT)}


def n_params(H):
    return (N_IN + 1) * H + (H + 1) * N_OUT


def forward(P, X):
    h = sigmoid(X @ P["W1"].T + P["b1"])
    return h, softmax(h @ P["W2"].T + P["b2"])


def cross_entropy(p, y):
    return -np.sum(y * np.log(p + 1e-12))


def backward(P, x, y):
    h, p = forward(P, x)
    d2 = p - y
    d1 = (P["W2"].T @ d2) * h * (1 - h)
    return {"W1": np.outer(d1, x), "b1": d1, "W2": np.outer(d2, h), "b2": d2}


def dataset_errors(P, X, Y):
    _, p = forward(P, X)
    return (0.5 * ((Y - p) ** 2).sum(1)).mean(), (-(Y * np.log(p + 1e-12)).sum(1)).mean()


def train(X, Y, H, eta=ETA, seed=0, ee=EE, max_epochs=MAX_EPOCHS):
    rng = np.random.default_rng(seed)
    P = init_params(H, rng)
    hist_es, hist_ce = [], []
    for epoch in range(1, max_epochs + 1):
        for i in rng.permutation(len(X)):
            g = backward(P, X[i], Y[i])
            for k in P:
                P[k] -= eta * g[k]
        es, ce = dataset_errors(P, X, Y)
        hist_es.append(es)
        hist_ce.append(ce)
        if es <= ee:
            return P, np.array(hist_es), np.array(hist_ce), epoch, True
    return P, np.array(hist_es), np.array(hist_ce), max_epochs, False


def predict(P, X):
    _, p = forward(P, X)
    return p.argmax(-1) + 1, p.max(-1), p


def accuracy(P, X, y):
    return float((predict(P, X)[0] == y).mean())


def confusion(true, pred):
    M = np.zeros((N_OUT, N_OUT), dtype=int)
    np.add.at(M, (true - 1, pred - 1), 1)
    return M


def print_confusion(M, pad=""):
    print(pad + "ответ:     " + "   ".join(L))
    for i in range(N_OUT):
        print(pad + f"истина {L[i]}:  " + "   ".join(f"{v:<3d}" for v in M[i]))


def add_noise(x, m, rng):
    z = x.copy()
    if m > 0:
        idx = rng.choice(len(x), m, replace=False)
        z[idx] = 1 - z[idx]
    return z


def noise_test(P, X, labels, m_max=M_MAX, n_rep=N_NOISE, seed=2026):
    rng = np.random.default_rng(seed)
    total = np.zeros(m_max + 1)
    per_class = np.zeros((m_max + 1, N_OUT))
    for m in range(m_max + 1):
        noisy = np.array([[add_noise(x, m, rng) for _ in range(n_rep)] for x in X]).reshape(-1, N_IN)
        pred = predict(P, noisy)[0].reshape(len(X), n_rep)
        hits = (pred == labels[:, None]).mean(1)
        total[m] = hits.mean()
        for c in range(1, N_OUT + 1):
            per_class[m, c - 1] = hits[labels == c].mean()
    return total, per_class


def numerical_gradient(P, x, y, eps=1e-5):
    G = {}
    for k in P:
        G[k] = np.zeros_like(P[k])
        it = np.nditer(P[k], flags=["multi_index"])
        for _ in it:
            idx = it.multi_index
            old = P[k][idx]
            P[k][idx] = old + eps
            cp = cross_entropy(forward(P, x)[1], y)
            P[k][idx] = old - eps
            cm = cross_entropy(forward(P, x)[1], y)
            P[k][idx] = old
            G[k][idx] = (cp - cm) / (2 * eps)
    return G


def gradient_check(P, x, y):
    ga, gn = backward(P, x, y), numerical_gradient(P, x, y)
    worst = max(np.abs(ga[k] - gn[k]).max() for k in P)
    print(f"Наибольшее расхождение аналитического и численного градиента: {worst:.2e}")
    return worst


def classify_report(P, x, note=""):
    pred, conf, p = predict(P, x[None, :])
    print(f"\n{note}".rstrip())
    print_grid(x, pad="  ")
    print("  p1 = {:.4f}, p2 = {:.4f}, p3 = {:.4f}".format(*p[0]))
    final = L[pred[0] - 1] if conf[0] >= TAU else "не распознано"
    print(f"  Буква: {L[pred[0] - 1]}, уверенность {conf[0]:.4f}, итог: {final}")


def manual_input_mode(P):
    print("\nРучной ввод сетки: 7 строк по 5 символов (# и .). 'q' — выход.")
    while True:
        rows = []
        while len(rows) < ROWS:
            s = input(f"строка {len(rows) + 1}: ").strip()
            if s.lower() == "q":
                return
            if len(s) == COLS and not set(s) - set("#."):
                rows.append(s)
            else:
                print("  нужно ровно 5 символов из '#' и '.'")
        classify_report(P, grid_to_vector(rows), note="Ручной ввод")


def reject_line(P, X, labels, name):
    pred, conf, _ = predict(P, X)
    rej = conf < TAU
    would_ok = int((rej & (pred == labels)).sum()) if labels is not None else 0
    print(f"  {name}: {int(rej.sum())} из {len(X)} (верных {would_ok})")


def main():
    X, labels, ids = read_dataset(BASE_DIR / DATA_FILE)

    section("Контроль качества датасета")
    n_fill = dataset_quality(X, labels, ids)

    tr, te = ids <= 7, ids >= 8
    Xtr, Xte, ltr, lte = X[tr], X[te], labels[tr], labels[te]
    Ytr = one_hot(ltr)
    print(f"\nОбучающих примеров: {len(Xtr)}, тестовых: {len(Xte)}")

    section("Проверка градиентов")
    gradient_check(init_params(H_VAR, np.random.default_rng(SEEDS[0])), Xtr[0], Ytr[0])

    section("Влияние числа скрытых нейронов")
    Hs = [2, H_VAR, 2 * H_VAR]
    study = {H: [dict(zip(("net", "hist_es", "hist_ce", "epochs", "reached",
                          "test_acc"),
                         (*train(Xtr, Ytr, H, ETA, seed=s)[:2],
                          train(Xtr, Ytr, H, ETA, seed=s)[3],
                          train(Xtr, Ytr, H, ETA, seed=s)[4],
                          accuracy(train(Xtr, Ytr, H, ETA, seed=s)[0], Xte, lte))))
                  for s in SEEDS]
             for H in Hs}

    study = {}
    for H in Hs:
        runs = []
        for s in SEEDS:
            net, es_h, ce_h, ep, rch = train(Xtr, Ytr, H, ETA, seed=s)
            runs.append({"net": net, "hist_es": es_h, "hist_ce": ce_h,
                         "epochs": ep, "reached": rch,
                         "test_acc": accuracy(net, Xte, lte)})
        study[H] = runs
        ep = [r["epochs"] for r in runs]
        ac = [r["test_acc"] for r in runs]
        fails = sum(not r["reached"] for r in runs)
        print(f"H = {H:<2d} параметров {n_params(H):<3d}, эпох (в среднем {np.mean(ep):.1f}, "
              f"от {min(ep)} до {max(ep)}), точность на тесте (в среднем {percent(np.mean(ac))}, "
              f"от {percent(min(ac))} до {percent(max(ac))}), не достигли Ee — {fails}")

    base = study[H_VAR][0]
    P = base["net"]
    ptr = predict(P, Xtr)[0]
    pte, cte, pr_te = predict(P, Xte)

    section(f"Базовый эксперимент (H = {H_VAR}, seed = {SEEDS[0]})")
    print(f"Эпох: {base['epochs']}, Es <= Ee: {'да' if base['reached'] else 'нет'}")
    print(f"Итоговая Es = {base['hist_es'][-1]:.5f}, кросс-энтропия = {base['hist_ce'][-1]:.5f}")
    print(f"Точность на обучающей выборке: {percent(accuracy(P, Xtr, ltr))}, "
          f"на тестовой: {percent(accuracy(P, Xte, lte))}")
    print("\nМатрица ошибок, обучение:")
    print_confusion(confusion(ltr, ptr))
    print("Матрица ошибок, тест:")
    Mte = confusion(lte, pte)
    print_confusion(Mte)

    ok = pte == lte
    mr = cte[ok].mean() if ok.any() else float("nan")
    mw = cte[~ok].mean() if (~ok).any() else float("nan")
    print(f"\nСредняя уверенность на верных: {mr:.4f}, на неверных: "
          f"{'таких нет' if np.isnan(mw) else f'{mw:.4f}'}")

    print("\nТестовые примеры (p1 / p2 / p3):")
    errors = []
    for i in range(len(Xte)):
        p1, p2, p3 = pr_te[i]
        mark = "" if pte[i] == lte[i] else "  <- ошибка"
        if pte[i] != lte[i]:
            errors.append(f"{L[lte[i] - 1]}{ids[te][i]} → {L[pte[i] - 1]}")
        print(f"  {L[lte[i] - 1]}{ids[te][i]:<3d} {p1:.4f} {p2:.4f} {p3:.4f}  -> {L[pte[i] - 1]}{mark}")
    print("Ошибки:", "; ".join(errors) if errors else "нет")

    section(f"Устойчивость к шуму ({N_NOISE} зашумлений на пример)")
    total, per_class = noise_test(P, Xte, lte)
    for m in range(M_MAX + 1):
        print(f"  m = {m:2d}: всего {percent(total[m]):>6},  " +
              "  ".join(f"{L[c]} {percent(per_class[m, c]):>6}" for c in range(N_OUT)))
    below = np.where(total < .8)[0]
    print("Точность впервые ниже 80% при m =", int(below[0]) if len(below) else "(не опускается)")
    fragile = int(per_class[1:].mean(0).argmin())
    print(f"Хуже всех к шуму устойчива буква {L[fragile]}")

    section("Скрытые нейроны базовой сети")
    for j in range(H_VAR):
        w, v = P["W1"][j], P["W2"][:, j]
        cells = ", ".join(f"({t // COLS + 1},{t % COLS + 1}): {w[t]:+.2f}"
                          for t in np.argsort(-np.abs(w))[:3])
        print(f"  Нейрон {j + 1}: работает на {L[v.argmax()]} "
              f"(v: " + ", ".join(f"{L[k]} {v[k]:+.2f}" for k in range(N_OUT)) +
              f"); веса: {cells}")

    section("Три самых неуверенных тестовых примера")
    uncertain = []
    for i in np.argsort(cte)[:3]:
        nm = f"{L[lte[i] - 1]}{ids[te][i]} → {L[pte[i] - 1]}"
        print(f"{nm}: " + ", ".join(f"{L[c]} {pr_te[i, c]:.4f}" for c in range(N_OUT)))
        print_grid(Xte[i], pad="  ")
        uncertain.append((Xte[i], nm, cte[i]))

    other = read_dataset(BASE_DIR / OTHER_FILE) if (BASE_DIR / OTHER_FILE).exists() else None
    foreign = read_dataset(BASE_DIR / FOREIGN_FILE) if (BASE_DIR / FOREIGN_FILE).exists() else None

    section("Чужой почерк")
    if other:
        Xo, lo, io = other
        po = predict(P, Xo)[0]
        ao = float((po == lo).mean())
        print(f"Точность: {percent(ao)} ({int(ao * len(po))} из {len(po)}); "
              f"на своём тесте было {percent(accuracy(P, Xte, lte))}")
        print_confusion(confusion(lo, po), pad="  ")
        errs = [f"{L[t - 1]}{n} → {L[p - 1]}" for t, p, n in zip(lo, po, io) if t != p]
        print("Ошибки:", "; ".join(errs) if errs else "нет")
    else:
        print(f"  [{OTHER_FILE} не найден — пропущено]")

    section("Чужая буква")
    if foreign:
        pf, cf, prf = predict(P, foreign[0])
        for i in range(len(pf)):
            print(f"  Сеть решила: {L[pf[i] - 1]}, вероятность {prf[i].max():.4f}")
    else:
        print(f"  [{FOREIGN_FILE} не найден — пропущено]")

    section(f"Порог отказа τ = {TAU}")
    reject_line(P, Xte, lte, "Тест")
    if other:
        reject_line(P, other[0], other[1], "Чужой почерк")
    if foreign:
        reject_line(P, foreign[0], None, "Чужая буква")

    section("Сохранение графиков")

    f, ax = plt.subplots(figsize=(8, 5))
    for i, H in enumerate(Hs):
        es = study[H][0]["hist_es"]
        ce = study[H][0]["hist_ce"]
        ax.plot(range(1, len(es) + 1), es, c=f"C{i}", label=f"Es, H={H}")
        ax.plot(range(1, len(ce) + 1), ce, "--", c=f"C{i}", label=f"CE, H={H}")
    ax.axhline(EE, c="gray", ls=":", label="Ee")
    ax.set(yscale="log", xlabel="Эпоха", ylabel="Ошибка (лог. шкала)",
           title=title("Сходимость", n_fill))
    ax.grid(alpha=.3, which="both")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(ncol=2, fontsize=8)
    save_fig(f, "convergence.png")

    f, ax = plt.subplots(figsize=(6.5, 5))
    for i, H in enumerate(Hs):
        ys = [r["epochs"] for r in study[H]]
        ax.scatter(i + np.linspace(-.1, .1, len(ys)), ys, s=55, c=f"C{i}")
    ax.set(xticks=range(len(Hs)), xticklabels=[f"H = {H}" for H in Hs], ylabel="Число эпох",
           title=title("Разброс числа эпох по 5 запускам", n_fill))
    ax.grid(alpha=.3, axis="y")
    save_fig(f, "epochs_scatter.png")

    f, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(Mte, cmap="Blues", vmin=0)
    for i in range(N_OUT):
        for j in range(N_OUT):
            ax.text(j, i, Mte[i, j], ha="center", va="center", fontsize=15,
                    color="white" if Mte[i, j] > Mte.max() / 2 else "black")
    ax.set(xticks=range(N_OUT), xticklabels=L, yticks=range(N_OUT), yticklabels=L,
           xlabel="Предсказанный класс", ylabel="Истинный класс")
    ax.set_title(title("Матрица ошибок (тест)", n_fill), fontsize=10)
    f.colorbar(im, ax=ax, fraction=.046)
    save_fig(f, "confusion_test.png")

    f, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(range(M_MAX + 1), total * 100, "k-o", lw=2.4, label="Все классы")
    for c in range(N_OUT):
        ax.plot(range(M_MAX + 1), per_class[:, c] * 100, "--s", ms=4, label=f"Буква {L[c]}")
    ax.axhline(80, c="gray", ls=":", label="80 %")
    ax.set(xlabel="Число инвертированных клеток m", ylabel="Accuracy, %", ylim=(-3, 103),
           title=title("Устойчивость к шуму", n_fill))
    ax.grid(alpha=.3); ax.legend()
    save_fig(f, "noise_accuracy.png")

    ncol = 3
    nrow = -(-H_VAR // ncol)
    f, axs = plt.subplots(nrow, ncol, figsize=(9.5, 3.9 * nrow), squeeze=False)
    lim = np.abs(P["W1"]).max()
    for j, ax in enumerate(axs.flat):
        if j >= H_VAR:
            ax.axis("off"); continue
        im = ax.imshow(P["W1"][j].reshape(ROWS, COLS), cmap="bwr", vmin=-lim, vmax=lim)
        ax.set_title(f"Нейрон {j + 1} → {L[P['W2'][:, j].argmax()]}", fontsize=10)
        ax.set_xticks(range(COLS), range(1, COLS + 1))
        ax.set_yticks(range(ROWS), range(1, ROWS + 1))
    f.colorbar(im, ax=axs, shrink=.7)
    f.suptitle(title("Карты весов скрытых нейронов", n_fill), fontsize=11)
    save_fig(f, "weight_maps.png")

    f, axs = plt.subplots(1, len(uncertain), figsize=(3.4 * len(uncertain), 4.8))
    for ax, (x, nm, pm) in zip(axs, uncertain):
        ax.imshow(x.reshape(ROWS, COLS), cmap="Greys", vmin=0, vmax=1)
        ax.set_xticks(np.arange(-.5, COLS), minor=True)
        ax.set_yticks(np.arange(-.5, ROWS), minor=True)
        ax.grid(which="minor", c="#999", lw=.5)
        ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
        ax.set_title(f"{nm}\np_max = {pm:.3f}", fontsize=10)
    f.suptitle(title("Три самых неуверенных тестовых примера", n_fill), fontsize=11, y=1.08)
    save_fig(f, "uncertain_examples.png")
    print(f"Графики сохранены в {OUT_DIR}")

    section("Работа сети на примерах")
    demo_idx = [(Xtr, ltr, tr, i, "обучающая") for i in (0, 8, 16)] + \
               [(Xte, lte, te, i, "тестовая") for i in (0, 4, 8)]
    for X_, l_, m_, i, kind in demo_idx:
        classify_report(P, X_[i], note=f"{kind}, {L[l_[i] - 1]} №{ids[m_][i]}")
    rng = np.random.default_rng(7)
    for m in (3, 6):
        classify_report(P, add_noise(Xte[0], m, rng), note=f"искажено клеток: {m}")
    if foreign:
        classify_report(P, foreign[0][0], note="чужая буква")
    if other:
        classify_report(P, other[0][0], note="чужой почерк")

    if "--manual" in sys.argv:
        manual_input_mode(P)
    else:
        print("\n[подсказка] для ручного ввода сетки: запустите с флагом --manual")


if __name__ == "__main__":
    main()