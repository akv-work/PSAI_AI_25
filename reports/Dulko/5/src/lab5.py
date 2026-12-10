from pathlib import Path
import argparse
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
LETTERS = "ДУЛ"
H, ETA, M_MAX = 6, 0.20, 6
EE, MAX_EPOCHS, TAU = 0.05, 5000, 0.6
SEEDS = [5, 13, 32, 60, 228]

def read_grid(rows):
    if len(rows) != 7 or any(len(row) != 5 or set(row) - {"#", "."} for row in rows):
        raise ValueError("Нужны 7 строк по 5 символов # или .")
    return np.array([cell == "#" for row in rows for cell in row], dtype=float)

def read_dataset(path, count):
    lines = [line for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(lines) != 3 * count * 8:
        raise ValueError(f"{path.name}: ожидалось {3 * count} примеров")
    records = {}
    for i in range(0, len(lines), 8):
        key = tuple(map(int, lines[i].split()))
        if key in records:
            raise ValueError(f"Повтор номера {key}")
        records[key] = read_grid(lines[i + 1:i + 8])
    keys = [(c, n) for c in range(1, 4) for n in range(1, count + 1)]
    if set(keys) != set(records):
        raise ValueError(f"{path.name}: неверная нумерация")
    return np.stack([records[k] for k in keys]), np.array(keys) - [1, 0]

def dataset_quality(x, y):
    i, j = np.triu_indices(len(x), 1)
    distances = np.count_nonzero(x[i] != x[j], axis=1)
    same_class = y[i] == y[j]
    return int(x.sum()), distances[same_class].mean(), distances[~same_class].mean()

def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def init_weights(h, rng):
    return [rng.uniform(-0.5, 0.5, (35, h)), np.zeros(h),
            rng.uniform(-0.5, 0.5, (h, 3)), np.zeros(3)]

def forward(x, model):
    w1, b1, w2, b2 = model
    h = 1 / (1 + np.exp(-np.clip(x @ w1 + b1, -500, 500)))
    return h, softmax(h @ w2 + b2)

def backward(x, target, model):
    h, p = forward(x, model)
    d2 = p - target
    d1 = (model[2] @ d2) * h * (1 - h)
    return [np.outer(x, d1), d1, np.outer(h, d2), d2]

def loss(p, target):
    return -np.sum(target * np.log(np.maximum(p, 1e-300)), axis=-1).mean()

def train(x, target, h, seed):
    rng = np.random.default_rng(seed)
    model = init_weights(h, rng)
    history = []
    for _ in range(MAX_EPOCHS):
        for i in rng.permutation(len(x)):
            for w, g in zip(model, backward(x[i], target[i], model)):
                w -= ETA * g
        _, p = forward(x, model)
        es = np.mean(np.sum((p - target) ** 2, axis=1)) / 2
        history.append((es, loss(p, target)))
        if es <= EE:
            break
    return model, np.array(history)

def gradient_check(x, target):
    model = init_weights(H, np.random.default_rng(SEEDS[0]))
    grads = backward(x, target, model)
    eps = 1e-5
    errors = []
    for weights, grad in zip(model, grads):
        for idx in np.ndindex(weights.shape):
            old = weights[idx]
            weights[idx] = old + eps
            plus = loss(forward(x, model)[1], target)
            weights[idx] = old - eps
            minus = loss(forward(x, model)[1], target)
            weights[idx] = old
            errors.append(abs((plus - minus) / (2 * eps) - grad[idx]))
    return float(max(errors))

def metrics(p, labels):
    guess = p.argmax(axis=1)
    conf = p.max(axis=1)
    correct = guess == labels
    rejected = conf < TAU
    matrix = np.zeros((3, 3), dtype=int)
    np.add.at(matrix, (labels, guess), 1)
    return dict(accuracy=float(correct.mean()), matrix=matrix.tolist(),
                confidence_correct=float(conf[correct].mean()) if correct.any() else None,
                confidence_wrong=float(conf[~correct].mean()) if (~correct).any() else None,
                rejected=int(rejected.sum()), rejected_correct=int((rejected & correct).sum()))

def invert(x, m, rng):
    y = x.copy()
    indices = rng.choice(35, size=m, replace=False)
    y[indices] = 1 - y[indices]
    return y

def noise_test(model, x, labels):
    rng = np.random.default_rng(2026)
    noise = []
    for m in range(M_MAX + 1):
        batch = np.array([invert(v, m, rng) for v in x for _ in range(50)])
        ok = (forward(batch, model)[1].argmax(axis=1) == labels.repeat(50)).reshape(len(x), 50)
        noise.append([ok.mean(), *(ok[labels == c].mean() for c in range(3))])
    return np.array(noise)

def example(name, x, model, truth=None):
    p = forward(x, model)[1]
    winner = int(p.argmax())
    confidence = float(p[winner])
    return dict(name=name, truth=truth, prediction=LETTERS[winner], confidence=confidence,
                decision=LETTERS[winner] if confidence >= TAU else "не распознано",
                probabilities=p.tolist(),
                grid=[''.join('#' if z else '.' for z in row) for row in x.reshape(7, 5)])

def interactive(model):
    while True:
        try:
            first = input("Первая строка сетки (пустая строка для выхода): ").strip()
            if not first:
                return
            v = read_grid([first] + [input().strip() for _ in range(6)])
            show(example("Введённая буква", v, model))
        except EOFError:
            return
        except ValueError as ex:
            print(ex)

def show(r):
    print(r["name"])
    print("\n".join(r["grid"]))
    print(" ".join(f"{c}={p:.4f}" for c, p in zip(LETTERS, r["probabilities"])))
    print(f"Класс {r['prediction']}, уверенность {r['confidence']:.4f}, решение {r['decision']}\n")

def graphs(output, nfill, runs, noise, test_matrix, base, uncertain):
    def save(fig, filename, title, layout=True):
        fig.suptitle(f"{title}\nNfill = {nfill}", fontsize=12)
        if layout:
            fig.tight_layout(rect=(0, 0, 1, 0.88))
        fig.savefig(output / filename, dpi=150, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for h, pack in runs.items():
        history = pack[0][1]
        epochs = np.arange(1, len(history) + 1)
        color = ax.semilogy(epochs, history[:, 0], label=f"H={h}, Es")[0].get_color()
        ax.semilogy(epochs, history[:, 1], "--", color=color, label=f"H={h}, CE")
    ax.axhline(EE, color="gray", ls=":", label="Ee")
    ax.set(xlabel="Эпоха", ylabel="Ошибка")
    ax.grid(alpha=0.2)
    ax.legend(ncol=2)
    save(fig, "1_convergence.png", "Сходимость при разных H")

    fig, ax = plt.subplots(figsize=(6.5, 3.7))
    for h, pack in runs.items():
        ax.scatter(np.arange(1, 6), [len(history) for _, history in pack], label=f"H={h}")
    ax.set(xlabel="Номер запуска", ylabel="Число эпох", xticks=np.arange(1, 6))
    ax.legend()
    ax.grid(alpha=0.2)
    save(fig, "2_epochs.png", "Разброс числа эпох")

    fig, ax = plt.subplots(figsize=(5.4, 4))
    ax.imshow(test_matrix, cmap="Blues", vmin=0, vmax=max(map(max, test_matrix)) or 1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(test_matrix[i][j]), ha="center", va="center",
                    color="white" if test_matrix[i][j] >= 2 else "black")
    ax.set(xlabel="Прогноз", ylabel="Истинный класс", xticks=range(3), yticks=range(3),
           xticklabels=list(LETTERS), yticklabels=list(LETTERS))
    save(fig, "3_confusion.png", "Матрица ошибок на своём тесте")

    fig, ax = plt.subplots(figsize=(7, 4))
    for col, label in enumerate(("Общая", *LETTERS)):
        ax.plot(range(M_MAX + 1), noise[:, col] * 100, "o-", label=label)
    ax.axhline(80, color="gray", ls=":")
    ax.set(xlabel="Число инвертированных клеток m", ylabel="Accuracy, %",
           xticks=range(M_MAX + 1), ylim=(0, 104))
    ax.grid(alpha=0.2)
    ax.legend()
    save(fig, "4_noise.png", "Устойчивость к шуму")

    fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.5))
    limit = np.abs(base[0]).max()
    for j, ax in enumerate(axs.flat):
        image = ax.imshow(base[0][:, j].reshape(7, 5), cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set(title=f"Нейрон {j + 1}", xticks=range(5), yticks=range(7),
               xticklabels=range(1, 6), yticklabels=range(1, 8))
    fig.subplots_adjust(left=0.07, right=0.86, bottom=0.05, top=0.82, wspace=0.4, hspace=0.45)
    scale = fig.add_axes([0.90, 0.17, 0.025, 0.55])
    fig.colorbar(image, cax=scale)
    save(fig, "5_weights.png", "Входные веса скрытых нейронов", layout=False)

    fig, axs = plt.subplots(1, 3, figsize=(7, 3.6))
    for ax, info in zip(axs, uncertain):
        bits = np.array([[c == "#" for c in row] for row in info["grid"]])
        ax.imshow(bits, cmap="gray_r", vmin=0, vmax=1)
        ax.set_title(info["name"] + f" → {info['prediction']}", fontsize=10)
        ax.set_xlabel("  ".join(f"{c} {v:.4f}" for c, v in zip(LETTERS, info["probabilities"])), fontsize=8)
        ax.set(xticks=[], yticks=[])
    save(fig, "6_uncertain.png", "Три самых неуверенных примера")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    x, keys = read_dataset(ROOT / "dataset.txt", 10)
    other, other_keys = read_dataset(ROOT / "other_hand.txt", 2)
    alien = read_grid((ROOT / "alien.txt").read_text(encoding="utf-8-sig").split())
    labels, ids = keys.T
    train_mask = ids <= 7
    xt, yt = x[train_mask], labels[train_mask]
    xe, ye, test_ids = x[~train_mask], labels[~train_mask], ids[~train_mask]
    targets = np.eye(3)[yt]
    nfill, intra, inter = dataset_quality(x, labels)
    gradient_error = gradient_check(xt[0], targets[0])
    runs = {h: [train(xt, targets, h, seed) for seed in SEEDS] for h in (2, H, 2 * H)}
    base, history = runs[H][0]
    pt, pe, po = [forward(v, base)[1] for v in (xt, xe, other)]
    train_stats, test_stats, other_stats = (metrics(p, y) for p, y in
                                          [(pt, yt), (pe, ye), (po, other_keys[:, 0])])
    noise = noise_test(base, xe, ye)
    raw_test = [example(f"{LETTERS[c]}{n}", v, base, LETTERS[c])
                for v, c, n in zip(xe, ye, test_ids)]
    uncertain = sorted(raw_test, key=lambda r: r["confidence"])[:3]
    demos = [example(f"Обучение {LETTERS[c]}1", xt[c * 7], base, LETTERS[c]) for c in range(3)]
    demos += [example(f"Тест {LETTERS[c]}8", xe[c * 3], base, LETTERS[c]) for c in range(3)]
    rng = np.random.default_rng(41)
    demos += [example(f"Тест {LETTERS[ye[i]]}{test_ids[i]}, m={m}", invert(xe[i], m, rng),
                      base, LETTERS[ye[i]]) for i, m in [(0, 2), (3, 4)]]
    alien_result = example("Посторонняя Г", alien, base)
    demos += [alien_result]
    demos.extend(example(f"Другой почерк {LETTERS[c]}{n}", v, base, LETTERS[c])
                 for v, (c, n) in zip(other, other_keys))
    study = []
    for h, pack in runs.items():
        es = [hist[-1, 0] for _, hist in pack]
        study.append(dict(h=h, epochs=[len(hist) for _, hist in pack],
                          accuracy=[float((forward(xe, model)[1].argmax(axis=1) == ye).mean())
                                    for model, _ in pack],
                          failed=sum(int(v > EE) for v in es), parameters=39 * h + 3))
    weights = []
    for j in range(H):
        strongest = np.argsort(-abs(base[0][:, j]))[:3]
        weights.append(dict(cells=[[int(k // 5 + 1), int(k % 5 + 1), float(base[0][k, j])]
                                   for k in strongest], output=base[2][j].tolist()))
    unique = np.array([not np.any(np.all(xt == v, axis=1)) for v in xe])
    scores = dict(nfill=nfill, intra=float(intra), inter=float(inter), seeds=SEEDS,
                  epochs=len(history), es=float(history[-1, 0]), ce=float(history[-1, 1]),
                  gradient_error=gradient_error, train=train_stats, test=test_stats,
                  other=other_stats, test_examples=raw_test, demos=demos,
                  unique_test=dict(count=int(unique.sum()), correct=int((pe[unique].argmax(axis=1) == ye[unique]).sum())),
                  study=study, noise=noise.tolist(), weights=weights, uncertain=uncertain, alien=alien_result)
    (out / "metrics.json").write_text(json.dumps(scores, ensure_ascii=False, indent=2), encoding="utf-8")
    graphs(out, nfill, runs, noise, test_stats["matrix"], base, uncertain)
    print(f"Nfill={nfill}, Хэмминг внутри={intra:.3f}, между={inter:.3f}")
    print(f"Эпохи={len(history)}, Es={history[-1, 0]:.6f}, CE={history[-1, 1]:.6f}")
    print(f"Обучение={train_stats['accuracy']:.4f}, тест={test_stats['accuracy']:.4f}, другой почерк={other_stats['accuracy']:.4f}")
    print(f"Максимальная ошибка проверки градиента: {gradient_error:.2e}")
    for r in demos:
        show(r)
    if args.interactive:
        interactive(base)

if __name__ == "__main__":
    main()
