import numpy as np
import matplotlib.pyplot as plt
C0, C1 = -10.0, 9.0
RANGE = C1 - C0  # 19

# XOR truth table in numeric class labels
X_RAW = np.array([
    [-10.0, -10.0],
    [-10.0,   9.0],
    [  9.0, -10.0],
    [  9.0,   9.0]
], dtype=float)

Y_RAW = np.array([-10.0, 9.0, 9.0, -10.0], dtype=float)

# Normalize targets to (0, 1)
Y_NORM = (Y_RAW - C0) / RANGE  # [-10 -> 0, 9 -> 1]

# Normalize inputs to [-1, 1] by dividing by 10.
# If your Lab 2 used raw inputs, set INPUT_SCALE = 1.0.
INPUT_SCALE = 10.0
X_NORM = X_RAW / INPUT_SCALE

EE = 0.05           # same as Lab 2 for BCE
MAX_EPOCHS = 10000
LR = 0.5

def sigmoid(z):
    z = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z))


def bce_sum(p, y):
    """Sum BCE over all examples, as in Lab 2."""
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return float(-np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

class MLP:
    def __init__(self, hidden_act="sigmoid", seed=0):
        assert hidden_act in ("sigmoid", "relu")
        self.hidden_act = hidden_act

        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, 0.5, size=(2, 2))
        self.b1 = np.full(2, 0.01)
        self.W2 = rng.normal(0.0, 0.5, size=(2, 1))
        self.b2 = np.zeros(1)

    def _act(self, z):
        if self.hidden_act == "sigmoid":
            return sigmoid(z)
        return np.maximum(0.0, z)  

    def _act_deriv(self, z, h):
        if self.hidden_act == "sigmoid":
            return h * (1.0 - h)
        return (z > 0.0).astype(float)  

    def forward(self, X):
        X = np.atleast_2d(X)
        z1 = X @ self.W1 + self.b1
        h = self._act(z1)
        z2 = h @ self.W2 + self.b2
        out = sigmoid(z2)
        return out.ravel()

    def train_online(self, X, y, lr=LR, max_epochs=MAX_EPOCHS, Ee=EE, rng=None):
        if rng is None:
            rng = np.random.default_rng(0)

        n = len(X)
        history = []
        converged = False

        for epoch in range(1, max_epochs + 1):
            for i in rng.permutation(n):
                x = X[i]
                yi = y[i]

                z1 = x @ self.W1 + self.b1
                h = self._act(z1)

                z2 = h @ self.W2 + self.b2
                out = float(sigmoid(z2)[0])

                delta2 = out - yi

                grad_W2 = h.reshape(2, 1) * delta2
                grad_b2 = np.array([delta2])

                delta1 = (self.W2[:, 0] * delta2) * self._act_deriv(z1, h)

                grad_W1 = x.reshape(2, 1) * delta1.reshape(1, 2)
                grad_b1 = delta1

                self.W2 -= lr * grad_W2
                self.b2 -= lr * grad_b2
                self.W1 -= lr * grad_W1
                self.b1 -= lr * grad_b1

            p = self.forward(X)
            Es = bce_sum(p, y)
            history.append(Es)

            if Es <= Ee:
                converged = True
                break

        return history, epoch, converged

def run_one(hidden_act, seed):
    model = MLP(hidden_act, seed)
    rng = np.random.default_rng(seed + 1000)

    hist, epochs, conv = model.train_online(
        X_NORM, Y_NORM,
        lr=LR,
        max_epochs=MAX_EPOCHS,
        Ee=EE,
        rng=rng
    )

    p_norm = model.forward(X_NORM)
    pred_class_norm = (p_norm >= 0.5).astype(int)
    acc = float(np.mean(pred_class_norm == Y_NORM.astype(int)))

    y_real = p_norm * RANGE + C0
    mae = float(np.mean(np.abs(y_real - Y_RAW)))

    return {
        "config": hidden_act,
        "seed": seed,
        "history": hist,
        "epochs": epochs,
        "converged": conv,
        "Es": hist[-1],
        "acc": acc,
        "mae": mae,
        "model": model,
        "p_norm": p_norm,
        "y_real": y_real
    }


def print_table(results):
    print("\n===== РЕЗУЛЬТАТЫ ПО 5 ЗАПУСКАМ =====")
    print(f"{'Конфиг':<10} {'Seed':>4} {'Эпохи':>8} {'Es':>10} {'Acc':>7} {'MAE':>8} {'Сошлась':>9}")
    print("-" * 65)

    for cfg_name, cfg_key in [("Sigmoid", "sigmoid"), ("ReLU", "relu")]:
        for r in results[cfg_key]:
            print(
                f"{cfg_name:<10} {r['seed']:>4} {r['epochs']:>8} "
                f"{r['Es']:>10.6f} {r['acc']:>7.3f} {r['mae']:>8.4f} "
                f"{'да' if r['converged'] else 'нет':>9}"
            )
        epochs_conv = [r["epochs"] for r in results[cfg_key] if r["converged"]]
        if epochs_conv:
            print(f"{cfg_name}: сошлось {len(epochs_conv)}/5, "
                  f"разброс эпох: {min(epochs_conv)}–{max(epochs_conv)}")
        else:
            print(f"{cfg_name}: не сошлось ни одного запуска")
        print("-" * 65)

def choose_representative(results_cfg):
    """Median converged run; if none, first run."""
    conv = sorted(
        [r for r in results_cfg if r["converged"]],
        key=lambda r: r["epochs"]
    )
    if conv:
        return conv[len(conv) // 2]
    return results_cfg[0]


def plot_convergence(rep_sig, rep_relu):
    plt.figure(figsize=(9, 5))
    plt.plot(
        rep_sig["history"],
        label=f"Сигмоида, seed={rep_sig['seed']}, эпох={rep_sig['epochs']}",
        color="tab:blue"
    )
    plt.plot(
        rep_relu["history"],
        label=f"ReLU, seed={rep_relu['seed']}, эпох={rep_relu['epochs']}",
        color="tab:red"
    )
    plt.axhline(EE, color="gray", linestyle="--", label=f"Ee = {EE}")
    plt.xlabel("Эпоха")
    plt.ylabel("Суммарная ошибка Es")
    plt.title("Сходимость BCE: Сигмоида vs ReLU, c0=-10, c1=9")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_epoch_bars(results):
    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.38
    x = np.arange(5)

    for j, (cfg_key, label, color) in enumerate([
        ("sigmoid", "Сигмоида", "tab:blue"),
        ("relu", "ReLU", "tab:red")
    ]):
        vals = [r["epochs"] for r in results[cfg_key]]
        bars = ax.bar(x + (j - 0.5) * width, vals, width, label=label, color=color)

        for bar, r in zip(bars, results[cfg_key]):
            if not r["converged"]:
                bar.set_hatch("//")
                bar.set_edgecolor("black")

    ax.set_xlabel("Seed")
    ax.set_ylabel("Эпохи")
    ax.set_title("Количество эпох по 5 запускам (штриховка — не сошлось)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"seed {i}" for i in range(5)])
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_surface(model, ax, title):
    a = np.linspace(-10.0, 10.0, 200)
    b = np.linspace(-10.0, 10.0, 200)
    A, B = np.meshgrid(a, b)

    grid_raw = np.column_stack([A.ravel(), B.ravel()])
    grid_norm = grid_raw / INPUT_SCALE

    Z_norm = model.forward(grid_norm).reshape(A.shape)
    Z_real = Z_norm * RANGE + C0

    cs = ax.contourf(
        A, B, Z_real,
        levels=np.linspace(C0, C1, 40),
        cmap="viridis"
    )

    ax.scatter(
        X_RAW[:, 0], X_RAW[:, 1],
        c=Y_RAW,
        cmap="coolwarm",
        vmin=C0, vmax=C1,
        edgecolors="k",
        s=120,
        zorder=5
    )

    for (x, y), lab in zip(X_RAW, Y_RAW):
        ax.text(x + 0.3, y + 0.3, f"{lab:g}", fontsize=9, color="black")

    ax.set_xlabel("A")
    ax.set_ylabel("B")
    ax.set_title(title)
    return cs


def plot_surfaces(rep_sig, rep_relu):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    cs1 = plot_surface(rep_sig["model"], axes[0], "Сигмоида: выход сети")
    cs2 = plot_surface(rep_relu["model"], axes[1], "ReLU: выход сети")

    fig.colorbar(cs1, ax=axes[0], label="Выход сети, шкала [-10; 9]")
    fig.colorbar(cs2, ax=axes[1], label="Выход сети, шкала [-10; 9]")
    plt.tight_layout()
    plt.show()


def plot_mae(results):
    labels = ["Сигмоида", "ReLU"]
    keys = ["sigmoid", "relu"]
    means, stds = [], []

    for key in keys:
        vals = [r["mae"] for r in results[key]]
        means.append(np.mean(vals))
        stds.append(np.std(vals))

    plt.figure(figsize=(7, 5))
    bars = plt.bar(
        labels, means,
        yerr=stds,
        capsize=5,
        color=["tab:blue", "tab:red"]
    )

    for bar, v in zip(bars, means):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            v,
            f"{v:.4f}",
            ha="center",
            va="bottom"
        )

    plt.ylabel("MAE в шкале [c0; c1] = [-10; 9]")
    plt.title("Средняя абсолютная ошибка восстановления шкалы")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()

def predict_point(model, A, B):
    x = np.array([[A, B]], dtype=float) / INPUT_SCALE
    p_norm = float(model.forward(x)[0])
    y_real = p_norm * RANGE + C0

    if abs(y_real - C0) <= abs(y_real - C1):
        cls = C0
    else:
        cls = C1

    return p_norm, y_real, cls


def demo_mode(model, name):
    print(f"\n=== Режим функционирования: {name} ===")
    pairs = [
        (-10, -10), (-10, 9), (9, -10), (9, 9),  
        (0, 0), (-5, 5), (5, -5), (2, 2)         
    ]

    for A, B in pairs:
        p_norm, y_real, cls = predict_point(model, A, B)
        print(
            f"A={A:6.1f}, B={B:6.1f} -> "
            f"y_norm={p_norm:.4f}, y_real={y_real:.4f}, класс={cls:g}"
        )


def interactive_mode(model, name):
    print(f"\n=== Интерактивный режим: {name} ===")
    print("Введите A и B из [-10; 10] через пробел. q — выход.")

    while True:
        s = input("> ").strip()
        if s.lower() == "q":
            break

        try:
            A, B = map(float, s.split())
        except ValueError:
            print("Введите два числа.")
            continue

        if not (-10.0 <= A <= 10.0 and -10.0 <= B <= 10.0):
            print("A и B должны быть в диапазоне [-10; 10].")
            continue

        p_norm, y_real, cls = predict_point(model, A, B)
        print(f"Нормализованный выход: {p_norm:.4f}")
        print(f"Выход в исходной шкале: {y_real:.4f}")
        print(f"Ближайший класс: {cls:g}")

if __name__ == "__main__":
    results = {"sigmoid": [], "relu": []}

    for cfg in ["sigmoid", "relu"]:
        for seed in range(5):
            results[cfg].append(run_one(cfg, seed))

    print_table(results)

    rep_sig = choose_representative(results["sigmoid"])
    rep_relu = choose_representative(results["relu"])

    print("\nПредставители:")
    print(f"Сигмоида: seed={rep_sig['seed']}, эпох={rep_sig['epochs']}")
    print(f"ReLU:     seed={rep_relu['seed']}, эпох={rep_relu['epochs']}")

    plot_convergence(rep_sig, rep_relu)
    plot_epoch_bars(results)
    plot_surfaces(rep_sig, rep_relu)
    plot_mae(results)

    demo_mode(rep_sig["model"], "Сигмоида")
    demo_mode(rep_relu["model"], "ReLU")

    interactive_mode(rep_relu["model"], "ReLU")