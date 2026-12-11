
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. Параметры варианта 10
# ==========================================
a, b, c, d = 2.2, 0.27, 1.1, 0.62
p_var, N_var = 8, 5
K_max = 200
train_split = 140

# ==========================================
# 2. Генерация и нормализация данных
# ==========================================
def generate_series():
    k = np.arange(K_max)
    return a * np.cos(b * k) + c * np.sin(d * k)


def min_max_normalize(data, train_len):
    x_min = np.min(data[:train_len])
    x_max = np.max(data[:train_len])
    return (data - x_min) / (x_max - x_min), x_min, x_max


def denormalize(data_norm, x_min, x_max):
    return data_norm * (x_max - x_min) + x_min


def create_windows(data, p):
    X, Y = [], []

    for i in range(len(data) - p):
        X.append(data[i:i + p])
        Y.append(data[i + p])

    return np.array(X), np.array(Y).reshape(-1, 1)


# ==========================================
# 3. Класс MLP
# ==========================================
class MLP:
    def __init__(self, p, N, lr=0.05, seed=42):
        np.random.seed(seed)

        self.lr = lr

        self.W1 = np.random.uniform(-0.1, 0.1, (p, N))
        self.b1 = np.random.uniform(-0.1, 0.1, (1, N))

        self.W2 = np.random.uniform(-0.1, 0.1, (N, 1))
        self.b2 = np.random.uniform(-0.1, 0.1, (1, 1))

    def sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

    def train(self, X, Y, Ee=1e-4, max_epochs=20000):
        N_samples = len(X)
        history = []

        for epoch in range(max_epochs):
            indices = np.random.permutation(N_samples)
            total_error = 0.0

            for i in indices:
                xi = X[i:i + 1]
                yi = Y[i:i + 1]

                # Forward
                z1 = np.dot(xi, self.W1) + self.b1
                a1 = self.sigmoid(z1)

                y_pred = np.dot(a1, self.W2) + self.b2

                # Error
                error = 0.5 * (y_pred - yi) ** 2
                total_error += error[0, 0]

                # Backward
                delta2 = y_pred - yi
                delta1 = np.dot(delta2, self.W2.T) * a1 * (1 - a1)

                # Update
                self.W2 -= self.lr * np.dot(a1.T, delta2)
                self.b2 -= self.lr * delta2

                self.W1 -= self.lr * np.dot(xi.T, delta1)
                self.b1 -= self.lr * delta1

            Es = total_error / N_samples
            history.append(Es)

            if Es <= Ee:
                break

        return epoch + 1, Es, history

    def predict(self, X):
        z1 = np.dot(X, self.W1) + self.b1
        a1 = self.sigmoid(z1)

        return np.dot(a1, self.W2) + self.b2


# ==========================================
# 4. Метрики
# ==========================================
def calc_metrics(y_true, y_pred):
    mae = np.mean(np.abs(y_true - y_pred))

    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))

    denom = np.abs(y_true) + np.abs(y_pred)

    smape = np.mean(
        200.0 * np.abs(y_true - y_pred) / (denom + 1e-8)
    )

    return mae, rmse, smape


# ==========================================
# 5. Основной сценарий
# ==========================================
series = generate_series()

series_norm, x_min, x_max = min_max_normalize(
    series, train_split
)

X_train, Y_train = create_windows(
    series_norm[:train_split], p_var
)

X_test, Y_test = create_windows(
    series_norm[train_split - p_var:], p_var
)

Y_test_real = denormalize(Y_test, x_min, x_max)

print("--- Базовый эксперимент (p=8, N=5) ---")

model_base = MLP(p=p_var, N=N_var)

epochs, Es, hist = model_base.train(
    X_train, Y_train
)

print(f"Эпох: {epochs}")
print(f"Итоговая Es: {Es:.6f}")

pred_train_norm = model_base.predict(X_train)
pred_test_norm = model_base.predict(X_test)

pred_train_real = denormalize(
    pred_train_norm, x_min, x_max
)

pred_test_real = denormalize(
    pred_test_norm, x_min, x_max
)

mae_tr, rmse_tr, smape_tr = calc_metrics(
    denormalize(Y_train, x_min, x_max),
    pred_train_real
)

mae_te, rmse_te, smape_te = calc_metrics(
    Y_test_real,
    pred_test_real
)

print(
    f"Train: MAE={mae_tr:.4f}, "
    f"RMSE={rmse_tr:.4f}, "
    f"sMAPE={smape_tr:.2f}%"
)

print(
    f"Test:  MAE={mae_te:.4f}, "
    f"RMSE={rmse_te:.4f}, "
    f"sMAPE={smape_te:.2f}%"
)


# ==========================================
# 6. Исследования окна и скрытого слоя
# ==========================================
def run_experiment(p, N, seeds=(42, 1, 2, 3, 4)):
    epochs_list = []
    mae_list = []
    failed_runs = 0

    Xtr, Ytr = create_windows(
        series_norm[:train_split], p
    )

    Xte, Yte = create_windows(
        series_norm[train_split - p:], p
    )

    Yte_real = denormalize(Yte, x_min, x_max)

    for seed in seeds:
        model = MLP(
            p=p,
            N=N,
            lr=0.05,
            seed=seed
        )

        ep, final_error, history = model.train(
            Xtr,
            Ytr,
            Ee=1e-4,
            max_epochs=20000
        )

        pred_te = model.predict(Xte)

        pred_te_real = denormalize(
            pred_te, x_min, x_max
        )

        mae = calc_metrics(
            Yte_real, pred_te_real
        )[0]

        epochs_list.append(ep)
        mae_list.append(mae)

        if final_error > 1e-4:
            failed_runs += 1

    return (
        np.mean(epochs_list),
        np.std(epochs_list),
        np.mean(mae_list),
        np.std(mae_list),
        failed_runs
    )


# Исследование размера окна
print("\n--- Исследование окна p (N=5) ---")

p_sizes = [2, 4, 8, 16]
p_results = []

for p in p_sizes:
    ep_m, ep_s, mae_m, mae_s, failed = run_experiment(
        p, N_var
    )

    p_results.append(
        (p, ep_m, ep_s, mae_m, mae_s, failed)
    )

    print(
        f"p={p:2d}: "
        f"Эпохи={ep_m:.1f}±{ep_s:.1f}, "
        f"MAE={mae_m:.4f}±{mae_s:.4f}, "
        f"Не достигли критерия: {failed}/5"
    )


# Исследование количества скрытых нейронов
print("\n--- Исследование нейронов N (p=8) ---")

n_sizes = [1, 2, 5, 10]
n_results = []

for N in n_sizes:
    ep_m, ep_s, mae_m, mae_s, failed = run_experiment(
        p_var, N
    )

    n_results.append(
        (N, ep_m, ep_s, mae_m, mae_s, failed)
    )

    print(
        f"N={N:2d}: "
        f"Эпохи={ep_m:.1f}±{ep_s:.1f}, "
        f"MAE={mae_m:.4f}±{mae_s:.4f}, "
        f"Не достигли критерия: {failed}/5"
    )


# ==========================================
# 7. Многошаговый прогноз (30 шагов)
# ==========================================
print("\n--- Многошаговый прогноз ---")

last_window = series_norm[
    train_split - p_var:train_split
].copy()

recursive_preds_norm = []

for _ in range(30):
    pred = model_base.predict(
        last_window.reshape(1, -1)
    )[0, 0]

    recursive_preds_norm.append(pred)

    last_window = np.append(
        last_window[1:], pred
    )

recursive_preds_real = denormalize(
    np.array(recursive_preds_norm),
    x_min,
    x_max
)

true_values_real = series[
    train_split:train_split + 30
]

range_series = np.max(series) - np.min(series)

threshold = 0.05 * range_series

abs_errors = np.abs(
    true_values_real - recursive_preds_real
)

exceed_steps = np.where(abs_errors > threshold)[0]

if len(exceed_steps) > 0:
    step = exceed_steps[0]

    print(
        f"Ошибка превысила 5% размаха "
        f"на шаге {step + 1}"
    )

    print(
        f"Абсолютная ошибка: {abs_errors[step]:.4f}"
    )

    print(
        f"Порог: {threshold:.4f}"
    )
else:
    print(
        "Ошибка не превысила 5% размаха за 30 шагов."
    )


# ==========================================
# 8. Визуализация
# ==========================================
plt.figure(figsize=(15, 10))

# График 1: Ряд и прогноз
plt.subplot(2, 2, 1)

plt.plot(
    range(K_max),
    series,
    label="Истинный ряд",
    color="black",
    alpha=0.6
)

plt.axvline(
    x=train_split,
    color="red",
    linestyle="--",
    label="Train/Test split"
)

plt.plot(
    range(p_var, train_split),
    pred_train_real,
    color="blue",
    linestyle="none",
    marker=".",
    markersize=2,
    label="Прогноз Train"
)

plt.plot(
    range(train_split, K_max),
    pred_test_real,
    color="green",
    linestyle="none",
    marker=".",
    markersize=3,
    label="Прогноз Test"
)

plt.title("Ряд и одношаговый прогноз")
plt.xlabel("k")
plt.legend()
plt.grid(True)


# График 2: Сходимость
plt.subplot(2, 2, 2)

plt.plot(
    hist,
    label="Базовая (p=8, N=5)"
)

_, _, hist_p2 = MLP(
    2, N_var, seed=42
).train(
    *create_windows(series_norm[:train_split], 2)
)

_, _, hist_p16 = MLP(
    16, N_var, seed=42
).train(
    *create_windows(series_norm[:train_split], 16)
)

plt.plot(hist_p2, label="p=2")
plt.plot(hist_p16, label="p=16")

plt.yscale("log")

plt.title("Сходимость (логарифмическая шкала)")
plt.xlabel("Эпоха")
plt.ylabel("MSE (норм.)")

plt.legend()
plt.grid(True)


# График 3: Scatter
plt.subplot(2, 2, 3)

plt.scatter(
    Y_test_real,
    pred_test_real,
    alpha=0.6,
    color="purple"
)

lims = [
    np.min([plt.xlim(), plt.ylim()]),
    np.max([plt.xlim(), plt.ylim()])
]

plt.plot(
    lims,
    lims,
    "k--",
    label="y = x"
)

plt.title("Эталон vs Прогноз (Test)")
plt.xlabel("Эталон")
plt.ylabel("Прогноз")

plt.legend()
plt.grid(True)


# График 4: Рекурсивный прогноз
plt.subplot(2, 2, 4)

steps = range(1, 31)

plt.plot(
    steps,
    true_values_real,
    label="Эталон",
    marker="o"
)

plt.plot(
    steps,
    recursive_preds_real,
    label="Рекурсивный прогноз",
    marker="x"
)

plt.title("Рекурсивный прогноз (30 шагов)")
plt.xlabel("Шаг")
plt.ylabel("Значение")

plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("results.png", dpi=300)
plt.show()


# ==========================================
# 9. Режим функционирования
# ==========================================
print("\n--- Режим функционирования ---")


def predict_window(window_raw, model):
    window_norm = (
        np.array(window_raw) - x_min
    ) / (x_max - x_min)

    pred_norm = model.predict(
        window_norm.reshape(1, -1)
    )[0, 0]

    pred_real = denormalize(
        pred_norm, x_min, x_max
    )

    return window_norm, pred_norm, pred_real


test_windows = [
    series[0:p_var],
    series[70:70 + p_var],
    series[130 - p_var:130],
    series[140:140 + p_var],
    series[170:170 + p_var],
    np.array([1.0, 2.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0]),
    np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
]

for i, w in enumerate(test_windows):
    w_norm, p_norm, p_real = predict_window(
        w, model_base
    )

    print(f"\nОкно {i + 1}: {w}")

    print(
        f"  Норм. входы: {np.round(w_norm, 2)}"
    )

    print(
        f"  Прогноз (норм): {p_norm:.4f}"
    )

    print(
        f"  Прогноз (исх): {p_real:.4f}"
    )
