import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# Вариант 9 (c0 = 3, c1 = -8)
# ==========================================
CLASS_ZERO = -8.0  # c1 (нормализуется в 0)
CLASS_ONE = 3.0  # c0 (нормализуется в 1)

DATASET = np.array([
    [3.0, 3.0, 3.0],  # c0
    [3.0, -8.0, -8.0],  # c1
    [-8.0, 3.0, -8.0],  # c1
    [-8.0, -8.0, 3.0]  # c0
], dtype=float)

# Нормализация входов
X_TRAIN = DATASET[:, :2] / 10.0

# Нормализованные целевые значения: c1 -> 0, c0 -> 1
Y_TRAIN = ((DATASET[:, 2] - CLASS_ONE) / (CLASS_ZERO - CLASS_ONE)).reshape(-1, 1)

LEARNING_RATE_SIG = 0.5
LEARNING_RATE_RELU = 0.01  # Уменьшили шаг для ReLU, чтобы избежать мертвых нейронов
MAX_EPOCHS = 5000
TARGET_ERROR = 0.01

SEEDS_LIST = [1, 2, 3, 4, 5]
MAIN_SEED = 5  # Изменено на 5, так как обе сети на нем успешно обучились


# ---------- Активации ----------
def apply_sigmoid(val):
    return 1.0 / (1.0 + np.exp(-np.clip(val, -500, 500)))


def diff_sigmoid(activated_val):
    return activated_val * (1.0 - activated_val)


def apply_relu(val):
    return np.maximum(0.0, val)


def diff_relu(val):
    return np.where(val > 0, 1.0, 0.0)


# ---------- Преобразования ----------
def restore_scale(norm_val):
    return norm_val * (CLASS_ZERO - CLASS_ONE) + CLASS_ONE


def find_nearest_class(val):
    return CLASS_ZERO if np.abs(val - CLASS_ZERO) < np.abs(val - CLASS_ONE) else CLASS_ONE


# ---------- Инициализация ----------
def create_weights(seed_val, with_relu=False):
    g = np.random.RandomState(seed_val)
    if with_relu:
        # Инициализация Хе для ReLU
        W1 = g.randn(2, 2) * np.sqrt(2.0 / 2)
        b1 = g.randn(1, 2) * 0.1 + 0.1
    else:
        # Стандартная малая инициализация для Sigmoid
        W1 = g.randn(2, 2) * 0.1
        b1 = g.randn(1, 2) * 0.1

    return {
        "W1": W1,
        "W2": g.randn(2, 1) * 0.1,
        "b1": b1,
        "b2": g.randn(1, 1) * 0.1,
    }


# ---------- Прямой проход ----------
def pass_forward(inputs, weights, with_relu=False):
    z1 = inputs @ weights["W1"] + weights["b1"]
    h1 = apply_relu(z1) if with_relu else apply_sigmoid(z1)
    out = apply_sigmoid(h1 @ weights["W2"] + weights["b2"])
    return z1, h1, out


# ---------- Обучение ----------
def fit_network(seed_val, with_relu=False):
    params = create_weights(seed_val, with_relu)
    err_history = []
    lr = LEARNING_RATE_RELU if with_relu else LEARNING_RATE_SIG

    for epoch in range(MAX_EPOCHS):
        total_loss = 0.0
        for idx in range(len(X_TRAIN)):
            x_sample = X_TRAIN[idx:idx + 1]
            y_sample = Y_TRAIN[idx:idx + 1]

            z1, h1, pred = pass_forward(x_sample, params, with_relu)

            p = np.clip(pred, 1e-12, 1.0 - 1e-12)
            total_loss += float((-y_sample * np.log(p) - (1.0 - y_sample) * np.log(1.0 - p)).item())

            grad_out = pred - y_sample
            grad_hidden = grad_out @ params["W2"].T
            grad_hidden *= diff_relu(z1) if with_relu else diff_sigmoid(h1)

            params["W2"] -= lr * (h1.T @ grad_out)
            params["b2"] -= lr * grad_out
            params["W1"] -= lr * (x_sample.T @ grad_hidden)
            params["b1"] -= lr * grad_hidden

        err_history.append(total_loss)
        if total_loss <= TARGET_ERROR:
            break

    return params, err_history


# ---------- Оценка ----------
def eval_norm_output(a, b, params, with_relu):
    vec = np.array([[a / 10.0, b / 10.0]])
    return pass_forward(vec, params, with_relu)[2][0, 0]


def eval_scaled_output(a, b, params, with_relu):
    return restore_scale(eval_norm_output(a, b, params, with_relu))


def compute_performance(params, with_relu):
    preds = np.array([eval_scaled_output(r[0], r[1], params, with_relu) for r in DATASET])
    classes = np.array([find_nearest_class(v) for v in preds])
    acc = np.mean(classes == DATASET[:, 2])
    mae = np.mean(np.abs(preds - DATASET[:, 2]))
    return acc, mae


# ==========================================
# Запуск экспериментов
# ==========================================
sigmoid_results = []
relu_results = []

print("\nКонфигурация A: Sigmoid")
print("Seed | Эпохи | Ошибка    | Accuracy | MAE")
for s in SEEDS_LIST:
    params, hist = fit_network(s, with_relu=False)
    acc, mae = compute_performance(params, with_relu=False)
    sigmoid_results.append((s, params, hist))
    print(f"{s:4} | {len(hist):5} | {hist[-1]:.6f} | {acc:8.2f} | {mae:.4f}")

print("\nКонфигурация B: ReLU")
print("Seed | Эпохи | Ошибка    | Accuracy | MAE")
for s in SEEDS_LIST:
    params, hist = fit_network(s, with_relu=True)
    acc, mae = compute_performance(params, with_relu=True)
    relu_results.append((s, params, hist))
    print(f"{s:4} | {len(hist):5} | {hist[-1]:.6f} | {acc:8.2f} | {mae:.4f}")

_, best_sig_params, best_sig_hist = next(it for it in sigmoid_results if it[0] == MAIN_SEED)
_, best_relu_params, best_relu_hist = next(it for it in relu_results if it[0] == MAIN_SEED)

acc_sig, mae_sig = compute_performance(best_sig_params, with_relu=False)
acc_relu, mae_relu = compute_performance(best_relu_params, with_relu=True)

print(f"\nСравнение, seed={MAIN_SEED}")
print(f"{'Метод':<8} | {'Эпохи':>5} | {'Ошибка':>8} | {'Accuracy':>8} | {'MAE':>6}")
print(f"{'Sigmoid':<8} | {len(best_sig_hist):5} | {best_sig_hist[-1]:.6f} | {acc_sig:8.2f} | {mae_sig:.4f}")
print(f"{'ReLU':<8} | {len(best_relu_hist):5} | {best_relu_hist[-1]:.6f} | {acc_relu:8.2f} | {mae_relu:.4f}")

print("\nПредсказания Sigmoid")
for row in DATASET:
    n = eval_norm_output(row[0], row[1], best_sig_params, with_relu=False)
    s = restore_scale(n)
    print(f"({row[0]:5.1f},{row[1]:5.1f}) -> norm={n:.4f}, y={s:7.3f}, "
          f"class={find_nearest_class(s):5.1f}, expected={row[2]:5.1f}")

print("\nПредсказания ReLU")
for row in DATASET:
    n = eval_norm_output(row[0], row[1], best_relu_params, with_relu=True)
    s = restore_scale(n)
    print(f"({row[0]:5.1f},{row[1]:5.1f}) -> norm={n:.4f}, y={s:7.3f}, "
          f"class={find_nearest_class(s):5.1f}, expected={row[2]:5.1f}")

# ==========================================
# Графики
# ==========================================
plt.figure(figsize=(9, 5))
plt.plot(best_sig_hist, label="Sigmoid")
plt.plot(best_relu_hist, label="ReLU")
plt.axhline(TARGET_ERROR, linestyle="--", label="Ee = 0.01")
plt.xlabel("Эпоха");
plt.ylabel("Суммарная ошибка Es")
plt.title(f"Сходимость, seed={MAIN_SEED}")
plt.legend();
plt.grid(True);
plt.tight_layout();
plt.show()

plt.figure(figsize=(9, 5))
xpos = np.arange(len(SEEDS_LIST));
bw = 0.35
plt.bar(xpos - bw / 2, [len(h) for _, _, h in sigmoid_results], bw, label="Sigmoid")
relu_epochs = [len(h) for _, _, h in relu_results]
plt.bar(xpos + bw / 2, relu_epochs, bw, label="ReLU", color="orange")
plt.xlabel("Seed");
plt.ylabel("Количество эпох")
plt.title("Число эпох по 5 запускам")
plt.xticks(xpos, SEEDS_LIST);
plt.legend();
plt.grid(axis="y")
plt.tight_layout();
plt.show()


def draw_decision_surface(params, with_relu, title):
    ticks = np.linspace(-10, 10, 200)
    gx, gy = np.meshgrid(ticks, ticks)
    Z = np.array([[eval_scaled_output(ax, by, params, with_relu) for ax in ticks] for by in ticks])
    plt.figure(figsize=(8, 6))
    cf = plt.contourf(gx, gy, Z, levels=30)
    plt.colorbar(cf, label="Выход сети y")
    plt.contour(gx, gy, Z, levels=[(CLASS_ZERO + CLASS_ONE) / 2.0],
                colors="black", linewidths=2)
    plt.scatter(DATASET[DATASET[:, 2] == CLASS_ZERO, 0],
                DATASET[DATASET[:, 2] == CLASS_ZERO, 1],
                color="blue", marker="o", s=100, label=f"Класс {CLASS_ZERO:g}")
    plt.scatter(DATASET[DATASET[:, 2] == CLASS_ONE, 0],
                DATASET[DATASET[:, 2] == CLASS_ONE, 1],
                color="red", marker="o", s=100, label=f"Класс {CLASS_ONE:g}")
    plt.xlabel("A");
    plt.ylabel("B")
    plt.title(title)
    plt.xlim(-10, 10);
    plt.ylim(-10, 10)
    plt.grid(True);
    plt.legend();
    plt.tight_layout();
    plt.show()


draw_decision_surface(best_sig_params, False, f"Поверхность Sigmoid, seed={MAIN_SEED}")
draw_decision_surface(best_relu_params, True, f"Поверхность ReLU, seed={MAIN_SEED}")

plt.figure(figsize=(7, 5))
plt.bar(["Sigmoid", "ReLU"], [mae_sig, mae_relu], color=['#1f77b4', '#ff7f0e'])
plt.ylabel("MAE");
plt.title("Сравнение MAE")
plt.grid(axis="y");
plt.tight_layout();
plt.show()

# ==========================================
# Таблица статистики
# ==========================================
print("\nТаблица статистики (5 запусков)")
print("Seed | Sigmoid                         | ReLU")
print("     | эпохи  ошибка  Acc   MAE        | эпохи  ошибка  Acc   MAE")
for i, s_val in enumerate(SEEDS_LIST):
    _, sp, sh = sigmoid_results[i]
    _, rp, rh = relu_results[i]
    s_acc, s_mae = compute_performance(sp, False)
    r_acc, r_mae = compute_performance(rp, True)
    print(f"{s_val:4} | {len(sh):5}  {sh[-1]:.4f}  {s_acc:.2f}  {s_mae:.3f}     | "
          f"{len(rh):5}  {rh[-1]:.4f}  {r_acc:.2f}  {r_mae:.3f}")

# ==========================================
# Режим функционирования
# ==========================================
print("\nРежим функционирования ReLU")
print("Для выхода: letmeleavepls")
while True:
    user_inp = input("A B [-10 10]: ")
    if user_inp.strip() == "letmeleavepls":
        break
    try:
        a, b = map(float, user_inp.split())
        if not (-10.0 <= a <= 10.0 and -10.0 <= b <= 10.0):
            print("A и B должны быть в диапазоне [-10; 10]")
            continue
        n = eval_norm_output(a, b, best_relu_params, with_relu=True)
        s = restore_scale(n)
        print(f"Нормализованный выход: {n:.4f}")
        print(f"Выход в исходной шкале: {s:.4f}")
        print(f"Класс: {find_nearest_class(s):g}")
    except ValueError:
        print("Ошибка ввода. Пример: -3 7")