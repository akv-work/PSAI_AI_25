import numpy as np
import matplotlib.pyplot as plt


def generate_series(a=2.2, b=0.27, c=1.1, d=0.62, length=200):
    k = np.arange(length)
    return a * np.cos(b * k) + c * np.sin(d * k)


def normalize(x, x_min, x_max):
    return (x - x_min) / (x_max - x_min)


def denormalize(x_norm, x_min, x_max):
    return x_min + x_norm * (x_max - x_min)


def create_windows(series, p):
    X, y = [], []
    for i in range(len(series) - p):
        X.append(series[i : i + p])
        y.append(series[i + p])
    return np.array(X), np.array(y)


def sigmoid(s):
    s = np.clip(s, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-s))


def mlp_forward(x, W1, b1, W2, b2):
    S1 = np.dot(x, W1) + b1
    h = sigmoid(S1)
    y_pred = np.dot(h, W2) + b2
    return S1, h, y_pred


def mlp_backward(x, y_true, h, y_pred, W1, b1, W2, b2, alpha):
    delta_out = y_pred - y_true
    delta_hid = delta_out * W2 * (h * (1.0 - h))

    W2 -= alpha * delta_out * h
    b2 -= alpha * delta_out
    W1 -= alpha * (x[:, None] * delta_hid)
    b1 -= alpha * delta_hid
    return W1, b1, W2, b2


def train_mlp(X_train, y_train, p, N, alpha=0.15, Ee=1e-4, max_epochs=20000, seed=42):
    np.random.seed(seed)
    W1 = np.random.uniform(-0.3, 0.3, (p, N))
    b1 = np.random.uniform(-0.3, 0.3, N)
    W2 = np.random.uniform(-0.3, 0.3, N)
    b2 = float(np.random.uniform(-0.3, 0.3))

    errors = []
    epoch = 0
    n_samples = len(X_train)

    while True:
        perm = np.random.permutation(n_samples)
        for idx in perm:
            xi = X_train[idx]
            yi = y_train[idx]
            _, h, y_pred = mlp_forward(xi, W1, b1, W2, b2)
            W1, b1, W2, b2 = mlp_backward(xi, yi, h, y_pred, W1, b1, W2, b2, alpha)

        _, _, y_all = mlp_forward(X_train, W1, b1, W2, b2)
        Es = float(np.mean((y_all - y_train) ** 2))
        errors.append(Es)
        epoch += 1

        if Es <= Ee or epoch >= max_epochs:
            break

    return W1, b1, W2, b2, errors, epoch


def compute_metrics(y_true, y_pred):
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    denom = np.abs(y_true) + np.abs(y_pred) + 1e-12
    smape = float(100.0 * np.mean(2.0 * np.abs(y_true - y_pred) / denom))
    return mae, rmse, smape


def recursive_forecast(init_window_norm, steps, W1, b1, W2, b2):
    window = init_window_norm.copy()
    preds_norm = []
    for _ in range(steps):
        _, _, y_hat = mlp_forward(window, W1, b1, W2, b2)
        preds_norm.append(float(y_hat))
        window = np.append(window[1:], y_hat)
    return np.array(preds_norm)


def print_window_prediction(window_raw, true_val, W1, b1, W2, b2, x_min, x_max, label=""):
    win_norm = normalize(window_raw, x_min, x_max)
    _, _, pred_norm = mlp_forward(win_norm, W1, b1, W2, b2)
    pred_real = denormalize(float(pred_norm), x_min, x_max)
    print(f"[{label}]")
    print(f"  Вход (норм.): {np.round(win_norm, 4)}")
    print(f"  Прогноз (норм.): {float(pred_norm):.4f} | Прогноз (исх.): {pred_real:.4f}")
    if true_val is not None:
        err = abs(true_val - pred_real)
        print(f"  Истинное x(k):   {true_val:.4f} | Абс. ошибка:    {err:.4f}")


def run_interactive_mode(series_raw, p, W1, b1, W2, b2, x_min, x_max):
    print("\n" + "=" * 65)
    print("П. 11. ДЕМОНСТРАЦИЯ РЕЖИМА ФУНКЦИОНИРОВАНИЯ (лучшая модель)")
    print("=" * 65)

    for k in [20, 60, 100]:
        print_window_prediction(series_raw[k - p : k], series_raw[k], W1, b1, W2, b2, x_min, x_max, f"Train k={k}")

    for k in [150, 170, 190]:
        print_window_prediction(series_raw[k - p : k], series_raw[k], W1, b1, W2, b2, x_min, x_max, f"Test k={k}")

    user_normal = series_raw[145 - p : 145].copy()
    print_window_prediction(user_normal, series_raw[145], W1, b1, W2, b2, x_min, x_max, "Польз. окно (без выброса)")

    user_outlier = user_normal.copy()
    user_outlier[-1] = 10.0
    print_window_prediction(user_outlier, None, W1, b1, W2, b2, x_min, x_max, "Польз. окно (с выбросом 10.0)")

    print("\n" + "=" * 65)
    print(f"ИНТЕРАКТИВНЫЙ РЕЖИМ (p={p}).")
    print("Введите индекс k (от p до 199), ИЛИ p чисел через пробел, ИЛИ 'q' для выхода.")
    print("=" * 65)

    while True:
        val = input("Ввод > ").strip()
        if val.lower() == "q":
            break
        try:
            parts = val.split()
            if len(parts) == 1:
                k = int(parts[0])
                if not (p <= k < len(series_raw)):
                    print(f"Индекс k должен быть от {p} до {len(series_raw) - 1}.")
                    continue
                print_window_prediction(series_raw[k - p : k], series_raw[k], W1, b1, W2, b2, x_min, x_max, f"Ряд k={k}")
            elif len(parts) == p:
                win = np.array([float(v) for v in parts])
                print_window_prediction(win, None, W1, b1, W2, b2, x_min, x_max, "Ручное окно")
            else:
                print(f"Нужно ввести либо 1 индекс k, либо ровно {p} чисел.")
        except ValueError:
            print("Ошибка ввода. Повторите попытку.")


def main():
    a, b, c, d = 2.2, 0.27, 1.1, 0.62
    p_var, N_var = 8, 5
    alpha = 0.15
    Ee = 1e-4
    max_epochs = 20000
    seeds = [42, 7, 13, 99, 2024]

    series_raw = generate_series(a, b, c, d, length=200)
    split_idx = 140
    train_raw = series_raw[:split_idx]
    test_raw = series_raw[split_idx:]

    x_min, x_max = float(np.min(train_raw)), float(np.max(train_raw))
    train_norm = normalize(train_raw, x_min, x_max)
    test_norm = normalize(test_raw, x_min, x_max)
    series_norm = normalize(series_raw, x_min, x_max)

    print("=== П. 1-3. ПАРАМЕТРЫ РЯДА И ВЫБОРОК (Вариант 10) ===")
    print(f"Train min = {x_min:.4f}, max = {x_max:.4f}, размах ряда = {np.ptp(series_raw):.4f}")

    # --- Базовый эксперимент (p=8, N=5) ---
    X_tr_base, y_tr_base = create_windows(train_norm, p_var)
    X_te_base, y_te_base = create_windows(test_norm, p_var)
    print(f"Базовое окно p={p_var}: примеров в train = {len(X_tr_base)}, в test = {len(X_te_base)}")

    W1_b, b1_b, W2_b, b2_b, errs_base, ep_base = train_mlp(
        X_tr_base, y_tr_base, p_var, N_var, alpha=alpha, Ee=Ee, max_epochs=max_epochs, seed=42
    )
    _, _, pred_tr_norm = mlp_forward(X_tr_base, W1_b, b1_b, W2_b, b2_b)
    _, _, pred_te_norm = mlp_forward(X_te_base, W1_b, b1_b, W2_b, b2_b)

    pred_tr_real = denormalize(pred_tr_norm, x_min, x_max)
    pred_te_real = denormalize(pred_te_norm, x_min, x_max)
    y_tr_real = denormalize(y_tr_base, x_min, x_max)
    y_te_real = denormalize(y_te_base, x_min, x_max)

    mae_tr, rmse_tr, smape_tr = compute_metrics(y_tr_real, pred_tr_real)
    mae_te, rmse_te, smape_te = compute_metrics(y_te_real, pred_te_real)

    print("\n=== П. 6. БАЗОВЫЙ ЭКСПЕРИМЕНТ (p=8, N=5, seed=42) ===")
    print(f"Эпох: {ep_base} | Итоговая Es (норм.): {errs_base[-1]:.6f}")
    print(f"Train -> MAE={mae_tr:.4f}, RMSE={rmse_tr:.4f}, sMAPE={smape_tr:.2f}%")
    print(f"Test  -> MAE={mae_te:.4f}, RMSE={rmse_te:.4f}, sMAPE={smape_te:.2f}%")

    best_model = {
        "mae": mae_te,
        "p": p_var,
        "N": N_var,
        "weights": (W1_b.copy(), b1_b.copy(), W2_b.copy(), b2_b),
    }

    # --- Исследование размера окна p (N = 5) ---
    p_values = [2, 4, p_var, 2 * p_var]
    conv_curves = {f"p={p_var}, N={N_var} (баз.)": errs_base}

    print("\n=== П. 7. ИССЛЕДОВАНИЕ РАЗМЕРА ОКНА p (N=5, 5 запусков) ===")
    print("  p | Train/Test | Эпохи: среднее (разброс)   | Test MAE: среднее (разброс)    | Не сошлось")
    for p_cur in p_values:
        X_tr, y_tr = create_windows(train_norm, p_cur)
        X_te, y_te = create_windows(test_norm, p_cur)
        y_te_r = denormalize(y_te, x_min, x_max)

        ep_list, mae_list = [], []
        not_conv = 0
        for s in seeds:
            W1, b1, W2, b2, errs, ep = train_mlp(
                X_tr, y_tr, p_cur, N_var, alpha=alpha, Ee=Ee, max_epochs=max_epochs, seed=s
            )
            _, _, p_te_n = mlp_forward(X_te, W1, b1, W2, b2)
            mae_cur, _, _ = compute_metrics(y_te_r, denormalize(p_te_n, x_min, x_max))
            ep_list.append(ep)
            mae_list.append(mae_cur)
            if errs[-1] > Ee:
                not_conv += 1

            if s == 42 and p_cur in (2, 16):
                conv_curves[f"p={p_cur}, N={N_var}"] = errs

            if mae_cur < best_model["mae"]:
                best_model = {"mae": mae_cur, "p": p_cur, "N": N_var, "weights": (W1.copy(), b1.copy(), W2.copy(), b2)}

        print(
            f"{p_cur:3d} |   {len(X_tr):3d}/{len(X_te):2d}   | "
            f"{np.mean(ep_list):7.1f} ({np.min(ep_list):5d}..{np.max(ep_list):5d}) | "
            f"{np.mean(mae_list):.4f} ({np.min(mae_list):.4f}..{np.max(mae_list):.4f}) |    {not_conv}/5",
            flush=True
        )

    # --- Исследование числа скрытых нейронов N (p = 8) ---
    N_values = [1, 2, N_var, 2 * N_var]
    X_tr_8, y_tr_8 = create_windows(train_norm, p_var)
    X_te_8, y_te_8 = create_windows(test_norm, p_var)
    y_te_8_r = denormalize(y_te_8, x_min, x_max)

    print("\n=== П. 8. ИССЛЕДОВАНИЕ ЧИСЛА СКРЫТЫХ НЕЙРОНОВ N (p=8, 5 запусков) ===")
    print("  N | Эпохи: среднее (разброс)   | Test MAE: среднее (разброс)    | Не сошлось")
    for N_cur in N_values:
        ep_list, mae_list = [], []
        not_conv = 0
        for s in seeds:
            W1, b1, W2, b2, errs, ep = train_mlp(
                X_tr_8, y_tr_8, p_var, N_cur, alpha=alpha, Ee=Ee, max_epochs=max_epochs, seed=s
            )
            _, _, p_te_n = mlp_forward(X_te_8, W1, b1, W2, b2)
            mae_cur, _, _ = compute_metrics(y_te_8_r, denormalize(p_te_n, x_min, x_max))
            ep_list.append(ep)
            mae_list.append(mae_cur)
            if errs[-1] > Ee:
                not_conv += 1

            if mae_cur < best_model["mae"]:
                best_model = {"mae": mae_cur, "p": p_var, "N": N_cur, "weights": (W1.copy(), b1.copy(), W2.copy(), b2)}

        print(
            f"{N_cur:3d} | {np.mean(ep_list):7.1f} ({np.min(ep_list):5d}..{np.max(ep_list):5d}) | "
            f"{np.mean(mae_list):.4f} ({np.min(mae_list):.4f}..{np.max(mae_list):.4f}) |    {not_conv}/5",
            flush=True
        )

    # --- П. 9. Рекурсивный прогноз на 30 шагов (для лучшей конфигурации) ---
    bp = best_model["p"]
    bN = best_model["N"]
    W1_best, b1_best, W2_best, b2_best = best_model["weights"]

    steps = 30
    init_win_norm = series_norm[split_idx - bp : split_idx]
    rec_norm = recursive_forecast(init_win_norm, steps, W1_best, b1_best, W2_best, b2_best)
    rec_real = denormalize(rec_norm, x_min, x_max)
    true_rec = series_raw[split_idx : split_idx + steps]
    rec_abs_err = np.abs(true_rec - rec_real)

    series_range = float(np.ptp(series_raw))
    threshold_5pct = 0.05 * series_range
    exceed_steps = np.where(rec_abs_err > threshold_5pct)[0] + 1

    print(f"\n=== П. 9. РЕКУРСИВНЫЙ ПРОГНОЗ (лучшая модель: p={bp}, N={bN}, Test MAE={best_model['mae']:.4f}) ===")
    print(f"Порог 5% от размаха ряда ({series_range:.4f}): {threshold_5pct:.4f}")
    if len(exceed_steps) > 0:
        print(f"Ошибка впервые превышает 5% размаха на шаге: {exceed_steps[0]} (k={split_idx + exceed_steps[0] - 1})")
    else:
        print("Ошибка не превысила 5% размаха на всём горизонте в 30 шагов!")

    # --- Сохранение 5 отдельных графиков для отчёта ---
    k_all = np.arange(len(series_raw))
    k_tr = np.arange(p_var, split_idx)
    k_te = np.arange(split_idx + p_var, len(series_raw))

    # 1. Исходный ряд (п. 1)
    plt.figure(figsize=(9, 4.5))
    plt.plot(k_all, series_raw, color="navy", linewidth=1.5, label="x(k) = 2.2*cos(0.27k) + 1.1*sin(0.62k)")
    plt.axvline(split_idx - 0.5, color="red", linestyle="--", linewidth=1.8, label="Граница train/test (k=140)")
    plt.title("Временной ряд (Вариант 10)")
    plt.xlabel("Индекс k")
    plt.ylabel("x(k)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("fig1_series.png", dpi=200)

    # 2. Одношаговый прогноз на train и test (п. 10.1)
    plt.figure(figsize=(9, 4.5))
    plt.plot(k_all, series_raw, color="black", linewidth=1.3, label="Эталонный ряд")
    plt.plot(k_tr, pred_tr_real, "--", color="blue", linewidth=1.4, label="Прогноз (train)")
    plt.plot(k_te, pred_te_real, "--", color="red", linewidth=1.4, label="Прогноз (test)")
    plt.axvline(split_idx - 0.5, color="green", linestyle=":", linewidth=2, label="Граница train/test (k=140)")
    plt.title(f"Одношаговый прогноз ряда (базовая MLP {p_var}-{N_var}-1)")
    plt.xlabel("Индекс k")
    plt.ylabel("x(k)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("fig2_one_step.png", dpi=200)

    # 3. Сходимость Es (п. 10.2)
    plt.figure(figsize=(8, 4.8))
    for label, curve in conv_curves.items():
        plt.plot(curve, linewidth=1.5, label=label)
    plt.axhline(Ee, color="black", linestyle=":", linewidth=1.5, label="Порог Ee = 1e-4")
    plt.yscale("log")
    plt.title("Сходимость обучения (Es от эпохи, seed=42)")
    plt.xlabel("Эпоха")
    plt.ylabel("MSE Es (логарифмическая шкала)")
    plt.legend()
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("fig3_convergence.png", dpi=200)

    # 4. Диаграмма рассеяния (п. 10.3)
    plt.figure(figsize=(6, 6))
    plt.scatter(y_te_real, pred_te_real, color="purple", alpha=0.8, edgecolors="k", label="Тестовые точки")
    lims = [min(y_te_real.min(), pred_te_real.min()), max(y_te_real.max(), pred_te_real.max())]
    plt.plot(lims, lims, "r--", linewidth=1.5, label="Идеал (y = x)")
    plt.title(f"Диаграмма рассеяния (тест, p={p_var}, N={N_var})")
    plt.xlabel("Эталон x(k)")
    plt.ylabel("Прогноз сети")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("fig4_scatter.png", dpi=200)

    # 5. Рекурсивный прогноз и рост ошибки (п. 9 и 10.4)
    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    step_nums = np.arange(1, steps + 1)

    ax_top.plot(step_nums, true_rec, "o-", color="black", markersize=4, label="Эталон")
    ax_top.plot(step_nums, rec_real, "s--", color="darkorange", markersize=4, label="Рекурсивный прогноз")
    ax_top.set_title(f"Многошаговый рекурсивный прогноз на 30 шагов (p={bp}, N={bN})")
    ax_top.set_ylabel("Значение ряда")
    ax_top.legend()
    ax_top.grid(True, linestyle="--", alpha=0.5)

    ax_bot.plot(step_nums, rec_abs_err, "o-", color="crimson", markersize=4, label="Абсолютная ошибка |x - x_hat|")
    ax_bot.axhline(threshold_5pct, color="black", linestyle="--", label=f"Порог 5% размаха ({threshold_5pct:.3f})")
    ax_bot.set_xlabel("Номер шага (от k=140)")
    ax_bot.set_ylabel("Абсолютная ошибка")
    ax_bot.legend()
    ax_bot.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("fig5_recursive.png", dpi=200)

    print("\n[INFO] Сохранены графики: fig1_series.png .. fig5_recursive.png")
    plt.show()

    run_interactive_mode(series_raw, bp, W1_best, b1_best, W2_best, b2_best, x_min, x_max)


if __name__ == "__main__":
    main()