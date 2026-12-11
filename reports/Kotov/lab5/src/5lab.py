import os
import numpy as np
import matplotlib.pyplot as plt

CLASS_NAMES = ["К", "О", "Т"]


def read_dataset(filename):
    if not os.path.exists(filename):
        return None, None, None

    with open(filename, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    X, y_cls, ex_nums = [], [], []
    i = 0
    while i < len(lines):
        header_parts = lines[i].split()
        if len(header_parts) < 2:
            raise ValueError(f"Ожидался заголовок 'класс экземпляр' в строке {i+1}: {lines[i]}")
        cls_id = int(header_parts[0])
        ex_id = int(header_parts[1])
        i += 1

        if i + 7 > len(lines):
            raise ValueError(f"Неполная сетка 7x5 после заголовка {cls_id} {ex_id}")

        grid_vec = []
        for r in range(7):
            row_str = lines[i + r]
            if len(row_str) != 5 or any(ch not in "#." for ch in row_str):
                raise ValueError(f"Ошибка в сетке ({cls_id} {ex_id}, строка {r+1}): '{row_str}'")
            grid_vec.extend([1.0 if ch == "#" else 0.0 for ch in row_str])
        i += 7

        X.append(grid_vec)
        y_cls.append(cls_id)
        ex_nums.append(ex_id)

    return np.array(X, dtype=float), np.array(y_cls, dtype=int), np.array(ex_nums, dtype=int)


def to_one_hot(y_idx, num_classes=3):
    oh = np.zeros((len(y_idx), num_classes), dtype=float)
    for i, c in enumerate(y_idx):
        oh[i, c] = 1.0
    return oh


def hamming_distance(v1, v2):
    return int(np.sum(v1 != v2))


def check_dataset_quality(X, y_idx):
    N_fill = int(np.sum(X))
    intra_dists = {0: [], 1: [], 2: []}
    all_intra, all_inter = [], []

    n = len(X)
    for i in range(n):
        for j in range(i + 1, n):
            d = hamming_distance(X[i], X[j])
            if y_idx[i] == y_idx[j]:
                intra_dists[y_idx[i]].append(d)
                all_intra.append(d)
            else:
                all_inter.append(d)

    print("=== П. 3. КОНТРОЛЬ КАЧЕСТВА ДАТАСЕТА ===")
    print(f"Общее число закрашенных клеток N_fill = {N_fill} (из {n * 35})")
    for c in range(3):
        m_c = np.mean(intra_dists[c])
        warn = " [!] МАЛО (< 3), ПЕРЕПИСАТЬ!" if m_c < 3.0 else " [OK]"
        print(f"  Внутриклассовое ср. расстояние '{CLASS_NAMES[c]}': {m_c:.2f}{warn}")
    mean_intra = float(np.mean(all_intra))
    mean_inter = float(np.mean(all_inter))
    print(f"  Общее среднее внутриклассовое:  {mean_intra:.2f}")
    print(f"  Общее среднее межклассовое:     {mean_inter:.2f}")
    return N_fill, mean_intra, mean_inter


def sigmoid(s):
    s = np.clip(s, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-s))


def softmax(z):
    z_shift = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(z_shift)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)


def cross_entropy_loss(probs, y_oh):
    p_clip = np.clip(probs, 1e-15, 1.0)
    return float(np.mean(-np.sum(y_oh * np.log(p_clip), axis=-1)))


def mlp_forward(x, W1, b1, W2, b2):
    S1 = np.dot(x, W1) + b1
    h = sigmoid(S1)
    z = np.dot(h, W2) + b2
    probs = softmax(z)
    return S1, h, z, probs


def compute_analytical_grads(x, y_oh, W1, b1, W2, b2):
    _, h, _, probs = mlp_forward(x, W1, b1, W2, b2)
    d_out = probs - y_oh
    dW2 = np.outer(h, d_out)
    db2 = d_out.copy()
    d_hid = np.dot(d_out, W2.T) * (h * (1.0 - h))
    dW1 = np.outer(x, d_hid)
    db1 = d_hid.copy()
    return dW1, db1, dW2, db2


def mlp_backward(x, y_oh, W1, b1, W2, b2, eta):
    dW1, db1, dW2, db2 = compute_analytical_grads(x, y_oh, W1, b1, W2, b2)
    W2 -= eta * dW2
    b2 -= eta * db2
    W1 -= eta * dW1
    b1 -= eta * db1
    return W1, b1, W2, b2


def check_numerical_gradients(x, y_oh, W1, b1, W2, b2, eps=1e-5):
    dW1_a, db1_a, dW2_a, db2_a = compute_analytical_grads(x, y_oh, W1, b1, W2, b2)
    params = [("W1", W1, dW1_a), ("b1", b1, db1_a), ("W2", W2, dW2_a), ("b2", b2, db2_a)]
    max_diff = 0.0

    for name, arr, grad_a in params:
        it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = arr[idx]

            arr[idx] = orig + eps
            _, _, _, p_plus = mlp_forward(x, W1, b1, W2, b2)
            L_plus = cross_entropy_loss(p_plus, y_oh)

            arr[idx] = orig - eps
            _, _, _, p_minus = mlp_forward(x, W1, b1, W2, b2)
            L_minus = cross_entropy_loss(p_minus, y_oh)

            arr[idx] = orig
            grad_num = (L_plus - L_minus) / (2.0 * eps)
            diff = abs(grad_num - grad_a[idx])
            if diff > max_diff:
                max_diff = diff
            it.iternext()

    print(f"\n=== АУДИТ ГРАДИЕНТОВ (численный vs аналитический) ===")
    print(f"Максимальная абсолютная разница градиентов: {max_diff:.2e} (норма < 1e-7)")
    return max_diff


def train_mlp(X_tr, y_tr_oh, H, eta=0.05, Ee=0.05, max_epochs=5000, seed=42):
    np.random.seed(seed)
    n_in = X_tr.shape[1]
    n_out = y_tr_oh.shape[1]
    W1 = np.random.uniform(-0.3, 0.3, (n_in, H))
    b1 = np.random.uniform(-0.3, 0.3, H)
    W2 = np.random.uniform(-0.3, 0.3, (H, n_out))
    b2 = np.random.uniform(-0.3, 0.3, n_out)

    errors = []
    epoch = 0
    n_samples = len(X_tr)

    while True:
        perm = np.random.permutation(n_samples)
        for idx in perm:
            W1, b1, W2, b2 = mlp_backward(X_tr[idx], y_tr_oh[idx], W1, b1, W2, b2, eta)

        _, _, _, probs_all = mlp_forward(X_tr, W1, b1, W2, b2)
        Es = cross_entropy_loss(probs_all, y_tr_oh)
        errors.append(Es)
        epoch += 1

        if Es <= Ee or epoch >= max_epochs:
            break

    return W1, b1, W2, b2, errors, epoch


def compute_accuracy_and_cm(y_true_idx, probs, num_classes=3):
    preds = np.argmax(probs, axis=1)
    acc = float(np.mean(preds == y_true_idx) * 100.0)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true_idx, preds):
        cm[t, p] += 1
    return acc, cm, preds


def apply_rejection(probs, tau=0.6):
    max_p = np.max(probs, axis=-1)
    preds = np.argmax(probs, axis=-1)
    return np.where(max_p >= tau, preds, -1)


def noise_robustness_test(X_te, y_te_idx, W1, b1, W2, b2, m_max=8, n_trials=50, seed=123):
    rng = np.random.default_rng(seed)
    m_vals = np.arange(0, m_max + 1)
    acc_overall = []
    acc_per_class = {0: [], 1: [], 2: []}

    for m in m_vals:
        correct_all = 0
        total_all = 0
        corr_cls = {0: 0, 1: 0, 2: 0}
        tot_cls = {0: 0, 1: 0, 2: 0}

        for xi, yi in zip(X_te, y_te_idx):
            for _ in range(n_trials):
                x_noisy = xi.copy()
                if m > 0:
                    flip_idx = rng.choice(len(xi), size=m, replace=False)
                    x_noisy[flip_idx] = 1.0 - x_noisy[flip_idx]
                _, _, _, pr = mlp_forward(x_noisy, W1, b1, W2, b2)
                pred = int(np.argmax(pr))
                if pred == yi:
                    correct_all += 1
                    corr_cls[yi] += 1
                total_all += 1
                tot_cls[yi] += 1

        acc_overall.append(100.0 * correct_all / total_all)
        for c in range(3):
            acc_per_class[c].append(100.0 * corr_cls[c] / tot_cls[c])

    return m_vals, acc_overall, acc_per_class


def print_grid(vec):
    grid = vec.reshape(7, 5)
    for row in grid:
        print("    " + "".join("#" if v > 0.5 else "." for v in row))


def run_interactive_mode(X_tr, y_tr_idx, X_te, y_te_idx, X_peer, y_peer_idx, X_alien, W1, b1, W2, b2, tau=0.6):
    def show_example(vec, true_label_str, title):
        _, _, _, pr = mlp_forward(vec, W1, b1, W2, b2)
        pred_idx = int(np.argmax(pr))
        conf = float(np.max(pr))
        dec = CLASS_NAMES[pred_idx] if conf >= tau else "не распознано"
        print(f"[{title}] (Истина: {true_label_str})")
        print_grid(vec)
        print(f"  Вероятности: К={pr[0]:.4f}, О={pr[1]:.4f}, Т={pr[2]:.4f}")
        print(f"  Класс: {CLASS_NAMES[pred_idx]} | Уверенность: {conf:.4f} | Итог (tau={tau}): {dec}")

    print("\n" + "=" * 65)
    print("П. 14. ДЕМОНСТРАЦИЯ РЕЖИМА ФУНКЦИОНИРОВАНИЯ")
    print("=" * 65)

    for c in range(3):
        idx_tr = np.where(y_tr_idx == c)[0][0]
        show_example(X_tr[idx_tr], CLASS_NAMES[c], f"Train ({CLASS_NAMES[c]})")

    for c in range(3):
        idx_te = np.where(y_te_idx == c)[0][0]
        show_example(X_te[idx_te], CLASS_NAMES[c], f"Test ({CLASS_NAMES[c]})")

    rng = np.random.default_rng(77)
    for m_noise, pos in [(3, 0), (6, 4)]:
        noisy = X_te[pos].copy()
        flips = rng.choice(35, size=m_noise, replace=False)
        noisy[flips] = 1.0 - noisy[flips]
        show_example(noisy, CLASS_NAMES[y_te_idx[pos]], f"Искажённый test (m={m_noise} клеток)")

    if X_alien is not None and len(X_alien) > 0:
        show_example(X_alien[0], "Чужая буква", "Тест с чужой буквой")

    if X_peer is not None and len(X_peer) >= 2:
        show_example(X_peer[0], CLASS_NAMES[y_peer_idx[0]], "Чужой почерк #1")
        show_example(X_peer[-1], CLASS_NAMES[y_peer_idx[-1]], "Чужой почерк #2")

    print("\n" + "=" * 65)
    print("ИНТЕРАКТИВНЫЙ РЕЖИМ: введите 7 строк по 5 символов ('#' и '.') или 'q' для выхода.")
    print("=" * 65)
    while True:
        first = input("Строка 1 (или 'q') > ").strip()
        if first.lower() == "q":
            break
        lines = [first]
        for r in range(2, 8):
            lines.append(input(f"Строка {r} > ").strip())
        if any(len(ln) != 5 or any(ch not in "#." for ch in ln) for ln in lines):
            print("Ошибка: нужно ровно 7 строк по 5 символов из '#' и '.'.")
            continue
        vec = np.array([1.0 if ch == "#" else 0.0 for ln in lines for ch in ln], dtype=float)
        show_example(vec, "ручной ввод", "Пользовательский ввод")


def main():
    H_var = 3
    eta = 0.05
    m_max = 8
    Ee = 0.05
    max_epochs = 5000
    tau = 0.6
    seeds = [42, 7, 13, 99, 2024]

    X_all, y_cls_raw, ex_nums = read_dataset("dataset.txt")
    if X_all is None:
        print("[ОШИБКА] Не найден файл dataset.txt! Сначала создайте и оцифруйте свой датасет.")
        return

    y_all_idx = y_cls_raw - 1  # классы 1,2,3 -> 0,1,2
    N_fill, _, _ = check_dataset_quality(X_all, y_all_idx)

    # Разбиение: экз. 1..7 -> train, 8..10 -> test
    train_mask = ex_nums <= 7
    test_mask = ex_nums >= 8
    X_tr, y_tr_idx = X_all[train_mask], y_all_idx[train_mask]
    X_te, y_te_idx = X_all[test_mask], y_all_idx[test_mask]
    y_tr_oh = to_one_hot(y_tr_idx, 3)
    y_te_oh = to_one_hot(y_te_idx, 3)

    print(f"\nВыборка: train = {len(X_tr)} объектов, test = {len(X_te)} объектов")

    # Аудит градиентов на случайных весах перед обучением
    np.random.seed(42)
    W1_t = np.random.uniform(-0.3, 0.3, (35, H_var))
    b1_t = np.random.uniform(-0.3, 0.3, H_var)
    W2_t = np.random.uniform(-0.3, 0.3, (H_var, 3))
    b2_t = np.random.uniform(-0.3, 0.3, 3)
    check_numerical_gradients(X_tr[0], y_tr_oh[0], W1_t, b1_t, W2_t, b2_t)

    # --- П. 6. Базовый эксперимент (H = 3, eta = 0.05) ---
    W1_b, b1_b, W2_b, b2_b, errs_b, ep_b = train_mlp(
        X_tr, y_tr_oh, H=H_var, eta=eta, Ee=Ee, max_epochs=max_epochs, seed=42
    )
    _, _, _, pr_tr = mlp_forward(X_tr, W1_b, b1_b, W2_b, b2_b)
    _, _, _, pr_te = mlp_forward(X_te, W1_b, b1_b, W2_b, b2_b)

    acc_tr, cm_tr, preds_tr = compute_accuracy_and_cm(y_tr_idx, pr_tr)
    acc_te, cm_te, preds_te = compute_accuracy_and_cm(y_te_idx, pr_te)

    max_p_te = np.max(pr_te, axis=1)
    corr_mask = preds_te == y_te_idx
    conf_right = float(np.mean(max_p_te[corr_mask])) if np.any(corr_mask) else 0.0
    conf_wrong = float(np.mean(max_p_te[~corr_mask])) if np.any(~corr_mask) else 0.0

    print(f"\n=== П. 6. БАЗОВЫЙ ЭКСПЕРИМЕНТ (35-{H_var}-3, eta={eta}, seed=42) ===")
    print(f"Эпох: {ep_b} | Итоговая Es (CE): {errs_b[-1]:.6f}")
    print(f"Train Accuracy: {acc_tr:.2f}% | Матрица ошибок (train):\n{cm_tr}")
    print(f"Test  Accuracy: {acc_te:.2f}% | Матрица ошибок (test):\n{cm_te}")
    print(f"Средняя уверенность на верных тесте: {conf_right:.4f} | на неверных: {conf_wrong:.4f}")

    # --- П. 7. Исследование скрытого слоя H in {2, 3, 6} ---
    H_values = [2, H_var, 2 * H_var]
    conv_curves = {}
    epochs_by_H = {}

    print("\n=== П. 7. ИССЛЕДОВАНИЕ ЧИСЛА СКРЫТЫХ НЕЙРОНОВ H (5 запусков) ===")
    print("  H | Параметров | Эпохи: ср. (min..max)     | Test Acc: ср. (min..max)   | Не сошлось")
    for H_cur in H_values:
        ep_list, acc_list = [], []
        not_conv = 0
        for s in seeds:
            W1, b1, W2, b2, errs, ep = train_mlp(
                X_tr, y_tr_oh, H=H_cur, eta=eta, Ee=Ee, max_epochs=max_epochs, seed=s
            )
            _, _, _, p_te = mlp_forward(X_te, W1, b1, W2, b2)
            acc_c, _, _ = compute_accuracy_and_cm(y_te_idx, p_te)
            ep_list.append(ep)
            acc_list.append(acc_c)
            if errs[-1] > Ee:
                not_conv += 1
            if s == 42:
                conv_curves[f"H={H_cur}"] = errs

        epochs_by_H[H_cur] = ep_list
        n_params = 35 * H_cur + H_cur + H_cur * 3 + 3
        print(
            f"{H_cur:3d} | {n_params:10d} | "
            f"{np.mean(ep_list):6.1f} ({np.min(ep_list):4d}..{np.max(ep_list):4d}) | "
            f"{np.mean(acc_list):5.1f}% ({np.min(acc_list):5.1f}%..{np.max(acc_list):5.1f}%) |    {not_conv}/5"
        )

    # --- П. 8. Устойчивость к шуму ---
    m_vals, acc_all_m, acc_cls_m = noise_robustness_test(
        X_te, y_te_idx, W1_b, b1_b, W2_b, b2_b, m_max=m_max, n_trials=50
    )
    drop_m = next((int(m) for m, a in zip(m_vals, acc_all_m) if a < 80.0), None)
    print(f"\n=== П. 8. УСТОЙЧИВОСТЬ К ШУМУ (m = 0..{m_max}, по 50 попыток) ===")
    for m in m_vals:
        print(f"  m={m}: Общая={acc_all_m[m]:5.1f}% | К={acc_cls_m[0][m]:5.1f}%, О={acc_cls_m[1][m]:5.1f}%, Т={acc_cls_m[2][m]:5.1f}%")
    print(f"Наименьшее m, при котором accuracy < 80%: {drop_m if drop_m is not None else 'не достигнуто'}")

    # --- П. 9. Анализ весов скрытых нейронов ---
    print("\n=== П. 9. АНАЛИЗ КАРТ ВЕСОВ СКРЫТЫХ НЕЙРОНОВ (H=3) ===")
    for j in range(H_var):
        w_map = W1_b[:, j].reshape(7, 5)
        abs_idx = np.argsort(np.abs(W1_b[:, j]))[::-1][:3]
        coords = [(idx // 5 + 1, idx % 5 + 1, float(W1_b[idx, j])) for idx in abs_idx]
        v_str = ", ".join(f"{CLASS_NAMES[k]}={W2_b[j, k]:+.3f}" for k in range(3))
        print(f"  Нейрон {j+1}: выходные веса [{v_str}]")
        print(f"    Топ-3 клетки (строка, столбец, вес): {[(r, c, round(v, 3)) for r, c, v in coords]}")

    # --- П. 10. Три самых неуверенных тестовых примера ---
    uncertain_idx = np.argsort(max_p_te)[:3]
    print("\n=== П. 10. ТРИ САМЫХ НЕУВЕРЕННЫХ ТЕСТОВЫХ ПРИМЕРА ===")
    for idx in uncertain_idx:
        ex_num = ex_nums[test_mask][idx]
        pr = pr_te[idx]
        print(f"  Буква '{CLASS_NAMES[y_te_idx[idx]]}', экз. #{ex_num} -> К={pr[0]:.4f}, О={pr[1]:.4f}, Т={pr[2]:.4f}")
        print_grid(X_te[idx])

    # --- П. 11-12. Кросс-тест на чужом почерке, «чужая» буква и порог отказа ---
    rej_te = apply_rejection(pr_te, tau)
    n_rej_te = int(np.sum(rej_te == -1))
    n_rej_te_corr = int(np.sum((rej_te == -1) & (preds_te == y_te_idx)))
    print(f"\n=== П. 12. ПОРОГ ОТКАЗА (tau={tau}) НА СВОЁМ ТЕСТЕ ===")
    print(f"Отвергнуто на тесте: {n_rej_te}/{len(X_te)}, из них были бы классифицированы верно: {n_rej_te_corr}")

    X_extra, y_extra_raw, ex_extra = read_dataset("extra_data.txt")
    X_peer, y_peer_idx, X_alien = None, None, None
    if X_extra is not None:
        peer_mask = (y_extra_raw >= 1) & (y_extra_raw <= 3)
        alien_mask = (y_extra_raw == 0) | (y_extra_raw == 4)

        if np.any(peer_mask):
            X_peer = X_extra[peer_mask]
            y_peer_idx = y_extra_raw[peer_mask] - 1
            _, _, _, pr_peer = mlp_forward(X_peer, W1_b, b1_b, W2_b, b2_b)
            acc_peer, cm_peer, preds_peer = compute_accuracy_and_cm(y_peer_idx, pr_peer)
            rej_peer = apply_rejection(pr_peer, tau)
            n_rej_p = int(np.sum(rej_peer == -1))
            n_rej_p_corr = int(np.sum((rej_peer == -1) & (preds_peer == y_peer_idx)))
            print(f"\n=== П. 11. КРОСС-ТЕСТ НА ЧУЖОМ ПОЧЕРКЕ ({len(X_peer)} примеров) ===")
            print(f"Accuracy на чужом почерке: {acc_peer:.2f}% (против {acc_te:.2f}% на своём тесте)")
            print(f"Матрица ошибок (чужой почерк):\n{cm_peer}")
            print(f"Отвергнуто при tau={tau}: {n_rej_p}/{len(X_peer)}, из них были бы верны: {n_rej_p_corr}")

        if np.any(alien_mask):
            X_alien = X_extra[alien_mask]
            _, _, _, pr_al = mlp_forward(X_alien, W1_b, b1_b, W2_b, b2_b)
            print(f"\n=== П. 12. ТЕСТ С «ЧУЖОЙ» БУКВОЙ ===")
            for k_al, pr in enumerate(pr_al):
                cls_al = CLASS_NAMES[int(np.argmax(pr))]
                conf_al = float(np.max(pr))
                status = "ОТВЕРГНУТО (не распознано)" if conf_al < tau else f"ПРИНЯТО как '{cls_al}'"
                print(f"  Чужая буква #{k_al+1}: К={pr[0]:.4f}, О={pr[1]:.4f}, Т={pr[2]:.4f} -> {status} (увер. {conf_al:.4f})")
    else:
        print("\n[INFO] Файл extra_data.txt не найден (кросс-тест и чужая буква пропущены).")

    # --- П. 13. Построение графиков ---
    title_tag = f"Котов, Вариант 10, N_fill={N_fill}"

    # 1. Сходимость (log Y)
    plt.figure(figsize=(8, 4.8))
    for lbl, curve in conv_curves.items():
        plt.plot(curve, linewidth=1.5, label=lbl)
    plt.axhline(Ee, color="black", linestyle=":", linewidth=1.5, label="Порог Ee = 0.05")
    plt.yscale("log")
    plt.title(f"Сходимость обучения (Es / CE) — {title_tag}")
    plt.xlabel("Эпоха")
    plt.ylabel("Кросс-энтропия Es (log)")
    plt.legend()
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("fig1_convergence.png", dpi=200)

    # 2. Разброс числа эпох по 5 запускам
    plt.figure(figsize=(8, 4.8))
    ind = np.arange(len(seeds))
    w = 0.25
    for idx_h, (H_cur, col) in enumerate(zip(H_values, ["steelblue", "darkorange", "forestgreen"])):
        plt.bar(ind + (idx_h - 1) * w, epochs_by_H[H_cur], w, label=f"H={H_cur}", color=col, alpha=0.85)
    plt.title(f"Число эпох по 5 запускам — {title_tag}")
    plt.xticks(ind, [f"Seed {s}" for s in seeds])
    plt.ylabel("Эпохи до критерия останова")
    plt.legend()
    plt.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("fig2_epochs.png", dpi=200)

    # 3. Матрица ошибок на тесте
    plt.figure(figsize=(5.5, 5))
    plt.imshow(cm_te, cmap="Blues")
    for r in range(3):
        for c in range(3):
            plt.text(c, r, str(cm_te[r, c]), ha="center", va="center",
                     color="white" if cm_te[r, c] > cm_te.max() / 2 else "black", fontsize=14, fontweight="bold")
    plt.xticks(range(3), CLASS_NAMES)
    plt.yticks(range(3), CLASS_NAMES)
    plt.xlabel("Предсказанный класс")
    plt.ylabel("Истинный класс")
    plt.title(f"Матрица ошибок (тест) — {title_tag}", fontsize=11)
    plt.tight_layout()
    plt.savefig("fig3_confusion.png", dpi=200)

    # 4. Устойчивость к шуму
    plt.figure(figsize=(8.5, 5))
    plt.plot(m_vals, acc_all_m, "o-", color="black", linewidth=2, label="Общая accuracy")
    for c, col in zip(range(3), ["royalblue", "crimson", "seagreen"]):
        plt.plot(m_vals, acc_cls_m[c], "--", color=col, linewidth=1.4, label=f"Класс '{CLASS_NAMES[c]}'")
    plt.axhline(80.0, color="red", linestyle=":", linewidth=1.5, label="Порог 80%")
    plt.title(f"Устойчивость к шуму (50 прогонов на пример) — {title_tag}")
    plt.xlabel("Число инвертированных клеток m")
    plt.ylabel("Accuracy, %")
    plt.ylim(-5, 105)
    plt.xticks(m_vals)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("fig4_noise.png", dpi=200)

    # 5. Карты весов скрытых нейронов
    fig, axes = plt.subplots(1, H_var, figsize=(3.8 * H_var, 4.5))
    vmax = float(np.max(np.abs(W1_b)))
    for j in range(H_var):
        ax = axes[j] if H_var > 1 else axes
        im = ax.imshow(W1_b[:, j].reshape(7, 5), cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(f"Нейрон {j+1}\nК:{W2_b[j,0]:+.2f} О:{W2_b[j,1]:+.2f} Т:{W2_b[j,2]:+.2f}", fontsize=9)
        ax.set_xticks(range(5))
        ax.set_yticks(range(7))
        ax.set_xticklabels(range(1, 6))
        ax.set_yticklabels(range(1, 8))
    fig.colorbar(im, ax=axes, fraction=0.03, pad=0.04)
    fig.suptitle(f"Карты весов скрытых нейронов — {title_tag}", fontsize=11)
    plt.savefig("fig5_weights.png", dpi=200, bbox_inches="tight")

    # 6. Три самых неуверенных тестовых примера
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.2))
    for i_u, idx in enumerate(uncertain_idx):
        ax = axes[i_u]
        ax.imshow(X_te[idx].reshape(7, 5), cmap="Greys", vmin=0, vmax=1)
        pr = pr_te[idx]
        ex_n = ex_nums[test_mask][idx]
        ax.set_title(
            f"Истина: '{CLASS_NAMES[y_te_idx[idx]]}' (#{ex_n})\n"
            f"К:{pr[0]:.2f} О:{pr[1]:.2f} Т:{pr[2]:.2f}",
            fontsize=10
        )
        ax.set_xticks(range(5))
        ax.set_yticks(range(7))
    fig.suptitle(f"Три самых неуверенных тестовых примера — {title_tag}", fontsize=11)
    plt.tight_layout()
    plt.savefig("fig6_uncertain.png", dpi=200)

    print("\n[INFO] Сохранены графики: fig1_convergence.png .. fig6_uncertain.png")
    plt.show()

    run_interactive_mode(X_tr, y_tr_idx, X_te, y_te_idx, X_peer, y_peer_idx, X_alien, W1_b, b1_b, W2_b, b2_b, tau=tau)


if __name__ == "__main__":
    main()