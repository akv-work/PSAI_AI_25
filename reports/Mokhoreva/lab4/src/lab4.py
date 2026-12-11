from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

A, B, C, D = 0.9, 0.33, 0.45, 0.75
P_VAR, N_VAR = 7, 4
K_MAX, TRAIN_LAST, TEST_FIRST = 199, 139, 140
EE, MAX_EPOCHS = 1e-4, 20_000
ETA = 0.1
ETA_CANDIDATES = (0.01, 0.05, 0.1, 0.2, 0.3)
INIT_SCALE = 0.5
SEEDS = (1, 2, 3, 4, 5)
BASE_SEED = 1
HORIZON, RECUR_START = 30, 140

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
RESULTS_PATH = ROOT / "results.json"
MODEL_PATH = ROOT / "model_base.json"


def generate_series(a, b, c, d, k_max):
    k = np.arange(k_max + 1, dtype=float)
    return k, a * np.cos(b * k) + c * np.sin(d * k)


def fit_normalizer(series_train):
    x_min, x_max = float(np.min(series_train)), float(np.max(series_train))
    if x_max == x_min:
        raise ValueError("Обучающий участок постоянный: нормировка невозможна.")
    return x_min, x_max


def normalize(values, x_min, x_max):
    return (values - x_min) / (x_max - x_min)


def denormalize(values, x_min, x_max):
    return values * (x_max - x_min) + x_min


def make_windows(series, p, k_from, k_to):
    inputs, targets, indices = [], [], []
    for k in range(k_from, k_to + 1):
        if k - p < 0:
            raise ValueError(f"Для k={k} не хватает {p} предыдущих значений.")
        inputs.append([float(series[k - i]) for i in range(1, p + 1)])
        targets.append(float(series[k]))
        indices.append(k)
    return inputs, targets, indices


def chronological_to_model_order(values):
    return list(reversed(values))


def init_weights(p, n_hidden, seed, scale=INIT_SCALE):
    rnd = random.Random(seed)
    return {
        "p": p, "n": n_hidden, "seed": seed,
        "W": [[rnd.uniform(-scale, scale) for _ in range(p)] for _ in range(n_hidden)],
        "b": [rnd.uniform(-scale, scale) for _ in range(n_hidden)],
        "v": [rnd.uniform(-scale, scale) for _ in range(n_hidden)],
        "c": rnd.uniform(-scale, scale),
    }


def sigmoid(value):
    if value >= 60.0:
        return 1.0
    if value <= -60.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-value))


def forward(model, inputs):
    hidden = []
    for j in range(model["n"]):
        total = model["b"][j]
        weights = model["W"][j]
        for i in range(model["p"]):
            total += weights[i] * inputs[i]
        hidden.append(sigmoid(total))
    output = model["c"] + sum(model["v"][j] * hidden[j] for j in range(model["n"]))
    return output, hidden


def backward_online(model, inputs, target, eta):
    output, hidden = forward(model, inputs)
    delta_out = output - target
    for j in range(model["n"]):
        activation = hidden[j]
        delta_hidden = delta_out * model["v"][j] * activation * (1.0 - activation)
        model["v"][j] -= eta * delta_out * activation
        step = eta * delta_hidden
        weights = model["W"][j]
        for i in range(model["p"]):
            weights[i] -= step * inputs[i]
        model["b"][j] -= step
    model["c"] -= eta * delta_out


def mean_squared_error(model, inputs, targets):
    return sum((forward(model, x)[0] - t) ** 2 for x, t in zip(inputs, targets)) / len(targets)


def train_mlp(inputs, targets, p, n_hidden, eta, seed, max_epochs=MAX_EPOCHS, ee=EE, record_history=False):
    model = init_weights(p, n_hidden, seed)
    order = list(range(len(targets)))
    rnd = random.Random(seed)
    history, epochs_done, error = [], 0, None
    for epoch in range(1, max_epochs + 1):
        rnd.shuffle(order)
        for index in order:
            backward_online(model, inputs[index], targets[index], eta)
        error, epochs_done = mean_squared_error(model, inputs, targets), epoch
        if record_history:
            history.append(error)
        if error <= ee:
            break
    return model, epochs_done, error, history, error is not None and error <= ee


def predict_denormalized(model, inputs, x_min, x_max):
    span = x_max - x_min
    return [forward(model, s)[0] * span + x_min for s in inputs]


def regression_metrics(y_true, y_pred):
    count = len(y_true)
    abs_sum = sq_sum = smape_sum = 0.0
    for truth, pred in zip(y_true, y_pred):
        absolute = abs(pred - truth)
        abs_sum += absolute
        sq_sum += absolute * absolute
        denom = abs(truth) + abs(pred)
        smape_sum += 0.0 if denom == 0.0 else 2.0 * absolute / denom
    return {"MAE": abs_sum / count, "RMSE": math.sqrt(sq_sum / count), "sMAPE": 100.0 * smape_sum / count}


def evaluate_split(model, series, series_norm, x_min, x_max, p, k_from, k_to):
    inputs, _, indices = make_windows(series_norm, p, k_from, k_to)
    predicted = predict_denormalized(model, inputs, x_min, x_max)
    actual = [float(series[k]) for k in indices]
    return regression_metrics(actual, predicted), indices, actual, predicted


def recursive_forecast(model, series_norm, start_k, horizon, p):
    window = [float(series_norm[start_k - i]) for i in range(1, p + 1)]
    forecasts = []
    for _ in range(horizon):
        output, _ = forward(model, window)
        forecasts.append(output)
        window = [output] + window[:-1]
    return forecasts


def function_mode(model, values_original, x_min, x_max, true_value=None):
    if len(values_original) != model["p"]:
        raise ValueError(f"Нужно {model['p']} значений, получено {len(values_original)}.")
    span = x_max - x_min
    ordered = chronological_to_model_order([float(v) for v in values_original])
    normalized = [(value - x_min) / span for value in ordered]
    output, _ = forward(model, normalized)
    result = {
        "input_original": [float(v) for v in values_original],
        "input_normalized": normalized,
        "forecast_normalized": output,
        "forecast_original": output * span + x_min,
    }
    if true_value is not None:
        result["true_value"] = float(true_value)
        result["absolute_error"] = abs(result["forecast_original"] - float(true_value))
    return result


def window_from_series(series, p, k):
    return [float(series[k - p + i]) for i in range(p)], float(series[k])


def mean_and_std(values):
    count = len(values)
    mean = sum(values) / count
    variance = sum((value - mean) ** 2 for value in values) / count
    return mean, math.sqrt(variance)


def probe_learning_rate(train_inputs, train_targets, p, n_hidden):
    rows = []
    for eta in ETA_CANDIDATES:
        epoch_list, error_list, reached_list = [], [], []
        for seed in SEEDS[:3]:
            _, epochs, error, _, reached = train_mlp(
                train_inputs, train_targets, p, n_hidden, eta, seed,
                max_epochs=8_000, record_history=False,
            )
            epoch_list.append(epochs)
            error_list.append(error)
            reached_list.append(bool(reached))
        mean_epochs, std_epochs = mean_and_std(epoch_list)
        rows.append({
            "eta": eta, "epochs": epoch_list,
            "mean_epochs": mean_epochs, "std_epochs": std_epochs,
            "final_Es": error_list, "all_reached": all(reached_list),
        })
    return rows


def run_configuration(series, series_norm, x_min, x_max, p, n_hidden, eta, seeds, record_p_values):
    train_inputs, train_targets, _ = make_windows(series_norm, p, p, TRAIN_LAST)
    runs = []
    for seed in seeds:
        record = seed == BASE_SEED and n_hidden == N_VAR and p in record_p_values
        model, epochs, error, history, reached = train_mlp(
            train_inputs, train_targets, p, n_hidden, eta, seed, record_history=record,
        )
        train_metrics, _, _, _ = evaluate_split(model, series, series_norm, x_min, x_max, p, p, TRAIN_LAST)
        test_metrics, _, _, _ = evaluate_split(model, series, series_norm, x_min, x_max, p, TEST_FIRST, K_MAX)
        runs.append({
            "seed": seed, "epochs": epochs, "Es": error, "reached": bool(reached),
            "train": train_metrics, "test": test_metrics,
            "history": history if record else None, "model": model,
        })
    return {
        "p": p, "N": n_hidden,
        "train_samples": len(train_targets),
        "test_samples": K_MAX - TEST_FIRST + 1,
        "runs": runs,
    }


def summarize_configuration(config):
    epochs = [run["epochs"] for run in config["runs"]]
    test_mae = [run["test"]["MAE"] for run in config["runs"]]
    train_mae = [run["train"]["MAE"] for run in config["runs"]]
    mean_epochs, std_epochs = mean_and_std(epochs)
    mean_test, std_test = mean_and_std(test_mae)
    mean_train, std_train = mean_and_std(train_mae)
    failed = sum(1 for run in config["runs"] if not run["reached"])
    return {
        "p": config["p"], "N": config["N"],
        "train_samples": config["train_samples"], "test_samples": config["test_samples"],
        "mean_epochs": mean_epochs, "std_epochs": std_epochs,
        "mean_test_MAE": mean_test, "std_test_MAE": std_test,
        "mean_train_MAE": mean_train, "std_train_MAE": std_train,
        "failed_runs": failed,
    }


def plot_series_forecast(k, series, base_indices, base_pred, path):
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.plot(k, series, color="#222222", linewidth=1.3, label="Ряд x(k)")
    train_k = [idx for idx in base_indices if idx <= TRAIN_LAST]
    test_k = [idx for idx in base_indices if idx >= TEST_FIRST]
    train_y = [y for idx, y in zip(base_indices, base_pred) if idx <= TRAIN_LAST]
    test_y = [y for idx, y in zip(base_indices, base_pred) if idx >= TEST_FIRST]
    ax.plot(train_k, train_y, color="#1b9e77", linewidth=1.2, label="Одношаговый прогноз, обучение")
    ax.plot(test_k, test_y, color="#d95f02", linewidth=1.2, label="Одношаговый прогноз, тест")
    ax.axvline(TRAIN_LAST + 0.5, color="#7570b3", linestyle="--", linewidth=1.2, label="Граница train/test")
    ax.set(xlabel="k", ylabel="x(k)", title="Ряд варианта 9 и одношаговый прогноз сети 7–4–1")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_convergence(histories, path):
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    colors = {2: "#e7298a", P_VAR: "#1f78b4", 2 * P_VAR: "#33a02c"}
    for p_value, history in histories.items():
        label = f"p={p_value}" + (" (базовая)" if p_value == P_VAR else "")
        ax.loglog(np.arange(1, len(history) + 1), history,
                  color=colors.get(p_value, "black"), linewidth=1.3, label=label)
    ax.axhline(EE, color="#666666", linestyle=":", linewidth=1.0, label="Ee = 10⁻⁴")
    ax.set(xlabel="Эпоха", ylabel="Es", title="Сходимость обучения при N = 4, seed = 1")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_scatter(actual, predicted, path):
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    ax.scatter(actual, predicted, s=22, color="#1f78b4", alpha=0.85, label="Тестовые точки")
    low, high = min(min(actual), min(predicted)), max(max(actual), max(predicted))
    pad = 0.05 * (high - low)
    limits = (low - pad, high + pad)
    ax.plot(limits, limits, color="#222222", linestyle="--", linewidth=1.0, label="y = x")
    ax.set(xlim=limits, ylim=limits, xlabel="Эталон x(k)", ylabel="Прогноз",
           title="Тестовый участок, сеть 7–4–1")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_recursive(k_future, actual, predicted, abs_error, threshold, exceed_step, path, caption):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))
    axes[0].plot(k_future, actual, color="#222222", linewidth=1.4, label="Эталон")
    axes[0].plot(k_future, predicted, color="#d95f02", linewidth=1.4, label="Рекурсивный прогноз")
    axes[0].set(xlabel="k", ylabel="x(k)", title=caption)
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)
    steps = np.arange(1, len(abs_error) + 1)
    axes[1].plot(steps, abs_error, color="#e31a1c", linewidth=1.4, label="|ошибка|")
    axes[1].axhline(threshold, color="#666666", linestyle="--", linewidth=1.0, label="5 % размаха")
    if exceed_step is not None:
        axes[1].axvline(exceed_step, color="#1f78b4", linestyle=":", linewidth=1.0, label=f"Шаг {exceed_step}")
    axes[1].set(xlabel="Шаг прогноза", ylabel="Абсолютная ошибка", title="Рост ошибки по горизонту")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def demo_cases(series, p, x_min, x_max):
    cases = []
    for k in (11, 47, 121):
        values, truth = window_from_series(series, p, k)
        cases.append({"title": f"k={k} (train)", "values": values, "true": truth, "kind": "train"})
    for k in (148, 163, 192):
        values, truth = window_from_series(series, p, k)
        cases.append({"title": f"k={k} (test)", "values": values, "true": truth, "kind": "test"})
    outlier_values = [float(v) for v in series[80:80 + p]]
    outlier_values[p // 2] += 3.0
    cases.append({
        "title": "окно 1 (с выбросом в середине +3)",
        "values": outlier_values, "true": None, "kind": "user",
    })
    flat_values = [0.3 * (x_max - x_min) + x_min] * p
    cases.append({
        "title": "окно 2 (без выброса)",
        "values": flat_values, "true": None, "kind": "user",
    })
    return cases


def run_demo(model, series, x_min, x_max):
    reports = []
    print("\nРежим функционирования: ")
    for case in demo_cases(series, model["p"], x_min, x_max):
        result = function_mode(model, case["values"], x_min, x_max, true_value=case["true"])
        result["title"], result["kind"] = case["title"], case["kind"]
        reports.append(result)
        print_function_result(result)
    return reports


def print_function_result(result):
    print(result["title"])
    chronological = list(reversed(result["input_normalized"]))
    print(f"нормализованные входы: [{', '.join(f'{v:.4f}' for v in chronological)}]")
    print(f"нормализованный прогноз: {result['forecast_normalized']:.4f}")
    print(f"прогноз (ряд): {result['forecast_original']:.4f}")
    if "true_value" in result:
        print(f"истинный x(k): {result['true_value']:.4f}")
        print(f"абсолютная ошибка: {result['absolute_error']:.4f}")
    print()


def interactive_function_mode(model, series, x_min, x_max):
    p = model["p"]
    print("\nИнтерактивный режим, для выхода введите q")
    while True:
        try:
            s = input(f"Введите номер k ({p}..{K_MAX}) или {p} чисел в исходной шкале: ").strip()
        except EOFError:
            break
        if s.lower() in ("q", "quit", "exit"):
            break
        parts = s.replace(",", " ").split()
        if len(parts) == 1:
            try:
                k = int(parts[0])
            except ValueError:
                print(f"  нужен номер k в [{p}; {K_MAX}]\n")
                continue
            if not (p <= k <= K_MAX):
                print(f"  k должен быть в [{p}; {K_MAX}]\n")
                continue
            region = "train" if k <= TRAIN_LAST else "test"
            values, truth = window_from_series(series, p, k)
            result = function_mode(model, values, x_min, x_max, true_value=truth)
            result["title"] = f"  k={k} ({region})"
            print_function_result(result)
        elif len(parts) == p:
            try:
                values = [float(v) for v in parts]
            except ValueError:
                print("  нужны числа\n")
                continue
            result = function_mode(model, values, x_min, x_max, true_value=None)
            result["title"] = "  пользовательское окно"
            print_function_result(result)
        else:
            print(f"  нужно либо 1 число (k), либо {p} чисел\n")


def model_to_json(model):
    return {key: model[key] for key in ("p", "n", "seed", "W", "b", "v", "c")}


def strip_models(config):
    runs = []
    for run in config["runs"]:
        item = {key: run[key] for key in ("seed", "epochs", "Es", "reached", "train", "test")}
        if run["history"] is not None:
            item["history"] = run["history"]
        runs.append(item)
    return {key: config[key] for key in ("p", "N", "train_samples", "test_samples")} | {"runs": runs}


def load_saved_model():
    payload = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    return payload["model"], payload["x_min"], payload["x_max"], np.array(payload["series"], dtype=float)


def save_results(payload):
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def run_experiments():
    FIGURES.mkdir(exist_ok=True)
    k, series = generate_series(A, B, C, D, K_MAX)
    x_min, x_max = fit_normalizer(series[: TRAIN_LAST + 1])
    series_norm = normalize(series, x_min, x_max)
    span = float(series.max() - series.min())

    print(f"train: k=0..{TRAIN_LAST} ({TRAIN_LAST + 1} точек); "
          f"test: k={TEST_FIRST}..{K_MAX} ({K_MAX - TEST_FIRST + 1} точек)")
    print(f"min по train: {x_min:.4f}, max по train: {x_max:.4f}")
    print(f"Окон train: {TRAIN_LAST + 1 - P_VAR}, окон test: {K_MAX - TEST_FIRST + 1}", flush=True)
    base_inputs, base_targets, _ = make_windows(series_norm, P_VAR, P_VAR, TRAIN_LAST)
    eta_probe = probe_learning_rate(base_inputs, base_targets, P_VAR, N_VAR)

    p_values = (2, 4, P_VAR, 2 * P_VAR)
    n_values = (1, 2, N_VAR, 2 * N_VAR)
    history_p = (2, P_VAR, 2 * P_VAR)

    by_key = {}
    for p_value in p_values:
        by_key[(p_value, N_VAR)] = run_configuration(
            series, series_norm, x_min, x_max, p_value, N_VAR, ETA, SEEDS, history_p
        )
    for n_value in n_values:
        if (P_VAR, n_value) in by_key:
            continue
        by_key[(P_VAR, n_value)] = run_configuration(
            series, series_norm, x_min, x_max, P_VAR, n_value, ETA, SEEDS, history_p
        )

    p_study = [by_key[(p_value, N_VAR)] for p_value in p_values]
    n_study = [by_key[(P_VAR, n_value)] for n_value in n_values]
    p_summary = [summarize_configuration(config) for config in p_study]
    n_summary = [summarize_configuration(config) for config in n_study]

    base_config = by_key[(P_VAR, N_VAR)]
    base_run = next(run for run in base_config["runs"] if run["seed"] == BASE_SEED)

    all_summaries, seen = [], set()
    for summary in p_summary + n_summary:
        key = (summary["p"], summary["N"])
        if key not in seen:
            seen.add(key)
            all_summaries.append(summary)
    best_summary = min(all_summaries, key=lambda item: (item["mean_test_MAE"], item["mean_epochs"]))
    best_config = by_key[(best_summary["p"], best_summary["N"])]
    best_run = min(best_config["runs"], key=lambda run: run["test"]["MAE"])

    metrics_tr, idx_tr, _, pred_tr = evaluate_split(
        base_run["model"], series, series_norm, x_min, x_max, P_VAR, P_VAR, TRAIN_LAST
    )
    metrics_te, idx_te, actual_te, pred_te = evaluate_split(
        base_run["model"], series, series_norm, x_min, x_max, P_VAR, TEST_FIRST, K_MAX
    )
    print(f"\nБазовый эксперимент: p={P_VAR}, N={N_VAR}, seed={BASE_SEED}")
    print(f"эпохи={base_run['epochs']}  Es={base_run['Es']:.6e}  сошлось={base_run['reached']}")
    print(f"train: MAE={metrics_tr['MAE']:.4f}  RMSE={metrics_tr['RMSE']:.4f}  sMAPE={metrics_tr['sMAPE']:.2f}%")
    print(f"test:  MAE={metrics_te['MAE']:.4f}  RMSE={metrics_te['RMSE']:.4f}  sMAPE={metrics_te['sMAPE']:.2f}%")

    def print_summary(item):
        print(f"{item['label']}  эпохи {item['mean_epochs']:.0f}±{item['std_epochs']:.0f}  "
              f"тест. MAE {item['mean_test_MAE']:.4f}±{item['std_test_MAE']:.4f}  "
              f"не сошлось {item['failed_runs']}/{len(SEEDS)}")

    print(f"\nИсследование p: N={N_VAR}, {len(SEEDS)} seed")
    for item in p_summary:
        print_summary({**item, "label": f"p={item['p']:2d}"})
    print(f"\nИсследование N: p={P_VAR}, {len(SEEDS)} seed")
    for item in n_summary:
        print_summary({**item, "label": f"N={item['N']:2d}"})
    print(f"\nЛучшая по среднему тест. MAE: p={best_summary['p']}, N={best_summary['N']}, "
          f"MAE={best_summary['mean_test_MAE']:.4f}")

    plot_series_forecast(k, series, idx_tr + idx_te, pred_tr + pred_te, FIGURES / "01_series_onestep.png")

    histories = {}
    for config in p_study:
        if config["p"] in history_p:
            run = next(item for item in config["runs"] if item["seed"] == BASE_SEED)
            histories[config["p"]] = run["history"]
    plot_convergence(histories, FIGURES / "02_convergence.png")
    plot_scatter(actual_te, pred_te, FIGURES / "03_scatter.png")

    rec_norm = recursive_forecast(best_run["model"], series_norm, RECUR_START, HORIZON, best_summary["p"])
    rec_pred = [float(denormalize(value, x_min, x_max)) for value in rec_norm]
    rec_k = list(range(RECUR_START, RECUR_START + HORIZON))
    rec_true = [float(series[idx]) for idx in rec_k]
    rec_abs = [abs(pred - truth) for pred, truth in zip(rec_pred, rec_true)]
    train_span = x_max - x_min
    threshold = 0.05 * train_span
    exceed_step = next((step for step, error in enumerate(rec_abs, start=1) if error > threshold), None)
    print(f"\nРекурсивный прогноз (p={best_summary['p']}, N={best_summary['N']}, steps={HORIZON}): "
          f"MAE={sum(rec_abs) / len(rec_abs):.4f}")
    print(f"размах train={train_span:.4f}, порог 5%={threshold:.4f}, "
          f"первый шаг превышения: {exceed_step if exceed_step else 'не превышен'}")
    plot_recursive(
        rec_k, rec_true, rec_pred, rec_abs, threshold, exceed_step, FIGURES / "04_recursive.png",
        f"Рекурсивный прогноз, p={best_summary['p']}, N={best_summary['N']}, seed={best_run['seed']}",
    )

    demo = run_demo(base_run["model"], series, x_min, x_max)

    payload = {
        "variant": {
            "a": A, "b": B, "c": C, "d": D, "p": P_VAR, "N": N_VAR, "eta": ETA,
            "ee": EE, "max_epochs": MAX_EPOCHS, "init_scale": INIT_SCALE,
            "base_seed": BASE_SEED, "seeds": list(SEEDS),
        },
        "normalizer": {
            "x_min": x_min, "x_max": x_max,
            "train_argmin": int(np.argmin(series[: TRAIN_LAST + 1])),
            "train_argmax": int(np.argmax(series[: TRAIN_LAST + 1])),
            "test_norm_min": float(np.min(series_norm[TEST_FIRST:])),
            "test_norm_max": float(np.max(series_norm[TEST_FIRST:])),
            "series_min": float(series.min()), "series_max": float(series.max()), "span": span,
        },
        "sample_counts_train": {str(p_value): by_key[(p_value, N_VAR)]["train_samples"] for p_value in p_values},
        "test_samples": K_MAX - TEST_FIRST + 1,
        "eta_probe": eta_probe,
        "base": {
            "epochs": base_run["epochs"], "Es": base_run["Es"], "reached": base_run["reached"],
            "train": metrics_tr, "test": metrics_te,
        },
        "p_study": p_summary, "n_study": n_summary,
        "p_runs": [strip_models(config) for config in p_study],
        "n_runs": [strip_models(config) for config in n_study],
        "best": {
            "p": best_summary["p"], "N": best_summary["N"], "seed": best_run["seed"],
            "mean_test_MAE": best_summary["mean_test_MAE"], "test_MAE": best_run["test"]["MAE"],
            "epochs": best_run["epochs"], "Es": best_run["Es"],
        },
        "recursive": {
            "start_k": RECUR_START, "horizon": HORIZON, "k": rec_k,
            "actual": rec_true, "predicted": rec_pred, "abs_error": rec_abs,
            "threshold": threshold, "exceed_step": exceed_step,
            "MAE": sum(rec_abs) / len(rec_abs),
        },
        "demo": demo,
        "sign_changes": int(np.sum(series[:-1] * series[1:] < 0)),
    }
    save_results(payload)
    MODEL_PATH.write_text(json.dumps({
        "model": model_to_json(base_run["model"]),
        "x_min": x_min, "x_max": x_max, "series": series.tolist(),
    }, ensure_ascii=False), encoding="utf-8")
    return payload


def main():
    parser = argparse.ArgumentParser(description="ЛР №4, вариант 9: прогноз ряда сетью p–N–1")
    parser.add_argument("--function", action="store_true",
                        help="Интерактивный режим функционирования уже обученной базовой сети")
    args = parser.parse_args()
    if args.function:
        model, x_min, x_max, series = load_saved_model()
        interactive_function_mode(model, series, x_min, x_max)
        return
    payload = run_experiments()
    if sys.stdin.isatty():
        model, x_min, x_max, series = load_saved_model()
        interactive_function_mode(model, series, x_min, x_max)
    print(f"\nграфики сохранены в: {FIGURES}")


if __name__ == "__main__":
    main()