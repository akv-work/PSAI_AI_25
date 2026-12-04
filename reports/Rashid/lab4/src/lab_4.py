import numpy as np
import matplotlib.pyplot as plt
a, b, c, d = 2.8, 0.24, 1.4, 0.58
p_base, N_base = 8, 6
K = 200
TRAIN_SIZE = 140
TEST_SIZE = 60
ETA = 0.08
EE = 1e-4
MAX_EPOCHS = 20000


k_vals = np.arange(K)
x_true = a * np.cos(b * k_vals) + c * np.sin(d * k_vals)


x_train = x_true[:TRAIN_SIZE]
x_test = x_true[TRAIN_SIZE:]


x_min = np.min(x_train)
x_max = np.max(x_train)
x_range = x_max - x_min

x_norm = (x_true - x_min) / x_range

def denorm(y_norm):
    return y_norm * x_range + x_min

def create_windows(data, p):
    X, Y = [], []
    for i in range(len(data) - p):
        X.append(data[i:i+p])
        Y.append(data[i+p])
    return np.array(X), np.array(Y)

class MLP:
    def __init__(self, p, N, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.1, size=(p, N))
        self.b1 = np.zeros(N)
        self.W2 = rng.normal(0, 0.1, size=(N, 1))
        self.b2 = np.zeros(1)
        
    def sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))
    
    def forward(self, X):
        z1 = X @ self.W1 + self.b1
        h = self.sigmoid(z1)
        z2 = h @ self.W2 + self.b2
        return z2.ravel(), h, z1
    
    def train(self, X, Y, lr=0.08, epochs=20000, Ee=1e-4, seed=0):
        rng = np.random.default_rng(seed)
        n = len(X)
        history = []
        for epoch in range(1, epochs + 1):
            idx = rng.permutation(n)
            for i in idx:
                xi = X[i]
                yi = Y[i]
                
                y_pred, h, z1 = self.forward(xi)
                
                
                delta_out = y_pred - yi 
                
                
                grad_W2 = h.reshape(-1, 1) * delta_out
                grad_b2 = delta_out
                
                
                delta_h = (self.W2.flatten() * delta_out) * h * (1 - h)
                grad_W1 = np.outer(xi, delta_h)
                grad_b1 = delta_h
                
                
                self.W2 -= lr * grad_W2
                self.b2 -= lr * grad_b2
                self.W1 -= lr * grad_W1
                self.b1 -= lr * grad_b1
                
            
            y_pred_all, _, _ = self.forward(X)
            Es = np.mean((y_pred_all - Y)**2)
            history.append(Es)
            
            if Es <= Ee:
                return history, epoch, True
                
        return history, epochs, False

def calc_metrics(y_true, y_pred):
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred)**2))
    smape = np.mean(2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred) + 1e-9)) * 100
    return mae, rmse, smape


X_train, Y_train = create_windows(x_norm[:TRAIN_SIZE], p_base)
X_test, Y_test = create_windows(x_norm[TRAIN_SIZE- p_base:], p_base) # Чтобы захватить начало теста

model = MLP(p_base, N_base, seed=0)
hist, ep, conv = model.train(X_train, Y_train, lr=ETA, epochs=MAX_EPOCHS, Ee=EE)


y_pred_test_norm, _, _ = model.forward(X_test)
y_pred_test = denorm(y_pred_test_norm)
y_test_real = denorm(Y_test)

mae, rmse, smape = calc_metrics(y_test_real, y_pred_test)
print(f"База: p={p_base}, N={N_base}. Эпох: {ep}, Сошлось: {conv}")
print(f"Test MAE: {mae:.4f}, RMSE: {rmse:.4f}, sMAPE: {smape:.2f}%")


p_vals = [2, 4, p_base, 2 * p_base]
print("\nИсследование p:")
for p in p_vals:
    Xtr, Ytr = create_windows(x_norm[:TRAIN_SIZE], p)
    Xte, Yte = create_windows(x_norm[TRAIN_SIZE - p:], p)
    maes, eps, fails = [], [], 0
    for seed in range(5):
        m = MLP(p, N_base, seed=seed)
        h, ep, conv = m.train(Xtr, Ytr, lr=ETA, epochs=MAX_EPOCHS, Ee=EE, seed=seed)
        if not conv: fails += 1
        yp, _, _ = m.forward(Xte)
        maes.append(calc_metrics(denorm(Yte), denorm(yp))[0])
        eps.append(ep)
    print(f"p={p:2d}: эпохи {np.mean(eps):.0f}±{np.std(eps):.0f}, MAE_te {np.mean(maes):.4f}±{np.std(maes):.4f}, fail {fails}/5")


n_vals = [1, 2, N_base, 2 * N_base]
print("\nИсследование N:")
for n_hidden in n_vals:
    Xtr, Ytr = create_windows(x_norm[:TRAIN_SIZE], p_base)
    Xte, Yte = create_windows(x_norm[TRAIN_SIZE - p_base:], p_base)
    maes, eps, fails = [], [], 0
    for seed in range(5):
        m = MLP(p_base, n_hidden, seed=seed)
        h, ep, conv = m.train(Xtr, Ytr, lr=ETA, epochs=MAX_EPOCHS, Ee=EE, seed=seed)
        if not conv: fails += 1
        yp, _, _ = m.forward(Xte)
        maes.append(calc_metrics(denorm(Yte), denorm(yp))[0])
        eps.append(ep)
    print(f"N={n_hidden:2d}: эпохи {np.mean(eps):.0f}±{np.std(eps):.0f}, MAE_te {np.mean(maes):.4f}±{np.std(maes):.4f}, fail {fails}/5")


start_k = 140
window = x_norm[start_k - p_base : start_k].copy()
rec_preds = []
true_vals = x_true[start_k : start_k + 30]

for step in range(30):
    y_norm, _, _ = model.forward(window)
    rec_preds.append(y_norm[0])
    window = np.append(window[1:], y_norm[0])

rec_preds_real = denorm(np.array(rec_preds))
errors = np.abs(rec_preds_real - true_vals)
threshold = 0.05 * x_range
print(f"\nРекурсия 30 шагов: MAE={np.mean(errors):.4f}")
print(f"Ошибка > 5% размаха ({threshold:.4f}) с шага: {np.argmax(errors > threshold) + 1}")

# Графики
plt.figure(figsize=(10, 5))
plt.plot(k_vals, x_true, label='Ряд', color='black', linewidth=1)
plt.axvline(TRAIN_SIZE, color='red', linestyle='--', label='Граница train/test')
plt.title("Временной ряд")
plt.legend()
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(hist, label='Es')
plt.axhline(EE, color='red', linestyle='--', label='Ee')
plt.yscale('log')
plt.title("Сходимость базовой модели")
plt.xlabel("Эпоха")
plt.ylabel("MSE (норм)")
plt.legend()
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(range(30), true_vals, label='Эталон', color='black')
plt.plot(range(30), rec_preds_real, label='Рекурсия', color='tab:blue', linestyle='--')
plt.title("Рекурсивный прогноз на 30 шагов")
plt.legend()
plt.show()