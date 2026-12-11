
import numpy as np
import matplotlib.pyplot as plt

c0, c1 = -3.0, -8.0

X_raw = np.array([[-3.0, -3.0], 
                  [-3.0, -8.0], 
                  [-8.0, -3.0], 
                  [-8.0, -8.0]])

Y_norm = np.array([[0.0], [1.0], [1.0], [0.0]])
Y_real = Y_norm * (c1 - c0) + c0

X = X_raw / 10.0


class MLP:
    def __init__(self, hidden_act='sigmoid', lr=0.1, seed=42):
        np.random.seed(seed)
        self.hidden_act = hidden_act
        self.lr = lr
        self.W1 = np.random.uniform(-0.5, 0.5, (2, 2))
        self.b1 = np.random.uniform(-0.5, 0.5, (1, 2))
        self.W2 = np.random.uniform(-0.5, 0.5, (2, 1))
        self.b2 = np.random.uniform(-0.5, 0.5, (1, 1))
        
    def _sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))
        
    def _relu(self, x):
        return np.maximum(0, x)
        
    def forward(self, X_input):
        z1 = np.dot(X_input, self.W1) + self.b1
        if self.hidden_act == 'sigmoid':
            a1 = self._sigmoid(z1)
        else:
            a1 = self._relu(z1)
        z2 = np.dot(a1, self.W2) + self.b2
        a2 = self._sigmoid(z2)
        return a1, a2
        
    def train_online(self, X_train, y_train, epochs=10000, Ee=0.01):
        Es_history = []
        for epoch in range(epochs):
            Es = 0
            for i in range(len(X_train)):
                xi = X_train[i:i+1]
                yi = y_train[i:i+1]
                
                z1 = np.dot(xi, self.W1) + self.b1
                if self.hidden_act == 'sigmoid':
                    a1 = self._sigmoid(z1)
                    da1 = a1 * (1 - a1)
                else:
                    a1 = self._relu(z1)
                    da1 = (z1 > 0).astype(float)
                    
                z2 = np.dot(a1, self.W2) + self.b2
                a2 = self._sigmoid(z2)
                
                loss = -yi * np.log(a2 + 1e-15) - (1 - yi) * np.log(1 - a2 + 1e-15)
                Es += loss[0, 0]
                
                delta2 = a2 - yi
                delta1 = np.dot(delta2, self.W2.T) * da1
                
                self.W2 -= self.lr * np.dot(a1.T, delta2)
                self.b2 -= self.lr * delta2
                self.W1 -= self.lr * np.dot(xi.T, delta1)
                self.b1 -= self.lr * delta1
                
            Es_history.append(Es)
            if Es <= Ee:
                break
        return epoch + 1, Es, Es_history


def evaluate_network(model, X_raw, Y_norm, Y_real):
    _, y_pred_norm = model.forward(X_raw / 10.0)
    y_pred_real = y_pred_norm * (c1 - c0) + c0
    
    preds_class = (y_pred_norm >= 0.5).astype(int)
    true_class = (Y_norm >= 0.5).astype(int)
    acc = np.mean(preds_class == true_class) * 100
    
    mae = np.mean(np.abs(y_pred_real - Y_real))
    return acc, mae


def plot_decision_boundary(model, ax, title):
    xx, yy = np.meshgrid(np.linspace(-10, 10, 100), np.linspace(-10, 10, 100))
    grid = np.c_[xx.ravel(), yy.ravel()]
    _, zz = model.forward(grid / 10.0)
    zz = zz.reshape(xx.shape)
    
    zz_real = zz * (c1 - c0) + c0
    
    contour = ax.contourf(xx, yy, zz_real, levels=20, cmap='RdYlBu', alpha=0.8)
    plt.colorbar(contour, ax=ax, label='Выход в шкале [c0; c1]')
    
    ax.scatter(X_raw[:2, 0], X_raw[:2, 1], c='red', edgecolors='k', s=100, label='Класс c0')
    ax.scatter(X_raw[2:, 0], X_raw[2:, 1], c='blue', edgecolors='k', s=100, label='Класс c1')
    ax.set_title(title)
    ax.set_xlabel('A')
    ax.set_ylabel('B')
    ax.legend()


seeds = [42, 1, 2, 3, 4]
Ee = 0.05
max_epochs = 10000

results = {
    'A': {'epochs': [], 'Es': [], 'acc': [], 'mae': [], 'best_model': None, 'best_history': None, 'best_epochs': 99999},
    'B': {'epochs': [], 'Es': [], 'acc': [], 'mae': [], 'best_model': None, 'best_history': None, 'best_epochs': 99999}
}

for config_name, hidden_act in [('A', 'sigmoid'), ('B', 'relu')]:
    print(f"\n--- Конфигурация {config_name} ({hidden_act}) ---")
    for seed in seeds:
        model = MLP(hidden_act=hidden_act, lr=0.1, seed=seed)
        epochs, final_Es, history = model.train_online(X, Y_norm, epochs=max_epochs, Ee=Ee)
        acc, mae = evaluate_network(model, X_raw, Y_norm, Y_real)
        
        results[config_name]['epochs'].append(epochs)
        results[config_name]['Es'].append(final_Es)
        results[config_name]['acc'].append(acc)
        results[config_name]['mae'].append(mae)
        
        if epochs < results[config_name]['best_epochs']:
            results[config_name]['best_epochs'] = epochs
            results[config_name]['best_model'] = model
            results[config_name]['best_history'] = history
            
        print(f"Seed {seed}: Эпох = {epochs:4d}, Es = {final_Es:.4f}, Accuracy = {acc:.1f}%, MAE = {mae:.4f}")

print("\n" + "="*70)
print(f"{'Конфиг':<8} | {'Сред. эпохи':<12} | {'Сред. Es':<10} | {'Acc (сред)':<12} | {'MAE (сред)':<12}")
print("-" * 70)
for cfg in ['A', 'B']:
    avg_epochs = np.mean(results[cfg]['epochs'])
    avg_es = np.mean(results[cfg]['Es'])
    avg_acc = np.mean(results[cfg]['acc'])
    avg_mae = np.mean(results[cfg]['mae'])
    print(f"{cfg:<8} | {avg_epochs:<12.1f} | {avg_es:<10.4f} | {avg_acc:<12.1f} | {avg_mae:<12.4f}")
print("="*70)


plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
plt.plot(results['A']['best_history'], label='Конфиг А (Sigmoid)', color='blue', linewidth=2)
plt.plot(results['B']['best_history'], label='Конфиг В (ReLU)', color='red', linewidth=2)
plt.axhline(y=Ee, color='green', linestyle='--', label=f'Порог Ee={Ee}')
plt.title('Сходимость суммарной ошибки Es')
plt.xlabel('Эпоха')
plt.ylabel('Суммарная ошибка Es (BCE)')
plt.legend()
plt.grid(True)

plt.subplot(2, 2, 2)
x = np.arange(len(seeds))
width = 0.35
plt.bar(x - width/2, results['A']['epochs'], width, label='Конфиг А (Sigmoid)', color='blue')
plt.bar(x + width/2, results['B']['epochs'], width, label='Конфиг В (ReLU)', color='red')
plt.title('Количество эпох до остановки по запускам')
plt.xlabel('Запуск (seed)')
plt.ylabel('Эпохи')
plt.xticks(x, [str(s) for s in seeds])
plt.legend()
plt.grid(True, axis='y')

plt.subplot(2, 2, 3)
plot_decision_boundary(results['A']['best_model'], plt.gca(), 'Разделяющая поверхность: Конфиг А (Sigmoid)')

plt.subplot(2, 2, 4)
plot_decision_boundary(results['B']['best_model'], plt.gca(), 'Разделяющая поверхность: Конфиг В (ReLU)')

plt.tight_layout()
plt.show()


def predict_network(model, A, B):
    x_norm = np.array([[A, B]]) / 10.0
    _, y_norm = model.forward(x_norm)
    y_real = y_norm[0, 0] * (c1 - c0) + c0
    pred_class = c1 if y_norm[0, 0] >= 0.5 else c0
    return y_norm[0, 0], y_real, pred_class


print("\n--- Режим функционирования (Конфиг В: ReLU) ---")
test_points = [(-3, -3), (-3, -8), (-8, -3), (-8, -8), (0, 0), (5, -5), (-2, -9)]
for A, B in test_points:
    y_n, y_r, cls = predict_network(results['B']['best_model'], A, B)
    print(f"Вход: ({A:3.0f}, {B:3.0f}) | Норм. выход: {y_n:.4f} | Исходный: {y_r:6.2f} | Класс: {cls}")
