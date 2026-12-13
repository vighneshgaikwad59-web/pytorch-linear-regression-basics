"""
Linear regression from scratch with PyTorch.

The cell (model) tries to learn the rule  y = w * x + b
from examples, by repeating: guess -> measure error -> adjust.
"""
import torch
import matplotlib
matplotlib.use("Agg")  # save plots to files, no window needed
import matplotlib.pyplot as plt

# 1. Data: the true rule is y = 2x
x = torch.tensor([1.0, 2.0, 3.0, 4.0])
y = torch.tensor([2.0, 4.0, 6.0, 8.0])

# 2. Parameters: the model starts knowing nothing
w = torch.tensor(0.0, requires_grad=True)  # requires_grad = "track me, I will learn"
b = torch.tensor(0.0, requires_grad=True)

learning_rate = 0.01
epochs = 200
loss_history = []

for epoch in range(epochs + 1):
    # 3. Forward pass: make a guess
    y_pred = w * x + b

    # 4. Loss: Mean Squared Error (how wrong is the guess?)
    loss = ((y_pred - y) ** 2).mean()
    loss_history.append(loss.item())

    if epoch % 20 == 0:
        print(f"epoch {epoch:3d} | w = {w.item():.4f} | b = {b.item():.4f} | loss = {loss.item():.5f}")

    # 5. Backward pass: PyTorch finds how w and b affect the loss
    loss.backward()

    # 6. Update: move w and b a small step to reduce the loss
    with torch.no_grad():
        w -= learning_rate * w.grad
        b -= learning_rate * b.grad

    # 7. Clear old gradients, otherwise they pile up
    w.grad.zero_()
    b.grad.zero_()

print("\nPredicted values:", (w * x + b).detach().numpy().round(2))
print("Actual values   :", y.numpy())
print(f"Learned rule    : y = {w.item():.3f} * x + {b.item():.3f}")

# 8. Plots
plt.figure(figsize=(6, 4))
plt.plot(loss_history, color="crimson")
plt.title("Loss going down (the model is learning)")
plt.xlabel("Epoch")
plt.ylabel("Loss (MSE)")
plt.tight_layout()
plt.savefig("loss_curve.png", dpi=150)

plt.figure(figsize=(6, 4))
plt.scatter(x.numpy(), y.numpy(), color="teal", label="Actual data", zorder=3)
plt.plot(x.numpy(), (w * x + b).detach().numpy(), color="orange", label="Learned line")
plt.title("Learned line vs actual data")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.tight_layout()
plt.savefig("fit.png", dpi=150)
print("Saved loss_curve.png and fit.png")
