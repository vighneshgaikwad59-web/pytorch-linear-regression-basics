# 🧬 Learn Gradient Descent from Scratch (PyTorch)

A tiny project that teaches a model the rule **y = 2x** using only
PyTorch, a loss function, and gradient descent. No `nn.Module`, no optimizer. Every step is visible.

## 🔬 The biology analogy

| Machine learning | Biology |
|---|---|
| Model (`w`, `b`) | An organism's traits |
| Loss | How badly the organism fits its environment |
| Gradient | The direction that improves fitness |
| Learning rate | Mutation size (too big = chaos, too small = slow) |
| Epoch | One generation |
| Training | Natural selection, but guided by math |

## 🚀 Run it

```bash
git clone https://github.com/vighneshgaikwad59-web/learn-gradient-descent.git
cd learn-gradient-descent
pip install -r requirements.txt
python linear_regression.py
```

It prints progress and saves `loss_curve.png` and `fit.png`.

## 🧠 What happens, step by step

```
1. Guess      y_pred = w * x + b
2. Measure    loss   = mean((y_pred - y)²)
3. Blame      loss.backward()        -> how much did w and b cause the error?
4. Adjust     w -= lr * w.grad       -> small step downhill
5. Reset      w.grad.zero_()         -> forget old blame
6. Repeat
```

## 📉 Execution trace (real run: lr = 0.01)

| Epoch | w | b | Loss |
|---|---|---|---|
| 0 | 0.0000 | 0.0000 | 30.00000 |
| 1 | 0.3000 | 0.1000 | 20.83500 |
| 2 | 0.5500 | 0.1830 | 14.47549 |
| 10 | 1.5104 | 0.4936 | 0.83304 |
| 50 | 1.8213 | 0.5248 | 0.04600 |
| 100 | 1.8463 | 0.4518 | 0.03408 |
| 200 | 1.8862 | 0.3347 | 0.01871 |

The loss drops fast at first, then slowly. Run more epochs and `w` gets closer to 2 and `b` closer to 0.

## 🐞 Bug I fixed on the way

```python
y_pred = w * x * + b   # wrong: Python reads this as w * x * (+b), so with b = 0 it gives 0
y_pred = w * x + b     # correct
```

## 🧪 Try these experiments

1. Change `learning_rate` to `0.1`, then `0.5`. What happens?
2. Change the data to `y = 3x + 1`. Does the model find it?
3. Remove `w.grad.zero_()`. Why does training break?
4. Replace the manual update with `torch.optim.SGD`.

## 🗺️ Next steps

- [ ] Use `torch.nn.Linear`
- [ ] Add noise to the data
- [ ] Try a gene expression or clinical dataset

## 📄 License

MIT
