# Machine & Deep Learning

An interactive, **offline** module covering the full classical machine-learning workflow — regression and classification and the algorithms behind them — and the step up into deep learning. Every core idea has a **live, in-browser demo**. No install, no server.

**→ Open [`index.html`](index.html)** for the full module.

---

## What's inside

### Live, interactive demos (pure JavaScript — no frameworks, no CDN math libraries)

| Demo | What it does |
|------|--------------|
| **Regression playground** | Fits a polynomial (degree 1 = simple linear regression, higher = polynomial regression) to noisy data by **least squares**, live — with R² and MSE, so you can watch the bias–variance trade-off as the degree climbs. |
| **Classification playground** | The same dataset classified by **KNN, logistic regression, linear SVM, decision tree, or naive Bayes** — each one's real decision boundary, side by side, on blobs / moons / circles. |
| **Neural network trainer** | A real multi-layer perceptron trained with **backpropagation** on non-linearly-separable data (moons, XOR, circle, spiral) — decision surface + loss curve, adjustable hidden size and learning rate. |
| **CNN convolution** | Slide a 3×3 kernel over an image to build a feature map — the core operation of a convolutional network. |

### Algorithm map

The classical supervised-learning algorithms from the course, by family:
- **Regression** — linear, multiple linear, polynomial, Support Vector Regression (SVR), decision-tree & random-forest regression.
- **Classification** — logistic regression, K-Nearest Neighbors, Support Vector Machine (SVM), decision tree, random forest, naive Bayes.
- **Workflow** — data preprocessing, encoding, feature scaling, train/test split.

### ML for security

The same algorithms applied to security benchmarks: **KDD Cup 99** network-intrusion detection and **phishing email** classification.

### Project showcase

- **Network Steganography Detection** — CNN-LSTM deep-learning models (PyTorch) detecting data hidden in network traffic.
- **Smart API Payload Mutator** — a reinforcement-learning API fuzzer, baseline + research-grade v2.

---

## Running it

- **Easiest:** open [`index.html`](index.html) directly in any modern browser.
- Or serve the folder: `python3 -m http.server 8080`, then open `http://localhost:8080`.

Everything runs locally in the browser. The only external request is Google Fonts.

## Scope & ethics

All security-related work was carried out in authorized academic lab environments, against systems built for the exercise.

## License

MIT — see [LICENSE](LICENSE).

— G.M.I
