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

### ML & DL for security

The same algorithms applied to security benchmarks: **KDD Cup 99** network-intrusion detection and **phishing email** classification.

### Applied projects

Each folder is a standalone, deployable project: a Python package served over FastAPI, a pytest suite, a Dockerfile, a design document and model card, and an interactive browser demo (`demo/index.html`). Each has its own CI workflow — lint, strict type-checking, code and dependency security scans, tests with a coverage gate, and a container scan.

| Project | Technique | Task |
|---------|-----------|------|
| [`alert-triage-engine`](alert-triage-engine/) | Logistic regression (scikit-learn) | Scores security alerts: auto-closes the noise, escalates the rest, with the reason behind every decision |
| [`network-intrusion-detector`](network-intrusion-detector/) | Random forest (scikit-learn) | Classifies network connections into normal, DoS, probe, R2L and U2R |
| [`malware-vision`](malware-vision/) | CNN, from scratch in NumPy | Classifies malware family from raw bytes rendered as a greyscale image |
| [`dga-detector`](dga-detector/) | Character-level LSTM, from scratch in NumPy | Flags DGA domains used for malware command-and-control |
| [`adversarial-lab`](adversarial-lab/) | MLP with FGSM / PGD, from scratch in NumPy | Evasion attacks on a classifier, and adversarial training as a defense |
| [`phish-detector`](phish-detector/) | Multinomial Naive Bayes, from scratch in NumPy | Flags phishing URLs and shows which tokens drove each verdict |

Related work in separate repositories: **Network Steganography Detection** (CNN-LSTM models in PyTorch detecting data hidden in network traffic) and **Smart API Payload Mutator** (a reinforcement-learning API fuzzer, baseline + research-grade v2).

---

## Running it

- **Easiest:** open [`index.html`](index.html) directly in any modern browser.
- Or serve the folder: `python3 -m http.server 8080`, then open `http://localhost:8080`.

Everything runs locally in the browser. The only external request is Google Fonts.

Each applied project runs on its own from its folder: `pip install -e .` then `uvicorn`, or `docker build .` — see the project's `docs/DESIGN.md`.

## Scope & ethics

All security-related work was carried out in authorized academic lab environments, against systems built for the exercise.

## License

MIT — see [LICENSE](LICENSE).

— G.M.I
