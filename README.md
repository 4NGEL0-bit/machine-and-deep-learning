# Machine Learning & Cloud

**Semester 6 (S6) — Machine Learning & Cloud track.**

An interactive, **offline** module covering machine-learning foundations from a single neuron to convolutional networks — each with a **live, in-browser demo** — alongside the cloud and infrastructure-as-code practices that take a model to production. No install, no server, no accounts: open a file and start.

**→ Open [`index.html`](index.html)** for the full module.

---

## What's inside

### Interactive ML labs (pure JavaScript — no frameworks, no CDN math libraries)

| Lab | What it does |
|-----|--------------|
| **Perceptron** | A single neuron as a linear classifier — drag the weights to move the decision line, or let it learn the boundary from labelled points with the classic perceptron rule. |
| **Neural network trainer** | A real multi-layer perceptron trained live with **backpropagation** and gradient descent: watch the decision surface form and the loss fall on non-linearly-separable data (two moons, XOR, circle, spiral). Hidden size and learning rate are adjustable. |
| **CNN convolution** | Slide a 3x3 kernel across an image to build a feature map — edge detect, Sobel X/Y, sharpen, blur, emboss — the operation at the heart of every convolutional network. |

### Cloud & Infrastructure-as-Code

Containers (**Docker**), infrastructure as code (**Terraform**), orchestration (**Kubernetes**), and a secured **DevSecOps CI/CD** pipeline — commit -> SAST -> build -> image scan -> `terraform plan` -> rolling deploy — applied across **AWS, GCP and Oracle Cloud**.

### Project showcase

- **Network Steganography Detection** — CNN-LSTM deep-learning models (PyTorch) detecting data hidden in network traffic, with time-window packet analysis for extraction.
- **Smart API Payload Mutator** — a reinforcement-learning API fuzzer whose agent is rewarded for responses that signal a vulnerability; a baseline and a research-grade v2 with a measured comparison.

---

## Running it

- **Easiest:** open [`index.html`](index.html) directly in any modern browser.
- Or serve the folder: `python3 -m http.server 8080`, then open `http://localhost:8080`.

Everything runs locally in the browser. The only external request is Google Fonts; the demos themselves need no network.

---

## Scope & ethics

All security-related work was carried out in authorized academic lab environments, against systems built for the exercise.

## License

MIT — see [LICENSE](LICENSE).

— G.M.I
