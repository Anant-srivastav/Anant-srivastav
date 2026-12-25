# Hi, I'm Anant Srivastav 👋

**Final-year B.Tech CSE student at KIIT** building end-to-end AI systems, from data pipelines and model training to deployed dashboards, plus hardware robotics on the side.

- 🔭 Built **NeuroGuard**, an explainable AI predictive-maintenance system for jet engines
- ⚙️ Built a **GPT-2 inference engine** in pure NumPy, with a KV cache and 8-bit quantization
- 🚦 Built a **vLLM-style LLM serving engine** on top of it: paged KV cache, continuous batching, speculative decoding
- 🔥 Wrote **GPU kernels in Metal** that run GPT-2 faster than PyTorch on Apple silicon
- 🌫️ Built a **72-hour air-quality (PM2.5) forecaster** for 8 cities with uncertainty bands
- ♟️ Built **AlphaZero from scratch**: a four-in-a-row player that learns only from self-play
- 🐕 Trained a **Unitree Go1 robot dog to walk** over slopes, stairs and obstacles with reinforcement learning, on a laptop CPU
- 🦾 Trained a **Franka Panda robot arm to pick up objects** in simulation, using only a camera and its own joint readings, on a laptop
- 🦾 Trained a **simulated robot arm to pick up objects from a camera image**, with reinforcement learning and imitation learning
- 🚢 Built **Ship Check**, a Jira app that gives a GO / NO-GO verdict for releases, usable from AI agents via MCP
- 🧠 Interests: Machine Learning, Deep Learning, Reinforcement Learning, LLM inference, time-series forecasting, Computer Vision, Robotics
- 🎓 Graduating in 2027, open to **AI/ML internships and full-time roles**
- 📫 Reach me on [LinkedIn](https://www.linkedin.com/in/anant-srivastav-26b916321) · models and live demos on [Hugging Face](https://huggingface.co/ANANT786)

---

## 🚀 Featured projects

### 🛩️ NeuroGuard: AI Predictive Maintenance for Jet Engines
Predicts the **Remaining Useful Life** of turbofan engines from 21 sensor streams using the NASA C-MAPSS dataset. Ensemble reaches **10.6–12.6 cycles RMSE** on NASA's four test sets. → [Repo](https://github.com/Anant-srivastav/neuroguard)
- Benchmarks **28 models** (14 classical ML + 14 deep-learning: LSTM, TCN, InceptionTime, Transformer, TSMixer, …) and combines the top 5 into a weighted ensemble
- Condition-aware normalization (K-Means flight regimes), calibrated 90% prediction intervals, autoencoder anomaly detection, sensor-level explanations
- Streamlit dashboard with fleet risk triage and auto-generated PDF maintenance reports

`Python` `PyTorch` `scikit-learn` `XGBoost` `LightGBM` `CatBoost` `Streamlit`

### ⚙️ GPT-2 Inference Engine From Scratch
Runs the real pretrained **GPT-2 (124M)** in pure NumPy, with no PyTorch. Logits match Hugging Face to within **7e-4**. → [Repo](https://github.com/Anant-srivastav/gpt2-inference-engine)
- Hand-written BPE tokenizer, safetensors weight parser, transformer forward pass and top-k / top-p sampling, covered by 112 tests
- **KV cache** for an **8.3x** generation speedup (159 tokens/s on CPU)
- **8-bit quantization** for **4x** smaller weights at a 10–12% perplexity cost

`Python` `NumPy` `Transformers` `BPE` `KV cache` `Quantization`

### 🚦 LLM Serving Engine From Scratch
A vLLM-style serving engine for GPT-2 in pure NumPy, built on the inference engine above. → [Repo](https://github.com/Anant-srivastav/llm-serving-engine)
- **Paged KV cache**, **continuous batching**, chunked prefill and preemption, with output identical token for token to the single-request engine
- Continuous batching gives **50x faster time to first token** than static batching; throughput scales **4.2x** to 702 tokens/s on CPU
- **Speculative decoding** (GPT-2 small drafts, GPT-2 medium verifies) with exact rejection sampling, plus an analysis of why it is slower on CPU
- **OpenAI-compatible streaming API** (`/v1/completions`), load-tested at 800 tokens/s with 64 clients; 37 tests

`Python` `NumPy` `FastAPI` `asyncio` `LLM serving` `Speculative decoding`

### 🔥 GPT-2 on the Apple GPU, With Hand-Written Metal Kernels
Runs GPT-2 on the M4 Pro GPU through **GPU kernels I wrote in Metal**, called from Python through a ~100-line Objective-C runtime. No PyTorch or MLX. → [Repo](https://github.com/Anant-srivastav/gpt2-metal)
- Matmul kernel reads each weight once for up to 8 tokens, so checking 7 tokens costs **1.2x** one token (vs **3.7x** with NumPy on CPU)
- That turns **speculative decoding** from **0.64x** (slower) on CPU into **1.3x faster** on GPU, with output identical to the big model alone
- **107 tokens/s** on GPT-2 medium, vs 78 for PyTorch (MPS) and 57 for NumPy; large matmuls reach 200–240 GB/s of the chip's 273 GB/s
- 22 tests check every kernel against NumPy

`Metal` `GPU kernels` `Objective-C` `Python` `ctypes` `Speculative decoding`

### 🌫️ Air-Quality Forecaster: 72-Hour PM2.5 Forecasts
Forecasts hourly PM2.5 for the next **72 hours** in 8 cities (Delhi, Bangkok, Tokyo, London, …) with an **80% uncertainty band**. → [Repo](https://github.com/Anant-srivastav/air-quality-forecaster)
- Data pipeline joins OpenAQ sensor readings (~40,000 files) with hourly weather from Open-Meteo, 2024–2026
- GRU encoder-decoder shared across cities, with a city embedding and quantile (pinball) loss
- Backtest on a held-out year: **32% lower error than persistence**, and beats a gradient-boosting baseline in 7 of 8 cities

`Python` `PyTorch` `GRU` `Time-series forecasting` `Pandas` `scikit-learn`

### ♟️ AlphaZero From Scratch: Four-in-a-Row
Learns four-in-a-row with **no human games and no hand-written strategy**: it plays itself, trains a neural network on those games, and repeats. → [Repo](https://github.com/Anant-srivastav/alphazero-from-scratch) · [Play it](https://huggingface.co/spaces/ANANT786/alphazero-four-in-a-row)
- Monte Carlo tree search (PUCT) batched across 256 games at once, a residual CNN with policy and value outputs, and a replay buffer
- After 120 iterations (30,720 self-play games): beats depth-8 alpha-beta search **31–4** (5 draws), about **1040 Elo** above random play
- Checked against an exact solver: picks a best move in **91.8%** of 500 solved positions; web page to play against it; 37 tests

`Python` `PyTorch` `Reinforcement learning` `MCTS` `Self-play`

### 🐕 Go1 Robot Dog Locomotion: Teacher → Student RL
Teaches a simulated **Unitree Go1** quadruped to walk over slopes, stairs and obstacles, trained entirely on a laptop CPU with no GPU. → [Repo](https://github.com/Anant-srivastav/go1-locomotion-rl) · [Model](https://huggingface.co/ANANT786/go1-locomotion-teacher-student) · [Demo](https://huggingface.co/spaces/ANANT786/go1-stairs-on-a-cpu)
- **PPO** in MuJoCo with a 10-level terrain curriculum and domain randomization (friction, payload, motor strength, pushes); 100M steps at ~6.5k steps/s
- A privileged **teacher** (sees terrain and physics) is distilled with **DAgger** into a **blind student** that uses only its own joint history, as a real robot would
- Student: **0% falls** with a +6 kg payload (3x the training maximum) and on near-ice friction, and falls **4x less** than the teacher under hard shoves
- Fixed six training failures (reward collapse, a "stand still" optimum, curriculum bugs)

`Python` `PyTorch` `MuJoCo` `PPO` `DAgger` `Reinforcement learning` `Robotics`

### 🦾 Robot Arm Grasping: Camera-Only Student
Teaches a simulated **Franka Panda** arm to pick up cubes using only a 64x64 colour-and-depth camera and its own joint readings. → [Repo](https://github.com/Anant-srivastav/grasping-arm-rl) · [Report](https://github.com/Anant-srivastav/grasping-arm-rl/blob/main/docs/REPORT.md)
- A **PPO teacher** that sees the cube's exact position is distilled with **DAgger** into a camera-only student, on scenes with random cube size, weight, friction, colour, lighting and camera position
- Student: **100%** success over 500 test episodes with a clean camera and **99.6%** with a noisy one (simulation only)
- Found and fixed a **reward hack**: the teacher kept lifting the cube but never finished the hold. Success went from 22% to 100%
- Reports what did not work too: a camera student with a turning wrist reached only 66% on rotated cubes, against 91% without the wrist; 42 tests

`Python` `PyTorch` `MuJoCo` `PPO` `DAgger` `Imitation learning` `Robotics`

### 🦾 Grasping Arm: Learning to Pick Up Objects From a Camera
Teaches a simulated **Franka Panda** arm to find, grasp and lift a cube using a 64x64 colour-and-depth camera and its own joint readings. → [Repo](https://github.com/Anant-srivastav/grasping-arm-rl)
- Best camera student: **100%** success over 500 test episodes with random cube size, weight, friction, colour, lighting and camera position, and **99.6%** with a noisy camera
- A **PPO** teacher that sees the exact cube position is distilled with **DAgger** into the camera student; changing only the teacher moved the student from **72.8% to 99.4%**
- Reports what failed too: a student that could turn its wrist did worse on rotated cubes (66%) than one that couldn't (91%)
- Built with an AI coding agent (Claude); 42 tests

`Python` `PyTorch` `MuJoCo` `PPO` `DAgger` `Imitation learning` `Robotics`

### 🚢 Ship Check: Release Readiness for Jira
A Jira app on Atlassian Forge that answers **"can this release or sprint ship, and if not, what is in the way?"** → [Repo](https://github.com/Anant-srivastav/ship-check)
- Gives a **GO / CAUTION / NO-GO** verdict, a confidence score and the exact issues behind each risk (blocked work, overdue dates, unassigned or stalled issues)
- Rules are plain, tested code, not an LLM, so the verdict is repeatable; risks escalate as the deadline nears
- One codebase serves a **Rovo AI agent**, **MCP tools** for clients like Claude and Cursor, and a Jira project page; read-only, 12 tests

`JavaScript` `Atlassian Forge` `Jira REST API` `MCP` `AI agents`

### 🌐 Sampurn Electroworks: Company Website
Built and deployed a live, responsive business website → [sampurnelectroworks.com](https://www.sampurnelectroworks.com)

`HTML` `CSS` `JavaScript`

### 🤖 Robotics & Embedded
- **Fire-Extinguishing Robot**: ESP32 robot that detects fire, drives toward it and triggers a pump
- **Obstacle-Avoiding Car**: self-navigating ESP32 car using sensor-based collision avoidance
- **Solar Road Safety Light**: off-grid light that charges by day and switches on automatically at night

---

## 🛠️ Tech stack

**Languages:** Python · SQL · JavaScript · Metal (GPU kernels) · HTML · CSS
**ML / DL:** PyTorch · TensorFlow · scikit-learn · XGBoost · LightGBM · CatBoost
**Data & Apps:** Pandas · NumPy · Matplotlib · Streamlit
**Simulation:** MuJoCo
**Hardware:** ESP32 · sensors & actuators · motor control · IoT
**Tools:** Git · GitHub · VS Code
