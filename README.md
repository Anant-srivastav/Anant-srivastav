# Hi, I'm Anant Srivastav 👋

**Final-year B.Tech CSE student at KIIT** building end-to-end AI systems, from data pipelines and model training to deployed dashboards, plus hardware robotics on the side.

- 🔭 Built **NeuroGuard**, an explainable AI predictive-maintenance system for jet engines
- ⚙️ Built a **GPT-2 inference engine** in pure NumPy, with a KV cache and 8-bit quantization
- 🚦 Built a **vLLM-style LLM serving engine** on top of it: paged KV cache, continuous batching, speculative decoding
- 🧠 Interests: Machine Learning, Deep Learning, LLM inference, time-series forecasting, Computer Vision, Robotics
- 🎓 Graduating in 2027, open to **AI/ML internships and full-time roles**
- 📫 Reach me on [LinkedIn](https://www.linkedin.com/in/anant-srivastav-26b916321)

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

### 🌐 Sampurn Electroworks: Company Website
Built and deployed a live, responsive business website → [sampurnelectroworks.com](https://www.sampurnelectroworks.com)

`HTML` `CSS` `JavaScript`

### 🤖 Robotics & Embedded
- **Fire-Extinguishing Robot**: ESP32 robot that detects fire, drives toward it and triggers a pump
- **Obstacle-Avoiding Car**: self-navigating ESP32 car using sensor-based collision avoidance
- **Solar Road Safety Light**: off-grid light that charges by day and switches on automatically at night

---

## 🛠️ Tech stack

**Languages:** Python · SQL · JavaScript · HTML · CSS
**ML / DL:** PyTorch · TensorFlow · scikit-learn · XGBoost · LightGBM · CatBoost
**Data & Apps:** Pandas · NumPy · Matplotlib · Streamlit
**Hardware:** ESP32 · sensors & actuators · motor control · IoT
**Tools:** Git · GitHub · VS Code
