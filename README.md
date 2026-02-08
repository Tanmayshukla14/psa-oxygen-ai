# 🫁 AI Oxygen Concentrator

<div align="center">

![AI Oxygen Concentrator](https://img.shields.io/badge/AI-Oxygen%20Concentrator-blue?style=for-the-badge&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIyNCIgaGVpZ2h0PSIyNCIgdmlld0JveD0iMCAwIDI0IDI0IiBmaWxsPSJub25lIiBzdHJva2U9IndoaXRlIiBzdHJva2Utd2lkdGg9IjIiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCI+PGNpcmNsZSBjeD0iMTIiIGN5PSIxMiIgcj0iMTAiLz48L3N2Zz4=)

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)](https://tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![ESP32](https://img.shields.io/badge/ESP32--S3-Firmware-E7352C?style=flat-square&logo=espressif&logoColor=white)](https://www.espressif.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-17%20Passed-brightgreen?style=flat-square)]()
[![Security](https://img.shields.io/badge/Security-Audited-blue?style=flat-square)]()

**An AI-powered dual-bed Pressure Swing Adsorption (PSA) oxygen concentrator with reinforcement learning optimization, real-time monitoring dashboard, and embedded firmware.**

[Features](#-features) •
[Quick Start](#-quick-start) •
[Dashboard](#-dashboard) •
[Training](#-training) •
[Firmware](#-firmware) •
[Documentation](#-documentation)

</div>

---

## ✨ Features

<table>
<tr>
<td width="50%">

### 🧠 AI-Powered Optimization
- **PPO Reinforcement Learning** for adaptive cycle timing
- **Physics-based simulation** with Langmuir isotherm modeling
- **Real-time adaptation** based on sensor feedback
- **TFLite deployment** for edge inference

</td>
<td width="50%">

### 📊 Real-Time Monitoring
- **Interactive Streamlit dashboard**
- **Live pressure and O₂ visualization**
- **Training progress monitoring**
- **Historical log analysis**

</td>
</tr>
<tr>
<td width="50%">

### 🔧 Embedded Control
- **ESP32-S3 firmware** with dual operating modes
- **5 solenoid valve control** for PSA cycling
- **Multiple sensor integration** (pressure, O₂, humidity)
- **SD card data logging**

</td>
<td width="50%">

### 🛡️ Safety Features
- **Automatic fallback** to standard mode
- **Overpressure protection**
- **Watchdog monitoring**
- **Sensor fault detection**

</td>
</tr>
</table>

---

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- Git

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/ai-oxygen-concentrator.git
cd ai-oxygen-concentrator

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -m pytest python/tests/ -v
```

### Launch Dashboard

```bash
streamlit run python/dashboard/app.py
```

Open **http://localhost:8501** in your browser.

---

## 🎮 Dashboard

The Streamlit dashboard provides three modes of operation:

### 🔬 Simulation Mode
Real-time PSA cycle simulation with adjustable parameters.

| Parameter | Range | Description |
|-----------|-------|-------------|
| T_ads | 3-15s | Adsorption time per bed |
| T_eq | 0.5-3s | Equalization time |
| O₂ Threshold | 70-95% | Warning level |
| Max Pressure | 200-500 kPa | Safety limit |

### 🎓 Training Monitor
Visualize and compare trained RL models with reward curves.

### 📈 Log Analysis
Analyze CSV logs from hardware or simulation runs.

---

## 🧠 Training

### Basic Training

```bash
python python/training/train_ppo.py
```

### Advanced Options

```bash
python python/training/train_ppo.py \
    --timesteps 500000 \
    --n-envs 4 \
    --learning-rate 0.0003 \
    --seed 42 \
    --run-name my_experiment
```

### Export for ESP32

```bash
python python/utils/export_tflite.py \
    --model models/ppo_psa_*/final_model.zip \
    --output firmware/include/model_data.h \
    --quantize
```

---

## ⚡ Firmware

### Hardware Requirements

| Component | GPIO | Description |
|-----------|------|-------------|
| Inlet Valve A | 12 | Pressurize Bed A |
| Inlet Valve B | 13 | Pressurize Bed B |
| Exhaust Valve A | 14 | Depressurize Bed A |
| Exhaust Valve B | 27 | Depressurize Bed B |
| Equalization | 26 | Connect beds |
| Pressure Sensors | 34, 35 | ADC inputs |
| O₂ Sensor | 16, 17 | UART |

### Build & Flash

```bash
cd firmware
pio build
pio upload
pio device monitor
```

### Operating Modes

- **AI Mode**: Adaptive timing using TFLite inference
- **Standard Mode**: Fixed "Golden Cycle" (7s/1s) for fallback

---

## 🔬 PSA Physics

The simulation uses realistic physics modeling:

```
Langmuir Isotherm: q = q_max × (k × P) / (1 + k × P)
```

| Gas | k (adsorption) | q_max (mol/kg) |
|-----|----------------|----------------|
| N₂ | 0.8 | 4.0 |
| O₂ | 0.2 | 1.0 |

N₂ is preferentially adsorbed, allowing O₂-enriched air to pass through.

---

## 📁 Project Structure

```
ai-oxygen-concentrator/
├── python/
│   ├── dashboard/app.py          # Streamlit dashboard
│   ├── environments/psa_env.py   # Gymnasium environment
│   ├── models/psa_model.py       # Physics simulation
│   ├── training/train_ppo.py     # PPO training
│   ├── utils/
│   │   ├── export_tflite.py      # Model export
│   │   └── analyze_logs.py       # Log analysis
│   └── tests/                    # Unit tests
├── firmware/
│   └── src/                      # ESP32-S3 code
├── models/                       # Trained models
├── logs/                         # Training logs
└── data/                         # Run data
```

---

## 🔒 Security

This project has been security audited with the following protections:

| Protection | Status |
|------------|--------|
| XSS Prevention | ✅ HTML sanitization |
| Path Traversal | ✅ Validated file paths |
| Input Validation | ✅ Size & format checks |
| Division Safety | ✅ Zero-division protection |
| Exception Handling | ✅ Graceful error handling |

---

## 📊 Performance

| Metric | Value |
|--------|-------|
| Target O₂ Purity | >90% |
| Typical Flow Rate | 3-5 LPM |
| Training Time | ~30 min (100K steps) |
| Inference Time | <10ms (ESP32) |

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) for RL algorithms
- [Gymnasium](https://gymnasium.farama.org/) for environment framework
- [TensorFlow Lite](https://www.tensorflow.org/lite) for edge inference
- [Streamlit](https://streamlit.io/) for dashboard framework

---

<div align="center">

**Built with ❤️ for oxygen concentration optimization**

⭐ Star this repo if you find it useful!

</div>
