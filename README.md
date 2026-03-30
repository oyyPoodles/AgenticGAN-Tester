<div align="center">

<br/>

```
 █████╗  ██████╗ ███████╗███╗   ██╗████████╗██╗ ██████╗ ██████╗  █████╗ ███╗   ██╗
██╔══██╗██╔════╝ ██╔════╝████╗  ██║╚══██╔══╝██║██╔════╝██╔════╝ ██╔══██╗████╗  ██║
███████║██║  ███╗█████╗  ██╔██╗ ██║   ██║   ██║██║     ██║  ███╗███████║██╔██╗ ██║
██╔══██║██║   ██║██╔══╝  ██║╚██╗██║   ██║   ██║██║     ██║   ██║██╔══██║██║╚██╗██║
██║  ██║╚██████╔╝███████╗██║ ╚████║   ██║   ██║╚██████╗╚██████╔╝██║  ██║██║ ╚████║
╚═╝  ╚═╝ ╚═════╝ ╚══════╝╚═╝  ╚═══╝   ╚═╝   ╚═╝ ╚═════╝ ╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═══╝
```

# 🚀 Model Robustness via Generative Agents

### An Agentic Framework for Synthesizing Realistic Failure Cases to Improve Model Robustness

<br/>

[![Status](https://img.shields.io/badge/Status-Research-green?style=for-the-badge&logo=academia&logoColor=white)](.)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge&logo=opensourceinitiative&logoColor=white)](.)
[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](.)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](.)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](.)

<br/>

**🔁 Closed-Loop Learning &nbsp;•&nbsp; 🤖 Generative AI &nbsp;•&nbsp; 🎯 Robust AI Systems**

<br/>

<table>
<tr>
<td align="center"><b>🚦 Traffic Signs</b><br/>98.2% → <b>99.1%</b></td>
<td align="center"><b>🛰️ Satellite</b><br/>94.5% → <b>96.8%</b></td>
<td align="center"><b>🧠 Brain MRI</b><br/>92.1% → <b>95.4%</b></td>
</tr>
</table>

<br/>

</div>

---

## 🌟 Project Overview

AgenticGAN is a closed-loop AI framework designed to automatically detect weaknesses in machine learning models by generating realistic failure cases.

Unlike traditional adversarial attacks that rely on noise, this system:
- Uses GAN/Diffusion models
- Is guided by an intelligent agent (RL / Evolution)
- Searches latent space intelligently
- Produces semantically meaningful failures

These failure samples are then used to retrain (harden) the model, significantly improving robustness against:
- Out-of-Distribution (OOD) data
- Edge cases
- Real-world noise conditions

<br/>

> ### 🧠 Core Idea (Quick Insight)
> *"Don't just test models — actively break them, learn from failures, and make them stronger."*

---

## 🏗️ System Architecture

### ✨ Architecture Diagram

*🔍 Shows how Generator + Agent + Model interact in a closed loop*

```mermaid
flowchart TB

  %% ── 1. INPUT DOMAINS ──────────────────────────────
  subgraph IN["📂  Input Domains"]
    direction LR
    D1["🚦 GTSRBT\n━━━━━━━━━━━━━\n43-class traffic signs\nCNN Classifier"]:::blue
    D2["🛰️ EuroSAT\n━━━━━━━━━━━━━\n10-class land use\nResNet50"]:::blue
    D3["🧠 Brain MRI\n━━━━━━━━━━━━━\nGlioma · Pituitary\nResNet18"]:::blue
  end

  %% ── 2. AGENTIC CLOSED LOOP ─────────────────────────
  subgraph LOOP["⟳  Agentic Closed Loop"]
    direction TB

    subgraph ROW1["Generation"]
      direction LR
      Z(["🎲 Latent z\nNoise vector"]):::gray
      G["⚙️ Generator G\nGAN · Diffusion"]:::purple
      SI["🖼️ Synthetic images\nRealistic candidates"]:::gray
      Z --> G --> SI
    end

    subgraph ROW2["Evaluation & Search"]
      direction RL
      RF["🔍 Realism filter\nDiscriminator check"]:::purple
      M["🎯 Target model M\nClassifier under test"]:::coral
      A(["🤖 Agent\nRL · Evolution"]):::amber
      RF -->|"✓ realistic"| M -->|"loss signal"| A
    end

    SI -->|"sample"| RF
    A  -->|"optimize z"| Z
  end

  %% ── 3. HARDENING PIPELINE ──────────────────────────
  subgraph HARD["⚡  Hardening Pipeline"]
    direction LR
    FC["⚠️ Failure cases\nEdge case bank"]:::coral
    H["🔧 Hardening\nFine-tune retrain"]:::teal
    HM(["✅ Hardened model\nRobust classifier"]):::teal
    FC --> H --> HM
  end

  %% ── 4. RESULTS ─────────────────────────────────────
  subgraph RES["📊  Results"]
    direction LR
    R1["🚦 GTSRBT\n━━━━━━━━━━━━━\n98.2% → 99.1%\n↑ +0.9%"]:::green
    R2["🛰️ EuroSAT\n━━━━━━━━━━━━━\n94.5% → 96.8%\n↑ +2.3%"]:::green
    R3["🧠 Brain MRI\n━━━━━━━━━━━━━\n92.1% → 95.4%\n↑ +3.3%"]:::green
  end

  %% ── CONNECTIONS ────────────────────────────────────
  IN   -->|"training data"| LOOP
  A    -->|"identified failures"| FC
  HM   -->|"evaluated on"| RES

  %% ── STYLES ─────────────────────────────────────────
  classDef gray   fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
  classDef purple fill:#CECBF6,stroke:#534AB7,color:#26215C
  classDef amber  fill:#FAC775,stroke:#BA7517,color:#412402
  classDef coral  fill:#F5C4B3,stroke:#993C1D,color:#4A1B0C
  classDef teal   fill:#9FE1CB,stroke:#0F6E56,color:#04342C
  classDef blue   fill:#B5D4F4,stroke:#185FA5,color:#042C53
  classDef green  fill:#C0DD97,stroke:#3B6D11,color:#173404

  style ROW1 fill:transparent,stroke:#AFA9EC,stroke-dasharray:4 2
  style ROW2 fill:transparent,stroke:#AFA9EC,stroke-dasharray:4 2
```

---

## 🔄 End-to-End Workflow

### ⚙️ Workflow Diagram

*📡 Shows system execution like a real production pipeline*

```mermaid
sequenceDiagram
    autonumber

    participant User
    participant Client
    participant API as API Gateway
    participant Pre as Preprocessing Engine
    participant Base as Target Model M₀ (CNN/ResNet)
    participant Gen as Generator G (GAN/Diffusion)
    participant Disc as Discriminator (Realism Filter)
    participant Agent as RL/Evolution Agent
    participant Hard as Hardening Module
    participant Eval as Evaluation Engine

    User->>Client: Upload Dataset / Input
    Client->>API: POST /train
    API->>Pre: Data Cleaning, Resize, Normalize
    Pre->>Pre: Train/Val/Test Split

    Pre->>Base: Train Initial Model
    Base-->>API: Baseline Model M₀ (92–98%)

    Pre->>Gen: Train GAN / Diffusion Model
    Gen-->>API: Generator G (FID Validated)

    loop Agentic Closed Loop
        Agent->>Gen: Sample latent vector z
        Gen->>Disc: Generate image G(z)
        Disc-->>Gen: Realism Score
        
        alt Realistic Sample
            Gen->>Base: Evaluate on Model M₀
            Base-->>Agent: Loss Signal
            Agent->>Agent: Optimize z
        else Unrealistic
            Disc-->>Agent: Reject
        end
    end

    Agent->>Hard: Store Failure Cases
    Hard->>Base: Fine-tune → M*
    Base-->>API: Hardened Model

    API->>Eval: Evaluate
    Eval-->>Client: Metrics
    Client-->>User: Display Results
```

---

## 📊 Supported Domains & Results

<div align="center">

| Domain | Model | Before | After | Gain |
| :---: | :---: | :---: | :---: | :---: |
| 🚦 Traffic Signs | CNN + DCGAN | 98.2% | 99.1% | **+0.9%** |
| 🛰️ Satellite | ResNet50 + cGAN | 94.5% | 96.8% | **+2.3%** |
| 🧠 Brain MRI | ResNet18 | 92.1% | 95.4% | **+3.3%** |

</div>

<br/>

<details>
<summary><b>🚦 GTSRBT — German Traffic Sign Recognition</b></summary>
<br/>

- **Task:** Multi-class Classification (43 classes)
- **Model:** CNN Classifier (TrafficSignNet) + DCGAN Generator
- **Key win:** Learned significantly better edge detection for blurry signs
- **Robustness to Fog/Blur:** Improved by **15%**

</details>

<details>
<summary><b>🛰️ EuroSAT — Satellite Land Use Classification</b></summary>
<br/>

- **Task:** Land Use and Land Cover Classification (10 classes)
- **Model:** ResNet50 (Transfer Learning) + Conditional GAN
- **Key win:** Resolved texture confusion between *River* vs. *Highway*

</details>

<details>
<summary><b>🧠 Brain Tumor MRI Classification</b></summary>
<br/>

- **Task:** Binary + Multi-class (Glioma, Meningioma, Pituitary)
- **Model:** ResNet18 (Transfer Learning)
- **Key win:** Significant reduction in false negatives for small tumors

</details>

---

## 🔬 Key Contributions

| | Contribution |
|:---:|:---|
| ✅ | Agent-driven failure discovery |
| ✅ | Realistic (not noise-based) adversarial samples |
| ✅ | Cross-domain validation |
| ✅ | Closed-loop self-improving system |
| ✅ | Significant robustness gains |

---

## ⚙️ Installation & Usage

### Clone repository
```bash
git clone https://github.com/your-username/AgenticGAN.git
cd AgenticGAN
```

### Install dependencies
```bash
pip install -r requirements.txt
```

---

## ▶️ Running Experiments

Navigate to a domain:
```bash
cd models/satellite_imaging
```

Add dataset → `DATA/`

Run:
```bash
jupyter notebook agenticgan.ipynb
```

---

## 📁 Project Structure

```text
models/
├── GTSRBT/
├── satellite_imaging/
└── Brain_Tumor_Classification/
```

---

## 📜 License

MIT License

---

<div align="center">

*Built with 🤖 generative agents · closed-loop learning · adversarial robustness*

</div>
