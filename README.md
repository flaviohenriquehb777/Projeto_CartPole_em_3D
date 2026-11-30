<div align="center">

# CartPole 3D — Reinforcement Learning em Física Real

### Um agente PPO aprendendo a equilibrar o pêndulo invertido clássico em uma cena 3D com física de corpos rígidos (MuJoCo)

[![CI](https://github.com/flaviohenriquehb777/Projeto_CartPole_em_3D/actions/workflows/ci.yml/badge.svg)](https://github.com/flaviohenriquehb777/Projeto_CartPole_em_3D/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-4.x-1f6feb)](https://mujoco.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-1.x-0f9d58)](https://gymnasium.farama.org/)
[![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.x-8a2be2)](https://stable-baselines3.readthedocs.io/)
[![uv](https://img.shields.io/badge/uv-managed-2b2b2b?logo=uv&logoColor=white)](https://docs.astral.sh/uv/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE.md)

</div>

<div align="center">

<a href="media/cartpole3d_ppo_vs_random.mp4">
  <img src="media/cartpole3d_poster.png" alt="CartPole 3D — agente PPO vs. agente aleatório" width="820" style="border-radius: 30px;" />
</a>

<sub>Clique na imagem para assistir ao vídeo final (MP4, 1080×1080, 10 s a 50 fps)</sub>

</div>

---

## Sumário

- [Visão geral](#visão-geral)
- [O desafio do controle invertido](#o-desafio-do-controle-invertido)
- [Objetivos](#objetivos)
- [Estrutura do projeto](#estrutura-do-projeto)
- [O ambiente 3D e a formulação do MDP](#o-ambiente-3d-e-a-formulação-do-mdp)
- [Metodologia](#metodologia)
- [Resultados-chave](#resultados-chave)
- [Tecnologias](#tecnologias)
- [Instalação](#instalação)
- [Reprodução do pipeline](#reprodução-do-pipeline)
- [Qualidade e CI](#qualidade-e-ci)
- [Licença](#licença)
- [Contato](#contato)

---

## Visão geral

Este projeto parte do problema mais clássico do Reinforcement Learning — o **CartPole** — e o reconstrói como uma simulação **3D com física de corpos rígidos**, treinando um agente **PPO** capaz de equilibrar a haste em tempo real. O resultado é um vídeo cinematográfico em **split-screen** que coloca, lado a lado e no mesmo instante, um **agente aleatório** falhando repetidamente e o **agente treinado** mantendo a haste em pé até o fim do horizonte.

O repositório é o oposto de um "hello world de RL": a física não é uma equação reciclada do Gymnasium, mas sim um modelo **MJCF** completo (junta prismática + junta de revolução, gravidade, integrador RK4, colisões e materiais PBR) renderizado **offscreen** quadro a quadro e composto com um HUD de telemetria. Tudo é reprodutível ponta a ponta com uma única semente (**SEED = 42**).

<div align="center">

| |
|---|
| **Agente aleatório** — cai em ~20 passos (0,4 s) |
| **Agente PPO treinado** — 500/500 passos (100% de sucesso) |
| **Formato final** — MP4 H.264, 1080×1080, 50 fps, 10 s |

</div>

## O desafio do controle invertido

O CartPole é um sistema **subatuado** e intrinsecamente instável: o carrinho só pode se mover sobre um trilho horizontal, e é por meio desse único grau de liberdade que o agente precisa estabilizar a haste. Toda decisão exige antecipar o futuro — corrigir o ângulo agora para não perder o controle no passo seguinte.

No CartPole clássico, a dinâmica é um conjunto de equações analíticas. Aqui, o ambiente é um **sistema físico simulado**: forças reais atuam sobre um carrinho de 1 kg com rodas, e uma haste de 1 m com massa concentrada na ponta gira livremente sob gravidade. O agente não conhece as equações — ele as **descobre** por tentativa e erro, aprendendo uma política que mapeia o estado observado diretamente para a força de correção.

## Objetivos

- **Reproduzir e elevar** o clássico CartPole para uma cena 3D com física de corpos rígidos (MuJoCo), mantendo a semântica de observação e recompensa do ambiente original.
- **Treinar** um agente de Reinforcement Learning (PPO) reprodutível que atinja o teto teórico de retorno (500 passos).
- **Comprovar** a superioridade quantitativa do aprendizado contra dois baselines: uma política aleatória e um controlador clássico proporcional-derivativo (PD).
- **Produzir** um entregável visual de nível profissional — um vídeo MP4 1080×1080 pronto para publicação — que comunique o resultado técnico em segundos.
- **Manter** engenharia de software sênior: ambiente gerenciado por `uv`, código tipado e testado, lint/format automatizados e CI em GitHub Actions.

## Estrutura do projeto

```text
Projeto_CartPole_em_3D/
├── .github/
│   └── workflows/
│       └── ci.yml               # Lint (ruff) + testes (pytest) em cada push/PR
├── media/                       # Entregáveis visuais (prontos para publicação)
│   ├── cartpole3d_ppo_vs_random.mp4   # Vídeo final 1080×1080
│   ├── cartpole3d_preview.gif         # Pré-visualização para o README
│   ├── cartpole3d_poster.png          # Frame de capa (clicável)
│   └── learning_curve.png             # Curva de aprendizado do PPO
├── models/
│   └── ppo_cartpole3d.zip       # Agente PPO treinado (semente 42)
├── notebooks/
│   ├── clean/
│   │   └── cartpole3d_walkthrough.ipynb      # Walkthrough do pipeline (sem saídas)
│   └── executed/
│       └── cartpole3d_walkthrough.ipynb      # Walkthrough executado (com saídas)
├── reports/                     # Métricas legíveis por máquina (geradas)
│   ├── evaluation.json
│   └── train_summary.json
├── src/cartpole3d/
│   ├── config.py                # Física, layout, paleta e caminhos (fonte única)
│   ├── env.py                   # Ambiente MuJoCo + Gymnasium (MJCF embutido)
│   ├── train.py                 # Treino PPO + curva de aprendizado
│   ├── evaluate.py              # Avaliação: aleatório vs. PD vs. PPO
│   └── render.py                # Render cinematográfico (MP4/GIF/poster)
├── tests/
│   ├── test_config.py
│   └── test_env.py
├── pyproject.toml               # Dependências, scripts e configurações
├── uv.lock                      # Lockfile reprodutível
└── README.md
```

## O ambiente 3D e a formulação do MDP

O ambiente é um `gym.Env` completo (Gymnasium 1.x) sustentado por um modelo MuJoCo. A cena MJCF inclui arena com skybox em gradiente, piso texturizado (checker), iluminação com sombras, o carrinho com quatro rodas, a haste em cápsula com massa na ponta e o trilho de referência.

<div align="center">

| Elemento | Especificação |
|:---|:---|
| **Observação** | `Box(4,)` — `[x, ẋ, θ, θ̇]` (posição, velocidade, ângulo, velocidade angular) |
| **Ação** | `Discrete(2)` — `0` empurra para a esquerda, `1` para a direita |
| **Recompensa** | `+1.0` por passo enquanto a haste e o carrinho permanecem dentro dos limites |
| **Força do atuador** | ±15 N (motor na junta prismática) |
| **Terminação** | `\|x\| > 2,4 m` **ou** `\|θ\| > 12°` |
| **Truncamento** | 500 passos (horizonte do episódio) |
| **Passo de integração** | 0,02 s (integrador RK4) → 50 Hz |

</div>

O laço de decisão é o laço padrão de um MDP:

```mermaid
flowchart LR
    S["Estado s_t = [x, ẋ, θ, θ̇]"] --> P["Política π_θ<br/>(MLP 64-64)"]
    P --> A["Ação a_t em {←, →}"]
    A --> E["Ambiente MuJoCo<br/>força ±15 N · recompensa +1"]
    E --> R{"Dentro dos<br/>limites?"}
    R -- Sim --> S
    R -- Não --> T["Fim do episódio<br/>retorno = nº de passos"]
    T --> S
```

## Metodologia

O pipeline é organizado em cinco fases encadeadas, cada uma isolada em um módulo testável do pacote `cartpole3d`.

```mermaid
flowchart LR
    A["Física 3D<br/>MJCF + MuJoCo"] --> B["Ambiente Gymnasium<br/>env.py"]
    B --> C["Treino PPO<br/>train.py"]
    C --> D["Modelo treinado<br/>models/*.zip"]
    D --> E["Avaliação<br/>evaluate.py"]
    D --> F["Render cinematográfico<br/>render.py"]
    E --> G["reports/evaluation.json"]
    F --> H["Vídeo MP4 1080x1080"]
    F --> I["GIF + Poster"]
    C --> J["Curva de aprendizado"]
```

<div align="center">

| Fase | Módulo | Responsabilidade |
|:---:|:---|:---|
| 1 | `env.py` | Modelagem física 3D (MJCF) e contrato Gymnasium do ambiente |
| 2 | `train.py` | Treino PPO reprodutível + registro da curva de aprendizado |
| 3 | `evaluate.py` | Comparação com baselines (aleatório e PD) em modo determinístico |
| 4 | `render.py` | Composição do vídeo split-screen com HUD, barras e dashboard |
| 5 | `config.py` | Fonte única de parâmetros (física, layout, paleta, caminhos) |

</div>

**Configuração do agente PPO (Stable-Baselines3):**

| Hiperparâmetro | Valor |
|:---|:---|
| Algoritmo | PPO (on-policy, `MlpPolicy`) |
| Arquitetura da rede | `[64, 64]` |
| `learning_rate` | `3e-4` |
| `n_steps` / `batch_size` | 512 / 256 |
| `n_epochs` | 10 |
| `gamma` / `gae_lambda` | 0,99 / 0,95 |
| `clip_range` | 0,2 |
| Ambiente | 8 instâncias em paralelo (`DummyVecEnv` + `Monitor`) |
| Passos de treino | 300.000 |
| Semente | 42 |

## Resultados-chave

Avaliação determinística em **50 episódios** por política, sempre com a mesma semente (reproduzível):

<div align="center">

| Política | Retorno médio | Desvio padrão | Mín | Máx | Teto (500) |
|:---|:---:|:---:|:---:|:---:|:---:|
| Aleatória | **19,8** | ±11,2 | 8 | 59 | 4% |
| PD (controle clássico) | **500,0** | ±0,0 | 500 | 500 | 100% |
| **PPO (treinado)** | **500,0** | ±0,0 | 500 | 500 | 100% |

</div>

O agente aleatório colapsa em poucos passos (média de ~20) — ou seja, o pêndulo é genuinamente difícil. O agente PPO converge para a política ótima, empatando com o controlador clássico no teto teórico, mas **sem que ninguém tenha programado a regra de controle**: ele foi descoberto por otimização.

<p align="center">
  <img src="media/learning_curve.png" alt="Curva de aprendizado do PPO" width="780" style="border-radius: 16px;" />
</p>

<p align="center">
  <img src="media/cartpole3d_preview.gif" alt="Pré-visualização da animação split-screen" width="640" />
</p>

## Tecnologias

<div align="center">

| Camada | Ferramentas |
|:---|:---|
| **Simulação física** | MuJoCo 4.x (modelo MJCF, render offscreen) |
| **Interface de RL** | Gymnasium 1.x (contrato de 5 retornos) |
| **Aprendizado** | Stable-Baselines3 2.x (PPO) sobre PyTorch (CPU) |
| **Visualização** | Pillow (composição de camadas + HUD), imageio/imageio-ffmpeg (H.264), Matplotlib (curva) |
| **Ambiente e empacotamento** | uv, `pyproject.toml`, `uv.lock` |
| **Qualidade** | Ruff (lint + format), Pytest (11 testes), GitHub Actions |
| **Linguagem** | Python 3.12 |

</div>

## Instalação

**Pré-requisitos:** [uv](https://docs.astral.sh/uv/) e Python **3.12**.

```bash
git clone https://github.com/flaviohenriquehb777/Projeto_CartPole_em_3D.git
cd Projeto_CartPole_em_3D
uv sync --all-groups
```

O `uv` cria o ambiente virtual, resolve as dependências a partir do `uv.lock` e instala o pacote `cartpole3d` em modo editável — sem passos manuais.

> **Render headless (Linux/servidores):** para renderizar sem display, defina `MUJOCO_GL=osmesa` (no CI já é feito). No Windows e no macOS, o backend padrão funciona sem configuração.

## Reprodução do pipeline

Cada etapa é exposta como um *script* de console instalado pelo próprio pacote:

```bash
# 1) Treinar o agente PPO (gera models/ppo_cartpole3d.zip e a curva de aprendizado)
uv run cartpole3d-train --timesteps 300000 --n-envs 8

# 2) Avaliar contra os baselines (aleatório e PD) em 50 episódios
uv run cartpole3d-evaluate --episodes 50

# 3) Renderizar o vídeo final, o GIF de pré-visualização e o poster
uv run cartpole3d-render
```

Equivalente via módulo, caso prefira:

```bash
uv run python -m cartpole3d.render --frames 500
```

Ao final, os artefatos ficam em `media/` (vídeo, GIF, poster e curva) e as métricas em `reports/`. O treino é totalmente reprodutível: com **SEED = 42**, os mesmos números se repetem em qualquer máquina.

## Qualidade e CI

O projeto é mantido em estado **"técnico-pronto"** — um terceiro consegue clonar, instalar e rodar o pipeline inteiro sem ajustes manuais.

```bash
uv run ruff check .          # lint
uv run ruff format --check . # formatação
uv run pytest -q             # 11 testes
```

A **CI** (GitHub Actions) executa, a cada `push` e `pull_request`, exatamente esses três passos em `ubuntu-latest`, instalando o suporte a render headless (`libosmesa6`) e rodando o MuJoCo com `MUJOCO_GL=osmesa`. Os testes cobrem:

- Contrato Gymnasium (formato e tipos de `reset`/`step`);
- Reprodutibilidade determinística por semente;
- Estabilidade do controlador PD (sobrevive ao horizonte completo);
- Detecção de terminação fora dos limites;
- Consistência do layout do vídeo (soma das faixas = 1080 px) e da física;
- Render offscreen retornando um quadro RGB válido.

## Licença

Distribuído sob a **Licença MIT**. Consulte o arquivo [LICENSE.md](LICENSE.md) para os termos completos.

## Contato

<div align="center">

| Canal | Endereço |
|:---:|:---|
| **GitHub** | [github.com/flaviohenriquehb777](https://github.com/flaviohenriquehb777) |
| **LinkedIn** | [Flávio Henrique Barbosa](https://www.linkedin.com/in/fl%C3%A1vio-henrique-barbosa-38465938) |
| **E-mail** | [flaviohenriquehb777@outlook.com](mailto:flaviohenriquehb777@outlook.com) |

<br/>

**Flávio Henrique Barbosa** · Machine Learning & Data Science

</div>
