# Quantum Routing RL - SeQUENCe

Base del proyecto de enrutamiento cuántico mediante aprendizaje por refuerzo,
con integración prevista para el simulador SeQUENCe y una plataforma
Hardware-in-the-Loop (HIL).

## Estructura

- `src/`: entorno Gymnasium, agente DQN y puente serie.
- `baselines/`: algoritmo de enrutamiento dinámico RIP.
- `hardware_hil/`: firmware ESP32 y diagrama del circuito Wokwi.
- `experiments/`: puntos de entrada para entrenamiento y evaluación.
- `results/`: carpetas para figuras y métricas exportadas.

## Instalación

Se recomienda crear un entorno virtual e instalar las dependencias:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Estado actual

Este repositorio contiene el esqueleto inicial del proyecto. La conexión con
SeQUENCe, la definición de observaciones/recompensas y la configuración del
hardware deben completarse de acuerdo con la topología y versión del simulador
que se vaya a utilizar.

Los puntos de entrada de `experiments/` indican explícitamente que aún no se
puede ejecutar un experimento completo hasta configurar el entorno.

## Resultados

Guarda las gráficas en `results/figures/` y los datos tabulares en
`results/metrics/`.
