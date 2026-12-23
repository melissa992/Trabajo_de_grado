# Enrutamiento cuántico con aprendizaje por refuerzo

Prototipo académico para explorar decisiones de enrutamiento cuántico con un
agente DQN, compararlo con estrategias de referencia y visualizar simulaciones
en un dashboard web. El proyecto contempla el simulador SeQUENCe y una futura
integración Hardware-in-the-Loop (HIL) con ESP32.

> **Estado:** prototipo en desarrollo. La integración completa con SeQUENCe y
> el hardware todavía requiere trabajo. En particular, el entorno genera
> observaciones de 4 valores, mientras que los scripts de entrenamiento y
> evaluación inicializan actualmente el DQN con 3 entradas. Alinea esas
> dimensiones antes de ejecutar los experimentos.

## Contenido

- [Requisitos](#requisitos)
- [Instalación](#instalación)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Componentes](#componentes)
- [Ejecución](#ejecución)
- [Dashboard y API](#dashboard-y-api)
- [Resultados](#resultados)
- [Limitaciones conocidas](#limitaciones-conocidas)

## Requisitos

- Python y `pip`.
- Las dependencias listadas en [`requirements.txt`](requirements.txt).
- Para el dashboard web: Flask y Flask-CORS.
- Para probar la comunicación HIL: un ESP32, un puerto serie disponible y el
  firmware de `hardware_hil/`.

## Instalación

En Windows, desde la raíz del repositorio:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Para instalar además las dependencias del dashboard:

```powershell
python -m pip install flask flask-cors
```

## Estructura del proyecto

```text
.
├── app.py                       # Servidor Flask y endpoints del dashboard
├── dashboard.html               # Interfaz web
├── dqn_routing_model.pth        # Pesos del agente DQN
├── baselines/
│   └── dynamic_rip.py           # Estrategias estática y dinámica por umbral
├── experiments/
│   ├── train.py                 # Entrenamiento del agente
│   └── evaluate_all.py          # Comparación de estrategias
├── hardware_hil/
│   ├── esp32_firmware.ino       # Lectura básica del sensor LDR
│   └── wokwi_diagram.json       # Diagrama para Wokwi
├── src/
│   ├── env_wrapper.py           # Entorno Gymnasium basado en SeQUENCe
│   ├── rl_agent.py              # Agente DQN
│   └── serial_bridge.py         # Comunicación serie básica
└── results/
    ├── figures/                 # Espacio para gráficas
    ├── metrics/                 # Espacio para métricas
    └── simulation_data.json     # Resultados exportados de evaluación
```

## Componentes

- **Entorno:** `QuantumRoutingEnv` modela dos acciones de enrutamiento y
  considera fidelidad, tiempo de coherencia, ruido y distancia.
- **Agente de aprendizaje:** `DQNAgent` implementa una red Q para seleccionar
  una ruta.
- **Referencias:** `StaticRoutingAgent` siempre elige la ruta directa;
  `DynamicRIPAgent` cambia de ruta cuando supera el umbral de ruido o cae la
  fidelidad.
- **Evaluación:** compara las estrategias con episodios de ruido variable y
  exporta métricas en JSON.
- **HIL:** incluye un firmware de lectura LDR y un puente serie básico. La
  integración entre ambos y el entorno todavía debe completarse.

## Ejecución

Los siguientes son los puntos de entrada disponibles. Debido a la discrepancia
de dimensiones indicada arriba, el entrenamiento y la evaluación requieren
ajustar el tamaño de entrada del agente para que coincida con el estado del
entorno.

```powershell
# Entrenamiento (modo de simulación)
python -m experiments.train

# Evaluación comparativa
python -m experiments.evaluate_all

# Dashboard web (requiere Flask y Flask-CORS)
python app.py
```

Al iniciar el servidor web, abre <http://127.0.0.1:5000> en el navegador.

## Dashboard y API

El servidor de `app.py` ofrece estos endpoints:

- `POST /api/step`: ejecuta un paso de simulación. Acepta un JSON opcional con
  `noise`, `t2`, `distance`, `bsm_eff` y `strategy` (`rl`, `rip` o `static`).
  `bsm_eff` se recibe, pero todavía no se aplica al modelo de simulación.
- `GET /api/run_eval`: ejecuta una evaluación comparativa y devuelve las
  fidelidades y recompensas de las estrategias.

## Resultados

La evaluación guarda sus resultados numéricos en
[`results/simulation_data.json`](results/simulation_data.json). El script de
evaluación también muestra gráficas; `results/figures/` y `results/metrics/`
están reservados para guardar figuras y métricas adicionales.

El entrenamiento guarda los pesos del modelo en
[`dqn_routing_model.pth`](dqn_routing_model.pth).

## Limitaciones conocidas

- El entorno declara observaciones con 4 valores, pero entrenamiento y
  evaluación inicializan el DQN con `state_dim=3`. Estas dimensiones deben
  coincidir para que la inferencia y el entrenamiento funcionen.
- El dashboard crea el agente con 4 entradas, por lo que los pesos actuales,
  generados por un agente de 3 entradas, no se pueden cargar directamente.
- La comunicación HIL es una base inicial: el firmware emite lecturas JSON y
  el puente serie aún no implementa el protocolo que consume el entorno.
- La configuración física y la integración final con SeQUENCe deben validarse
  para la topología y el hardware que se utilicen.
