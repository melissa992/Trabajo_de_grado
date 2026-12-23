import os
import json
import numpy as np
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

from src.env_wrapper import QuantumRoutingEnv
from src.rl_agent import DQNAgent
from baselines.dynamic_rip import DynamicRIPAgent, StaticRoutingAgent

app = Flask(__name__, template_folder='.')
CORS(app)

# Cargar entorno y agentes
env = QuantumRoutingEnv(serial_bridge=None)
rl_agent = DQNAgent(state_dim=4, action_dim=2)  # 4 dimensiones (Fidelidad, T2, Ruido, Distancia)

if os.path.exists("dqn_routing_model.pth"):
    import torch
    try:
        rl_agent.policy_net.load_state_dict(torch.load("dqn_routing_model.pth"))
        rl_agent.epsilon = 0.0
        print("-> Modelo 'dqn_routing_model.pth' cargado exitosamente.")
    except RuntimeError as e:
        print("-> Aviso: El modelo guardado usaba 3 entradas. Se inicializará con pesos nuevos o debes reentrenar.")
        rl_agent.epsilon = 0.0

rip_agent = DynamicRIPAgent(fidelity_threshold=0.75, noise_threshold=2200.0)
static_agent = StaticRoutingAgent()

@app.route('/')
def index():
    return render_template('dashboard.html')

@app.route('/api/step', methods=['POST'])
def step_simulation():
    """Ejecuta un paso de simulación interactiva con los parámetros físicos ajustados en la web."""
    data = request.json or {}
    
    # Capturar parámetros ajustados en los deslizadores web
    noise_level = float(data.get('noise', 800.0))
    t2_us = float(data.get('t2', 100.0))
    distance_km = float(data.get('distance', 10.0))
    bsm_eff = float(data.get('bsm_eff', 80.0)) / 100.0
    strategy = data.get('strategy', 'rl')  # 'rl', 'rip', 'static'

    # Asignar variables físicas al entorno de SeQUENCe
    env.current_noise = noise_level
    env.coherence_t2 = t2_us * 1e-6
    env.distance_km = distance_km

    state, _ = env.reset()
    state[2] = noise_level
    state[3] = distance_km

    # Inferencia de la estrategia seleccionada
    if strategy == 'static':
        action = static_agent.select_action(state)
    elif strategy == 'rip':
        action = rip_agent.select_action(state)
    else:
        action = rl_agent.select_action(state)

    next_state, reward, terminated, truncated, info = env.step(action)

    response = {
        "timeline_tick": env.timeline.time,
        "action": int(action),
        "route_name": "Ruta 2 (Protegida)" if action == 1 else "Ruta 1 (Directa)",
        "fidelity": float(info.get("fidelidad", 0.0)),
        "t2_remaining": float(next_state[1]),
        "reward": float(reward),
        "noise": noise_level,
        "distance": distance_km,
        "t2_us": t2_us
    }
    return jsonify(response)

@app.route('/api/run_eval', methods=['GET'])
def run_full_evaluation():
    """Ejecuta la evaluación comparativa completa y retorna los resultados."""
    results = {
        "static": {"fidelities": [], "rewards": []},
        "rip": {"fidelities": [], "rewards": []},
        "rl": {"fidelities": [], "rewards": []}
    }
    
    agents = {"static": static_agent, "rip": rip_agent, "rl": rl_agent}
    
    for name, agent in agents.items():
        for ep in range(20):
            state, _ = env.reset()
            total_reward = 0
            ep_fidelities = []
            for step in range(15):
                current_noise = 3800.0 if 4 <= step <= 10 else 800.0
                env.current_noise = current_noise
                state[2] = current_noise
                
                action = agent.select_action(state)
                next_state, reward, _, _, info = env.step(action)
                
                total_reward += reward
                ep_fidelities.append(info.get("fidelidad", 0.0))
                state = next_state
                
            results[name]["rewards"].append(float(total_reward))
            results[name]["fidelities"].append(float(np.mean(ep_fidelities)))

    return jsonify(results)

if __name__ == '__main__':
    print("=== SERVIDOR FLASK DE SEQUENCE & DQNAgent INICIADO ===")
    print("-> Accede al dashboard institucional en: http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)