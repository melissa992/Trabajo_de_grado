import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt

from src.env_wrapper import QuantumRoutingEnv
from src.rl_agent import DQNAgent
from baselines.dynamic_rip import DynamicRIPAgent, StaticRoutingAgent

def evaluate_strategies(episodes=30):
    env = QuantumRoutingEnv(serial_bridge=None)
    
    rl_agent = DQNAgent(state_dim=3, action_dim=2)
    if os.path.exists("dqn_routing_model.pth"):
        rl_agent.policy_net.load_state_dict(torch.load("dqn_routing_model.pth"))
        print("-> Modelo 'dqn_routing_model.pth' cargado exitosamente.")
        
    rl_agent.epsilon = 0.0  # Modo Explotación (IA)
    
    rip_agent = DynamicRIPAgent(fidelity_threshold=0.75, noise_threshold=2200.0)
    static_agent = StaticRoutingAgent()
    
    results = {
        "Enrutamiento Estático (Fijo)": {"rewards": [], "fidelities": []},
        "Dynamic RIP (Reglas/Umbral)": {"rewards": [], "fidelities": []},
        "IA - Aprendizaje por Refuerzo": {"rewards": [], "fidelities": []}
    }
    
    agents = {
        "Enrutamiento Estático (Fijo)": static_agent,
        "Dynamic RIP (Reglas/Umbral)": rip_agent,
        "IA - Aprendizaje por Refuerzo": rl_agent
    }

    print("\n=== EVALUACIÓN COMPARATIVA CON SEQUENCE (ESTÁTICO vs DINÁMICO vs IA) ===")

    for name, agent in agents.items():
        for ep in range(episodes):
            state, _ = env.reset()
            total_reward = 0
            ep_fidelities = []
            done = False
            step = 0
            
            while not done and step < 20:
                # Pico de ruido severo en el canal (pasos 5 al 15)
                current_noise = 3800.0 if 5 <= step <= 15 else 800.0
                env.current_noise = current_noise
                state[2] = current_noise
                    
                action = agent.select_action(state)
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                total_reward += reward
                ep_fidelities.append(info.get("fidelidad", 0.0))
                state = next_state
                step += 1
                
            results[name]["rewards"].append(float(total_reward))
            results[name]["fidelities"].append(float(np.mean(ep_fidelities)))
            
        print(f"-> {name} | Fidelidad Prom: {np.mean(results[name]['fidelities'])*100:.1f}% | Recompensa: {np.mean(results[name]['rewards']):.1f}")

    # Guardar resultados numéricos para el Dashboard Web
    os.makedirs("results", exist_ok=True)
    with open("results/simulation_data.json", "w") as f:
        json.dump(results, f, indent=4)
    print("-> Resultados exportados a 'results/simulation_data.json'")

    plot_comparison(results)

def plot_comparison(results):
    plt.figure(figsize=(13, 5))
    colors = {
        "Enrutamiento Estático (Fijo)": "tab:red",
        "Dynamic RIP (Reglas/Umbral)": "tab:orange",
        "IA - Aprendizaje por Refuerzo": "tab:green"
    }
    
    plt.subplot(1, 2, 1)
    for name, data in results.items():
        plt.plot(data["fidelities"], label=name, color=colors[name], linewidth=2)
    plt.axhline(y=0.75, color='black', linestyle='--', label='Umbral Mínimo (75%)')
    plt.title('Comparativa de Fidelidad de Entrelazamiento (SeQUENCe)')
    plt.xlabel('Episodio de Prueba')
    plt.ylabel('Fidelidad Obtenida')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    for name, data in results.items():
        plt.plot(data["rewards"], label=name, color=colors[name], linewidth=2)
    plt.title('Rendimiento Acumulado del Plano de Control')
    plt.xlabel('Episodio de Prueba')
    plt.ylabel('Recompensa Acumulada ($R_t$)')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    evaluate_strategies(episodes=30)