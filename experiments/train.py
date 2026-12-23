import time
import random
import numpy as np
import matplotlib.pyplot as plt

from src.env_wrapper import QuantumRoutingEnv
from src.rl_agent import DQNAgent
from src.serial_bridge import HILBridge

def run_training(episodes=60, use_hil=False, port='COM3'):
    bridge = HILBridge(port=port) if use_hil else None
    env = QuantumRoutingEnv(serial_bridge=bridge)
    agent = DQNAgent(state_dim=3, action_dim=2, lr=1e-3, epsilon=1.0, epsilon_decay=0.99)
    
    rewards_history = []
    fidelity_history = []
    
    print("=== INICIANDO ENTRENAMIENTO DEL AGENTE RL (RUIDO DINÁMICO) ===")
    
    for ep in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False
        step_count = 0
        ep_fidelities = []
        
        while not done and step_count < 20:
            # Variación aleatoria de ruido durante el entrenamiento para forzar aprendizaje adaptativo
            if not use_hil:
                noise_level = random.choice([800.0, 1200.0, 3500.0, 3900.0])
                env.current_noise = noise_level
                state[2] = noise_level

            action = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            agent.store_transition(state, action, reward, next_state, done)
            agent.train_step()
            
            state = next_state
            total_reward += reward
            ep_fidelities.append(info.get("fidelidad", 0.0))
            step_count += 1
            
            if use_hil:
                time.sleep(0.1)
                
        if ep % 5 == 0:
            agent.update_target_network()
            
        mean_fid = np.mean(ep_fidelities)
        rewards_history.append(total_reward)
        fidelity_history.append(mean_fid)
        
        print(f"Episodio {ep+1:03d}/{episodes} | Recompensa: {total_reward:.2f} | Fidelidad Prom: {mean_fid*100:.1f}% | Epsilon: {agent.epsilon:.2f}")
        
    print("\n=== ENTRENAMIENTO FINALIZADO ===")
    
    if bridge:
        bridge.close()
        
    # Guardar los pesos del agente entrenado
    import torch
    torch.save(agent.policy_net.state_dict(), "dqn_routing_model.pth")
    print("-> Modelo guardado como 'dqn_routing_model.pth'")
    
    plot_results(rewards_history, fidelity_history)

def plot_results(rewards, fidelities):
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(rewards, color='blue')
    plt.title('Recompensa por Episodio (Entrenamiento)')
    plt.xlabel('Episodio')
    plt.ylabel('Recompensa')
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(fidelities, color='green')
    plt.axhline(y=0.75, color='r', linestyle='--', label='Umbral Mínimo (75%)')
    plt.title('Fidelidad Promedio obtenida')
    plt.xlabel('Episodio')
    plt.ylabel('Fidelidad')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_training(episodes=60, use_hil=False)