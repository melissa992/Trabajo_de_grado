import gymnasium as gym
from gymnasium import spaces
import numpy as np

from sequence.kernel.timeline import Timeline
from sequence.components.memory import Memory

class QuantumRoutingEnv(gym.Env):
    def __init__(self, serial_bridge=None, distance_km=10.0, coherence_t2=0.0001):
        super(QuantumRoutingEnv, self).__init__()
        self.bridge = serial_bridge
        self.distance_km = distance_km
        self.coherence_t2 = coherence_t2
        
        self.action_space = spaces.Discrete(2)
        
        # Estado ampliado: [Fidelidad, T2 restante, Ruido LDR, Distancia]
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 100.0, 4095.0, 100.0], dtype=np.float32),
            dtype=np.float32
        )
        self.current_noise = 800.0
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.timeline = Timeline()
        
        # Configuración de memoria en SeQUENCe con parámetros dinámicos
        self.memory = Memory(
            name="QM_Source",
            timeline=self.timeline,
            fidelity=0.95,
            frequency=8e7,
            efficiency=0.8,
            wavelength=1550,
            coherence_time=self.coherence_t2
        )
        
        fidelidad_init = 0.95
        t2_rem = self.coherence_t2 * 1e6  # Convertir a us
        noise_level = self.bridge.read_noise_level() if self.bridge else self.current_noise
        
        state = np.array([fidelidad_init, t2_rem, float(noise_level), float(self.distance_km)], dtype=np.float32)
        return state, {}

    def step(self, action):
        self.timeline.time += 10000  # Latencia de procesamiento (10 us)
        
        noise_level = self.bridge.read_noise_level() if self.bridge else self.current_noise
        
        # Modelo físico combinando atenuación por distancia y ruido LDR
        loss_distance = self.distance_km * 0.01
        
        if action == 0:
            factor_ruido = (noise_level / 4095.0) * 0.5
            fidelidad = max(0.30, 0.95 - factor_ruido - loss_distance)
        else:
            fidelidad = max(0.40, 0.85 - loss_distance)

        # Cálculo de métricas adicionales
        success_probability = fidelidad * 0.9
        generation_rate = (1.0 / (self.timeline.time * 1e-6)) * success_probability  # pares/seg
        latency_us = self.timeline.time
        throughput = generation_rate * fidelidad

        if self.bridge:
            self.bridge.send_routing_decision(action=action, fidelity=fidelidad)

        reward = 10.0 * fidelidad if fidelidad >= 0.75 else -15.0

        t2_rem = max(0.0, (self.coherence_t2 * 1e6) - (1.0 - fidelidad) * 50)
        next_state = np.array([fidelidad, t2_rem, float(noise_level), float(self.distance_km)], dtype=np.float32)
        
        info = {
            "fidelidad": fidelidad,
            "tasa_generacion": generation_rate,
            "probabilidad_exito": success_probability,
            "latencia_us": latency_us,
            "throughput": throughput,
            "ruta_activa": action + 1
        }
        
        return next_state, reward, False, False, info