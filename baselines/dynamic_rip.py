class DynamicRIPAgent:
    def __init__(self, fidelity_threshold=0.75, noise_threshold=2200.0):
        self.fidelity_threshold = fidelity_threshold
        self.noise_threshold = noise_threshold
        self.current_route = 0

    def select_action(self, state):
        fidelidad, t2_rem, noise_level = state[0], state[1], state[2]
        
        if noise_level > self.noise_threshold or fidelidad < self.fidelity_threshold:
            self.current_route = 1
        else:
            self.current_route = 0
            
        return self.current_route

class StaticRoutingAgent:
    """Algoritmo Estático: Siempre utiliza la Ruta 0 independientemente del ruido."""
    def __init__(self):
        pass

    def select_action(self, state):
        return 0  # Siempre mantiene la Ruta 1 (Directa)


class DynamicRIPAgent:
    """Algoritmo Dinámico por Reglas: Cambia si el ruido supera el umbral."""
    def __init__(self, fidelity_threshold=0.75, noise_threshold=2200.0):
        self.fidelity_threshold = fidelity_threshold
        self.noise_threshold = noise_threshold

    def select_action(self, state):
        fidelidad, t2_rem, noise_level = state[0], state[1], state[2]
        
        if noise_level > self.noise_threshold or fidelidad < self.fidelity_threshold:
            return 1  # Reenruta a Ruta 2
        return 0  # Mantiene Ruta 1