
class RotationalGrazingAgent:
    def __init__(self, num_of_herds, num_of_paddocks, one_hot = False):
        self.num_of_herds = num_of_herds
        self.num_of_paddocks = num_of_paddocks
        self.one_hot = one_hot

    #we have to name the function predict because stable baselines called agent.predict. The parameters should also match what stable baseline expects
    def predict(self, observation, state=None, episode_start=None, deterministic=True):
        current_paddocks = observation[..., 1 : 1 + self.num_of_herds].astype(int)
        if self.one_hot:
            blocks = observation[..., 1 : 1 + self.num_of_herds * self.num_of_paddocks].reshape(*observation.shape[:-1], self.num_of_herds, self.num_of_paddocks)
            current_paddocks = blocks.argmax(axis=-1)
        next_paddocks = (current_paddocks + 1) % self.num_of_paddocks
        return next_paddocks, None