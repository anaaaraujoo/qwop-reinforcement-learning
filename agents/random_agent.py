class RandomAgent:
    def __init__(self, action_space):
        self.action_space = action_space

    def reset(self, seed=None):
        if seed is not None:
            self.action_space.seed(seed)

    def act(self, observation):
        # Select a random action, independently of the observation.
        return self.action_space.sample()