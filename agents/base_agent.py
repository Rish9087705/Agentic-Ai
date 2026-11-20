class BaseAgent:
    """Common base: every agent has a name and shares one Runtime (models, store)."""

    def __init__(self, name: str, runtime=None):
        self.name = name
        self.runtime = runtime
