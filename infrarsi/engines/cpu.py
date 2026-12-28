"""Local streaming example for hardware-independent integration tests."""
parameters = {"flush-ms"}
scheduler = None
backends = ("cpu",)


def addon(backend, options):
    return None


def launch(model, backend, count):
    return ["-m", "cpu_engine"]


def profile(directory, options):
    raise ValueError("CPU example supports host probes only")
