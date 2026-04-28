import numpy as np

def tanh(z):
    a = np.tanh(z)
    df = 1 - a**2
    return a, df

def sigmoid(z):
    a = 1 / (1 + np.exp(-np.clip(z, -500, 500)))
    df = a * (1 - a)
    return a, df

def relu(z):
    a = np.maximum(0, z)
    df = (z > 0).astype(float)
    return a, df

def sintr(z):
    a = np.sin(z)
    df = np.cos(z)
    return a, df

def identity(z):
    a = z.copy()
    df = np.ones_like(z)
    return a, df
