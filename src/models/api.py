import torch


def predict_derivative(model, x: torch.Tensor) -> torch.Tensor:
    if hasattr(model, "get_dynamics"):           # HNN, DoubleHeadHNN, CholeskyHNN
        return model.get_dynamics(x)
    return model(x)                              # MLP and GeoHNN: forward() returns dx/dt
