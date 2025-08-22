import json
from pathlib import Path
from typing import Dict, Tuple, Callable

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


# ---------- Data loading & preparation ----------

def load_json(path: str | Path) -> dict:
    """Load the experiment settings and data from JSON."""
    with open(path, "r") as f:
        return json.load(f)


def extract_vectors(payload: dict) -> Tuple[np.ndarray, np.ndarray, float, float, float, float, int]:
    """
    Returns:
        B (np.ndarray): x values
        R (np.ndarray): y values (already normalized per node)
        intranodeHeader, intranodePayload, internodeHeader, internodePayload, numNodes
    """
    intranodeHeader = payload["intranodeHeader"]
    intranodePayload = payload["intranodePayload"]
    internodeHeader = payload["internodeHeader"]
    internodePayload = payload["internodePayload"]
    numNodes = payload["numNodes"]

    data = np.asarray(payload["data"], dtype=float)
    if data.ndim != 2 or data.shape[1] != 2:
        raise ValueError("Expected 'data' to be an array of [B, R] pairs.")

    B = data[:, 0]
    R = data[:, 1] / numNodes  # normalize per node
    return B, R, intranodeHeader, intranodePayload, internodeHeader, internodePayload, numNodes


def print_header(intra_h, intra_p, inter_h, inter_p, num_nodes) -> None:
    """Pretty-print the loaded configuration."""
    print("Data loaded from JSON file:\n")
    print(f"{'Intra-node Header':<20} {'Intra-node Payload':<20} "
          f"{'Inter-node Header':<20} {'Inter-node Payload':<20} {'Num Nodes':<20}")
    print(f"{intra_h:<20} {intra_p:<20} {inter_h:<20} {inter_p:<20} {num_nodes:<20}\n")


# ---------- Models & fitting ----------

def fit_poly(B: np.ndarray, R: np.ndarray, deg: int) -> Tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Fit a polynomial of degree `deg` and return (coeffs, evaluator)."""
    coeffs = np.polyfit(B, R, deg)
    poly = np.poly1d(coeffs)
    return coeffs, poly


def power_law_factory(intra_h, intra_p, inter_h, inter_p) -> Callable[[np.ndarray, float], np.ndarray]:
    """
    Build the power-law model:
        R = (a / ((intra_h / intra_p + 1) / (inter_h / inter_p + 1))) * B^(-1)
    """
    denom = (intra_h / intra_p + 1.0) / (inter_h / inter_p + 1.0)

    def model(B: np.ndarray, a: float) -> np.ndarray:
        return (a / denom) * np.power(B, -1.0)

    return model


def fit_power_law(B: np.ndarray, R: np.ndarray, model_fn: Callable) -> Tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Fit the provided power-law model (one-parameter a)."""
    popt, _ = curve_fit(model_fn, B, R, maxfev=10000)
    a = popt[0]

    def evaluator(x: np.ndarray) -> np.ndarray:
        return model_fn(x, a)

    return np.array([a]), evaluator


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))


# ---------- Reporting ----------

def describe_poly(name: str, coeffs: np.ndarray) -> str:
    """Return a compact human-readable formula for polynomial fits."""
    deg = len(coeffs) - 1
    if deg == 1:
        a, b = coeffs
        return f"{name}: R = {a:.6g} * B + {b:.6g}"
    if deg == 2:
        a, b, c = coeffs
        return f"{name}: R = {a:.6g} * B^2 + {b:.6g} * B + {c:.6g}"
    if deg == 3:
        a, b, c, d = coeffs
        return f"{name}: R = {a:.6g} * B^3 + {b:.6g} * B^2 + {c:.6g} * B + {d:.6g}"
    return f"{name}: degree {deg} polynomial"


def describe_power_law(a: float, intra_h, intra_p, inter_h, inter_p) -> str:
    return (f"Power-law: R = ({a:.6g} / (({intra_h}/{intra_p} + 1) / ({inter_h}/{inter_p} + 1))) * B^(-1)")


def summarize_fits(B: np.ndarray,
                   R: np.ndarray,
                   intra_h, intra_p, inter_h, inter_p) -> Tuple[Dict[str, float], Dict[str, Tuple[np.ndarray, Callable]]]:
    """Fit all models, compute MSEs, and print a short summary."""
    results: Dict[str, Tuple[np.ndarray, Callable]] = {}

    # Linear
    c_lin, f_lin = fit_poly(B, R, 1)
    print(describe_poly("Linear", c_lin))
    # Quadratic
    c_quad, f_quad = fit_poly(B, R, 2)
    print(describe_poly("Quadratic", c_quad))
    # Cubic
    c_cub, f_cub = fit_poly(B, R, 3)
    print(describe_poly("Cubic", c_cub))
    # Power-law
    pl_model = power_law_factory(intra_h, intra_p, inter_h, inter_p)
    c_pl, f_pl = fit_power_law(B, R, pl_model)
    print(describe_power_law(c_pl[0], intra_h, intra_p, inter_h, inter_p))
    print()

    results["Linear"] = (c_lin, f_lin)
    results["Quadratic"] = (c_quad, f_quad)
    results["Cubic"] = (c_cub, f_cub)
    results["Power-law"] = (c_pl, f_pl)

    errors = {name: mse(R, fn(B)) for name, (_, fn) in results.items()}

    print("Compare MSE:")
    for name, err in errors.items():
        print(f"  {name:<9} {err:.6g}")
    best = min(errors, key=errors.get)
    print(f"\nBest model: {best} (MSE={errors[best]:.6g})\n")

    return errors, results


# ---------- Plotting ----------

def plot_models(B: np.ndarray,
                R: np.ndarray,
                fits: Dict[str, Tuple[np.ndarray, Callable]],
                out_png: str | Path = "model_adjustment.png",
                out_pdf: str | Path = "model_adjustment.pdf",
                title: str = "Model adjustment of data",
                x_label: str = "Inter-node traffic (%)",
                y_label: str = "Throughput per node (Gbps)") -> None:
    """Plot original data and each fitted model; save to PNG and PDF."""
    # Sorting B for smooth curves
    order = np.argsort(B)
    B_sorted = B[order]
    R_sorted = R[order]

    # Common grid for nicer lines
    xgrid = np.linspace(B_sorted.min(), B_sorted.max(), 400)

    plt.figure(figsize=(12, 6))
    plt.scatter(B, R, label="Original data")
    for name, (_, fn) in fits.items():
        plt.plot(xgrid, fn(xgrid), label=f"{name} fit")

    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.savefig(out_png, format="png", bbox_inches="tight")
    print(f"Plots saved as {out_pdf} and {out_png}")


# ---------- Main ----------

def main(json_path: str | Path = "data.json") -> None:
    payload = load_json(json_path)
    B, R, intra_h, intra_p, inter_h, inter_p, num_nodes = extract_vectors(payload)
    print_header(intra_h, intra_p, inter_h, inter_p, num_nodes)

    errors, fits = summarize_fits(B, R, intra_h, intra_p, inter_h, inter_p)
    plot_models(B, R, fits)


if __name__ == "__main__":
    main()
