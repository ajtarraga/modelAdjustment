import numpy as np
from numpy.polynomial.polynomial import Polynomial
import matplotlib.pyplot as plt
import json
from scipy.optimize import curve_fit

# --- Load JSON file ---
with open("data.json", "r") as f:
    data = json.load(f)

intranodeHeader=data["intranodeHeader"]
intranodePayload=data["intranodePayload"]
internodeHeader=data["internodeHeader"]
internodePayload=data["internodePayload"]
numNodes=data["numNodes"]
print("Data loaded from JSON file:")
print(f"{'Intra-node Header':<20} {'Intra-node Payload':<20} {'Inter-node Header':<20} {'Inter-node Payload':<20} {'Num Nodes':<20}")
print(f"{intranodeHeader:<20} {intranodePayload:<20} {internodeHeader:<20} {internodePayload:<20} {numNodes:<20}")
print("")

# Access as list of [x, y] pairs
pairs = data["data"]
data = np.array(pairs)

# Separate B and R from the data array
B = data[:, 0]
R = data[:, 1]
# Divide all the values by the numNodes
R = R / numNodes

# Quadratic fit
coefs = np.polyfit(B, R, 2)
print("Quadratic fit (a * B^2 + b * B + c) coefficients:")
print("a=", coefs[0])
print("b=", coefs[1])
print("c=", coefs[2])
print("Formula: R = {:.2f} * B^2 + {:.2f} * B + {:.2f}".format(coefs[0], coefs[1], coefs[2]))
c = np.poly1d(coefs)
R_fit = c(B)
# Mean Squared Error (MSE)
mse_cubic = np.mean((R - R_fit) ** 2)
print("Mean Squared Error=", mse_cubic)
print("")
# Visualization
plt.scatter(B, R, label='Original data', color='blue')
plt.plot(B, R_fit, label='Quadratic fit', color='red')

# Linear fit
coefs_linear = np.polyfit(B, R, 1)
print("Linear fit (a * B + b) coefficients:")
print("a=", coefs_linear[0])
print("b=", coefs_linear[1])
print("Formula: R = {:.2f} * B + {:.2f}".format(coefs_linear[0], coefs_linear[1]))
R_fit_linear = np.polyval(coefs_linear, B)
mse_linear = np.mean((R - R_fit_linear) ** 2)
print("Mean Squared Error=", mse_linear)
print("")
plt.plot(B, R_fit_linear, label='Linear fit', color='green')

# Cubic fit
coefs_cubic = np.polyfit(B, R, 3)
print("Cubic fit (a * B^3 + b * B^2 + c * B + d) coefficients:")
print("a=", coefs_cubic[0])
print("b=", coefs_cubic[1])
print("c=", coefs_cubic[2])
print("d=", coefs_cubic[3])
print("Formula: R = {:.2f} * B^3 + {:.2f} * B^2 + {:.2f} * B + {:.2f}".format(coefs_cubic[0], coefs_cubic[1], coefs_cubic[2], coefs_cubic[3]))
R_fit_cubic = np.polyval(coefs_cubic, B)
mse_cubic = np.mean((R - R_fit_cubic) ** 2)
print("Mean Squared Error=", mse_cubic)
print("")
plt.plot(B, R_fit_cubic, label='Cubic fit', color='purple')

# Power-law fit
def power_law_model(B, a):
    return (a / ((intranodeHeader / intranodePayload + 1) / (internodeHeader / internodePayload + 1))) * B ** -1
popt_power_law, pcov_power_law = curve_fit(power_law_model, B, R)
print("Power-law fit (a / ((intranodeHeader / intranodePayload + 1) / (internodeHeader / internodePayload + 1))) * B^(-1)) coefficients:")
print("a=", popt_power_law[0])
print("Formula: R = {:.2f} / ((intranodeHeader / intranodePayload + 1) / (internodeHeader / internodePayload + 1))) * B^(-1)".format(popt_power_law[0]))
R_fit_power_law = power_law_model(B, *popt_power_law)
mse_power_law = np.mean((R - R_fit_power_law) ** 2)
print("Mean Squared Error=", mse_power_law)
print("")
plt.plot(B, R_fit_power_law, label='Power-law fit', color='orange')
plt.xlabel('B')
plt.ylabel('R')
plt.title('Model adjustment of data')
plt.legend()
plt.grid() 

errors = {
    'Quadratic': mse_cubic,
    'Linear': mse_linear,
    'Cubic': mse_cubic,
    'Power-law': mse_power_law
}
print("\nCompare MSE:")
for model, error in errors.items():
    print(f"{model}: {error:.2f}")
best_model = min(errors, key=errors.get)
print(f"\nThe model that fits better is: **{best_model}** with MSE of {errors[best_model]:.2f}")

plt.title('Model adjustment of data')
plt.ylabel('Throughput per node (Gbps)')
plt.xlabel('Inter-node traffic (%)')

# save in pdf and png with width=1920 and height=1080
plt.savefig('model_adjustment.pdf', format='pdf', bbox_inches='tight')
plt.savefig('model_adjustment.png', format='png', bbox_inches='tight')
print("Plots saved as model_adjustment.pdf and model_adjustment.png")
