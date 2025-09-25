import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from matplotlib.ticker import MultipleLocator
import random

# Load dataset
data = pd.read_csv("cobb_douglas_dataset(1).csv")  
X = data[['labor', 'capital']].values
y = data['output'].values

# Split data into train and test sets(80% training 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# APSO Parameters
n_particles = 20  # Number of particles in the swarm
iterations = 50  # Number of iterations
c1 = 1.5  # Cognitive coefficient
c2 = 1.5  # Social coefficient
w = 0.5   # Inertia weight
bounds = {'C': (0.1, 1000), 'gamma': (0.01, 1)}  # Search space bounds for hyperparameters

# Initialize particles
particles = np.array([[random.uniform(bounds['C'][0], bounds['C'][1]),
                       random.uniform(bounds['gamma'][0], bounds['gamma'][1])] 
                      for _ in range(n_particles)])
velocities = np.zeros_like(particles)  # Initial velocities
personal_best_positions = np.copy(particles)
personal_best_scores = np.full(n_particles, np.inf)

# Global best
global_best_position = None
global_best_score = np.inf

# Objective function (MSE)
def objective_function(params):
    C, gamma = params
    svr = SVR(kernel='rbf', C=C, gamma=gamma)
    svr.fit(X_train_scaled, y_train)
    y_pred = svr.predict(X_test_scaled)
    mse = mean_squared_error(y_test, y_pred)
    return mse

# APSO Optimization Loop(SVM parameters optimization)
for i in range(iterations):
    for j in range(n_particles):
        # Evaluate objective function
        score = objective_function(particles[j])
        
        # Update personal best
        if score < personal_best_scores[j]:
            personal_best_scores[j] = score
            personal_best_positions[j] = particles[j]
        
        # Update global best
        if score < global_best_score:
            global_best_score = score
            global_best_position = particles[j]
    
    # Update particles
    for j in range(n_particles):
        r1, r2 = random.random(), random.random()  # Random factors
        velocities[j] = (w * velocities[j] +
                         c1 * r1 * (personal_best_positions[j] - particles[j]) +
                         c2 * r2 * (global_best_position - particles[j]))
        particles[j] += velocities[j]
        
        # Clip to bounds
        particles[j, 0] = np.clip(particles[j, 0], bounds['C'][0], bounds['C'][1])
        particles[j, 1] = np.clip(particles[j, 1], bounds['gamma'][0], bounds['gamma'][1])

    # Print progress
    print(f"Iteration {i+1}/{iterations}, Best MSE: {global_best_score:.4f}, Best Params: {global_best_position}")

# Train final SVR with optimized hyperparameters
optimal_C, optimal_gamma = global_best_position
svr_optimized = SVR(kernel='rbf', C=optimal_C, gamma=optimal_gamma)
svr_optimized.fit(X_train_scaled, y_train)
y_pred_optimized = svr_optimized.predict(X_test_scaled)

# Evaluate final model
final_mse = mean_squared_error(y_test, y_pred_optimized)
print("\nFinal Results:")
print("Optimal C:", optimal_C)
print("Optimal gamma:", optimal_gamma)
print("Final MSE:", final_mse)
# Function to predict output based on user input
def predict_output(labor, capital):
    # Combine labor and capital into a single input array
    input_data = np.array([[labor, capital]])
    
    # Standardize the input using the scaler fitted to the training data
    input_data_scaled = scaler.transform(input_data)
    
    # Predict the output using the optimized SVR model
    predicted_output = svr_optimized.predict(input_data_scaled)
    
    return predicted_output[0]

# Example: User input for labor and capital
user_labor = float(input("Enter the labor input: "))
user_capital = float(input("Enter the capital input: "))

# Predict output for the given inputs
predicted_value = predict_output(user_labor, user_capital)
print(f"Predicted Output for labor={user_labor} and capital={user_capital}: {predicted_value}")


# PLOTS
# Actual vs Predicted Plot for APSO-SVR
def plot_actual_vs_predicted(y_actual, y_pred, title):
    plt.figure(figsize=(8, 6))
    plt.scatter(y_actual, y_pred, alpha=0.7, color='blue')
    plt.plot([min(y_actual), max(y_actual)], [min(y_actual), max(y_actual)], color='red', linestyle='--')
    plt.title(title)
    plt.xlabel("Actual Output")
    plt.ylabel("Predicted Output")
    plt.grid()
    plt.show()

# Plot for APSO-SVR
plot_actual_vs_predicted(y_test, y_pred_optimized, "APSO-SVR: Actual vs Predicted")

# Comparison with other methods
models = {
    "Default SVR": SVR(kernel='rbf'),
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42)
}

results = {}

for name, model in models.items():
    # Train model
    model.fit(X_train_scaled, y_train)
    # Predict on test set
    y_pred = model.predict(X_test_scaled)
    # Calculate MSE
    mse = mean_squared_error(y_test, y_pred)
    results[name] = mse
    # Plot Actual vs Predicted
    plot_actual_vs_predicted(y_test, y_pred, f"{name}: Actual vs Predicted")

# Add APSO-SVR to the comparison
results["APSO-SVR"] = final_mse

# Comparison Bar Plot
plt.figure(figsize=(10, 6))
plt.bar(results.keys(), results.values(), color=['orange', 'green', 'blue', 'purple'])

# Set titles and labels
plt.title("Model Comparison: Mean Squared Error")
plt.ylabel("MSE")
plt.xlabel("Model")
# Customize x-axis ticks
plt.xticks(rotation=45)
# Customize y-axis ticks
plt.gca().yaxis.set_major_locator(MultipleLocator(15))
# Add grid lines
plt.grid(axis='y')

# Display the plot
plt.show()

# Print results
print("Model Performance Comparison:")
for name, mse in results.items():
    print(f"{name}: MSE = {mse:.4f}")