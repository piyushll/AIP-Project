import os
import numpy as np
import matplotlib.pyplot as plt
from heterogeneity_aware_testing import analyze_prevalence_estimation

# Define the true prevalence rates

FIGURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)
def _fig(name):
    return os.path.join(FIGURES_DIR, name)

true_prevalence = 0.05  # fixed true prevalence

# Generate estimated prevalence values with different error levels
# Range from 50% underestimation to 100% overestimation
error_factors = np.linspace(0.5, 2.0, 20)  # from 50% to 200% of true value
estimated_prevalence = [true_prevalence * factor for factor in error_factors]

# Calculate relative error
relative_errors = [(est_p - true_prevalence) / true_prevalence * 100 for est_p in estimated_prevalence]

# Use the analyze_prevalence_estimation function
results_matrix = analyze_prevalence_estimation(estimated_prevalence, [true_prevalence])

# Extract the expected number of tests for each estimation
expected_tests = results_matrix[:, 0]  # First column since we have only one true prevalence value

# Create the plot
plt.figure(figsize=(10, 6))
plt.plot(relative_errors, expected_tests, 'o-', linewidth=2, color='blue')

# Add reference line for the optimal (no error) case
optimal_tests = expected_tests[np.argmin(np.abs(np.array(relative_errors)))]
plt.axhline(y=optimal_tests, color='r', linestyle='--', label=f'Optimal tests: {optimal_tests:.4f}')

# Add labels and title
plt.xlabel('Prevalence Estimation Error (%)', fontsize=12)
plt.ylabel('Expected Number of Tests', fontsize=12)
plt.title('Impact of Prevalence Estimation Error on Testing Efficiency', fontsize=14)
plt.grid(True, alpha=0.3)
plt.legend()

# Add text explaining the heterogeneity profile used
plt.figtext(0.5, 0.01, 
            'Heterogeneity profile: [0.05p, p, 6p] with distribution [0.6, 0.29, 0.11]\n'
            f'True prevalence: {true_prevalence}', 
            ha='center', fontsize=10)

# Save the figure
plt.tight_layout(rect=[0, 0.03, 1, 0.97])
plt.savefig(_fig('prevalence_estimation_error_vs_tests.png'), dpi=300)
plt.show()

# Additional analysis: Create a plot with multiple true prevalence values
true_prevalence_values = [0.01, 0.05, 0.1, 0.2]
error_factors = np.linspace(0.5, 2.0, 20)

plt.figure(figsize=(12, 8))

for true_p in true_prevalence_values:
    # Generate estimated prevalence values
    estimated_prevalence = [true_p * factor for factor in error_factors]
    
    # Calculate relative error
    relative_errors = [(est_p - true_p) / true_p * 100 for est_p in estimated_prevalence]
    
    # Calculate expected tests
    results_matrix = analyze_prevalence_estimation(estimated_prevalence, [true_p])
    expected_tests = results_matrix[:, 0]
    
    # Normalize by the optimal (no error) value
    optimal_idx = np.argmin(np.abs(np.array(relative_errors)))
    optimal_tests = expected_tests[optimal_idx]
    normalized_tests = expected_tests / optimal_tests
    
    # Plot
    plt.plot(relative_errors, normalized_tests, 'o-', linewidth=2, 
             label=f'True prevalence: {true_p}')

# Add labels and title
plt.xlabel('Prevalence Estimation Error (%)', fontsize=12)
plt.ylabel('Relative Expected Number of Tests\n(normalized to optimal estimation)', fontsize=12)
plt.title('Relative Impact of Prevalence Estimation Error Across Different True Prevalence Rates', fontsize=14)
plt.grid(True, alpha=0.3)
plt.legend()
plt.axhline(y=1.0, color='k', linestyle='--', alpha=0.5)

# Save the figure
plt.tight_layout()
plt.savefig(_fig('prevalence_estimation_error_across_prevalence.png'), dpi=300)
plt.show() 