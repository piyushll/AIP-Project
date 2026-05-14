import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.neighbors import KernelDensity
import scipy.stats as stats
from scipy.cluster.hierarchy import linkage, fcluster
import time

# Import core functions from the existing implementation
from heterogeneity_aware_testing import (
    get_optimal_parameters_doubly_constant,
    calculate_expected_tests,
    heterogeneity_aware_testing,
    run_doubly_constant
)

FIGURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)
def _fig(name):
    return os.path.join(FIGURES_DIR, name)

def generate_heterogeneous_population_with_individual_prevalences(N=10000, distribution_type="bimodal"):
    """
    Generate a population where each sample has its own prevalence value.
    
    Parameters:
    - N: Population size
    - distribution_type: Type of prevalence distribution ("bimodal", "continuous", "realistic")
    
    Returns:
    - population: List of sample IDs
    - prevalences: List of individual prevalence values
    - status: Binary infection status (0 or 1)
    """
    population = [f"Sample_{i}" for i in range(N)]
    prevalences = np.zeros(N)
    
    if distribution_type == "bimodal":
        # Generate bimodal distribution to simulate low and high risk groups
        group1_size = int(N * 0.7)
        group2_size = N - group1_size
        
        prevalences[:group1_size] = np.random.beta(2, 20, group1_size)  # Low risk group (~0.09)
        prevalences[group1_size:] = np.random.beta(5, 10, group2_size)  # High risk group (~0.33)
        
    elif distribution_type == "continuous":
        # Generate a continuous distribution of risk values
        prevalences = np.random.beta(1.5, 15, N)  # Skewed distribution with long tail
        
    elif distribution_type == "realistic":
        # More realistic multi-modal distribution based on epidemic data
        group1_size = int(N * 0.5)  # Very low risk
        group2_size = int(N * 0.3)  # Medium risk
        group3_size = N - group1_size - group2_size  # High risk
        
        prevalences[:group1_size] = np.random.beta(1, 40, group1_size)  # ~0.025
        prevalences[group1_size:group1_size+group2_size] = np.random.beta(2, 8, group2_size)  # ~0.2
        prevalences[group1_size+group2_size:] = np.random.beta(4, 4, group3_size)  # ~0.5
    
    # Generate binary status based on individual prevalences
    status = np.random.binomial(1, prevalences)
    
    return population, prevalences, status

def cluster_using_kde(prevalences, bandwidth=0.05):
    """
    Use Kernel Density Estimation to identify clusters in the prevalence distribution.
    
    Parameters:
    - prevalences: Array of individual prevalence values
    - bandwidth: Bandwidth parameter for KDE
    
    Returns:
    - cluster_assignments: Cluster ID for each sample
    - cluster_info: Dictionary with cluster prevalence and proportion info
    """
    # Reshape data for KDE
    X = prevalences.reshape(-1, 1)
    
    # Fit KDE model
    kde = KernelDensity(kernel='gaussian', bandwidth=bandwidth).fit(X)
    
    # Evaluate density at each point
    log_density = kde.score_samples(X)
    density = np.exp(log_density)
    
    # Find peaks in the density
    grid = np.linspace(0, 1, 1000).reshape(-1, 1)
    log_density_grid = kde.score_samples(grid)
    
    # Find local maxima in density
    peaks = []
    for i in range(1, len(log_density_grid) - 1):
        if log_density_grid[i] > log_density_grid[i-1] and log_density_grid[i] > log_density_grid[i+1]:
            peaks.append(grid[i][0])
    
    # If no clear peaks, use fallback method
    if len(peaks) < 2:
        # Use GMM as fallback
        return cluster_using_gmm(prevalences)
    
    # Find valleys between peaks (for cluster boundaries)
    peak_densities = [np.exp(kde.score_samples([[p]]))[0] for p in peaks]
    sorted_peaks = [x for _, x in sorted(zip(peak_densities, peaks), reverse=True)]
    
    # Use top peaks based on density
    n_clusters = min(len(sorted_peaks), 5)  # Limit to max 5 clusters
    selected_peaks = sorted_peaks[:n_clusters]
    selected_peaks.sort()
    
    # Assign points to nearest peak
    cluster_assignments = np.zeros(len(prevalences), dtype=int)
    
    for i, p in enumerate(prevalences):
        distances = [abs(p - peak) for peak in selected_peaks]
        cluster_assignments[i] = np.argmin(distances)
    
    # Calculate cluster info
    cluster_info = {}
    for c in range(n_clusters):
        mask = cluster_assignments == c
        if np.sum(mask) > 0:
            cluster_info[c] = {
                "size": np.sum(mask),
                "proportion": np.sum(mask) / len(prevalences),
                "avg_prevalence": np.mean(prevalences[mask])
            }
    
    return cluster_assignments, cluster_info

def cluster_using_gmm(prevalences, max_clusters=8):
    """
    Use Gaussian Mixture Model to cluster samples based on prevalence values.
    
    Parameters:
    - prevalences: Array of individual prevalence values
    - max_clusters: Maximum number of clusters to consider
    
    Returns:
    - cluster_assignments: Cluster ID for each sample
    - cluster_info: Dictionary with cluster prevalence and proportion info
    """
    X = prevalences.reshape(-1, 1)
    
    # Determine optimal number of clusters using BIC
    bic_scores = []
    lowest_bic = np.inf
    best_n = 2  # Default to at least 2 clusters
    
    for n in range(2, max_clusters + 1):
        gmm = GaussianMixture(n_components=n, random_state=42)
        gmm.fit(X)
        bic = gmm.bic(X)
        bic_scores.append(bic)
        
        if bic < lowest_bic:
            lowest_bic = bic
            best_n = n
    
    # Fit GMM with optimal components
    gmm = GaussianMixture(n_components=best_n, random_state=42)
    cluster_assignments = gmm.fit_predict(X)
    
    # Calculate cluster statistics
    cluster_info = {}
    for c in range(best_n):
        mask = cluster_assignments == c
        if np.sum(mask) > 0:
            cluster_info[c] = {
                "size": np.sum(mask),
                "proportion": np.sum(mask) / len(prevalences),
                "avg_prevalence": np.mean(prevalences[mask]),
                "weight": gmm.weights_[c],
                "mean": float(gmm.means_[c][0]),
                "variance": float(gmm.covariances_[c][0][0])
            }
    
    return cluster_assignments, cluster_info

def cluster_using_quantiles(prevalences, n_clusters=3):
    """
    Simple clustering based on prevalence quantiles.
    
    Parameters:
    - prevalences: Array of individual prevalence values
    - n_clusters: Number of clusters to create
    
    Returns:
    - cluster_assignments: Cluster ID for each sample
    - cluster_info: Dictionary with cluster prevalence and proportion info
    """
    # Calculate quantile boundaries
    quantiles = np.linspace(0, 1, n_clusters + 1)
    boundaries = np.quantile(prevalences, quantiles)[1:-1]
    
    # Assign clusters based on boundaries
    cluster_assignments = np.zeros(len(prevalences), dtype=int)
    
    for i, boundary in enumerate(boundaries):
        cluster_assignments[prevalences > boundary] = i + 1
    
    # Calculate cluster info
    cluster_info = {}
    for c in range(n_clusters):
        mask = cluster_assignments == c
        if np.sum(mask) > 0:
            cluster_info[c] = {
                "size": np.sum(mask),
                "proportion": np.sum(mask) / len(prevalences),
                "avg_prevalence": np.mean(prevalences[mask])
            }
    
    return cluster_assignments, cluster_info

def cluster_using_kmeans(prevalences, n_clusters=3):
    """
    Use K-means clustering on prevalence values.
    
    Parameters:
    - prevalences: Array of individual prevalence values
    - n_clusters: Number of clusters to create
    
    Returns:
    - cluster_assignments: Cluster ID for each sample
    - cluster_info: Dictionary with cluster prevalence and proportion info
    """
    X = prevalences.reshape(-1, 1)
    
    # Determine optimal K if not specified
    if n_clusters is None:
        best_score = -1
        best_k = 2
        
        for k in range(2, 10):
            if k >= len(prevalences):
                break
                
            kmeans = KMeans(n_clusters=k, random_state=42)
            labels = kmeans.fit_predict(X)
            
            if len(np.unique(labels)) > 1:  # Ensure we have multiple clusters
                score = silhouette_score(X, labels)
                
                if score > best_score:
                    best_score = score
                    best_k = k
        
        n_clusters = best_k
    
    # Run K-means with optimal or specified K
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    cluster_assignments = kmeans.fit_predict(X)
    
    # Calculate cluster info
    cluster_info = {}
    for c in range(n_clusters):
        mask = cluster_assignments == c
        if np.sum(mask) > 0:
            cluster_info[c] = {
                "size": np.sum(mask),
                "proportion": np.sum(mask) / len(prevalences),
                "avg_prevalence": np.mean(prevalences[mask]),
                "centroid": float(kmeans.cluster_centers_[c][0])
            }
    
    return cluster_assignments, cluster_info

def cluster_using_sorted_equal_size(prevalences, n_clusters=3):
    """
    Simple method 1: Sort prevalences and divide into equal-sized clusters.
    
    Parameters:
    - prevalences: Array of individual prevalence values
    - n_clusters: Number of clusters to create
    
    Returns:
    - cluster_assignments: Cluster ID for each sample
    - cluster_info: Dictionary with cluster prevalence and proportion info
    """
    # Sort indices by prevalence values
    sorted_indices = np.argsort(prevalences)
    samples_per_cluster = len(prevalences) // n_clusters
    
    # Initialize cluster assignments
    cluster_assignments = np.zeros(len(prevalences), dtype=int)
    
    # Assign clusters by sorted chunks
    for c in range(n_clusters):
        start_idx = c * samples_per_cluster
        end_idx = (c+1) * samples_per_cluster if c < n_clusters-1 else len(sorted_indices)
        cluster_assignments[sorted_indices[start_idx:end_idx]] = c
    
    # Calculate cluster info
    cluster_info = {}
    for c in range(n_clusters):
        mask = cluster_assignments == c
        if np.sum(mask) > 0:
            cluster_info[c] = {
                "size": np.sum(mask),
                "proportion": np.sum(mask) / len(prevalences),
                "avg_prevalence": np.mean(prevalences[mask])
            }
    
    return cluster_assignments, cluster_info

def cluster_using_equal_width(prevalences, n_clusters=3):
    """
    Simple method 2: Divide prevalence range into equal-width intervals.
    
    Parameters:
    - prevalences: Array of individual prevalence values
    - n_clusters: Number of clusters to create
    
    Returns:
    - cluster_assignments: Cluster ID for each sample
    - cluster_info: Dictionary with cluster prevalence and proportion info
    """
    min_val = min(prevalences)
    max_val = max(prevalences)
    width = (max_val - min_val) / n_clusters
    
    # Assign clusters based on prevalence ranges
    cluster_assignments = np.zeros(len(prevalences), dtype=int)
    
    for i, p in enumerate(prevalences):
        c = min(n_clusters - 1, int((p - min_val) / width))
        cluster_assignments[i] = c
    
    # Calculate cluster info
    cluster_info = {}
    for c in range(n_clusters):
        mask = cluster_assignments == c
        if np.sum(mask) > 0:
            cluster_info[c] = {
                "size": np.sum(mask),
                "proportion": np.sum(mask) / len(prevalences),
                "avg_prevalence": np.mean(prevalences[mask])
            }
    
    return cluster_assignments, cluster_info

def cluster_using_random_assignment(prevalences, n_clusters=3):
    """
    Simple method 3: Randomly assign samples to clusters.
    
    Parameters:
    - prevalences: Array of individual prevalence values
    - n_clusters: Number of clusters to create
    
    Returns:
    - cluster_assignments: Cluster ID for each sample
    - cluster_info: Dictionary with cluster prevalence and proportion info
    """
    # Random cluster assignment
    cluster_assignments = np.random.randint(0, n_clusters, size=len(prevalences))
    
    # Calculate cluster info
    cluster_info = {}
    for c in range(n_clusters):
        mask = cluster_assignments == c
        if np.sum(mask) > 0:
            cluster_info[c] = {
                "size": np.sum(mask),
                "proportion": np.sum(mask) / len(prevalences),
                "avg_prevalence": np.mean(prevalences[mask])
            }
    
    return cluster_assignments, cluster_info

def cluster_using_fixed_thresholds(prevalences):
    """
    Simple method 4: Use fixed threshold values to create clusters.
    
    Parameters:
    - prevalences: Array of individual prevalence values
    
    Returns:
    - cluster_assignments: Cluster ID for each sample
    - cluster_info: Dictionary with cluster prevalence and proportion info
    """
    # Define fixed thresholds
    thresholds = [0.05, 0.15, 0.3]
    n_clusters = len(thresholds) + 1
    
    # Assign clusters based on thresholds
    cluster_assignments = np.zeros(len(prevalences), dtype=int)
    
    for i, p in enumerate(prevalences):
        for c, threshold in enumerate(thresholds):
            if p > threshold:
                cluster_assignments[i] = c + 1
    
    # Calculate cluster info
    cluster_info = {}
    for c in range(n_clusters):
        mask = cluster_assignments == c
        if np.sum(mask) > 0:
            cluster_info[c] = {
                "size": np.sum(mask),
                "proportion": np.sum(mask) / len(prevalences),
                "avg_prevalence": np.mean(prevalences[mask])
            }
    
    return cluster_assignments, cluster_info

def run_heterogeneity_aware_testing_with_clustering(population, prevalences, status, clustering_method, n_clusters=3):
    """
    Run heterogeneity-aware testing using specified clustering method.
    """
    # Step 1: Apply clustering method
    if clustering_method == "gmm":
        cluster_assignments, cluster_info = cluster_using_gmm(prevalences)
    elif clustering_method == "sorted":
        cluster_assignments, cluster_info = cluster_using_sorted_equal_size(prevalences, n_clusters)
    elif clustering_method == "equal_width":
        cluster_assignments, cluster_info = cluster_using_equal_width(prevalences, n_clusters)
    elif clustering_method == "random":
        cluster_assignments, cluster_info = cluster_using_random_assignment(prevalences, n_clusters)
    elif clustering_method == "fixed":
        cluster_assignments, cluster_info = cluster_using_fixed_thresholds(prevalences)
    else:
        raise ValueError(f"Unknown clustering method: {clustering_method}")
    
    # Step 2: Get cluster prevalence values
    cluster_prevalences = [info["avg_prevalence"] for _, info in sorted(cluster_info.items())]
    
    # Step 3: Run heterogeneity-aware testing
    testing_results = heterogeneity_aware_testing(
        population, 
        cluster_assignments, 
        status, 
        cluster_prevalences
    )
    
    # Step 4: Add clustering info to results
    testing_results["cluster_info"] = cluster_info
    testing_results["n_clusters"] = len(cluster_info)
    
    return testing_results

def compare_clustering_approaches(iterations=10, population_size=5000, distribution_type="realistic"):
    """
    Compare GMM (optimal) clustering with simpler approaches.
    """
    methods = ["gmm", "sorted", "equal_width", "random", "fixed"]
    method_names = {
        "gmm": "GMM (Optimal)",
        "sorted": "Sorted Equal Size",
        "equal_width": "Equal Width Ranges", 
        "random": "Random Assignment",
        "fixed": "Fixed Thresholds"
    }
    
    results = {m: {"tests": [], "n_clusters": [], "time": []} for m in methods}
    results["unaware"] = {"tests": []}
    
    for i in range(iterations):
        print(f"Running iteration {i+1}/{iterations}...")
        
        # Generate population
        population, prevalences, status = generate_heterogeneous_population_with_individual_prevalences(
            N=population_size, 
            distribution_type=distribution_type
        )
        
        # Calculate overall prevalence for heterogeneity-unaware approach
        overall_prevalence = np.mean(prevalences)
        
        # Run heterogeneity-unaware testing
        r, s = get_optimal_parameters_doubly_constant(overall_prevalence)
        unaware_results, _ = run_doubly_constant(population, status, r, s)
        results["unaware"]["tests"].append(unaware_results["total"])
        
        # Run each clustering method
        for method in methods:
            start_time = time.time()
            
            method_results = run_heterogeneity_aware_testing_with_clustering(
                population, prevalences, status, clustering_method=method
            )
            
            elapsed_time = time.time() - start_time
            
            results[method]["tests"].append(method_results["total_tests"])
            results[method]["n_clusters"].append(method_results["n_clusters"])
            results[method]["time"].append(elapsed_time)
    
    # Calculate averages and reductions
    for method in methods:
        avg_tests = np.mean(results[method]["tests"])
        avg_unaware = np.mean(results["unaware"]["tests"])
        
        results[method]["avg_tests"] = avg_tests
        results[method]["avg_clusters"] = np.mean(results[method]["n_clusters"])
        results[method]["avg_time"] = np.mean(results[method]["time"])
        results[method]["reduction"] = 100 * (1 - avg_tests / avg_unaware)
    
    results["unaware"]["avg_tests"] = np.mean(results["unaware"]["tests"])
    
    # Visualize results
    plot_clustering_comparison(results, method_names, distribution_type)
    
    return results

def visualize_clustering_comparison(prevalences, distribution_type="realistic"):
    """
    Visualize how different clustering methods partition the same data.
    """
    methods = ["gmm", "sorted", "equal_width", "random", "fixed"]
    method_names = {
        "gmm": "GMM (Optimal)",
        "sorted": "Sorted Equal Size",
        "equal_width": "Equal Width Ranges", 
        "random": "Random Assignment",
        "fixed": "Fixed Thresholds"
    }
    
    # Create subplots
    fig, axs = plt.subplots(len(methods), 1, figsize=(10, 3*len(methods)))
    
    # Apply each clustering method and visualize
    for i, method in enumerate(methods):
        if method == "gmm":
            cluster_assignments, cluster_info = cluster_using_gmm(prevalences)
        elif method == "sorted":
            cluster_assignments, cluster_info = cluster_using_sorted_equal_size(prevalences)
        elif method == "equal_width":
            cluster_assignments, cluster_info = cluster_using_equal_width(prevalences)
        elif method == "random":
            cluster_assignments, cluster_info = cluster_using_random_assignment(prevalences)
        else:  # fixed
            cluster_assignments, cluster_info = cluster_using_fixed_thresholds(prevalences)
        
        # Plot histogram with cluster coloring
        n_clusters = len(cluster_info)
        colors = plt.cm.tab10(np.linspace(0, 1, n_clusters))
        
        for c in range(n_clusters):
            mask = cluster_assignments == c
            if np.sum(mask) > 0:
                axs[i].hist(prevalences[mask], bins=30, alpha=0.6, color=colors[c],
                          label=f"Cluster {c}: p={cluster_info[c]['avg_prevalence']:.4f}")
        
        axs[i].set_title(f"{method_names[method]} - {n_clusters} clusters")
        axs[i].set_ylabel("Count")
        axs[i].legend(loc='upper right')
        
        # Add vertical lines for cluster means
        for c in range(n_clusters):
            axs[i].axvline(x=cluster_info[c]["avg_prevalence"], color=colors[c], 
                          linestyle='--', alpha=0.8)
    
    axs[-1].set_xlabel("Prevalence")
    plt.tight_layout()
    plt.savefig(_fig(f"clustering_comparison_visualization_{distribution_type}.png"), dpi=300)
    plt.close()

def plot_clustering_comparison(results, method_names, distribution_type):
    """
    Plot comparison of different clustering approaches.
    """
    methods = [m for m in results.keys() if m != "unaware"]
    
    # Figure for test efficiency
    plt.figure(figsize=(12, 10))
    
    # Plot 1: Tests comparison
    plt.subplot(2, 2, 1)
    all_methods = ["unaware"] + methods
    all_method_names = ["Unaware"] + [method_names[m] for m in methods]
    tests_values = [results["unaware"]["avg_tests"]] + [results[m]["avg_tests"] for m in methods]
    
    # Sort by performance (ascending)
    sorted_indices = np.argsort(tests_values)
    sorted_methods = [all_method_names[i] for i in sorted_indices]
    sorted_values = [tests_values[i] for i in sorted_indices]
    
    bars = plt.bar(range(len(sorted_methods)), sorted_values, 
                  color=['gray' if m == "Unaware" else 'blue' for m in sorted_methods])
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 5,
                f'{height:.0f}', ha='center', va='bottom')
    
    plt.xticks(range(len(sorted_methods)), sorted_methods, rotation=45, ha='right')
    plt.ylabel('Average Number of Tests')
    plt.title('Testing Efficiency (Lower is Better)')
    
    # Plot 2: Percent improvement
    plt.subplot(2, 2, 2)
    reduction_values = [results[m]["reduction"] for m in methods]
    method_display = [method_names[m] for m in methods]
    
    # Sort by improvement (descending)
    sorted_indices = np.argsort(reduction_values)[::-1]
    sorted_methods = [method_display[i] for i in sorted_indices]
    sorted_reductions = [reduction_values[i] for i in sorted_indices]
    
    bars = plt.bar(range(len(sorted_methods)), sorted_reductions, color='green')
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{height:.1f}%', ha='center', va='bottom')
    
    plt.xticks(range(len(sorted_methods)), sorted_methods, rotation=45, ha='right')
    plt.ylabel('Percent Reduction in Tests')
    plt.title('Improvement vs. Heterogeneity-Unaware')
    
    # Plot 3: Number of clusters
    plt.subplot(2, 2, 3)
    method_display = [method_names[m] for m in methods]
    cluster_values = [results[m]["avg_clusters"] for m in methods]
    
    bars = plt.bar(range(len(methods)), cluster_values, color='purple')
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{height:.1f}', ha='center', va='bottom')
    
    plt.xticks(range(len(methods)), method_display, rotation=45, ha='right')
    plt.ylabel('Average Number of Clusters')
    plt.title('Clustering Complexity')
    
    # Plot 4: Computation time
    plt.subplot(2, 2, 4)
    time_values = [results[m]["avg_time"] for m in methods]
    
    bars = plt.bar(range(len(methods)), time_values, color='orange')
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}s', ha='center', va='bottom')
    
    plt.xticks(range(len(methods)), method_display, rotation=45, ha='right')
    plt.ylabel('Computation Time (seconds)')
    plt.title('Processing Efficiency')
    
    plt.suptitle(f'Comparison of Clustering Methods ({distribution_type.capitalize()} Distribution)', fontsize=16)
    plt.tight_layout()
    plt.subplots_adjust(top=0.9)
    
    plt.savefig(_fig(f"clustering_method_comparison_{distribution_type}.png"), dpi=300)
    plt.close()

if __name__ == "__main__":
    # Run comparison of clustering methods
    # bimodal_results = compare_clustering_methods(
    #     iterations=5, 
    #     population_size=5000, 
    #     distribution_type="bimodal"
    # )
    # plot_comparison_results(bimodal_results, "bimodal")
    
    # continuous_results = compare_clustering_methods(
    #     iterations=5, 
    #     population_size=5000, 
    #     distribution_type="continuous"
    # )
    # plot_comparison_results(continuous_results, "continuous")
    
    # realistic_results = compare_clustering_methods(
    #     iterations=5, 
    #     population_size=5000, 
    #     distribution_type="realistic"
    # )
    # plot_comparison_results(realistic_results, "realistic")
    
    # # Demonstrate visualization of a specific clustering
    # population, prevalences, status = generate_heterogeneous_population_with_individual_prevalences(
    #     N=5000, distribution_type="realistic"
    # )
    
    # # Try different clustering methods
    # gmm_clusters, gmm_info = cluster_using_gmm(prevalences)
    # visualize_clustering_results(prevalences, gmm_clusters, gmm_info)
    
    # kde_clusters, kde_info = cluster_using_kde(prevalences)
    # visualize_clustering_results(prevalences, kde_clusters, kde_info)
    
    # # Run sensitivity analysis
    # sensitivity_analysis_cluster_count()

    # Simulate different prevalence distributions
    for dist_type in ["bimodal", "continuous", "realistic"]:
        print(f"\nTesting {dist_type} distribution...")
        
        # Compare clustering approaches
        results = compare_clustering_approaches(
            iterations=3,  # Use more iterations for more reliable results
            population_size=5000,
            distribution_type=dist_type
        )
        
        # Also generate visualization of the clustering methods
        population, prevalences, _ = generate_heterogeneous_population_with_individual_prevalences(
            N=5000, distribution_type=dist_type
        )
        
        visualize_clustering_comparison(prevalences, dist_type)