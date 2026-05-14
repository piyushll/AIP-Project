import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
import random

# Simulate a heterogeneous population

FIGURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)
def _fig(name):
    return os.path.join(FIGURES_DIR, name)

def simulate_heterogeneous_population(N=10000, clusters=3, prevalence_profile=None, alpha_profile=None):
    if prevalence_profile is None:
        prevalence_profile = [0.005, 0.05, 0.5]  # Low, Medium, High risk
    if alpha_profile is None:
        alpha_profile = [0.6, 0.22, 0.18]  # Population distribution

    population = []
    cluster_assignments = []
    status = []

    for c in range(clusters):
        cluster_size = int(N * alpha_profile[c])
        cluster_status = np.random.binomial(1, prevalence_profile[c], cluster_size)

        population.extend([f"Sample_{c}_{i}" for i in range(cluster_size)])
        cluster_assignments.extend([c] * cluster_size)
        status.extend(cluster_status)

    return population, cluster_assignments, status

def get_optimal_parameters_doubly_constant(prevalence, max_r=20, max_s=100):
    if prevalence >= 0.3:
        return 1, 1
    
    best_r = 1
    best_s = 1
    min_tests = float('inf')
    
    for r in range(2, max_r + 1):
        for s in range(2, max_s + 1):
            expected_tests = (r - 1) / s + prevalence + \
                            (1 - prevalence) * (1 - (1 - prevalence)**(s-1))**(r-1)
            
            if expected_tests < min_tests:
                min_tests = expected_tests
                best_r = r
                best_s = s
    
    return best_r, best_s

# Run doubly constant group testing for a cluster
def run_doubly_constant(samples, status, r, s):
    total_tests = 0
    definite_negatives = set()

    for _ in range(r - 1):
        indices = list(range(len(samples)))
        np.random.shuffle(indices)  
        pools = [indices[i:i + s] for i in range(0, len(indices), s)]

        for pool in pools:
            total_tests += 1
            if all(status[idx] == 0 for idx in pool): 
                definite_negatives.update(pool) 

    stage2_tests = len([idx for idx in range(len(samples)) if idx not in definite_negatives])
    total_tests += stage2_tests

    return {"stage1": total_tests - stage2_tests, "stage2": stage2_tests, "total": total_tests}, [samples[idx] for idx in definite_negatives]

# Heterogeneity-aware two-stage group testing
def heterogeneity_aware_testing(population, cluster_assignments, status, prevalence_estimates):
    clusters = {}
    for i, (sample, cluster_id, sample_status) in enumerate(zip(population, cluster_assignments, status)):
        if cluster_id not in clusters:
            clusters[cluster_id] = {"samples": [], "status": [], "indices": []}
        clusters[cluster_id]["samples"].append(sample)
        clusters[cluster_id]["status"].append(sample_status)
        clusters[cluster_id]["indices"].append(i)

    total_tests = 0
    results = {"definite_negatives": [], "tests_per_cluster": {}, "stage1_tests": 0, "stage2_tests": 0}

    for c, cluster_data in clusters.items():
        pc = prevalence_estimates[c]
        r, s = get_optimal_parameters_doubly_constant(pc)

        cluster_tests, cluster_dns = run_doubly_constant(
            cluster_data["samples"], 
            cluster_data["status"], 
            r, s
        )

        total_tests += cluster_tests["total"]
        
        for sample in cluster_dns:
            if sample in cluster_data["samples"]:
                sample_idx = cluster_data["samples"].index(sample)
                results["definite_negatives"].append(cluster_data["indices"][sample_idx])
                
        results["tests_per_cluster"][c] = cluster_tests
        results["stage1_tests"] += cluster_tests["stage1"]
        results["stage2_tests"] += cluster_tests["stage2"]

    results["total_tests"] = total_tests
    return results

# Comparison framework
def run_comparative_analysis(N=10000, varying_parameter='prevalence', iterations=50,prevalence=0.2,alpha=0.5):
    results = {
        "heterogeneity_aware": {"tests": [], "reduction": []},
        "heterogeneity_unaware": {"tests": []}
    }

    if varying_parameter == 'prevalence':
        param_values = np.linspace(0.01, 0.20, 10)
    elif varying_parameter == 'heterogeneity':
        param_values = [
            {"prevalence": [0.007, 0.01, 0.013], "name": "Low"},
            {"prevalence": [0.001, 0.01, 0.05], "name": "Medium"},
            {"prevalence": [0.0005, 0.01, 0.1], "name": "High"}
        ]
    
    results["param_values"] = param_values

    r,s = get_optimal_parameters_doubly_constant(prevalence)
    alpha_2 = (1-2*prevalence-0.99*alpha)/0.9
    alpha_3 = 1-alpha-alpha_2
    for param in param_values:
        aware_tests = []
        unaware_tests = []
        for _ in range(iterations):

            population, cluster_assignments, status = simulate_heterogeneous_population(N=N,alpha_profile=[alpha, alpha_2, alpha_3])
            prevalence_estimates = [0.005, 0.05, 0.5]

            aware_result = heterogeneity_aware_testing(population, cluster_assignments, status, prevalence_estimates)
            aware_tests.append(aware_result["total_tests"])
            
            unaware_result, _ = run_doubly_constant(population, status, r,s)
            unaware_tests.append(unaware_result["total"])

        results["heterogeneity_aware"]["tests"].append(np.mean(aware_tests))
        results["heterogeneity_unaware"]["tests"].append(np.mean(unaware_tests))
        results["heterogeneity_aware"]["reduction"].append(
            100 * (1 - np.mean(aware_tests) / np.mean(unaware_tests))
        )

    return results

def run_dorfman_pooling(samples, status, pool_size):
    total_tests = 0
    definite_negatives = set()
    
    # Stage 1: Pool testing
    pools = [samples[i:i + pool_size] for i in range(0, len(samples), pool_size)]
    pool_results = []

    for pool in pools:
        total_tests += 1
        if all(status[samples.index(sample)] == 0 for sample in pool):
            definite_negatives.update(pool)
            pool_results.append(0)  # Pool is negative
        else:
            pool_results.append(1)  # Pool is positive

    # Stage 2: Individual testing for positive pools
    stage2_tests = 0
    for pool, result in zip(pools, pool_results):
        if result == 1:  # Pool is positive
            for sample in pool:
                total_tests += 1
                stage2_tests += 1

    return {"stage1": total_tests - stage2_tests, "stage2": stage2_tests, "total": total_tests}, list(definite_negatives)

def run_bernoulli_pooling(samples, status, pool_probability):
    total_tests = 0
    definite_negatives = set()
    
    # Stage 1: Randomized pooling
    pool_results = []
    pools = []
    num_pools = int(len(samples)*pool_probability)
    for _ in range(num_pools): 
        pool = [sample for sample in samples if random.random() < pool_probability]
        if pool:
            pools.append(pool)
            total_tests += 1
            if all(status[samples.index(sample)] == 0 for sample in pool):
                definite_negatives.update(pool)
                pool_results.append(0)  # Pool is negative
            else:
                pool_results.append(1)  # Pool is positive

    # Stage 2: Individual testing for unresolved samples
    unresolved_samples = [sample for sample in samples if sample not in definite_negatives]
    stage2_tests = len(unresolved_samples)
    total_tests += stage2_tests

    return {"stage1": total_tests - stage2_tests, "stage2": stage2_tests, "total": total_tests}, list(definite_negatives)

def get_optimal_parameters_cts(prevalence, max_r=20, max_avg_s=16):
    if prevalence >= 0.3:
        return 1, 1
    
    best_r = 1
    best_s_avg = 1
    min_tests = float('inf')
    
    for r in range(2, max_r + 1):
        for s_avg in range(2, max_avg_s + 1):
            expected_tests = (r - 1) / s_avg + prevalence + \
                            (1 - prevalence) * (1 - np.exp(-prevalence * s_avg))**(r-1)
            
            if expected_tests < min_tests:
                min_tests = expected_tests
                best_r = r
                best_s_avg = s_avg
    
    return best_r, best_s_avg

def run_constant_tests_per_sample(samples, status, r, avg_pool_size=None):
    n = len(samples)
    tests_per_sample = r - 1  # Each sample appears in r-1 pools
    
    if avg_pool_size is None:
        avg_pool_size = min(n // 3, 8)
    
    pools_per_round = max(1, int(n / avg_pool_size))
    total_tests = 0
    definite_negatives = set()
    
    # Stage 1: r-1 rounds of pooling
    for round_idx in range(tests_per_sample):
        round_pools = [[] for _ in range(pools_per_round)]
        
        for sample in samples:
            pool_idx = random.randint(0, pools_per_round - 1)
            round_pools[pool_idx].append(sample)
        
        # Test all non-empty pools in this round
        for pool in round_pools:
            if pool:  
                total_tests += 1
                if all(status[samples.index(sample)] == 0 for sample in pool):
                    definite_negatives.update(pool)
    
    # Stage 2: Individual testing for unresolved samples
    unresolved_samples = [sample for sample in samples if sample not in definite_negatives]
    stage2_tests = len(unresolved_samples)
    total_tests += stage2_tests
    
    return {"stage1": total_tests - stage2_tests, "stage2": stage2_tests, "total": total_tests}, list(definite_negatives)


def calculate_lower_bound(prevalence_range):
    def f_p(p, max_w=100):
        max_val = 0
        for w in range(2, max_w + 1):
            val = -w * np.log(1 - (1 - p) ** (w - 1))
            if val > max_val:
                max_val = val
        return max_val
    
    def g_p(p, max_w=100):
        max_val = 0
        for w in range(2, max_w + 1):
            val = -w * np.log(1 - (1 - p) ** w)
            if val > max_val:
                max_val = val
        return max_val
    
    lower_bounds = []
    
    for p in prevalence_range:
        if p >= 0.382:
            # Case 1: p ≥ 0.382
            lower_bound = 1
        elif p < 0.171:
            # Case 2: p < 0.171
            g_val = g_p(p)
            lower_bound = (1 / g_val) * (np.log(g_val) + 1)
        else:
            # Case 3: 0.171 ≤ p < 0.382
            f_val = f_p(p)
            lower_bound = p + (1 / f_val) * (np.log((1 - p) * f_val) + 1)
        
        lower_bounds.append(lower_bound)
    
    return lower_bounds

def compare_group_testing_algorithms(N=10000, prevalence_range=None, iterations=10):
    if prevalence_range is None:
        prevalence_range = np.linspace(0.01, 0.20, 10)
    
    # Initialize results dictionary
    results = {
        "doubly_constant": [],
        "dorfman": [],
        "bernoulli": [],
        "cts": []
    }
    
    for p in prevalence_range:
        print(f"Processing prevalence: {p:.3f}")
        dc_tests = []
        dorf_tests = []
        bern_tests = []
        cts_tests = []
        
        for _ in range(iterations):
            status = np.random.binomial(1, p, N).tolist()
            samples = list(range(N))  

            r_dc, s_dc = get_optimal_parameters_doubly_constant(p)
            s_dorf = max(2, int(1/np.sqrt(p)))  # Optimal Dorfman pool size
            prob_bern = min(1, 1/(N*p))  # Optimal Bernoulli probability
            r_cts, s_avg_cts = get_optimal_parameters_cts(p)
            
            # Run each algorithm
            dc_result, _ = run_doubly_constant(samples, status, r_dc, s_dc)
            dorf_result, _ = run_dorfman_pooling(samples, status, s_dorf)
            bern_result, _ = run_bernoulli_pooling(samples, status, prob_bern)
            cts_result, _ = run_constant_tests_per_sample(samples, status, r_cts, s_avg_cts)
            
            # Record number of tests
            dc_tests.append(dc_result["total"] / N)  
            dorf_tests.append(dorf_result["total"] / N)
            bern_tests.append(bern_result["total"] / N)
            cts_tests.append(cts_result["total"] / N)
        
        # Store average normalized number of tests
        results["doubly_constant"].append(np.mean(dc_tests))
        results["dorfman"].append(np.mean(dorf_tests))
        results["bernoulli"].append(np.mean(bern_tests))
        results["cts"].append(np.mean(cts_tests))
    
    lower_bounds = calculate_lower_bound(prevalence_range)
    
    plt.figure(figsize=(12, 8))
    plt.plot(prevalence_range, results["doubly_constant"], 'o-', label="Doubly Constant")
    plt.plot(prevalence_range, results["dorfman"], 's-', label="Dorfman")
    plt.plot(prevalence_range, results["bernoulli"], '^-', label="Bernoulli")
    plt.plot(prevalence_range, results["cts"], 'D-', label="Constant Tests per Sample")
    plt.plot(prevalence_range, lower_bounds, 'k--', linewidth=2, label="Lower Bound (Lemma 1)")
    
    plt.plot(prevalence_range, [1] * len(prevalence_range), 'r--', label="Individual Testing")
    
    plt.xlabel("Prevalence")
    plt.ylabel("Average Normalized Number of Tests")
    plt.title("Comparison of Group Testing Algorithms")
    plt.legend()
    plt.grid(True)
    plt.savefig(_fig("group_testing_comparison.png"))
    
    return results, prevalence_range


def plot_comparative_performance(results):
    x = range(len(results["heterogeneity_aware"]["tests"]))
    plt.figure(figsize=(10, 6))
    plt.bar(x, results["heterogeneity_aware"]["tests"], label="Heterogeneity Aware", alpha=0.7)
    plt.bar(x, results["heterogeneity_unaware"]["tests"], label="Heterogeneity Unaware", alpha=0.7)
    plt.xlabel("Scenario")
    plt.ylabel("Average Number of Tests")
    plt.legend()
    plt.title("Comparison of Testing Strategies")
    plt.savefig(_fig("heterogeneity_comparison.png"))

def get_optimal_s_for_given_r(p, r, s_max=100):
    min_tests = float('inf')
    s_opt = 1
    
    # For prevalence ≥ 0.3, individual testing is optimal
    if p >= 0.3:
        return 1, 1
    
    # Iterate over possible s values
    for s in range(2, s_max + 1):
        expected_tests = (r - 1) / s + p + (1 - p) * (1 - (1 - p)**(s-1))**(r-1)
        
        if expected_tests < min_tests:
            min_tests = expected_tests
            s_opt = s
    
    return s_opt, min(1,min_tests)

def calculate_optimal_s_approx(p, r, smax=100):
    return min(smax, int(1 + p**(-((r-1)/r))))

def calculate_expected_tests(p, r, s):
    return min(1,(r-1)/s + p + (1-p)*((1-(1-p)**(s-1))**(r-1)))

def plot_optimal_comparison(pmax=0.3, num_points=30, s_max=100):
    prevalence_range = np.linspace(0.005, pmax, num_points)
    
    plt.figure(figsize=(12, 8))
    r_values = [2, 3, 4]
    colors = ['blue', 'green', 'magenta']
    
    for i, r in enumerate(r_values):
        numerical_tests = []
        for p in prevalence_range:
            _, tests = get_optimal_s_for_given_r(p, r, s_max)
            numerical_tests.append(tests)
        
        plt.plot(prevalence_range, numerical_tests, color=colors[i], linestyle='-', 
                 label=f'r={r}, Numerical optimization')
        
        approx_tests = []
        for p in prevalence_range:
            s_approx = calculate_optimal_s_approx(p, r)
            tests = calculate_expected_tests(p, r, s_approx)
            approx_tests.append(tests)
        
        plt.plot(prevalence_range, approx_tests, color=colors[i], linestyle='--', 
                 label=f'r={r}, Analytical approximation')
    
    plt.xlabel('Prevalence Rate (p)', fontsize=12)
    plt.ylabel('Expected Normalized Number of Tests', fontsize=12)
    plt.title('Doubly Constant Group Testing: Numerical vs Analytical Optimization', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=9)
    plt.savefig(_fig('doubly_constant_optimization_comparison.png'), dpi=300)
    
def plot_optimal_comparison_separate(pmax=0.3, num_points=30, s_max=100):
    prevalence_range = np.linspace(0.005, pmax, num_points)
    r_values = [2, 3, 4]
    
    for r in r_values:
        plt.figure(figsize=(10, 6))
        numerical_tests = []
        for p in prevalence_range:
            _, tests = get_optimal_s_for_given_r(p, r, s_max)
            numerical_tests.append(tests)
        
        plt.plot(prevalence_range, numerical_tests, color='blue', linestyle='--', 
                 label='Optimal s')
        
        approx_tests = []
        for p in prevalence_range:
            s_approx = calculate_optimal_s_approx(p, r)
            tests = calculate_expected_tests(p, r, s_approx)
            approx_tests.append(tests)
        
        plt.plot(prevalence_range, approx_tests, color='red', linestyle='-', 
                 label='Approximate Formula')
        
        plt.plot(prevalence_range, [1] * len(prevalence_range), color='black', linestyle=':', 
                 label='Individual Testing')
        
        plt.xlabel('Prevalence Rate (p)', fontsize=12)
        plt.ylabel('Expected Normalized Number of Tests', fontsize=12)
        plt.title(f'Doubly Constant Group Testing (r={r}): Optimal vs approximation', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=10)
        plt.savefig(_fig(f'doubly_constant_r{r}_comparison.png'), dpi=300)

def run_comparative_analysis(N=10000, iterations=50, prevalence=0.05):
    results = {
        "heterogeneity_aware": {"tests": [], "reduction": []},
        "heterogeneity_unaware": {"tests": []},
    }

    alpha_values = [0.8, 0.7, 0.6, 0.5, 0.4]
    results["param_values"] = alpha_values
    
    r, s = get_optimal_parameters_doubly_constant(prevalence)
    
    for alpha in alpha_values:
        alpha_2 = (1-2*prevalence-0.99*alpha)/0.9
        alpha_3 = 1-alpha-alpha_2
        
        aware_tests = []
        unaware_tests = []
        
        for _ in range(iterations):
            population, cluster_assignments, status = simulate_heterogeneous_population(
                N=N, 
                alpha_profile=[alpha, alpha_2, alpha_3]
            )
            prevalence_estimates = [0.005, 0.05, 0.5]  # Low, Medium, High risk estimates

            aware_result = heterogeneity_aware_testing(population, cluster_assignments, status, prevalence_estimates)
            aware_tests.append(aware_result["total_tests"])
            
            unaware_result, _ = run_doubly_constant(population, status, r, s)
            unaware_tests.append(unaware_result["total"])

        results["heterogeneity_aware"]["tests"].append(np.mean(aware_tests))
        results["heterogeneity_unaware"]["tests"].append(np.mean(unaware_tests))
        results["heterogeneity_aware"]["reduction"].append(
            100 * (1 - np.mean(aware_tests) / np.mean(unaware_tests))
        )

    return results


def plot_comparative_results(results):
    param_values = results["param_values"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    ax1.plot(param_values, results["heterogeneity_aware"]["tests"], 'b-o', 
             label="Heterogeneity-Aware Testing")
    ax1.plot(param_values, results["heterogeneity_unaware"]["tests"], 'r-s', 
             label="Heterogeneity-Unaware Testing")
    ax1.set_ylabel("Number of Tests", fontsize=12)
    ax1.set_title("Comparison of Testing Strategies", fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10)
    
    ax2.plot(param_values, results["heterogeneity_aware"]["reduction"], 'g-D', linewidth=2)
    ax2.set_xlabel("Alpha (High-Risk Proportion)", fontsize=12)
    ax2.set_ylabel("% Reduction in Tests", fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0, color='k', linestyle=':', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(_fig("comparative_analysis_alpha_p_0.05.png"), dpi=300)

def plot_optimal_parameters_comparison(p_min=0, p_max=0.4, num_points=40, s_max=100):
    prevalence_range = np.linspace(p_min, p_max, num_points)
    
    plt.figure(figsize=(12, 8))
    
    # Individual testing
    plt.plot(prevalence_range, [1] * len(prevalence_range), 'k:', linewidth=1.5, 
             label='T(p,r=1) Individual Testing')
    
    # Expected tests for r=2 with optimal s
    r2_tests = []
    for p in prevalence_range:
        s_opt, _ = get_optimal_s_for_given_r(p, r=2, s_max=s_max)
        tests = calculate_expected_tests(p, r=2, s=s_opt)
        r2_tests.append(tests)
    plt.plot(prevalence_range, r2_tests, 'g-', linewidth=1.5, 
             label='T(p,r=2) with optimal s')
    
    # Expected tests for r=20 with optimal s
    r20_tests = []
    for p in prevalence_range:
        s_opt, _ = get_optimal_s_for_given_r(p, r=20, s_max=s_max)
        tests = calculate_expected_tests(p, r=20, s=s_opt)
        r20_tests.append(tests)
    plt.plot(prevalence_range, r20_tests, 'b-', linewidth=1.5,
             label='T(p,r=20) with optimal s')
    
    # Optimal curve using get_optimal_parameters_doubly_constant
    opt_tests = []
    for p in prevalence_range:
        r_opt, s_opt = get_optimal_parameters_doubly_constant(p)
        tests = calculate_expected_tests(p, r=r_opt, s=s_opt)
        opt_tests.append(tests)
    plt.plot(prevalence_range, opt_tests, 'r-', linewidth=2.0, 
             label='T(p) Optimal Parameters')
    
    # Lower bound from Lemma 1
    lower_bounds = calculate_lower_bound(prevalence_range)
    plt.plot(prevalence_range, lower_bounds, 'm--', linewidth=2.0, 
             label='Lower Bound (Lemma 1)')
    
    plt.xlabel('Prevalence Rate (p)', fontsize=12)
    plt.ylabel('Expected Normalized Number of Tests', fontsize=12)
    plt.title('Comparison of Doubly Constant Group Testing Strategies', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.savefig(_fig('doubly_constant_comprehensive_comparison.png'), dpi=300)

def plot_optimal_parameters_separately(p_min=0, p_max=1.0, num_points=100):
    prevalence_range = np.linspace(p_min, p_max, num_points)
    
    r_values = []
    s_values = []
    t_values = []
    
    for p in prevalence_range:
        r_opt, s_opt = get_optimal_parameters_doubly_constant(p)
        t_opt = calculate_expected_tests(p, r_opt, s_opt)
        
        r_values.append(r_opt)
        s_values.append(s_opt)
        t_values.append(t_opt)
    
    # Optimal number of rounds (r)
    plt.figure(figsize=(10, 6))
    plt.plot(prevalence_range, r_values, 'b-', linewidth=2.5)
    plt.xlabel('Prevalence Rate (p)', fontsize=12)
    plt.ylabel('Optimal Rounds (r)', fontsize=12)
    plt.title('Optimal Number of Rounds vs. Prevalence Rate', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.savefig(_fig('optimal_rounds_vs_prevalence.png'), dpi=300)
    
    # Optimal pool size (s)
    plt.figure(figsize=(10, 6))
    plt.plot(prevalence_range, s_values, 'g-', linewidth=2.5)
    plt.xlabel('Prevalence Rate (p)', fontsize=12)
    plt.ylabel('Optimal Pool Size (s)', fontsize=12)
    plt.title('Optimal Pool Size vs. Prevalence Rate', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.savefig(_fig('optimal_pool_size_vs_prevalence.png'), dpi=300)
    
    # Expected normalized number of tests (T)
    plt.figure(figsize=(10, 6))
    plt.plot(prevalence_range, t_values, 'r-', linewidth=2.5, label='Optimal Testing')
    plt.plot(prevalence_range, [1] * len(prevalence_range), 'k--', 
             alpha=0.7, label='Individual Testing')
    plt.xlabel('Prevalence Rate (p)', fontsize=12)
    plt.ylabel('Expected Tests (T)', fontsize=12)
    plt.title('Expected Normalized Number of Tests vs. Prevalence Rate', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.savefig(_fig('expected_tests_vs_prevalence.png'), dpi=300)
    
def heterogeneity_aware_testing(population, cluster_assignments, status, prevalence_estimates, algorithm="doubly_constant"):
    clusters = {}
    for i, (sample, cluster_id, sample_status) in enumerate(zip(population, cluster_assignments, status)):
        if cluster_id not in clusters:
            clusters[cluster_id] = {"samples": [], "status": [], "indices": []}
        clusters[cluster_id]["samples"].append(sample)
        clusters[cluster_id]["status"].append(sample_status)
        clusters[cluster_id]["indices"].append(i)

    total_tests = 0
    results = {"definite_negatives": [], "tests_per_cluster": {}, "stage1_tests": 0, "stage2_tests": 0}

    for c, cluster_data in clusters.items():
        pc = prevalence_estimates[c]
        
        if algorithm == "doubly_constant":
            r, s = get_optimal_parameters_doubly_constant(pc)
            cluster_tests, cluster_dns = run_doubly_constant(
                cluster_data["samples"], cluster_data["status"], r, s)
        
        elif algorithm == "dorfman":
            s = max(2, int(1/np.sqrt(pc)))  # Optimal Dorfman pool size
            cluster_tests, cluster_dns = run_dorfman_pooling(
                cluster_data["samples"], cluster_data["status"], s)
        
        elif algorithm == "bernoulli":
            prob = min(1, 1/(len(cluster_data["samples"]) * pc))
            cluster_tests, cluster_dns = run_bernoulli_pooling(
                cluster_data["samples"], cluster_data["status"], prob)
        
        elif algorithm == "cts":
            r, s_avg = get_optimal_parameters_cts(pc)
            cluster_tests, cluster_dns = run_constant_tests_per_sample(
                cluster_data["samples"], cluster_data["status"], r, s_avg)
        
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        total_tests += cluster_tests["total"]
        
        for sample in cluster_dns:
            if sample in cluster_data["samples"]:
                sample_idx = cluster_data["samples"].index(sample)
                results["definite_negatives"].append(cluster_data["indices"][sample_idx])
                
        results["tests_per_cluster"][c] = cluster_tests
        results["stage1_tests"] += cluster_tests["stage1"]
        results["stage2_tests"] += cluster_tests["stage2"]

    results["total_tests"] = total_tests
    return results

def compare_heterogeneity_aware_algorithms(prevalence_values=[0.05, 0.1, 0.15], iterations=50, N=10000):
    heterogeneity_profiles = {
        "Low": {"prevalence": [0.035, 0.05, 0.1], "alpha": [0.6, 0.22, 0.18]},
        "Medium": {"prevalence": [0.01, 0.1, 0.4], "alpha": [0.6, 0.22, 0.18]},
        "High": {"prevalence": [0.0075, 0.15, 0.9], "alpha": [0.6, 0.29, 0.11]}
    }
    
    algorithms = ["Dorfman", "Bernoulli", "CTS", "Doubly Constant"]
    all_results = {}
    
    for p in prevalence_values:
        results = {level: {alg: [] for alg in algorithms} for level in heterogeneity_profiles.keys()}
        
        for level_name, profile in heterogeneity_profiles.items():
            adjusted_prevalence = profile["prevalence"]
            alpha_profile = profile["alpha"]
            
            for _ in range(iterations):
                population, cluster_assignments, status = simulate_heterogeneous_population(
                    N=N, 
                    clusters=3,
                    prevalence_profile=adjusted_prevalence, 
                    alpha_profile=alpha_profile
                )
                
                dorf_result = heterogeneity_aware_testing(
                    population, cluster_assignments, status, adjusted_prevalence, algorithm="dorfman")
                
                bern_result = heterogeneity_aware_testing(
                    population, cluster_assignments, status, adjusted_prevalence, algorithm="bernoulli")
                
                cts_result = heterogeneity_aware_testing(
                    population, cluster_assignments, status, adjusted_prevalence, algorithm="cts")
                
                dc_result = heterogeneity_aware_testing(
                    population, cluster_assignments, status, adjusted_prevalence, algorithm="doubly_constant")
                
                results[level_name]["Dorfman"].append(dorf_result["total_tests"])
                results[level_name]["Bernoulli"].append(bern_result["total_tests"])
                results[level_name]["CTS"].append(cts_result["total_tests"])
                results[level_name]["Doubly Constant"].append(dc_result["total_tests"])
        
        for level_name in heterogeneity_profiles:
            for alg in algorithms:
                results[level_name][alg] = np.mean(results[level_name][alg])
        
        all_results[p] = results
    
    for p in prevalence_values:
        fig, axs = plt.subplots(1, 3, figsize=(15, 6), sharey=True)
        results = all_results[p]
        
        for i, level_name in enumerate(["Low", "Medium", "High"]):
            ax = axs[i]
            data = [results[level_name][alg] for alg in algorithms]
            
            bars = ax.bar(range(len(algorithms)), data, color=['royalblue', 'orangered', 'green', 'purple'])
            
            ax.set_xticks(range(len(algorithms)))
            ax.set_xticklabels(algorithms, rotation=45, ha='right')
            ax.set_title(f"{level_name} Heterogeneity")
            
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                       f'{height:.0f}', ha='center', va='bottom')
        
        fig.suptitle(f"Heterogeneity-Aware Group Testing (p={p})", fontsize=16)
        fig.tight_layout()
        fig.subplots_adjust(top=0.85)
        axs[0].set_ylabel("Average Number of Tests")
        plt.savefig(_fig(f"heterogeneity_aware_comparison_p{p}.png"), dpi=300)
    
    return all_results

def get_optimal_parameters_doubly_constant_with_rmax(prevalence, r_max=20, max_s=100):
    # For prevalence ≥ 0.3, individual testing is optimal
    if prevalence >= 0.3:
        return 1, 1
    
    best_r = 1
    best_s = 1
    min_tests = float('inf')
    
    for r in range(1, min(r_max+1, 21)):
        for s in range(1, max_s + 1):
            if r == 1:  
                expected_tests = 1.0
            else:
                expected_tests = (r - 1) / s + prevalence + \
                               (1 - prevalence) * (1 - (1 - prevalence)**(s-1))**(r-1)
            
            if expected_tests < min_tests:
                min_tests = expected_tests
                best_r = r
                best_s = s
    
    return best_r, best_s

def calculate_heterogeneity_aware_lower_bound(prevalence_range, alpha_profile, prev_scale, s_max=20):
    lower_bounds = []
    
    for p in prevalence_range:
        prevalences = [min(0.99, p * scale) for scale in prev_scale]
        f_val = calculate_f_smax_p_alpha(prevalences, alpha_profile, s_max)
        bound1 = (1.0 / f_val) * (1.0 + np.log(f_val))
        g_val = calculate_g_smax_p_alpha(prevalences, alpha_profile, s_max)
        prevalence_sum = sum(p_c * alpha_c for p_c, alpha_c in zip(prevalences, alpha_profile))
        log_term = sum(alpha_c * np.log(1 - p_c) for p_c, alpha_c in zip(prevalences, alpha_profile))
        bound2 = prevalence_sum + (1.0 / g_val) * (log_term + np.log(g_val) + 1.0)
        lb = max(bound1, bound2)
        lower_bounds.append(lb)
    
    return lower_bounds

def calculate_f_smax_p_alpha(prevalences, alpha_profile, s_max):
    min_value = float('inf')
    N = 1000  
    
    for w in range(2, s_max + 1):
        valid_partitions = generate_valid_partitions(w, len(prevalences), alpha_profile, N)
        
        for partition in valid_partitions:
            product_term = 1.0
            for c, w_c in enumerate(partition):
                product_term *= (1 - prevalences[c]) ** w_c
            
            value = -w * np.log(1 - product_term)
            
            if value < min_value and value > 0:
                min_value = value
    
    return min_value if min_value < float('inf') else 1.0

def calculate_g_smax_p_alpha(prevalences, alpha_profile, s_max):
    min_value = float('inf')
    N = 1000  
    min_p = min(prevalences)
    
    for w in range(2, s_max + 1):
        valid_partitions = generate_valid_partitions(w, len(prevalences), alpha_profile, N)
        
        for partition in valid_partitions:
            sum_term = 0.0
            for c, w_c in enumerate(partition):
                if w_c > 0:
                    inner_term = 1 - (1 - prevalences[c]) ** (w_c - 1) * (1 - min_p) ** (w - w_c)
                    if inner_term > 0:
                        sum_term += w_c * np.log(inner_term)
            
            value = -sum_term
            
            if value < min_value and value > 0:
                min_value = value
    
    return min_value if min_value < float('inf') else 1.0

def generate_valid_partitions(w, num_clusters, alpha_profile, N):
    def backtrack(remaining, current_partition, cluster_idx):
        if cluster_idx == num_clusters:
            if remaining == 0:
                return [current_partition[:]]
            return []
        
        results = []
        max_samples = min(remaining, int(alpha_profile[cluster_idx] * N))
        
        for samples in range(max_samples + 1):
            current_partition[cluster_idx] = samples
            results.extend(backtrack(remaining - samples, current_partition, cluster_idx + 1))
        
        current_partition[cluster_idx] = 0
        return results
    
    if num_clusters == 3:
        partitions = []
        alpha_limits = [min(w, int(alpha * N)) for alpha in alpha_profile]
        
        for w1 in range(min(w, alpha_limits[0]) + 1):
            for w2 in range(min(w - w1, alpha_limits[1]) + 1):
                w3 = w - w1 - w2
                if 0 <= w3 <= alpha_limits[2]:
                    partitions.append([w1, w2, w3])
        
        return partitions
    else:
        return backtrack(w, [0] * num_clusters, 0)

def plot_heterogeneity_aware_bounds(p_min=0, p_max=0.25, num_points=30):
    prevalence_range = np.linspace(p_min, p_max, num_points)
    heterogeneity_profiles = {
        "Medium": {
            "prev_scale": [0.1, 1, 4], 
            "alpha": [0.6, 0.22, 0.18]
        }
    }
    
    plt.figure(figsize=(12, 8))
    rmax_values = [2, 4, 6, 8, 10]
    colors = ['blue', 'green', 'orange', 'red', 'purple']
    
    for i, r_max in enumerate(rmax_values):
        results = []
        for p in prevalence_range:
            profile = heterogeneity_profiles["Medium"]
            prev_actual = [p * scale for scale in profile["prev_scale"]]
            alpha = profile["alpha"]
            prev_actual = [min(0.99, max(0.001, prev)) for prev in prev_actual]
            expected_tests = 0
            
            for j in range(len(prev_actual)):
                cluster_prev = prev_actual[j]
                cluster_alpha = alpha[j]
                
                r_opt, s_opt = get_optimal_parameters_doubly_constant_with_rmax(cluster_prev, r_max)
                cluster_tests = calculate_expected_tests(cluster_prev, r_opt, s_opt)
                expected_tests += cluster_alpha * cluster_tests
            
            results.append(expected_tests)
        
        plt.plot(prevalence_range, results, color=colors[i], linestyle='-', linewidth=2, 
                 label=f'r_max = {r_max}')
    
    profile = heterogeneity_profiles["Medium"]
    theorem_bounds = calculate_heterogeneity_aware_lower_bound(
        prevalence_range, profile["alpha"], profile["prev_scale"]
    )
    plt.plot(prevalence_range, theorem_bounds, 'k--', linewidth=2.5, 
             label='Heterogeneity-Aware Lower Bound (Theorem 1)')
    
    plt.xlabel('Overall Prevalence Rate (p)', fontsize=12)
    plt.ylabel('Expected Normalized Number of Tests', fontsize=12)
    plt.title('Heterogeneity-Aware Testing with Theoretical Lower Bound', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.savefig(_fig('heterogeneity_aware_with_bounds.png'), dpi=300)

def calculate_f_function(prevalences, alpha_profile, s_max=20, N=1000):
    min_value = float('inf')
    
    for w in range(2, s_max + 1):
        valid_partitions = []
        
        if len(prevalences) == 3:
            for w1 in range(min(w+1, int(alpha_profile[0]*N)+1)):
                for w2 in range(min(w-w1+1, int(alpha_profile[1]*N)+1)):
                    w3 = w - w1 - w2
                    if 0 <= w3 <= int(alpha_profile[2]*N):
                        valid_partitions.append([w1, w2, w3])
        
        for partition in valid_partitions:
            product = 1.0
            for c, w_c in enumerate(partition):
                if w_c > 0:
                    product *= (1 - prevalences[c]) ** w_c
            
            if product >= 0.9999:
                continue
                
            value = w * np.log(1 - product)
            
            if value < min_value:
                min_value = value
    
    return -min_value if min_value < float('inf') else 1.0

def calculate_g_function(prevalences, alpha_profile, s_max=20, N=1000):
    min_value = float('inf')
    min_p = min(prevalences)
    
    for w in range(2, s_max + 1):
        valid_partitions = []
        
        if len(prevalences) == 3:
            for w1 in range(min(w+1, int(alpha_profile[0]*N)+1)):
                for w2 in range(min(w-w1+1, int(alpha_profile[1]*N)+1)):
                    w3 = w - w1 - w2
                    if 0 <= w3 <= int(alpha_profile[2]*N):
                        valid_partitions.append([w1, w2, w3])
        
        for partition in valid_partitions:
            sum_term = 0.0
            valid = True
            
            for c, w_c in enumerate(partition):
                if w_c > 0:
                    inner = 1 - (1-prevalences[c])**(w_c-1) * (1-min_p)**(w-w_c)
                    
                    if inner <= 0.0001: 
                        valid = False
                        break
                        
                    sum_term += w_c * np.log(inner)
            
            if not valid:
                continue
                
            value = sum_term
            
            if value < min_value:
                min_value = value
    
    return -min_value if min_value < float('inf') else 1.0

def calculate_heterogeneity_lower_bound(prevalences, alpha_profile, s_max=20):
    f_val = calculate_f_function(prevalences, alpha_profile, s_max)
    bound1 = (1.0 / f_val) * (1.0 + np.log(f_val))
    g_val = calculate_g_function(prevalences, alpha_profile, s_max)
    weighted_prev_sum = sum(p_c * alpha_c for p_c, alpha_c in zip(prevalences, alpha_profile))
    log_term = sum(alpha_c * np.log(1.0 - p_c) for p_c, alpha_c in zip(prevalences, alpha_profile))
    bound2 = weighted_prev_sum + (1.0 / g_val) * (log_term + np.log(g_val) + 1.0)
    
    return max(bound1, bound2)

def plot_heterogeneity_lower_bounds(p_min=0, p_max=0.25, num_points=30):
    prevalence_range = np.linspace(p_min, p_max, num_points)
   
    heterogeneity_profile = {
        "prev_scale": [0.1, 1, 4],  
        "alpha": [0.6, 0.22, 0.18]
    }
    
    lower_bounds = []
    for p in prevalence_range:
        prev_actual = [min(0.99, max(0.001, p * scale)) for scale in heterogeneity_profile["prev_scale"]]
        lb = calculate_heterogeneity_lower_bound(prev_actual, heterogeneity_profile["alpha"])
        lower_bounds.append(lb)
    
    plt.figure(figsize=(10, 6))
    plt.plot(prevalence_range, lower_bounds, 'k--', linewidth=2, 
             label='Heterogeneity-Aware Lower Bound (Theorem 1)')
    
    plt.xlabel('Overall Prevalence Rate (p)', fontsize=12)
    plt.ylabel('Lower Bound on Tests', fontsize=12)
    plt.title('Heterogeneity-Aware Testing Lower Bound', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.savefig(_fig("heterogeneity_lower_bounds.png"), dpi=300)
    
    return prevalence_range, lower_bounds
    
def plot_heterogeneity_rmax_comparison(p_min=0, p_max=0.25, num_points=30):
    prevalence_range = np.linspace(p_min, p_max, num_points)
    
    heterogeneity_profile = {
        "prev_scale": [0.1, 1, 4], 
        "alpha": [0.6, 0.22, 0.18]
    }
    
    rmax_values = [2, 4, 6, 8, 10]
    colors = ['blue', 'green', 'orange', 'red', 'purple']
    
    plt.figure(figsize=(12, 8))
    for i, r_max in enumerate(rmax_values):
        results = []
        for p in prevalence_range:
            prev_actual = [min(0.99, max(0.001, p * scale)) for scale in heterogeneity_profile["prev_scale"]]
            alpha = heterogeneity_profile["alpha"]
            expected_tests = 0
            
            for j in range(len(prev_actual)):
                cluster_prev = prev_actual[j]
                cluster_alpha = alpha[j]
                
                r_opt, s_opt = get_optimal_parameters_doubly_constant_with_rmax(cluster_prev, r_max)
                cluster_tests = calculate_expected_tests(cluster_prev, r_opt, s_opt)
                expected_tests += cluster_alpha * cluster_tests
            
            results.append(expected_tests)
        
        plt.plot(prevalence_range, results, color=colors[i], linestyle='-', linewidth=2, 
                 label=f'r_max = {r_max}')
    
    lower_bounds = []
    for p in prevalence_range:
        prev_actual = [min(0.99, max(0.001, p * scale)) for scale in heterogeneity_profile["prev_scale"]]
        lb = calculate_heterogeneity_lower_bound(prev_actual, heterogeneity_profile["alpha"])
        lower_bounds.append(lb)
    
    plt.plot(prevalence_range, lower_bounds, 'k--', linewidth=2.5, 
             label='Heterogeneity-Aware Lower Bound (Theorem 1)')
    
    plt.plot(prevalence_range, [1] * len(prevalence_range), 'k:', linewidth=1.5, 
             label='Individual Testing')
    
    plt.xlabel('Overall Prevalence Rate (p)', fontsize=12)
    plt.ylabel('Expected Normalized Number of Tests', fontsize=12)
    plt.title('Medium Heterogeneity-Aware Testing with Various r_max Values', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.savefig(_fig('rmax_comparison_medium_heterogeneity.png'), dpi=300)

def plot_heterogeneity_comparison(p_min=0, p_max=0.5, num_points=20):
    prevalence_range = np.linspace(p_min, p_max, num_points)
    
    heterogeneity_profiles = {
        "Low": {
            "prev_scale": [0.7, 1, 2],  
            "alpha": [0.6, 0.22, 0.18]
        },
        "Medium": {
            "prev_scale": [0.1, 1, 4],
            "alpha": [0.6, 0.22, 0.18]
        },
        "High": {
            "prev_scale": [0.05, 1, 6],
            "alpha": [0.6, 0.29, 0.11]
        }
    }
    
    results = {
        "unaware": [],
        "low_hetero": [],
        "low_bound": [],
        "med_hetero": [],
        "med_bound": [],
        "high_hetero": [],
        "high_bound": []
    }
    
    for p in prevalence_range:
        r, s = get_optimal_parameters_doubly_constant(p)
        unaware_tests = calculate_expected_tests(p, r, s)
        results["unaware"].append(unaware_tests)
        
        for profile_name, profile in heterogeneity_profiles.items():
            prev_actual = [min(0.99, max(0.001, p * scale)) for scale in profile["prev_scale"]]
            alpha = profile["alpha"]
            expected_tests = 0
        
            for i in range(len(prev_actual)):
                cluster_prev = prev_actual[i]
                cluster_alpha = alpha[i]
                
                r_opt, s_opt = get_optimal_parameters_doubly_constant(cluster_prev)
                cluster_tests = calculate_expected_tests(cluster_prev, r_opt, s_opt)
                expected_tests += cluster_alpha * cluster_tests
            
            lower_bound_value = calculate_heterogeneity_lower_bound(prev_actual, alpha)
            
            if profile_name == "Low":
                results["low_hetero"].append(expected_tests)
                results["low_bound"].append(lower_bound_value)
            elif profile_name == "Medium":
                results["med_hetero"].append(expected_tests)
                results["med_bound"].append(lower_bound_value)
            else:  
                results["high_hetero"].append(expected_tests)
                results["high_bound"].append(lower_bound_value)
    
    plt.figure(figsize=(12, 8))
    
    plt.plot(prevalence_range, results["unaware"], 'k-', linewidth=2, 
             label='Heterogeneity-Unaware')
    
    plt.plot(prevalence_range, results["low_hetero"], 'b-', linewidth=2, 
             label='Low Heterogeneity')
    plt.plot(prevalence_range, results["low_bound"], 'b--', linewidth=1.5, 
             label='Low Heterogeneity Lower Bound')
    
    plt.plot(prevalence_range, results["med_hetero"], 'g-', linewidth=2, 
             label='Medium Heterogeneity')
    plt.plot(prevalence_range, results["med_bound"], 'g--', linewidth=1.5, 
             label='Medium Heterogeneity Lower Bound')
    
    plt.plot(prevalence_range, results["high_hetero"], 'r-', linewidth=2, 
             label='High Heterogeneity')
    plt.plot(prevalence_range, results["high_bound"], 'r--', linewidth=1.5, 
             label='High Heterogeneity Lower Bound')
   
    plt.plot(prevalence_range, [1] * len(prevalence_range), 'k:', linewidth=1.5, 
             label='Individual Testing')
    
    plt.xlabel('Overall Prevalence Rate (p)', fontsize=12)
    plt.ylabel('Expected Normalized Number of Tests', fontsize=12)
    plt.title('Heterogeneity-Aware vs. Unaware Group Testing Performance', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.savefig(_fig('heterogeneity_comparison.png'), dpi=300)
    
    return results

def plot_heterogeneity_smax_comparison(p_min=0, p_max=0.25, num_points=30):
    prevalence_range = np.linspace(p_min, p_max, num_points)
    heterogeneity_profile = {
        "prev_scale": [0.1, 1, 4],  
        "alpha": [0.6, 0.22, 0.18]
    }
    
    smax_values = [16, 32, 100]  
    colors = ['blue', 'green', 'red']
    labels = ['smax = 16', 'smax = 32', 'smax = ∞']
    
    plt.figure(figsize=(12, 8))
    for i, smax in enumerate(smax_values):
        results = []
        lower_bounds = []
        
        for p in prevalence_range:
            prev_actual = [min(0.99, max(0.001, p * scale)) for scale in heterogeneity_profile["prev_scale"]]
            alpha = heterogeneity_profile["alpha"]
            expected_tests = 0
            
            for j in range(len(prev_actual)):
                cluster_prev = prev_actual[j]
                cluster_alpha = alpha[j]
            
                r_opt, s_opt = get_optimal_parameters_doubly_constant(cluster_prev, max_s=smax)
                cluster_tests = calculate_expected_tests(cluster_prev, r_opt, s_opt)
                expected_tests += cluster_alpha * cluster_tests
            
            results.append(expected_tests)
            lb = calculate_heterogeneity_lower_bound(prev_actual, alpha, s_max=smax)
            lower_bounds.append(lb)
        
        plt.plot(prevalence_range, results, color=colors[i], linestyle='-', linewidth=2, 
                 label=f'{labels[i]} Performance')
    
        plt.plot(prevalence_range, lower_bounds, color=colors[i], linestyle='--', linewidth=1.5, 
                 label=f'{labels[i]} Lower Bound')
    
    plt.plot(prevalence_range, [1] * len(prevalence_range), 'k:', linewidth=1.5, 
             label='Individual Testing')
    
    plt.xlabel('Overall Prevalence Rate (p)', fontsize=12)
    plt.ylabel('Expected Normalized Number of Tests', fontsize=12)
    plt.title('Effect of Maximum Pool Size (smax) on Heterogeneity-Aware Testing', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.savefig(_fig('smax_comparison_heterogeneity.png'), dpi=300)

def analyze_prevalence_estimation(estimated_p_values, true_p_values):
    heterogeneity_profile = {
        "prev_scale": [0.05, 1, 6],    
        "alpha": [0.6, 0.29, 0.11]      
    }
    
    results_matrix = np.zeros((len(estimated_p_values), len(true_p_values)))
    
    for i, est_p in enumerate(estimated_p_values):
        cluster_params = []
        
        for scale in heterogeneity_profile["prev_scale"]:
            cluster_est_p = min(0.99, max(0.001, est_p * scale))
            r_opt, s_opt = get_optimal_parameters_doubly_constant(cluster_est_p)
            cluster_params.append((r_opt, s_opt))
        
        for j, true_p in enumerate(true_p_values):
            true_cluster_p = [min(0.99, max(0.001, true_p * scale)) 
                              for scale in heterogeneity_profile["prev_scale"]]
            
            expected_tests = 0
            
            for k, (r, s) in enumerate(cluster_params):
                cluster_true_p = true_cluster_p[k]
                cluster_alpha = heterogeneity_profile["alpha"][k]
                cluster_tests = calculate_expected_tests(cluster_true_p, r, s)
                expected_tests += cluster_alpha * cluster_tests
            
            results_matrix[i, j] = expected_tests
    
    return results_matrix

if __name__ == "__main__":
    results = run_comparative_analysis()
    plot_comparative_results(results)
    results, prevalence_range = compare_group_testing_algorithms(
        N=1000,  
        prevalence_range=np.linspace(0.01, 0.25, 8),
        iterations=5
    )
    plot_optimal_parameters_comparison(p_min=1e-6, p_max=0.4)
    plot_optimal_comparison_separate()
    plot_optimal_parameters_separately()
    results = compare_heterogeneity_aware_algorithms()
    plot_heterogeneity_comparison()
    plot_heterogeneity_rmax_comparison()
    plot_heterogeneity_smax_comparison()
    plot_heterogeneity_lower_bounds()

    p_values = [0.05, 0.06, 0.07, 0.08]
    results_matrix = analyze_prevalence_estimation(p_values, p_values)
    print("Effect of Prevalence Estimation on Expected Normalized Tests")
    print("High Heterogeneity Profile: [0.05p, p, 6p] with distribution [0.6, 0.29, 0.11]\n")
    print(f"Est. p \\ True p".ljust(12), end="")
    # print(f"{'Est. p \\ True p':<12}", end="")
    for p in p_values:
        print(f"{p:.2f}      ", end="")
    print()
    for i, est_p in enumerate(p_values):
        print(f"Est. p \\ True p".ljust(12), end="")
        # print(f"{est_p:<12.2f}", end="")
        for j in range(len(p_values)):
            print(f"{results_matrix[i,j]:.6f}  ", end="")
        print()