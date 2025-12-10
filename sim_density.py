import math
import random
from typing import List, Dict, Callable, Tuple
from ast_ir import eval_expr
from gen_ir import ProgramIR, LatentStmt, LetStmt, ObserveStmt
import autodiff

Trace = Dict[str, float]

def gaussian_log_pdf(x, mu, sigma):
    # Polymorphic log pdf
    if isinstance(sigma, autodiff.Var) or isinstance(x, autodiff.Var) or isinstance(mu, autodiff.Var):
        x = autodiff.ensure_var(x)
        mu = autodiff.ensure_var(mu)
        sigma = autodiff.ensure_var(sigma)
        return -0.5 * math.log(2 * math.pi) - autodiff.log(sigma) - 0.5 * ((x - mu) / sigma) ** 2
    else:
        return -0.5 * math.log(2 * math.pi) - math.log(sigma) - 0.5 * ((x - mu) / sigma) ** 2

def bernoulli_log_pmf(k, p):
    # Polymorphic log pmf
    # k is 0 or 1
    if isinstance(p, autodiff.Var) or isinstance(k, autodiff.Var):
        p = autodiff.ensure_var(p)
        k = autodiff.ensure_var(k) # Though k is usually observed/sampled discrete
        # log(p^k * (1-p)^(1-k)) = k*log(p) + (1-k)*log(1-p)
        # Avoid log(0) with clamping or assume p in (0,1)
        return k * autodiff.log(p) + (1 - k) * autodiff.log(1 - p)
    else:
        return k * math.log(p) + (1 - k) * math.log(1 - p)

def compile_sim(ir: ProgramIR) -> Callable[[Dict[str, float], int], List[Tuple[Trace, float, float]]]:
    def simulate(guide_params: Dict[str, float], K: int) -> List[Tuple[Trace, float, float]]:
        results = []
        for _ in range(K):
            trace = {}
            log_q = 0.0
            
            # Guide
            env = guide_params.copy()
            for stmt in ir.guide.stmts:
                # stmt.args is list of Expr
                args_vals = [eval_expr(arg, env) for arg in stmt.args]
                
                if stmt.dist_type == 'Normal':
                    mu, sigma = args_vals
                    val = random.gauss(mu, sigma)
                    log_q += gaussian_log_pdf(val, mu, sigma)
                elif stmt.dist_type == 'Bernoulli':
                    p = args_vals[0]
                    val = 1.0 if random.random() < p else 0.0
                    log_q += bernoulli_log_pmf(val, p)
                else:
                    raise ValueError(f"Unknown dist: {stmt.dist_type}")

                trace[stmt.name] = val
                env[stmt.name] = val
                
            # Model
            log_p = 0.0
            model_env = trace.copy()
            for stmt in ir.model.stmts:
                if isinstance(stmt, LatentStmt):
                    if stmt.name in trace:
                        val = trace[stmt.name]
                        args_vals = [eval_expr(arg, model_env) for arg in stmt.args]
                        if stmt.dist_type == 'Normal':
                            mu, sigma = args_vals
                            log_p += gaussian_log_pdf(val, mu, sigma)
                        elif stmt.dist_type == 'Bernoulli':
                            p = args_vals[0]
                            log_p += bernoulli_log_pmf(val, p)
                        else:
                             raise ValueError(f"Unknown dist: {stmt.dist_type}")
                elif isinstance(stmt, LetStmt):
                    val = eval_expr(stmt.expr, model_env)
                    model_env[stmt.name] = val
                elif isinstance(stmt, ObserveStmt):
                    args_vals = [eval_expr(arg, model_env) for arg in stmt.args]
                    val = stmt.observed_val
                    if stmt.dist_type == 'Normal':
                         mu, sigma = args_vals
                         log_p += gaussian_log_pdf(val, mu, sigma)
                    elif stmt.dist_type == 'Bernoulli':
                         p = args_vals[0]
                         log_p += bernoulli_log_pmf(val, p)
                    else:
                        raise ValueError(f"Unknown dist: {stmt.dist_type}")
            
            results.append((trace, log_p, log_q))
        return results
    return simulate

def compile_log_density(ir: ProgramIR) -> Callable[[Dict[str, float], Dict[str, float]], Tuple[float, float]]:
    # This function is used to check density of a trace, less critical for ADEV gradient generation 
    # but essential for checking correctness. Updating to match new IR.
    def density(guide_params: Dict[str, float], trace: Dict[str, float]) -> Tuple[float, float]:
        log_q = 0.0
        log_p = 0.0
        
        # Guide
        env = guide_params.copy()
        env.update(trace) 
        for stmt in ir.guide.stmts:
            if stmt.name in trace:
                val = trace[stmt.name]
                args_vals = [eval_expr(arg, env) for arg in stmt.args]
                if stmt.dist_type == 'Normal':
                    mu, sigma = args_vals
                    log_q += gaussian_log_pdf(val, mu, sigma)
                elif stmt.dist_type == 'Bernoulli':
                    p = args_vals[0]
                    log_q += bernoulli_log_pmf(val, p)
                
        # Model
        model_env = trace.copy()
        for stmt in ir.model.stmts:
            if isinstance(stmt, LatentStmt):
                if stmt.name in trace:
                    val = trace[stmt.name]
                    args_vals = [eval_expr(arg, model_env) for arg in stmt.args]
                    if stmt.dist_type == 'Normal':
                        mu, sigma = args_vals
                        log_p += gaussian_log_pdf(val, mu, sigma)
                    elif stmt.dist_type == 'Bernoulli':
                        p = args_vals[0]
                        log_p += bernoulli_log_pmf(val, p)

            elif isinstance(stmt, LetStmt):
                val = eval_expr(stmt.expr, model_env)
                model_env[stmt.name] = val
            elif isinstance(stmt, ObserveStmt):
                args_vals = [eval_expr(arg, model_env) for arg in stmt.args]
                val = stmt.observed_val
                if stmt.dist_type == 'Normal':
                    mu, sigma = args_vals
                    log_p += gaussian_log_pdf(val, mu, sigma)
                elif stmt.dist_type == 'Bernoulli':
                    p = args_vals[0]
                    log_p += bernoulli_log_pmf(val, p)
                
        return log_p, log_q
    return density

def compile_adev_gradient(ir: ProgramIR) -> Callable[[Dict[str, float], int], Dict[str, float]]:
    """
    Compiler Pass: ADEV Transformation Gradient Estimator.
    
    This function acts as the compiled artifact of the `adev` transformation applied to the ELBO objective:
    grad_phi(ELBO) = E[ adev{sim_q}(trace) ]
    
    Correspondence to PLDI 2024 "Probabilistic Programming with Programmable Variational Inference":
    1. **sim{.} (Section 4)**: 
       Implemented by `compile_sim`, which generates execution traces (Effectively `sim{model}`).
    
    2. **density{.} (Section 4)**:
       Implemented by the `gaussian_log_pdf` and `bernoulli_log_pmf` calls within the estimator, 
       representing the evaluation of `log density{model}(trace)`.
       
    3. **adev{.} (Section 5, Fig 6)**:
       This compiler pass implements the `adev` transformation rules for a subset of Gen:
       - **Reparameterization Rule**: For Normal distributions, we transform sample sites 
         using the reparameterization trick (z = mu + sigma*eps), flowing gradients pathwise.
       - **Score Function Rule**: For Discrete (Bernoulli) distributions, we apply the 
         score function estimator logic (adding `log_q * signal` terms).
       - **Objective**: The objective constructed `elbo_ad` acts as the `Let` binding in ADEV 
         where gradients from both strategies are combined.
         
    Limitation:
    This is a specialized implementation for an ELBO-only subset of the full ADEV calculus. 
    It does not support arbitrary ADEV terms or the `dom{}` domination checking transformation.
    """
    simulate = compile_sim(ir) 
    
    def adev_estimator(guide_params: Dict[str, float], K: int) -> Dict[str, float]:
        # 1. Simulate Traces 
        traces = simulate(guide_params, K)
        
        # 2. Compute Gradients per Sample
        total_grads = {k: 0.0 for k in guide_params}
        
        for trace, _, _ in traces:
            autodiff.reset_tape()
            
            ad_params = {k: autodiff.Var(v, name=k) for k, v in guide_params.items()}
            guide_env_ad = ad_params.copy()
            model_env_ad = {} 
            
            log_q_ad = 0.0
            score_function_terms = [] # List of (log_q_term) for non-reparam sites
            
            guide_env_float = guide_params.copy()
            
            # --- GUIDE PASS ---
            for stmt in ir.guide.stmts:
                # Evaluate AD params
                args_ad = [eval_expr(arg, guide_env_ad) for arg in stmt.args]
                args_float = [eval_expr(arg, guide_env_float) for arg in stmt.args]
                
                z_val = trace[stmt.name]
                
                if stmt.dist_type == 'Normal':
                    # Reparameterization Rule
                    mu_float, sigma_float = args_float
                    epsilon = (z_val - mu_float) / sigma_float
                    
                    mu_ad, sigma_ad = args_ad
                    z_ad = mu_ad + sigma_ad * epsilon # Pathwise flow
                    
                    guide_env_ad[stmt.name] = z_ad
                    model_env_ad[stmt.name] = z_ad
                    
                    log_q_ad += gaussian_log_pdf(z_ad, mu_ad, sigma_ad)
                    
                elif stmt.dist_type == 'Bernoulli':
                    # Score Function Rule
                    # z is not reparameterizable, so z_ad is constant constant w.r.t phi in the flow
                    # But we must track log_q(z|phi) for the score term
                    p_ad = args_ad[0]
                    
                    # z_ad is just the value (stop gradient implicit as it's not from params)
                    z_ad = autodiff.Var(z_val) 
                    
                    guide_env_ad[stmt.name] = z_ad
                    model_env_ad[stmt.name] = z_ad
                    
                    term = bernoulli_log_pmf(z_ad, p_ad)
                    log_q_ad += term
                    score_function_terms.append(term)
                    
                else:
                     raise ValueError(f"Unknown dist: {stmt.dist_type}")

            # --- MODEL PASS ---
            log_p_ad = 0.0
            model_env_ad.update({k: v for k, v in trace.items() if k not in model_env_ad})
            
            for stmt in ir.model.stmts:
                if isinstance(stmt, LatentStmt):
                    if stmt.name in trace:
                         z_ad = model_env_ad[stmt.name] 
                         args_ad = [eval_expr(arg, model_env_ad) for arg in stmt.args]
                         if stmt.dist_type == 'Normal':
                             log_p_ad += gaussian_log_pdf(z_ad, *args_ad)
                         elif stmt.dist_type == 'Bernoulli':
                             log_p_ad += bernoulli_log_pmf(z_ad, *args_ad)

                elif isinstance(stmt, LetStmt):
                    val_ad = eval_expr(stmt.expr, model_env_ad)
                    model_env_ad[stmt.name] = val_ad
                elif isinstance(stmt, ObserveStmt):
                    args_ad = [eval_expr(arg, model_env_ad) for arg in stmt.args]
                    val = stmt.observed_val
                    if stmt.dist_type == 'Normal':
                         log_p_ad += gaussian_log_pdf(val, *args_ad)
                    elif stmt.dist_type == 'Bernoulli':
                         log_p_ad += bernoulli_log_pmf(val, *args_ad)
            
            # --- OBJECTIVE CONSTRUCTION ---
            # ELBO = log P - log Q
            elbo_ad = log_p_ad - log_q_ad
            
            # Reparam gradients flow naturally through elbo_ad.backward() because z_ad depends on phi
            # Score Function gradients need explicit term: (log P - log Q) * grad(log Q)
            # We add: (elbo_value) * log_q_score_term
            
            surrogate_objective = elbo_ad
            
            if score_function_terms:
                elbo_val = elbo_ad.val # Detached value as signal
                for term in score_function_terms:
                    surrogate_objective += elbo_val * term
            
            surrogate_objective.backward()
            
            for k, var in ad_params.items():
                total_grads[k] += var.grad
                
        avg_grads = {k: v / K for k, v in total_grads.items()}
        return avg_grads
        
    return adev_estimator
