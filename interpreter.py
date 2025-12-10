from typing import Dict, Any, List, Tuple
from adev_ir import *
from ast_ir import eval_expr, Var, Literal
import autodiff
import math
import random

# Reuse logic from sim_density but adapted for the interpreter
def gaussian_log_pdf(x, mu, sigma):
    # Same polymorphic logic
    if isinstance(sigma, autodiff.Var) or isinstance(x, autodiff.Var) or isinstance(mu, autodiff.Var):
        x = autodiff.ensure_var(x)
        mu = autodiff.ensure_var(mu)
        sigma = autodiff.ensure_var(sigma)
        return -0.5 * math.log(2 * math.pi) - autodiff.log(sigma) - 0.5 * ((x - mu) / sigma) ** 2
    else:
        return -0.5 * math.log(2 * math.pi) - math.log(sigma) - 0.5 * ((x - mu) / sigma) ** 2

def bernoulli_log_pmf(k, p):
    if isinstance(p, autodiff.Var) or isinstance(k, autodiff.Var):
        p = autodiff.ensure_var(p)
        k = autodiff.ensure_var(k)
        return k * autodiff.log(p) + (1 - k) * autodiff.log(1 - p)
    else:
         return k * math.log(p) + (1 - k) * math.log(1 - p)

class Context:
    def __init__(self):
        self.log_p_accum = 0.0
        self.log_q_accum = 0.0 # Track log_q for score terms if needed
        self.score_terms = [] # List of (log_q_term) for reinforce
        
def eval_term(term: Term, env: Dict[str, Any], ctx: Context) -> Any:
    if isinstance(term, Ret):
        return eval_expr(term.expr, env)
        
    elif isinstance(term, Bind):
        # x <- op
        val = eval_term(term.op, env, ctx)
        # bind x
        new_env = env.copy()
        new_env[term.name] = val
        return eval_term(term.body, new_env, ctx)
        
    elif isinstance(term, Let):
        val = eval_expr(term.expr, env)
        new_env = env.copy()
        new_env[term.name] = val
        return eval_term(term.body, new_env, ctx)
        
    elif isinstance(term, Sample):
        # Standard Sampling (Forward Pass / Sim Mode)
        args_val = [eval_expr(arg, env) for arg in term.args]
        if term.dist_type == 'Normal':
            mu, sigma = args_val
            return random.gauss(mu, sigma)
        elif term.dist_type == 'Bernoulli':
            p = args_val[0]
            return 1.0 if random.random() < p else 0.0
        else:
             raise ValueError(f"Unknown dist: {term.dist_type}")
             
    elif isinstance(term, Expectation):
        # Interpret Expectation as a single sample for MC estimation
        # (Since main.py handles the K loop)
        return eval_term(term.body, env, ctx)

    elif isinstance(term, AdevReparam):
        # ADEV Gradient Execution for Reparam
        # x = mu + sigma * eps
        args_val = [eval_expr(arg, env) for arg in term.args]
        mu, sigma = args_val
        epsilon = random.gauss(0, 1)
        x_ad = mu + sigma * epsilon
        
        # We also compute and track log_q for ELBO metric and Score terms implicitly
        # (Though Reparam doesn't need Score term, we need log_q for ELBO value)
        log_q = gaussian_log_pdf(x_ad, mu, sigma)
        
        # In make_elbo_term, we emitted Score(-log_q).
        # We need to make sure that Variable matches this.
        # But we haven't bound it to a name accessible by the explicit Score(-logq) term?
        # make_elbo_term uses "log_q_" + name. 
        # So we should bind it in the env!
        env["log_q_" + term.site_name] = log_q
        
        return x_ad
        
    elif isinstance(term, AdevScore):
        args_val = [eval_expr(arg, env) for arg in term.args]
        p = args_val[0]
        x_val = 1.0 if random.random() < (p.val if isinstance(p, autodiff.Var) else p) else 0.0
        x_ad = autodiff.Var(x_val) 
        
        log_q = bernoulli_log_pmf(x_ad, p)
        
        # Bind for ELBO Score(-logq)
        env["log_q_" + term.site_name] = log_q
        
        # Add to score terms accumulator (for Reinforce)
        # Note: AdevScore implies we need Reinforce term.
        ctx.score_terms.append(log_q)
        
        return x_ad
        
    elif isinstance(term, Sample):
        # Standard Sample (for untransformed execution)
        args_val = [eval_expr(arg, env) for arg in term.args]
        if term.dist_type == 'Normal':
            mu, sigma = args_val
            val = random.gauss(mu, sigma)
            log_q = gaussian_log_pdf(val, mu, sigma)
        elif term.dist_type == 'Bernoulli':
            p = args_val[0]
            val = 1.0 if random.random() < p else 0.0
            log_q = bernoulli_log_pmf(val, p)
        else:
             raise ValueError(f"Unknown dist: {term.dist_type}")
             
        # Bind log_q for manual scoring matching
        env["log_q_" + term.site_name] = log_q
        return val
        
    elif isinstance(term, Prim):
        if term.op == 'log_pdf':
             # Args: [dist_type, val, ...dist_args]
             args_val = [eval_expr(arg, env) for arg in term.args]
             dist_type = args_val[0] # Literal
             val = args_val[1]
             dist_args = args_val[2:]
             
             if dist_type == 'Normal':
                 return gaussian_log_pdf(val, dist_args[0], dist_args[1])
             elif dist_type == 'Bernoulli':
                 return bernoulli_log_pmf(val, dist_args[0])
        else:
             raise ValueError(f"Unknown Prim: {term.op}")
             
    elif isinstance(term, Score):
        val = eval_expr(term.expr, env)
        ctx.log_p_accum += val # We assume Score is used for log_p accumulation in this ELBO construction
        return 0.0
        
    return 0.0

def run_adev_program(term: Term, guide_params: Dict[str, float]) -> Tuple[float, Dict[str, float]]:
    # 1. Setup AD
    autodiff.reset_tape()
    ad_params = {k: autodiff.Var(v, name=k) for k, v in guide_params.items()}
    
    # 2. Run Interpreter
    ctx = Context()
    env = ad_params.copy() # Bind parameters
    
    # Result of ELBO term usually is 0, side effects are in ctx
    eval_term(term, env, ctx)
    
    # 3. Construct Surrogate Objective
    # ELBO = log P - log Q
    elbo = ctx.log_p_accum - ctx.log_q_accum
    
    surrogate = elbo
    
    # Score Function Terms: (ELBO_detached) * sum(log_q_i)
    if ctx.score_terms:
        elbo_val = elbo.val if isinstance(elbo, autodiff.Var) else elbo
        for term in ctx.score_terms:
            surrogate += elbo_val * term
            
    # 4. Backward
    if isinstance(surrogate, autodiff.Var):
        surrogate.backward()
        
    grads = {k: v.grad for k, v in ad_params.items()}
    elbo_float = elbo.val if isinstance(elbo, autodiff.Var) else elbo
    
    return elbo_float, grads
