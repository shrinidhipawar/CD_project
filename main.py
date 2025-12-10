import argparse
import sys
import random
from ast_ir import Var, BinOp, UnaryOp, Call, Literal
from dsl import parse_program
from optimize import optimize_program
from transforms import make_elbo_term, adev_transform
from interpreter import run_adev_program

def get_params_from_ast(expr):
    params = set()
    if isinstance(expr, Var):
        params.add(expr.name)
    elif isinstance(expr, BinOp):
        params.update(get_params_from_ast(expr.left))
        params.update(get_params_from_ast(expr.right))
    elif isinstance(expr, UnaryOp):
        params.update(get_params_from_ast(expr.expr))
    elif isinstance(expr, Call):
        for arg in expr.args:
            params.update(get_params_from_ast(arg))
    return params

def extract_guide_params(ir):
    params = set()
    for stmt in ir.guide.stmts:
        for arg in stmt.args:
            params.update(get_params_from_ast(arg))
    return params

def main():
    parser = argparse.ArgumentParser(description='Probabilistic Programming with structural ADEV (PLDI 2024)')
    parser.add_argument('file', help='The .prob file to run')
    parser.add_argument('--samples', type=int, default=100, help='Samples per step')
    parser.add_argument('--steps', type=int, default=500, help='Optimization steps')
    parser.add_argument('--lr', type=float, default=0.05, help='Learning rate')
    
    args, unknown = parser.parse_known_args()

    # Parse initial params overrides
    cli_params = {}
    i = 0
    while i < len(unknown):
        arg = unknown[i]
        if arg.startswith('--'):
            key = arg[2:]
            if i + 1 < len(unknown):
                try:
                    val = float(unknown[i+1])
                    cli_params[key] = val
                    i += 2
                    continue
                except ValueError:
                    pass
        i += 1

    with open(args.file, 'r') as f:
        source = f.read()

    # 1. Parse & Optimize
    ir = parse_program(source)
    ir = optimize_program(ir)

    print("=== Program Compile ===")
    print("Generating ELBO Objective Term...")
    elbo_term = make_elbo_term(ir)
    print("Applying ADEV Transformation (Auto-Deriving Gradient Estimator)...")
    adev_term = adev_transform(elbo_term)

    # 2. Init Params
    discovered_params = extract_guide_params(ir)
    guide_params = {}
    for p in discovered_params:
        if p in cli_params:
            guide_params[p] = cli_params[p]
        else:
            if p.startswith('s'):
                guide_params[p] = 1.0
            elif p.startswith('p'):
                guide_params[p] = 0.5
            else:
                guide_params[p] = 0.0

    print(f"\nInitial Params: {guide_params}")

    # 3. Training Loop
    print(f"\n=== ADEV Optimization (Steps={args.steps}, LR={args.lr}) ===")
    print(f"{'Step':<10} {'ELBO':<15} {'ADEV Grad Norm':<15}")
    
    for step in range(args.steps):
        
        # Monte Carlo Estimation
        total_elbo = 0.0
        total_grads = {k: 0.0 for k in guide_params}
        
        for _ in range(args.samples):
            elbo_sample, grads_sample = run_adev_program(adev_term, guide_params)
            total_elbo += elbo_sample
            for k, g in grads_sample.items():
                total_grads[k] += g
                
        # Average
        elbo = total_elbo / args.samples
        avg_grads = {k: v / args.samples for k, v in total_grads.items()}
        
        # Update Params (SGD)
        grad_norm = 0.0
        for k, g in avg_grads.items():
            guide_params[k] += args.lr * g
            grad_norm += g**2
            
            # Simple Constraint (Sigma > 0)
            if k.startswith('s') and guide_params[k] <= 0:
                 guide_params[k] = 0.01
            
            # Probability Constraint (0 < p < 1)
            if k.startswith('p'):
                if guide_params[k] <= 0: guide_params[k] = 0.01
                if guide_params[k] >= 1: guide_params[k] = 0.99
                 
        grad_norm = grad_norm ** 0.5

        if step % 50 == 0 or step == args.steps - 1:
            print(f"{step:<10} {elbo:<15.4f} {grad_norm:<15.4f}")

    print("\n=== Final Results ===")
    print(f"Final ELBO: {elbo:.4f}")
    print("Final Params:")
    for k, v in guide_params.items():
        print(f"  {k} = {v:.4f}")
    print("\nNOTE: Gradients were computed using the structural ADEV compiler pipeline.")

if __name__ == '__main__':
    main()
