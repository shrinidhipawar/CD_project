from typing import List
from adev_ir import *
from gen_ir import ProgramIR, LatentStmt, LetStmt, ObserveStmt
from ast_ir import Literal, Var

def sim_transform(ir: ProgramIR) -> Term:
    # Generates a term that returns a Trace (which we'll represent as a Dict in the interpreter)
    # Trace construction logic is implicit in the Interpreter state for simplicity here,
    # OR we make it explicit. Let's rely on the environment/interpreter to track the "active trace" being built.
    
    # Actually, simpler: Sim returns the trace object.
    
    def chain(stmts, idx):
        if idx >= len(stmts):
            return Ret(Literal(0)) # Return dummy, trace is side-effect or we return Env?
        
        stmt = stmts[idx]
        if isinstance(stmt, LatentStmt):
            # x <- Sample(...)
            return Bind(
                Sample(stmt.dist_type, stmt.args, stmt.name),
                stmt.name,
                chain(stmts, idx+1)
            )
        elif isinstance(stmt, LetStmt):
            return Let(stmt.name, stmt.expr, chain(stmts, idx+1))
        elif isinstance(stmt, ObserveStmt):
            return chain(stmts, idx+1) # Ignore observe in Sim
            
    # We chain guide then model latents (sampling from prior if not in guide? No, Guide covers latents)
    # Sim q: run guide.
    return chain(ir.guide.stmts, 0)

def density_transform(ir: ProgramIR) -> Term:
    # Generates a term that computes log_p - log_q
    # Assumes 'trace' is available or we replay values?
    # Actually density takes a Trace. The interpreter needs to provide values from the trace for Sample sites.
    
    def chain(stmts, idx, mode='model'):
        if idx >= len(stmts):
            return Ret(Literal(0.0))
        
        stmt = stmts[idx]
        if isinstance(stmt, LatentStmt):
            # Score( logprob(x, dist) )
            # In density mode, Sample terms become Score terms of their density
            # We assume 'x' is bound in the environment (from trace)
            
            # The ADEV paper uses 'density' macro which splits the trace.
            # Here we assume the interpreter handles "Sample" in density mode by looking up the value 
            # and executing "Score".
            
            # Use specific Score term? 
            # Let's keep it as Sample, but the Interpreter Mode determines behavior?
            # No, transformation should be explicit.
            
            # We explicitly compute the logprob and Score it.
            # But we need the value 'x'. 
            # Let's assume the environment has 'x' loaded from trace before execution?
            # Or we look it up.
            
            return Bind(
                Score(Literal(0.0)), # Placeholder: Score(LogPdf(x, ...))
                                     # Actual logic requires constructing the LogPdf expr
                "_",
                chain(stmts, idx+1, mode)
            )
            
        elif isinstance(stmt, ObserveStmt):
             # Score(LogPdf(val, ...))
             return Bind(
                 Score(Literal(0.0)),
                 "_",
                 chain(stmts, idx+1, mode)
             )
        else:
             return chain(stmts, idx+1, mode)

    # This is getting complicated to metaprogram correctly without a richer IR for Expr.
    # To keep it effectively "Compiled", let's make the Interpreter smarter about the "Mode".
    # So `sim` produces `Sample` terms. `density` produces `Score` terms?
    
    # Let's pivot: The ADEV transform operates on the Objective.
    # The Objective is: `sim_q >>= (\trace. log_p(trace) - log_q(trace))`
    
    # We can represent `log_prob` computation as a Term.
    pass 

# Revised Strategy:
# 1. compile_sim returns a Term that executes the Guide (Sampling). 
#    It produces a Trace.
# 2. compile_objective returns a Term that:
#    a. Executes Sim (getting trace).
#    b. Replays Guide on trace (computing log_q).
#    c. Replays Model on trace (computing log_p).
#    d. Returns (log_p - log_q).

def adev_transform(term: Term) -> Term:
    """
    Transforms an ADEV Objective (Expectation) into a Gradient Estimator Term.
    
    Rule:
    adev { E[m] } -> m' (where m' is the gradient estimator of m)
    """
    if isinstance(term, Expectation):
        # The core rule: transform the body
        return adev_transform_body(term.body)
        
    # If not an expectation, maybe it's already a term we want to differentiate directly?
    # Paper implies adev acts on Expectation. 
    return adev_transform_body(term)

def adev_transform_body(term: Term) -> Term:
    if isinstance(term, Ret):
        return term
        
    if isinstance(term, Bind):
        op = term.op
        if isinstance(op, Sample):
            if op.dist_type == 'Normal':
                new_op = AdevReparam(op.dist_type, op.args, op.site_name)
            elif op.dist_type == 'Bernoulli':
                new_op = AdevScore(op.dist_type, op.args, op.site_name)
            else:
                new_op = op 
        else:
            new_op = op
            
        return Bind(new_op, term.name, adev_transform_body(term.body))
        
    if isinstance(term, Let):
        return Let(term.name, term.expr, adev_transform_body(term.body))
        
    return term

def make_elbo_term(ir: ProgramIR) -> Term:
    # ELBO = E[ log P - log Q ]
    # We construct the term M = (Run Guide; Score -logQ; Run Model; Score logP)
    # Then we return Expectation(M)
    
    def chain_guide(idx):
        if idx >= len(ir.guide.stmts):
            return chain_model(0)
        
        stmt = ir.guide.stmts[idx]
        return Bind(
            Sample(stmt.dist_type, stmt.args, stmt.name),
            stmt.name,
            Bind(
                Score(Var("log_q_" + stmt.name)), # Implicitly computed
                "_",
                chain_guide(idx+1)
            )
        )

    def chain_model(idx):
        if idx >= len(ir.model.stmts):
            return Ret(Literal(0.0))
            
        stmt = ir.model.stmts[idx]
        if isinstance(stmt, LatentStmt):
            return Bind(
                Prim("log_pdf", [Literal(stmt.dist_type), Var(stmt.name)] + stmt.args),
                "lp_" + stmt.name,
                Bind(
                    Score(Var("lp_" + stmt.name)),
                    "_",
                    chain_model(idx+1)
                )
            )
        elif isinstance(stmt, ObserveStmt):
             return Bind(
                Prim("log_pdf", [Literal(stmt.dist_type), Literal(stmt.observed_val)] + stmt.args),
                "lp_" + stmt.name,
                Bind(
                    Score(Var("lp_" + stmt.name)),
                    "_",
                    chain_model(idx+1)
                )
            )
        elif isinstance(stmt, LetStmt):
            return Let(stmt.name, stmt.expr, chain_model(idx+1))
            
        return chain_model(idx+1)

    # Return Expectation of the trace-generating and scoring program
    return Expectation(chain_guide(0))
