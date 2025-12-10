import math
import operator
from dataclasses import dataclass
from typing import Any, Dict, Union, List

# Define the supported operators
OPS = {
    '+': operator.add,
    '-': operator.sub,
    '*': operator.mul,
    '/': operator.truediv,
    '>': operator.gt,
    '<': operator.lt,
    '>=': operator.ge,
    '<=': operator.le,
}

UNARY_OPS = {
    '-': operator.neg,
}

import autodiff

def polymorphic_sqrt(x):
    if isinstance(x, autodiff.Var):
        return autodiff.sqrt(x)
    return math.sqrt(x)

def polymorphic_exp(x):
    if isinstance(x, autodiff.Var):
        return autodiff.exp(x)
    return math.exp(x)

def polymorphic_log(x):
    if isinstance(x, autodiff.Var):
        return autodiff.log(x)
    return math.log(x)

FUNCS = {
    'sqrt': polymorphic_sqrt,
    'exp': polymorphic_exp,
    'log': polymorphic_log,
}

class Expr:
    pass

@dataclass
class Literal(Expr):
    value: float

@dataclass
class Var(Expr):
    name: str

@dataclass
class BinOp(Expr):
    op: str
    left: Expr
    right: Expr

@dataclass
class UnaryOp(Expr):
    op: str
    expr: Expr

@dataclass
class Call(Expr):
    func: str
    args: List[Expr]

def eval_expr(expr: Expr, env: Dict[str, float]) -> float:
    if isinstance(expr, Literal):
        return expr.value
    elif isinstance(expr, Var):
        if expr.name not in env:
            raise ValueError(f"Variable '{expr.name}' not found in environment.")
        return env[expr.name]
    elif isinstance(expr, BinOp):
        left_val = eval_expr(expr.left, env)
        right_val = eval_expr(expr.right, env)
        if expr.op not in OPS:
            raise ValueError(f"Unknown binary operator: {expr.op}")
        return OPS[expr.op](left_val, right_val)
    elif isinstance(expr, UnaryOp):
        val = eval_expr(expr.expr, env)
        if expr.op not in UNARY_OPS:
            raise ValueError(f"Unknown unary operator: {expr.op}")
        return UNARY_OPS[expr.op](val)
    elif isinstance(expr, Call):
        if expr.func not in FUNCS:
            raise ValueError(f"Unknown function: {expr.func}")
        args_val = [eval_expr(arg, env) for arg in expr.args]
        return FUNCS[expr.func](*args_val)
    else:
        raise TypeError(f"Unknown expression type: {type(expr)}")
