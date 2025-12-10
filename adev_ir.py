from dataclasses import dataclass
from typing import List, Union, Any, Dict

# Re-using AST IR for pure expressions
from ast_ir import Expr

# --- ADEV Calculus Terms ---

class Term:
    pass

@dataclass
class Ret(Term):
    expr: Expr

@dataclass
class Bind(Term):
    op: Term
    name: str # The variable name to bind the result to
    body: Term 

@dataclass
class Sample(Term):
    dist_type: str
    args: List[Expr]
    site_name: str 

@dataclass
class Expectation(Term):
    body: Term

@dataclass
class Map(Term):
    # Represents a map/trace data structure construction
    data: Dict[str, Any]

@dataclass
class Project(Term):
    # Project info from trace/map
    expr: Expr
    field: str

@dataclass
class Score(Term):
    expr: Expr

@dataclass
class Let(Term):
    name: str
    expr: Expr
    body: Term


@dataclass
class Prim(Term):
    op: str
    args: List[Expr]

# --- ADEV Ops for Gradient Logic ---

@dataclass
class AdevReparam(Term):
    # Represents the reparameterization gradient step
    # x = mu + sigma*eps
    dist_type: str
    args: List[Expr]
    site_name: str

@dataclass
class AdevScore(Term):
    # Represents the score function gradient step
    # Returns (val, 0) but emits score term
    dist_type: str
    args: List[Expr]
    site_name: str
