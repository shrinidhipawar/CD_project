from dataclasses import dataclass
from typing import List, Optional, Union
from ast_ir import Expr

@dataclass
class LatentStmt:
    name: str
    dist_type: str
    args: List[Expr]

@dataclass
class LetStmt:
    name: str
    expr: Expr

@dataclass
class ObserveStmt:
    name: str
    dist_type: str
    args: List[Expr]
    observed_val: float

@dataclass
class ModelIR:
    stmts: List[Union[LatentStmt, LetStmt, ObserveStmt]]

@dataclass
class GuideIR:
    stmts: List[LatentStmt]

@dataclass
class ProgramIR:
    model: ModelIR
    guide: GuideIR
