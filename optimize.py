from ast_ir import Expr, Literal, BinOp, UnaryOp, Call, eval_expr
from gen_ir import ProgramIR, ModelIR, GuideIR, LatentStmt, LetStmt, ObserveStmt

def optimize_expr(expr: Expr) -> Expr:
    if isinstance(expr, Literal):
        return expr
    elif isinstance(expr, BinOp):
        left = optimize_expr(expr.left)
        right = optimize_expr(expr.right)
        if isinstance(left, Literal) and isinstance(right, Literal):
            # Constant fold
            val = eval_expr(BinOp(expr.op, left, right), {})
            return Literal(val)
        return BinOp(expr.op, left, right)
    elif isinstance(expr, UnaryOp):
        inner = optimize_expr(expr.expr)
        if isinstance(inner, Literal):
            val = eval_expr(UnaryOp(expr.op, inner), {})
            return Literal(val)
        return UnaryOp(expr.op, inner)
    elif isinstance(expr, Call):
        args = [optimize_expr(arg) for arg in expr.args]
        if all(isinstance(a, Literal) for a in args):
            val = eval_expr(Call(expr.func, args), {})
            return Literal(val)
        return Call(expr.func, args)
    else:
        # Var and others
        return expr

def optimize_program(ir: ProgramIR) -> ProgramIR:
    new_model_stmts = []
    for stmt in ir.model.stmts:
        if isinstance(stmt, LatentStmt):
            new_model_stmts.append(LatentStmt(
                stmt.name,
                stmt.dist_type,
                [optimize_expr(arg) for arg in stmt.args]
            ))
        elif isinstance(stmt, LetStmt):
            new_model_stmts.append(LetStmt(
                stmt.name, 
                optimize_expr(stmt.expr)
            ))
        elif isinstance(stmt, ObserveStmt):
            new_model_stmts.append(ObserveStmt(
                stmt.name, 
                stmt.dist_type,
                [optimize_expr(arg) for arg in stmt.args],
                stmt.observed_val
            ))
            
    new_guide_stmts = []
    for stmt in ir.guide.stmts:
        # Guide only contains LatentStmt usually
        if isinstance(stmt, LatentStmt):
            new_guide_stmts.append(LatentStmt(
                stmt.name, 
                stmt.dist_type,
                [optimize_expr(arg) for arg in stmt.args]
            ))
        
    return ProgramIR(ModelIR(new_model_stmts), GuideIR(new_guide_stmts))
