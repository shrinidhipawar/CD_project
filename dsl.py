import re
from ast_ir import Expr, Literal, Var, BinOp, UnaryOp, Call
from gen_ir import LatentStmt, LetStmt, ObserveStmt, ModelIR, GuideIR, ProgramIR

# Tokenizer for expressions (simple regex based)
TOKEN_REGEX = re.compile(r'\s*(?:(\d+(?:\.\d*)?)|([a-zA-Z_]\w*)|([\+\-\*/\(\),]))\s*')

def tokenize(text):
    tokens = []
    pos = 0
    while pos < len(text):
        match = TOKEN_REGEX.match(text, pos)
        if not match:
            raise ValueError(f"Invalid syntax at: {text[pos:]}")
        if match.group(1):
            tokens.append(('NUMBER', float(match.group(1))))
        elif match.group(2):
            tokens.append(('ID', match.group(2)))
        elif match.group(3):
            tokens.append(('OP', match.group(3)))
        pos = match.end()
    return tokens

class ExprParser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def cur(self):
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def consume(self, expected_type=None, expected_val=None):
        token = self.cur()
        if not token:
            raise ValueError("Unexpected end of input")
        if expected_type and token[0] != expected_type:
            raise ValueError(f"Expected {expected_type}, got {token[0]}")
        if expected_val and token[1] != expected_val:
            raise ValueError(f"Expected {expected_val}, got {token[1]}")
        self.pos += 1
        return token

    def parse(self):
        return self.parse_expr()

    def parse_expr(self):
        return self.parse_term()

    def parse_term(self):
        left = self.parse_factor()
        while True:
            t = self.cur()
            if t and t[0] == 'OP' and t[1] in ('+', '-'):
                self.consume()
                right = self.parse_factor()
                left = BinOp(t[1], left, right)
            else:
                break
        return left

    def parse_factor(self):
        left = self.parse_atom()
        while True:
            t = self.cur()
            if t and t[0] == 'OP' and t[1] in ('*', '/'):
                self.consume()
                right = self.parse_atom()
                left = BinOp(t[1], left, right)
            else:
                break
        return left
    
    def parse_atom(self):
        t = self.cur()
        if not t:
             raise ValueError("Unexpected end of expression")
        
        if t[0] == 'NUMBER':
            self.consume()
            return Literal(t[1])
        elif t[0] == 'ID':
            name = t[1]
            self.consume()
            # Check for function call
            if self.cur() and self.cur()[1] == '(':
                self.consume(expected_val='(')
                args = []
                if self.cur() and self.cur()[1] != ')':
                    args.append(self.parse_expr())
                    while self.cur() and self.cur()[1] == ',':
                        self.consume()
                        args.append(self.parse_expr())
                self.consume(expected_val=')')
                return Call(name, args)
            return Var(name)
        elif t[1] == '(':
            self.consume()
            e = self.parse_expr()
            self.consume(expected_val=')')
            return e
        elif t[1] == '-':
             self.consume()
             e = self.parse_atom() # -x is UnaryOp
             return UnaryOp('-', e)
        else:
            raise ValueError(f"Unexpected token: {t}")

def parse_expression_string(s):
    tokens = tokenize(s)
    parser = ExprParser(tokens)
    return parser.parse()

def parse_program(source: str) -> ProgramIR:
    lines = source.splitlines()
    model_stmts = []
    guide_stmts = []
    
    mode = None # 'model' or 'guide'
    
    for line in lines:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
            
        if line == 'model:':
            mode = 'model'
            continue
        elif line == 'guide:':
            mode = 'guide'
            continue
            
        parts = line.split()
        keyword = parts[0]
        
        if keyword == 'latent':
            # Format: latent <name> ~ <Dist>(<args>)
            m = re.match(r'latent\s+(\w+)\s*~\s*(\w+)\((.*)\)', line)
            if not m:
                raise ValueError(f"Invalid latent stmt: {line}")
            name = m.group(1)
            dist_type = m.group(2)
            args_str = m.group(3)
            
            args_tokens = tokenize(args_str)
            p = ExprParser(args_tokens)
            args = []
            if args_str.strip():
                args.append(p.parse_expr())
                while p.cur() and p.cur()[1] == ',':
                    p.consume()
                    args.append(p.parse_expr())
            
            stmt = LatentStmt(name, dist_type, args)
            if mode == 'model':
                model_stmts.append(stmt)
            else:
                guide_stmts.append(stmt)
                
        elif keyword == 'let':
            # Format: let x = <expr>
            m = re.match(r'let\s+(\w+)\s*=\s*(.*)', line)
            if not m:
                raise ValueError(f"Invalid let stmt: {line}")
            name = m.group(1)
            expr_str = m.group(2)
            expr = parse_expression_string(expr_str)
            if mode == 'model':
                model_stmts.append(LetStmt(name, expr))
            else:
                # Guides shouldn't implicitly have lets according to spec? 
                # Prompt says: "Section guide: followed by latent lines."
                # But let's allow it if user wants, or just ignore/error? 
                # Prompt: "GuideIR (list of LatentStmts)". So probably no LetStmts in guide.
                raise ValueError("Let statements not allowed in guide")

        elif keyword == 'observe':
            # Format: observe <name> ~ <Dist>(<args>) = <val>
            m = re.match(r'observe\s+(\w+)\s*~\s*(\w+)\((.*)\)\s*=\s*(.*)', line)
            if not m:  
                 raise ValueError(f"Invalid observe stmt: {line}")
            name = m.group(1)
            dist_type = m.group(2)
            dist_args_str = m.group(3)
            val_str = m.group(4)
            
            # Parse dist args
            args_tokens = tokenize(dist_args_str)
            p = ExprParser(args_tokens)
            args = []
            if dist_args_str.strip():
                args.append(p.parse_expr())
                while p.cur() and p.cur()[1] == ',':
                    p.consume()
                    args.append(p.parse_expr())
                 
            observed_val = float(val_str)
            
            if mode == 'model':
                model_stmts.append(ObserveStmt(name, dist_type, args, observed_val))
            else:
                raise ValueError("Observe statements not allowed in guide")
                
    return ProgramIR(ModelIR(model_stmts), GuideIR(guide_stmts))
