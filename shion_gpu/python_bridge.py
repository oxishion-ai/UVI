"""Experimental, allowlisted Python-shaped notation into capability-free UVI.
Never executes Python. It is not a general Python transpiler.
"""
import ast
import json
import re

class Unsupported(ValueError): pass

ops={ast.Add:"+",ast.Sub:"-",ast.Mult:"*",ast.Mod:"%"}
cmp={ast.Eq:"==",ast.NotEq:"!=",ast.Lt:"<",ast.LtE:"<=",ast.Gt:">",ast.GtE:">="}
builtins={"print","range","len","stop"}
name_re=re.compile(r'[A-Za-z_][A-Za-z0-9_]{0,39}\Z')
fenced=re.compile(r'^\s*```(?:python|py)?\s*\n(.*?)\n```\s*$',re.S|re.I)

def name(value):
    if not name_re.fullmatch(value) or value in builtins or value.startswith("_shion_bridge_") or value=="_retour":
        raise Unsupported(f"Nom exclu : {value}")
    return value

def lit(value):
    if type(value) is int and abs(value)<=10000:return str(value)
    if type(value) is bool:return str(value)
    if type(value) is str and len(value)<=100 and not any(ord(c)<32 or c in '{}\\' for c in value):
        return json.dumps(value,ensure_ascii=False)
    raise Unsupported("Constante exclue")

def expr(n):
    if isinstance(n,ast.Constant): return lit(n.value)
    if isinstance(n,ast.Name): return name(n.id)
    if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub): return f"(-{expr(n.operand)})"
    if isinstance(n,ast.BinOp) and type(n.op) in ops:
        if isinstance(n.op,ast.Mult) and not any(isinstance(v,ast.Constant) and type(v.value) is int for v in (n.left,n.right)):
            raise Unsupported("Un produit exige une constante entière.")
        # Restrict modulo to literal positive divisors; other signed cases are outside this pilot.
        if isinstance(n.op,ast.Mod) and not (isinstance(n.right,ast.Constant) and type(n.right.value) is int and n.right.value>0):
            raise Unsupported("Diviseur de modulo exclu")
        return f"({expr(n.left)} {ops[type(n.op)]} {expr(n.right)})"
    if isinstance(n,(ast.Compare,ast.BoolOp)) or (isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.Not)):return cond(n)
    raise Unsupported("Expression hors sous-ensemble")

def cond(n):
    if isinstance(n,ast.Compare) and len(n.ops)==1 and type(n.ops[0]) in cmp:
        return f"({expr(n.left)} {cmp[type(n.ops[0])]} {expr(n.comparators[0])})"
    if isinstance(n,ast.BoolOp):
        return "("+(" AND " if isinstance(n.op,ast.And) else " OR ").join(cond(x) for x in n.values)+")"
    if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.Not):return f"(NOT {cond(n.operand)})"
    if isinstance(n,ast.Constant) and type(n.value) is bool:return lit(n.value)
    raise Unsupported("Une condition booléenne explicite est requise")

def call(n):
    if not isinstance(n,ast.Call) or not isinstance(n.func,ast.Name) or n.keywords:
        raise Unsupported("Appel exclu")
    return n.func.id,n.args

def _translate(code, *, reserved_names=()):
    if len(code)>8192:raise Unsupported("Taille dépassée")
    block=fenced.fullmatch(code)
    tree=ast.parse(block[1] if block else code.strip(),mode='exec')
    if any(isinstance(x,ast.Name) and x.id.startswith('_uvishion_ix_') for x in ast.walk(tree)):raise Unsupported('Nom interne réservé')
    if not tree.body or sum(1 for _ in ast.walk(tree))>250:raise Unsupported("Taille AST exclue")
    functions={}
    table_names=set()
    for n in tree.body:
        if isinstance(n,ast.FunctionDef):
            a=n.args
            if (n.decorator_list or n.returns or a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or a.defaults
               or getattr(n,'type_params',[]) or any(x.annotation for x in a.args)):
                raise Unsupported("Définition de fonction exclue")
            if n.name in functions:raise Unsupported("Fonction redéfinie")
            functions[name(n.name)]=[name(x.arg) for x in a.args]
        if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and isinstance(n.value,ast.List):
            table_names.add(name(n.targets[0].id))
    occupied={x.id for x in ast.walk(tree) if isinstance(x,ast.Name)} | {x.arg for x in ast.walk(tree) if isinstance(x,ast.arg)} | set(functions) | set(reserved_names)
    lines=["@UVI"]
    temp=0
    def add(depth,line):lines.append("    "*depth+line)
    def fresh(prefix):
        nonlocal temp
        while True:
            temp+=1
            candidate=f'{prefix}{temp}'
            if candidate not in occupied:
                occupied.add(candidate)
                return candidate
    def sequence(nodes,depth,inside=False):
        if not nodes or depth>8:raise Unsupported("Bloc vide ou trop profond")
        for idx,node in enumerate(nodes):
            if isinstance(node,ast.Assign) and len(node.targets)==1:
                dst=node.targets[0]
                v=node.value
                if isinstance(dst,ast.Subscript):
                    if not isinstance(dst.value,ast.Name) or dst.value.id not in table_names:raise Unsupported("Tableau inconnu")
                    add(depth,f'TAB.SET {name(dst.value.id)} -> {expr(dst.slice)} -> {expr(v)}');continue
                if not isinstance(dst,ast.Name):raise Unsupported("Affectation exclue")
                d=name(dst.id)
                if isinstance(v,ast.List):
                    if depth or len(v.elts)>12:raise Unsupported("Déclaration de tableau exclue")
                    add(depth,'TAB '+d+(' = '+', '.join(expr(e) for e in v.elts) if v.elts else ''));continue
                if d in table_names:raise Unsupported("Réaffectation de tableau exclue")
                if isinstance(v,ast.Call):
                    f,a=call(v)
                    if f=='len' and len(a)==1 and isinstance(a[0],ast.Name) and a[0].id in table_names:
                        add(depth,f"TAB.LEN {name(a[0].id)} -> {d}");continue
                    if f not in functions or len(a)!=len(functions[f]):raise Unsupported("Fonction inconnue")
                    add(depth,f"CALL {name(f)}({', '.join(expr(e) for e in a)}) -> {d}");continue
                if isinstance(v,ast.Subscript) and isinstance(v.value,ast.Name) and v.value.id in table_names:
                    add(depth,f'TAB.GET {name(v.value.id)} -> {expr(v.slice)} -> {d}');continue
                add(depth,f'{d} = {expr(v)}')
            elif isinstance(node,ast.AugAssign) and isinstance(node.target,ast.Name):
                add(depth,f'{name(node.target.id)} = {expr(ast.BinOp(node.target,node.op,node.value))}')
            elif isinstance(node,ast.Expr) and isinstance(node.value,ast.Call):
                f,a=call(node.value)
                if f=='stop' and not a and not inside:add(depth,'@STOP');continue
                if f!='print' or len(a)!=1:raise Unsupported("Instruction inconnue")
                v=a[0]
                if isinstance(v,ast.Subscript) and isinstance(v.value,ast.Name) and v.value.id in table_names:
                    t=fresh('_shion_bridge_')
                    add(depth,f'TAB.GET {name(v.value.id)} -> {expr(v.slice)} -> {t}')
                    add(depth,f'! {t}');continue
                if isinstance(v,ast.Call):
                    k,args=call(v)
                    if k!='len' or len(args)!=1 or not isinstance(args[0],ast.Name) or args[0].id not in table_names:raise Unsupported("Appel dans print exclu")
                    t=fresh('_shion_bridge_')
                    add(depth,f'TAB.LEN {name(args[0].id)} -> {t}');add(depth,f'! {t}');continue
                add(depth,'! '+expr(v))
            elif isinstance(node,ast.If):
                add(depth,'~ '+cond(node.test)+' ->');sequence(node.body,depth+1,inside)
                if node.orelse:add(depth,'|| ->');sequence(node.orelse,depth+1,inside)
            elif isinstance(node,ast.While) and not node.orelse:
                add(depth,'%% '+cond(node.test)+' ->');sequence(node.body,depth+1,inside)
            elif isinstance(node,ast.For) and not node.orelse and isinstance(node.target,ast.Name):
                f,a=call(node.iter)
                if f!='range' or len(a)!=1:raise Unsupported("Boucle fixe exige range(n)")
                binder=name(node.target.id)
                # Binder must not affect program state, including after the loop.
                uses=[x for x in ast.walk(tree) if isinstance(x,ast.Name) and x.id==binder and x is not node.target]
                if not uses:
                    add(depth,'% '+expr(a[0])+' ->');sequence(node.body,depth+1,inside);continue
                local={id(x) for st in node.body for x in ast.walk(st)}
                if not all(id(x) in local and isinstance(x.ctx,ast.Load) for x in uses):
                    raise Unsupported("Indice lu seulement dans son bloc, sans réaffectation")
                # A hygienic private counter implements range(n)'s zero-based read-only index.
                counter=fresh('_uvishion_ix_')
                # AST belongs exclusively to this call. Reusing the same node
                # identities lets nested loops validate their own binder use.
                for read in uses: read.id=counter
                body=node.body
                add(depth,f'{counter} = 0')
                add(depth,'% '+expr(a[0])+' ->')
                sequence(body,depth+1,inside)
                add(depth+1,f'{counter} = {counter} + 1')
            elif isinstance(node,ast.FunctionDef) and depth==0:
                if not isinstance(node.body[-1],ast.Return):raise Unsupported("Retour final explicite requis")
                add(depth,f"DEF {node.name}({', '.join(functions[node.name])}) ->")
                sequence(node.body,depth+1,True)
            elif isinstance(node,ast.Return) and inside and depth==1 and idx==len(nodes)-1 and node.value is not None:
                add(depth,'_retour = '+expr(node.value))
            else:raise Unsupported("Instruction hors sous-ensemble : "+type(node).__name__)
    sequence(tree.body,0)
    return '\n'.join(lines)


def translate(code: str, *, reserved_names=()) -> str:
    """Return a parsed, capability-free UVI proposal, or reject it.

    This does not execute the generated code, prove intent, or edit the IDE.
    An editor that supplies existing UVI variables must pass their names
    as reserved_names to avoid aliasing generated temporary variables.
    """
    from shion_native.data import _safe, parse_source
    from uvi_engine import BytecodeError

    if not isinstance(code, str):
        raise Unsupported("Source textuelle attendue")
    try:
        # Keep the caller's reserved namespace bounded too.
        from itertools import islice
        names = tuple(islice(iter(reserved_names), 513))
        if len(names) > 512 or any(
            not isinstance(value, str) or not name_re.fullmatch(value) for value in names
        ):
            raise Unsupported("Noms réservés hors limites")
        proposal = _translate(code, reserved_names=names)
        if not _safe(parse_source(proposal)):
            raise Unsupported("Traduction exclue du sous-ensemble UVI sans capacités")
    except Unsupported:
        raise
    except (SyntaxError, ValueError, BytecodeError, RecursionError, OverflowError) as error:
        raise Unsupported("Source ou traduction non admise") from error
    return proposal
