import jax
import jax.numpy as jnp
from jax._src import core

# 1. Define a function that operates on fixed-shape arrays/tensors
def target_array_math(x, y):
    return jnp.sin(x) * y + 5.0

# Create dummy inputs to trace the shapes (10x10 arrays)
shape_proto = jnp.ones((10, 10))
closed_jaxpr = jax.make_jaxpr(target_array_math)(shape_proto, shape_proto)
jaxpr = closed_jaxpr.jaxpr

# 2. Enhanced Fusing Compiler Backend
def generate_fused_cpp_array(jaxpr, consts, func_name="jax_array_func"):
    cpp_lines = []
    
    # Boilerplate headers
    cpp_lines.append("#include <iostream>")
    cpp_lines.append("#include <vector>")
    cpp_lines.append("#include <cmath>\n")
    
    # Helper to calculate total elements
    def get_size(shape):
        size = 1
        for dim in shape:
            size *= dim
        return size

    # Modern JAX Variable Naming Helper
    # Maps internal JAX Var objects to clean C++ variable names (x0, x1, etc.)
    var_map = {}
    def get_cpp_var_name(jax_var):
        if jax_var not in var_map:
            var_map[jax_var] = f"x{len(var_map)}"
        return var_map[jax_var]

    # Pre-register inputs so they get the first names
    input_names = [get_cpp_var_name(v) for v in jaxpr.invars]
    
    # Function signature
    args_str = ", ".join([f"const std::vector<double>& {name}" for name in input_names])
    cpp_lines.append(f"std::vector<double> {func_name}({args_str}) {{")
    
    # Expression Registry: maps our clean C++ var names to their inline representations
    expr_registry = {get_cpp_var_name(v): f"{get_cpp_var_name(v)}[i]" for v in jaxpr.invars}
    
    # Register literals/constants
    for var, val in zip(jaxpr.constvars, consts):
        expr_registry[get_cpp_var_name(var)] = str(float(val))
        
    # We trace equations to build expressions, but we only create a loop for the final output
    total_elements = get_size(jaxpr.outvars[0].aval.shape)
    
    for eqn in jaxpr.eqns:
        out_var = get_cpp_var_name(eqn.outvars[0])
        primitive = eqn.primitive.name
        
        # Resolve inputs from our registry
        in_exprs = []
        for v in eqn.invars:
            if isinstance(v, core.Var):
                in_exprs.append(expr_registry[get_cpp_var_name(v)])
            elif isinstance(v, core.Literal):
                in_exprs.append(str(float(v.val)))
            else:
                in_exprs.append(str(v))
        
        # Build the fused expression string instead of generating immediate loops
        if primitive == 'broadcast_in_dim':
            expr_registry[out_var] = in_exprs[0]
            
        elif primitive == 'sin':
            expr_registry[out_var] = f"std::sin({in_exprs[0]})"
            
        elif primitive == 'mul':
            expr_registry[out_var] = f"({in_exprs[0]} * {in_exprs[1]})"
            
        elif primitive == 'add':
            expr_registry[out_var] = f"({in_exprs[0]} + {in_exprs[1]})"
            
        else:
            raise NotImplementedError(f"C++ translation for '{primitive}' not implemented!")

    # Now we emit exactly ONE allocation and ONE loop using the final registered expression
    ret_var = get_cpp_var_name(jaxpr.outvars[0])
    final_expr = expr_registry[ret_var]
    
    cpp_lines.append(f"    // Allocate memory ONLY for the final output array")
    cpp_lines.append(f"    std::vector<double> {ret_var}({total_elements});")
    cpp_lines.append(f"    for (int i = 0; i < {total_elements}; ++i) {{")
    cpp_lines.append(f"        {ret_var}[i] = {final_expr};")
    cpp_lines.append("    }")
    
    # Return statement
    cpp_lines.append(f"\n    return {ret_var};")
    cpp_lines.append("}\n")
    
    # Main function for testing
    cpp_lines.append("int main() {")
    cpp_lines.append(f"    std::vector<double> {input_names[0]}(100, 1.0);")
    cpp_lines.append(f"    std::vector<double> {input_names[1]}(100, 2.0);")
    cpp_lines.append(f"    std::vector<double> result = {func_name}({input_names[0]}, {input_names[1]});")
    cpp_lines.append("    std::cout << \"First element output: \" << result[0] << std::endl;")
    cpp_lines.append("    return 0;")
    cpp_lines.append("}")
    
    return "\n".join(cpp_lines)

# 3. Output the Fused C++ code
cpp_fused_code = generate_fused_cpp_array(jaxpr, closed_jaxpr.literals)

with open("generated_fused_math.cpp", "w") as f:
    f.write(cpp_fused_code)

print("SUCCESS: Fused C++ compiler file 'generated_fused_math.cpp' created!")