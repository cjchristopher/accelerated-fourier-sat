"""JAXopt's FISTA line search with the sufficient-decrease test carried in the loop state.

Same signature, trial points and accepted step as jaxopt._src.proximal_gradient.fista_line_search (jaxopt 0.8.5).
The test is evaluated once per trial, in the body (and once before the loop for the first trial), and the loop
condition only reads the stored flag.

Why: under vmap, JAX lowers a while loop with a batched predicate by evaluating the predicate twice per
iteration, once in the loop condition (reduced with `any` over lanes) and once in the body (to select which lanes
advance). JAXopt's condition evaluates the objective, so XLA compiles two copies of it, and nothing makes them
round identically. At a point where the projected step is zero (common at converged vertices) the test reduces
to the sign of f(x) computed twice, so one ulp decides it. If the condition's copy says "continue" and the body's
copy says "done", that lane never advances its counter and the loop never exits. A carried flag cannot disagree
with itself. Under vmap it also halves the objective evaluations per trial.
"""
import jax.numpy as jnp
from jaxopt._src import loop
from jaxopt._src.tree_util import tree_l2_norm, tree_sub, tree_vdot

TRACES = 0  # number of times the line search was traced (the launcher reports it, to show the patch took)


def fista_line_search(fun, prox_grad, jit, unroll, maxls, x, x_fun_val, x_fun_grad, stepsize, decrease_factor,
                      hyperparams_prox, args, kwargs):
    global TRACES
    TRACES += 1
    eps = jnp.finfo(x_fun_val.dtype).eps

    def insufficient(next_x, stepsize):
        diff_x = tree_sub(next_x, x)
        sqdist = tree_l2_norm(diff_x, squared=True)
        fun_decrease = stepsize * (fun(next_x, *args, **kwargs) - x_fun_val)
        condition = stepsize * tree_vdot(diff_x, x_fun_grad) + 0.5 * sqdist
        return fun_decrease > condition + eps

    def cond_fun(state):
        return state[2]

    def body_fun(state):
        next_stepsize = state[1] * decrease_factor
        next_x = prox_grad(x, x_fun_grad, next_stepsize, hyperparams_prox)
        return next_x, next_stepsize, insufficient(next_x, next_stepsize)

    init_x = prox_grad(x, x_fun_grad, stepsize, hyperparams_prox)
    next_x, next_stepsize, _ = loop.while_loop(cond_fun=cond_fun, body_fun=body_fun,
                                               init_val=(init_x, stepsize, insufficient(init_x, stepsize)),
                                               maxiter=maxls, unroll=unroll, jit=jit)
    return next_x, next_stepsize
