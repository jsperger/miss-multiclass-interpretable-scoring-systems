import time
import numpy as np
from pyscipopt import Model, quicksum
from .setup_functions import setup_penalty_parameters
from .mip import create_risk_slim, set_scip_parameters
from .solution_pool import SolutionPool
from .bound_tightening import chained_updates, chained_updates_for_lp
from .heuristics import discrete_descent, sequential_rounding
from .defaults import DEFAULT_CPA_SETTINGS, DEFAULT_INITIALIZATION_SETTINGS
from .utils import print_log, validate_settings


def initialize_lattice_cpa(Z,
                           c0_value,
                           constraints,
                           bounds,
                           settings,
                           risk_slim_settings,
                           scip_settings,
                           compute_loss_real,
                           compute_loss_cut_real,
                           compute_loss_from_scores_real,
                           compute_loss_from_scores,
                           get_objval,
                           get_L0_penalty,
                           is_feasible):
    """

    Returns
    -------
    cuts
    solution pool
    bounds

    """
    #todo: recompute function handles here if required
    assert callable(compute_loss_real)
    assert callable(compute_loss_cut_real)
    assert callable(compute_loss_from_scores_real)
    assert callable(compute_loss_from_scores)
    assert callable(get_objval)
    assert callable(get_L0_penalty)
    assert callable(is_feasible)

    print_log('-' * 60)
    print_log('runnning initialization procedure')
    print_log('-' * 60)

    # trade-off parameter
    _, C_0, L0_reg_ind, C_0_nnz = setup_penalty_parameters(c0_value = c0_value, coef_set = constraints['coef_set'])

    settings = validate_settings(settings, default_settings = DEFAULT_INITIALIZATION_SETTINGS)
    settings['type'] = 'cvx'

    # create RiskSLIM LP
    risk_slim_settings = dict(risk_slim_settings)
    risk_slim_settings.update(bounds)
    risk_slim_settings['relax_integer_variables'] = True
    risk_slim_lp, risk_slim_lp_indices = create_risk_slim(coef_set = constraints['coef_set'], input = risk_slim_settings)
    risk_slim_lp = set_scip_parameters(risk_slim_lp, scip_settings, display_progress = settings['display_solver_progress'])

    # solve risk_slim_lp LP using standard CPA
    cpa_stats, cuts, cpa_pool = run_standard_cpa(cpx = risk_slim_lp,
                                                 cpx_indices = risk_slim_lp_indices,
                                                 compute_loss = compute_loss_real,
                                                 compute_loss_cut = compute_loss_cut_real,
                                                 settings = settings)

    # update bounds
    bounds = chained_updates(bounds, C_0_nnz, new_objval_at_relaxation = cpa_stats['lowerbound'])
    print_log('CPA produced %d cuts' % len(cuts))

    def rounded_model_size_is_ok(rho):
        zero_idx_rho_ceil = np.equal(np.ceil(rho), 0)
        zero_idx_rho_floor = np.equal(np.floor(rho), 0)
        cannot_round_to_zero = np.logical_not(np.logical_or(zero_idx_rho_ceil, zero_idx_rho_floor))
        rounded_rho_L0_min = np.count_nonzero(cannot_round_to_zero[L0_reg_ind])
        rounded_rho_L0_max = np.count_nonzero(rho[L0_reg_ind])
        return rounded_rho_L0_min >= constraints['L0_min'] and rounded_rho_L0_max <= constraints['L0_max']

    cpa_pool = cpa_pool.remove_infeasible(rounded_model_size_is_ok).distinct().sort()

    if len(cpa_pool) == 0:
        print_log('all CPA solutions are infeasible')

    pool = SolutionPool(cpa_pool.P)

    # round CPA solutions
    if settings['use_rounding'] and len(cpa_pool) > 0:
        print_log('running naive rounding on %d solutions' % len(cpa_pool))
        print_log('best objective value: %1.4f' % np.min(cpa_pool.objvals))
        rnd_pool, _, _ = round_solution_pool(cpa_pool,
                                             constraints,
                                             max_runtime = settings['rounding_max_runtime'],
                                             max_solutions = settings['rounding_max_solutions'])

        rnd_pool = rnd_pool.compute_objvals(get_objval).remove_infeasible(is_feasible)
        print_log('rounding produced %d integer solutions' % len(rnd_pool))
        if len(rnd_pool) > 0:
            pool.append(rnd_pool)
            print_log('best objective value is %1.4f' % np.min(rnd_pool.objvals))

    # sequentially round CPA solutions
    if settings['use_sequential_rounding'] and len(cpa_pool) > 0:
        print_log('running sequential rounding on %d solutions' % len(cpa_pool))
        print_log('best objective value: %1.4f' % np.min(cpa_pool.objvals))
        sqrnd_pool, _, _ = sequential_round_solution_pool(pool = cpa_pool,
                                                          Z = Z,
                                                          C_0 = C_0,
                                                          compute_loss_from_scores_real = compute_loss_from_scores_real,
                                                          get_L0_penalty = get_L0_penalty,
                                                          max_runtime = settings['sequential_rounding_max_runtime'],
                                                          max_solutions = settings['sequential_rounding_max_solutions'],
                                                          objval_cutoff = bounds['objval_max'])

        sqrnd_pool = sqrnd_pool.remove_infeasible(is_feasible)
        print_log('sequential rounding produced %d integer solutions' % len(sqrnd_pool))
        if len(sqrnd_pool) > 0:
            pool = pool.append(sqrnd_pool)
            print_log('best objective value: %1.4f' % np.min(pool.objvals))

    # polish rounded solutions
    if settings['polishing_after'] and len(pool) > 0:
        print_log('polishing %d solutions' % len(pool))
        print_log('best objective value: %1.4f' % np.min(pool.objvals))
        dcd_pool, _, _ = discrete_descent_solution_pool(pool = pool,
                                                        Z = Z,
                                                        C_0 = C_0,
                                                        constraints = constraints,
                                                        compute_loss_from_scores = compute_loss_from_scores,
                                                        get_L0_penalty = get_L0_penalty,
                                                        max_runtime = settings['polishing_max_runtime'],
                                                        max_solutions = settings['polishing_max_solutions'])

        dcd_pool = dcd_pool.remove_infeasible(is_feasible)
        if len(dcd_pool) > 0:
            print_log('polishing produced %d integer solutions' % len(dcd_pool))
            pool.append(dcd_pool)

    # remove solutions that are not feasible, not integer
    if len(pool) > 0:
        pool = pool.remove_nonintegral().distinct().sort()

    # update upper and lower bounds
    print_log('initialization produced %1.0f feasible solutions' % len(pool))
    if len(pool) > 0:
        bounds = chained_updates(bounds, C_0_nnz, new_objval_at_feasible = np.min(pool.objvals))
        print_log('best objective value: %1.4f' % np.min(pool.objvals))

    print_log('-' * 60)
    print_log('completed initialization procedure')
    print_log('-' * 60)
    return pool, cuts, bounds



def run_standard_cpa(cpx,
                     cpx_indices,
                     compute_loss,
                     compute_loss_cut,
                     settings = DEFAULT_CPA_SETTINGS,
                     print_flag = False):

    assert isinstance(cpx, Model)
    assert isinstance(cpx_indices, dict)
    assert callable(compute_loss)
    assert callable(compute_loss_cut)
    assert isinstance(settings, dict)

    settings = validate_settings(settings, default_settings = DEFAULT_CPA_SETTINGS)

    # cpx_indices values are now lists of PySCIPOpt Variable objects
    rho_vars = cpx_indices["rho"]
    loss_var = cpx_indices["loss"]  # list with one Variable
    alpha_vars = cpx_indices["alpha"]
    objval_var = cpx_indices.get("objval", [])
    L0_norm_var = cpx_indices.get("L0_norm", [])

    # For cuts: loss variable + rho variables
    cut_vars = loss_var + rho_vars

    P = len(rho_vars)
    C_0_alpha = np.array(cpx_indices['C_0_alpha'])
    C_0_nnz = C_0_alpha[np.flatnonzero(C_0_alpha)]

    if len(alpha_vars) > 0:
        get_alpha = lambda: np.array([cpx.getVal(v) for v in alpha_vars])
    else:
        get_alpha = lambda: np.array([])

    # Get variable bounds from the SCIP model
    def _get_lb(var_list):
        if isinstance(var_list, list) and len(var_list) == 1:
            return cpx.getVal(var_list[0]) if False else var_list[0].getLbOriginal()
        elif isinstance(var_list, list):
            return [v.getLbOriginal() for v in var_list]
        return var_list.getLbOriginal()

    def _get_ub(var_list):
        if isinstance(var_list, list) and len(var_list) == 1:
            return var_list[0].getUbOriginal()
        elif isinstance(var_list, list):
            return [v.getUbOriginal() for v in var_list]
        return var_list.getUbOriginal()

    bounds = {
        'loss_min': _get_lb(loss_var),
        'loss_max': _get_ub(loss_var),
        'objval_min': _get_lb(objval_var) if len(objval_var) > 0 else 0.0,
        'objval_max': _get_ub(objval_var) if len(objval_var) > 0 else float('inf'),
        'L0_min': _get_lb(L0_norm_var) if len(L0_norm_var) > 0 else 0.0,
        'L0_max': _get_ub(L0_norm_var) if len(L0_norm_var) > 0 else float('inf'),
        }

    if settings['update_bounds'] and settings['type'] == 'cvx':
        update_bounds = lambda bounds, lb, ub: chained_updates_for_lp(bounds, C_0_nnz, ub, lb)
    elif settings['update_bounds'] and settings['type'] == 'ntree':
        update_bounds = lambda bounds, lb, ub: chained_updates(bounds, C_0_nnz, ub, lb)
    else:
        update_bounds = lambda bounds, lb, ub: bounds

    SCIP_INFINITY = 1e20  # SCIP's default infinity value

    objval = 0.0
    upperbound = SCIP_INFINITY
    lowerbound = 0.0
    n_iterations = 0
    n_simplex_iterations = 0
    max_runtime = float(settings['max_runtime'])
    max_scip_time = float(settings['max_runtime_per_iteration'])
    remaining_total_time = max_runtime
    solutions = []
    objvals = []

    # Store cuts as we add them (since SCIP doesn't easily enumerate constraints by index range)
    stored_cuts = {
        'coefs': [],
        'lhs': []
    }

    progress_stats = {
        'upperbounds': [],
        'lowerbounds': [],
        'simplex_iterations': [],
        'cut_times': [],
        'total_times': []
        }

    run_start_time = time.time()
    while True:

        iteration_start_time = time.time()
        cpx.setParam("limits/time", min(remaining_total_time, max_scip_time))
        cpx.optimize()
        solution_status = cpx.getStatus()

        # get solution
        if solution_status not in ('optimal',):
            stop_reason = solution_status
            stop_msg = 'stopping CPA | solution is infeasible (status = %s)' % solution_status
            break

        # get solution values
        rho = np.array([cpx.getVal(v) for v in rho_vars])
        alpha = get_alpha()
        # SCIP does not directly expose simplex iteration count the same way;
        # use LP iterations as an approximation
        try:
            simplex_iterations = int(cpx.getNLPIterations())
        except Exception:
            simplex_iterations = 0

        # compute cut
        cut_start_time = time.time()
        loss_value, loss_slope = compute_loss_cut(rho)
        cut_rhs = float(loss_value - loss_slope.dot(rho))
        cut_time = time.time() - cut_start_time

        # compute objective bounds
        objval = float(loss_value + alpha.dot(C_0_alpha))
        upperbound = min(upperbound, objval)
        lowerbound = cpx.getObjVal()
        relative_gap = (upperbound - lowerbound)/(upperbound + np.finfo('float').eps)
        bounds = update_bounds(bounds, lb = lowerbound, ub = upperbound)

        #store solutions
        solutions.append(rho)
        objvals.append(objval)

        # Store cut coefficients for later retrieval
        # The cut is: 1.0 * loss + sum(-loss_slope_j * rho_j) >= cut_rhs
        # Store as coefficient values aligned with cut_vars (loss + rho variables)
        cut_coef_values = [1.0] + (-loss_slope).tolist()
        stored_cuts['coefs'].append(cut_coef_values)
        stored_cuts['lhs'].append(cut_rhs)

        # update run stats
        n_iterations += 1
        n_simplex_iterations += simplex_iterations
        current_time = time.time()
        total_time = current_time - run_start_time
        iteration_time = current_time - iteration_start_time
        remaining_total_time = max(max_runtime - total_time, 0.0)

        # print progress
        if print_flag and settings['display_progress']:
            print_log("cuts = %d \t UB = %.4f \t LB = %.4f \t GAP = %.4f%%\n" % (n_iterations, upperbound, lowerbound, 100.0 * relative_gap))

        # save progress
        if settings['save_progress']:
            progress_stats['upperbounds'].append(upperbound)
            progress_stats['lowerbounds'].append(lowerbound)
            progress_stats['total_times'].append(total_time)
            progress_stats['cut_times'].append(cut_time)
            progress_stats['simplex_iterations'].append(simplex_iterations)

        # check termination conditions
        if n_iterations >= settings['max_iterations']:
            stop_reason = 'aborted:reached_max_cuts'
            stop_msg = 'reached max iterations'
            break

        if n_iterations >= settings['min_iterations_before_coefficient_gap_check']:
            prior_rho = solutions[-2]
            coef_gap = np.abs(np.max(rho - prior_rho))
            if np.all(np.round(rho) == np.round(prior_rho)) and coef_gap < settings['max_coefficient_gap']:
                stop_reason = 'aborted:coefficient_gap_within_tolerance'
                stop_msg = 'stopping CPA | coef gap is within tolerance (%1.4f < %1.4f)' % (coef_gap, settings['max_coefficient_gap'])
                break

        if relative_gap < settings['max_tolerance']:
            stop_reason = 'converged:gap_within_tolerance'
            stop_msg = 'stopping CPA | optimality gap is within tolerance (%1.1f%% < %1.1f%%)' % (100 * settings['max_tolerance'], 100 * relative_gap)
            break

        if iteration_time > settings['max_runtime_per_iteration']:
            stop_reason = 'aborted:reached_max_train_time'
            stop_msg = 'stopping CPA (reached max training time per iteration of %1.0f secs)' % settings['max_runtime_per_iteration']
            break

        if (total_time > settings['max_runtime']) or (remaining_total_time == 0.0):
            stop_reason = 'aborted:reached_max_train_time'
            stop_msg = 'stopping CPA (reached max training time of %1.0f secs)' % settings['max_runtime']
            break

        # SCIP requires freeTransform() before modifying a solved model
        cpx.freeTransform()

        # update bounds on variables
        if settings['update_bounds']:
            if len(L0_norm_var) > 0:
                cpx.chgVarLb(L0_norm_var[0], bounds['L0_min'])
                cpx.chgVarUb(L0_norm_var[0], bounds['L0_max'])
            if len(loss_var) > 0:
                cpx.chgVarLb(loss_var[0], bounds['loss_min'])
                cpx.chgVarUb(loss_var[0], bounds['loss_max'])
            if len(objval_var) > 0:
                cpx.chgVarLb(objval_var[0], bounds['objval_min'])
                cpx.chgVarUb(objval_var[0], bounds['objval_max'])

        # add loss cut: loss + sum(-loss_slope_j * rho_j) >= cut_rhs
        cpx.addCons(
            quicksum(coef * var for coef, var in zip(cut_coef_values, cut_vars)) >= cut_rhs,
            name="loss_cut_%d" % n_iterations,
            removable=True,
        )

    if print_flag:
        print_log(stop_msg)

    #collect stats
    stats = {
        'solution': rho,
        'stop_reason': stop_reason,
        'n_iterations': n_iterations,
        'n_simplex_iterations': n_simplex_iterations,
        'objval': objval,
        'upperbound': upperbound,
        'lowerbound': lowerbound,
        'cut_time': cut_time,
        'total_time': total_time,
        'scip_time': total_time - cut_time,
        }

    stats.update(bounds)
    if settings['save_progress']:
        progress_stats['scip_times'] = (np.array(stats['total_times']) - np.array(stats['cut_times'])).tolist()
        progress_stats['objvals'] = objvals
        progress_stats['solutions'] = solutions
        stats.update(progress_stats)

    # Cuts are stored as we go since SCIP doesn't support easy constraint enumeration by index
    cuts = stored_cuts

    #create solution pool
    pool = SolutionPool(P)
    if len(objvals) > 0:
        pool.add(objvals, solutions)

    return stats, cuts, pool



def round_solution_pool(pool,
                        constraints,
                        max_runtime = float('inf'),
                        max_solutions = float('inf')):
    """

    Parameters
    ----------
    pool
    constraints
    max_runtime
    max_solutions

    Returns
    -------

    """
    # quick return
    if len(pool) == 0:
        return pool

    pool = pool.distinct().sort()
    P = pool.P
    L0_reg_ind = np.isnan(constraints['coef_set'].c0)
    L0_max = constraints['L0_max']


    total_runtime = 0.0
    total_rounded = 0
    rounded_pool = SolutionPool(P)

    for rho in pool.solutions:

        start_time = time.time()
        # sort from largest to smallest coefficients
        feature_order = np.argsort([-abs(x) for x in rho])
        rounded_solution = np.zeros(shape = (1, P))
        l0_norm_count = 0

        for k in range(P):
            j = feature_order[k]
            if not L0_reg_ind[j]:
                rounded_solution[0, j] = np.round(rho[j], 0)
            elif l0_norm_count < L0_max:
                rounded_solution[0, j] = np.round(rho[j], 0)
                l0_norm_count += L0_reg_ind[j]

        total_runtime += time.time() - start_time
        total_rounded += 1
        rounded_pool.add(objvals = np.nan, solutions = rounded_solution)

        if total_runtime > max_runtime or total_rounded >= max_solutions:
            break

    rounded_pool = rounded_pool.distinct().sort()
    return rounded_pool, total_runtime, total_rounded


def sequential_round_solution_pool(pool,
                                   Z,
                                   C_0,
                                   compute_loss_from_scores_real,
                                   get_L0_penalty,
                                   max_runtime = float('inf'),
                                   max_solutions = float('inf'),
                                   objval_cutoff = float('inf')):

    """
    runs sequential rounding for all solutions in a solution pool
    can be stopped early using max_runtime or max_solutions

    Parameters
    ----------
    pool
    Z
    C_0
    compute_loss_from_scores_real
    get_L0_penalty
    max_runtime
    max_solutions
    objval_cutoff
    L0_min
    L0_max

    Returns
    -------

    """
    # quick return
    if len(pool) == 0:
        return pool, 0.0, 0

    assert callable(get_L0_penalty)
    assert callable(compute_loss_from_scores_real)

    # if model size constraint is non-trivial, remove solutions that violate the model size constraint beforehand
    pool = pool.distinct().sort()
    rounding_handle = lambda rho: sequential_rounding(rho = rho,
                                                      Z = Z,
                                                      C_0 = C_0,
                                                      compute_loss_from_scores_real = compute_loss_from_scores_real,
                                                      get_L0_penalty = get_L0_penalty,
                                                      objval_cutoff = objval_cutoff)


    # apply sequential rounding to all solutions
    total_runtime = 0.0
    total_rounded = 0
    rounded_pool = SolutionPool(pool.P)

    for rho in pool.solutions:

        start_time = time.time()
        solution, objval, early_stop = rounding_handle(rho)
        total_runtime += time.time() - start_time
        total_rounded += 1

        if not early_stop:
            rounded_pool = rounded_pool.add(objvals = objval, solutions = solution)

        if total_runtime > max_runtime or total_rounded > max_solutions:
            break

    rounded_pool = rounded_pool.distinct().sort()
    return rounded_pool, total_runtime, total_rounded


def discrete_descent_solution_pool(pool,
                                   Z,
                                   C_0,
                                   constraints,
                                   get_L0_penalty,
                                   compute_loss_from_scores,
                                   max_runtime = float('inf'),
                                   max_solutions = float('inf')):
    """

    runs dcd polishing for all solutions in a solution pool
    can be stopped early using max_runtime or max_solutions


    Parameters
    ----------
    pool
    Z
    C_0
    constraints
    get_L0_penalty
    compute_loss_from_scores
    max_runtime
    max_solutions

    Returns
    -------

    """

    pool = pool.remove_nonintegral()
    if len(pool) == 0:
        return pool, 0.0, 0

    assert callable(get_L0_penalty)
    assert callable(compute_loss_from_scores)

    rho_ub = constraints['coef_set'].ub
    rho_lb = constraints['coef_set'].lb

    polishing_handle = lambda rho: discrete_descent(rho,
                                                    Z = Z,
                                                    C_0 = C_0,
                                                    rho_ub = rho_ub,
                                                    rho_lb = rho_lb,
                                                    get_L0_penalty = get_L0_penalty,
                                                    compute_loss_from_scores = compute_loss_from_scores)
    pool = pool.distinct().sort()

    polished_pool = SolutionPool(pool.P)
    total_runtime = 0.0
    total_polished = 0
    start_time = time.time()
    for rho in pool.solutions:
        polished_solution, _, polished_objval = polishing_handle(rho)
        total_runtime = time.time() - start_time
        total_polished += 1
        polished_pool = polished_pool.add(objvals = polished_objval, solutions = polished_solution)
        if total_runtime > max_runtime or total_polished >= max_solutions:
            break

    polished_pool = polished_pool.distinct().sort()
    return polished_pool, total_runtime, total_polished
