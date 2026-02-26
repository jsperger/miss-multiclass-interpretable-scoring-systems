from math import ceil, floor
import numpy as np
from pyscipopt import Model, quicksum
from .coefficient_set import CoefficientSet
from .utils import print_log


def create_risk_slim(coef_set, input, is_multiclass=False):
    """
    Create RiskSLIM MIP object using PySCIPOpt.

    Parameters
    ----------
    coef_set : CoefficientSet
        Coefficient set defining variable bounds, types, and penalties.
    input : dict
        Dictionary of RiskSLIM parameters and formulation settings.
    is_multiclass : bool
        Whether to use multiclass formulation.

    Returns
    -------
    mip : pyscipopt.Model
        RiskSLIM surrogate MIP without loss cuts.
    indices : dict
        Dictionary mapping variable group names to lists of Variable objects
        and related metadata.
    """
    assert isinstance(coef_set, CoefficientSet)
    assert isinstance(input, dict)

    # setup printing
    function_print_flag = input.get('print_flag', False)
    print_from_function = (lambda msg: print_log(msg)) if function_print_flag else (lambda msg: None)

    # set default parameters
    input.setdefault('w_pos', 1.0)
    input.setdefault('w_neg', 2.0 - input['w_pos'])
    input.setdefault('C_0', 0.01)
    input.setdefault('mc_C_0', 0.01)
    input.setdefault('include_auxillary_variable_for_objval', True)
    input.setdefault('include_auxillary_variable_for_L0_norm', True)
    input.setdefault('include_auxillary_variable_for_mc_L0_norm', True)
    input.setdefault('loss_min', 0.00)
    input.setdefault('loss_max', float('inf'))
    input.setdefault('L0_min', 0)
    input.setdefault('L0_max', len(coef_set))
    input.setdefault('mc_L0_min', 0)
    input.setdefault('mc_L0_max', 4)
    input.setdefault('objval_min', 0.00)
    input.setdefault('objval_max', float('inf'))
    input.setdefault('relax_integer_variables', False)
    input.setdefault('drop_variables', True)
    input.setdefault('tight_formulation', False)
    input.setdefault('set_cplex_cutoffs', True)

    # variables
    P = len(coef_set)
    w_pos = input['w_pos']
    C_0j = np.copy(coef_set.c0)
    L0_reg_ind = np.isnan(C_0j)
    C_0j[L0_reg_ind] = input['C_0']
    C_0j = C_0j.tolist()
    C_0_rho = np.copy(C_0j)
    trivial_L0_min = 0
    trivial_L0_max = np.sum(L0_reg_ind)

    if is_multiclass:
        F = input['F']
        mc_c0_value = input['mc_C_0']
        mc_C_0j = np.full(F, mc_c0_value)
        mc_C_0j[0] = 0  # intercept feature penalization = 0
        mc_L0_reg_ind = mc_C_0j != 0
        mc_C_0j = mc_C_0j.tolist()
        mc_C_0_rho = np.copy(mc_C_0j)
        mc_trivial_L0_min = 0
        mc_trivial_L0_max = np.sum(mc_L0_reg_ind)

    rho_ub = list(coef_set.ub)
    rho_lb = list(coef_set.lb)
    rho_vtype = list(coef_set.vtype)

    # calculate min/max values for loss
    loss_min = max(0.0, float(input['loss_min']))
    loss_max = float(input['loss_max'])  # may be inf -> will use None for SCIP

    # calculate min/max values for model size
    L0_min = max(input['L0_min'], 0.0)
    L0_max = min(input['L0_max'], trivial_L0_max)
    L0_min = ceil(L0_min)
    L0_max = floor(L0_max)
    assert L0_min <= L0_max

    # calculate min/max values for objval
    objval_min = max(input['objval_min'], 0.0)
    objval_max = float(input['objval_max'])  # may be inf
    assert objval_min <= objval_max

    # include constraint on min/max model size?
    nontrivial_L0_min = L0_min > trivial_L0_min
    nontrivial_L0_max = L0_max < trivial_L0_max
    include_auxillary_variable_for_L0_norm = (
        input['include_auxillary_variable_for_L0_norm']
        or nontrivial_L0_min
        or nontrivial_L0_max
    ) and input['C_0'] != 0

    # include constraint on min/max objective value?
    nontrivial_objval_min = objval_min > 0.0
    nontrivial_objval_max = np.isfinite(objval_max)
    include_auxillary_variable_for_objval = (
        input['include_auxillary_variable_for_objval']
        or nontrivial_objval_min
        or nontrivial_objval_max
    )

    include_auxillary_variable_for_mc_L0_norm = False
    if is_multiclass:
        mc_L0_min = max(input['mc_L0_min'], 0.0)
        mc_L0_max = min(input['mc_L0_max'], mc_trivial_L0_max)
        mc_L0_min = ceil(mc_L0_min)
        mc_L0_max = floor(mc_L0_max)
        assert mc_L0_min <= mc_L0_max
        mc_nontrivial_L0_min = mc_L0_min > mc_trivial_L0_min
        mc_nontrivial_L0_max = mc_L0_max < mc_trivial_L0_max
        include_auxillary_variable_for_mc_L0_norm = (
            input['include_auxillary_variable_for_mc_L0_norm']
            or mc_nontrivial_L0_min
            or mc_nontrivial_L0_max
        )

    has_intercept = False
    for var_name in coef_set.variable_names:
        if "Intercept" in var_name:
            has_intercept = True

    # Helper to convert infinity to None for SCIP upper bounds
    def _ub_for_scip(val):
        if np.isinf(val):
            return None
        return float(val)

    # Helper to map coefficient vtype to SCIP vtype string
    def _scip_vtype(vtype_char, relax=False):
        if relax:
            return "C"
        if vtype_char == 'I':
            return "I"
        elif vtype_char == 'B':
            return "B"
        else:
            return "C"

    relax = input['relax_integer_variables']

    # Determine which alpha and beta variables to skip (instead of creating then deleting)
    skip_alpha = set()
    skip_beta = set()

    if input['drop_variables']:
        # drop alpha for any variable where rho_ub == rho_lb
        fixed_value_ind = np.flatnonzero(coef_set.ub == coef_set.lb)
        for j in fixed_value_ind:
            skip_alpha.add(j)

    if has_intercept:
        for var_name in coef_set.variable_names:
            if "Intercept" in var_name:
                intercept_idx = coef_set.variable_names.index(var_name)
                skip_alpha.add(intercept_idx)
        if is_multiclass:
            num_classes = P // F
            for i in range(0, len(coef_set.variable_names), num_classes):
                if "Intercept" in coef_set.variable_names[i]:
                    intercept_feature_idx = i // num_classes
                    skip_beta.add(intercept_feature_idx)

    # Determine which constraints to skip
    skip_L0_lb = set()
    skip_L0_ub = set()
    skip_mc_L0_lb = set()
    skip_mc_L0_ub = set()

    if input['drop_variables']:
        sign_pos_ind = np.flatnonzero(coef_set.sign > 0)
        sign_neg_ind = np.flatnonzero(coef_set.sign < 0)
        for j in sign_pos_ind:
            skip_L0_lb.add(j)
        for j in sign_neg_ind:
            skip_L0_ub.add(j)

    if has_intercept:
        for var_name in coef_set.variable_names:
            if "Intercept" in var_name:
                intercept_idx = coef_set.variable_names.index(var_name)
                skip_L0_lb.add(intercept_idx)
                skip_L0_ub.add(intercept_idx)
                print_from_function(f"dropped L0 indicator for {var_name}")
        if is_multiclass:
            num_classes = P // F
            for i in range(0, len(coef_set.variable_names), num_classes):
                if "Intercept" in coef_set.variable_names[i]:
                    intercept_feature_idx = i // num_classes
                    skip_mc_L0_lb.add(intercept_feature_idx)
                    skip_mc_L0_ub.add(intercept_feature_idx)
                    print_from_function(f"dropped mc_L0 indicator for {coef_set.variable_names[i]}")

    # Create MIP model
    mip = Model("risk_slim")
    mip.setMinimize()

    # --- Add variables ---

    # Loss variable
    loss_var = mip.addVar(
        name="loss",
        vtype="C",
        lb=loss_min,
        ub=_ub_for_scip(loss_max),
        obj=w_pos,
    )

    # Rho variables
    rho_vars = []
    for j in range(P):
        v = mip.addVar(
            name="rho_%d" % j,
            vtype=_scip_vtype(rho_vtype[j], relax),
            lb=rho_lb[j],
            ub=rho_ub[j],
            obj=0.0,
        )
        rho_vars.append(v)

    # Alpha variables (skip those that would be dropped)
    alpha_vars = []
    alpha_var_map = {}  # j -> Variable, for constraint building
    for j in range(P):
        if j in skip_alpha:
            continue
        v = mip.addVar(
            name="alpha_%d" % j,
            vtype=_scip_vtype('B', relax),
            lb=0.0,
            ub=1.0,
            obj=C_0j[j],
        )
        alpha_vars.append(v)
        alpha_var_map[j] = v

    # Beta variables (multiclass only, skip those that would be dropped)
    beta_vars = []
    beta_var_map = {}
    if is_multiclass:
        for j in range(F):
            if j in skip_beta:
                continue
            v = mip.addVar(
                name="beta_%d" % j,
                vtype=_scip_vtype('B', relax),
                lb=0.0,
                ub=1.0,
                obj=mc_C_0j[j],
            )
            beta_vars.append(v)
            beta_var_map[j] = v

    # Auxiliary variable for objval
    objval_var = None
    if include_auxillary_variable_for_objval:
        print_from_function(
            "adding auxiliary variable for objval s.t. %1.4f <= objval <= %1.4f" % (objval_min, objval_max)
        )
        objval_var = mip.addVar(
            name="objval",
            vtype="C",
            lb=objval_min,
            ub=_ub_for_scip(objval_max),
            obj=0.0,
        )

    # Auxiliary variable for L0_norm
    l0_norm_var = None
    if include_auxillary_variable_for_L0_norm:
        print_from_function("adding auxiliary variable for L0_norm s.t. %d <= L0_norm <= %d" % (L0_min, L0_max))
        l0_norm_var = mip.addVar(
            name="L0_norm",
            vtype=_scip_vtype('I', relax),
            lb=L0_min,
            ub=L0_max,
            obj=0.0,
        )

    # Auxiliary variable for mc_L0_norm
    mc_l0_norm_var = None
    if include_auxillary_variable_for_mc_L0_norm:
        print_from_function(
            "adding auxiliary variable for mc_L0_norm s.t. %d <= L0_norm <= %d" % (mc_L0_min, mc_L0_max)
        )
        mc_l0_norm_var = mip.addVar(
            name="mc_L0_norm",
            vtype=_scip_vtype('I', relax),
            lb=mc_L0_min,
            ub=mc_L0_max,
            obj=0.0,
        )

    # --- Add constraints ---

    # L0-Norm LB Constraints: rho_j - rho_lb[j] * alpha_j >= 0
    for j in range(P):
        if j in skip_L0_lb:
            continue
        if j not in alpha_var_map:
            continue
        mip.addCons(
            rho_vars[j] - rho_lb[j] * alpha_var_map[j] >= 0.0,
            name="L0_norm_lb_%d" % j,
        )

    # L0-Norm UB Constraints: -rho_j + rho_ub[j] * alpha_j >= 0
    for j in range(P):
        if j in skip_L0_ub:
            continue
        if j not in alpha_var_map:
            continue
        mip.addCons(
            -rho_vars[j] + rho_ub[j] * alpha_var_map[j] >= 0.0,
            name="L0_norm_ub_%d" % j,
        )

    # Multiclass L0-Norm constraints
    if is_multiclass:
        num_classes = P // F
        feature_idx = 0
        for i in range(0, len(coef_set.variable_names), num_classes):
            if feature_idx in skip_mc_L0_lb or feature_idx not in beta_var_map:
                feature_idx += 1
                continue
            alphas_for_feature = []
            for k in range(num_classes):
                idx = i + k
                if idx in alpha_var_map:
                    alphas_for_feature.append(alpha_var_map[idx])
            if len(alphas_for_feature) > 0:
                # num_classes * beta_j - sum(alpha_ij) >= 0
                mip.addCons(
                    num_classes * beta_var_map[feature_idx] - quicksum(alphas_for_feature) >= 0.0,
                    name="mc_L0_norm_lb_%d" % feature_idx,
                )
                # num_classes * beta_j - sum(alpha_ij) <= 1  (i.e., -(expr) >= -1)
                # Using <= directly:
                mip.addCons(
                    num_classes * beta_var_map[feature_idx] - quicksum(alphas_for_feature) <= 1.0,
                    name="mc_L0_norm_ub_%d" % feature_idx,
                )
            feature_idx += 1

    # Objval definition constraint
    if include_auxillary_variable_for_objval:
        print_from_function("adding constraint so that objective value <= %s" % str(objval_max))
        if not is_multiclass:
            # objval = w_pos * loss + sum(C_0j * alpha_j)
            mip.addCons(
                -objval_var + w_pos * loss_var + quicksum(
                    C_0j[j] * alpha_var_map[j] for j in range(P) if j in alpha_var_map
                ) == 0.0,
                name="objval_def",
            )
        else:
            # objval = w_pos * loss + sum(C_0j * alpha_j) + sum(mc_C_0j * beta_j)
            mip.addCons(
                -objval_var + w_pos * loss_var
                + quicksum(C_0j[j] * alpha_var_map[j] for j in range(P) if j in alpha_var_map)
                + quicksum(mc_C_0j[j] * beta_var_map[j] for j in range(F) if j in beta_var_map)
                == 0.0,
                name="objval_def",
            )

    # L0_norm definition constraint: L0_norm = sum(alpha_j)
    if include_auxillary_variable_for_L0_norm:
        mip.addCons(
            l0_norm_var - quicksum(alpha_vars) == 0.0,
            name="L0_norm_def",
        )

    # mc_L0_norm definition constraint: mc_L0_norm = sum(beta_j)
    if include_auxillary_variable_for_mc_L0_norm:
        mip.addCons(
            mc_l0_norm_var - quicksum(beta_vars) == 0.0,
            name="mc_L0_norm_def",
        )

    # --- Build indices dict ---
    # C_0_alpha: objective coefficients for the alpha variables that were kept
    C_0_alpha = []
    for j in range(P):
        if j in alpha_var_map:
            C_0_alpha.append(C_0j[j])

    indices = {
        'loss': [loss_var],
        'rho': rho_vars,
        'alpha': alpha_vars,
        'L0_reg_ind': L0_reg_ind,
        'C_0_rho': C_0_rho,
        'C_0_alpha': C_0_alpha,
    }

    if is_multiclass:
        mc_C_0_beta = []
        for j in range(F):
            if j in beta_var_map:
                mc_C_0_beta.append(mc_C_0j[j])
        indices.update({
            'beta': beta_vars,
            'mc_L0_reg_ind': mc_L0_reg_ind,
            'mc_C_0_rho': mc_C_0_rho,
            'mc_C_0_beta': mc_C_0_beta,
        })

    if include_auxillary_variable_for_objval:
        indices['objval'] = [objval_var]

    if include_auxillary_variable_for_L0_norm:
        indices['L0_norm'] = [l0_norm_var]

    if include_auxillary_variable_for_mc_L0_norm:
        indices['mc_L0_norm'] = [mc_l0_norm_var]

    return mip, indices


def set_scip_parameters(model, param, display_progress=False):
    """
    Set SCIP parameters on a PySCIPOpt Model.

    Parameters
    ----------
    model : pyscipopt.Model
        The SCIP model to configure.
    param : dict
        Dictionary of parameter values. Recognized keys:
        - 'randomseed': int
        - 'mipgap': float
        - 'absmipgap': float
        - 'integrality_tolerance': float
        - 'sollimit': int
        - 'emphasis': str ('default', 'feasibility', 'optimality', etc.)
    display_progress : bool
        Whether to display solver progress.
    """
    if 'randomseed' in param:
        model.setParam("randomization/randomseedshift", int(param['randomseed']))

    if 'mipgap' in param:
        model.setParam("limits/gap", float(param['mipgap']))

    if 'absmipgap' in param:
        model.setParam("limits/absgap", float(param['absmipgap']))

    if 'integrality_tolerance' in param:
        model.setParam("numerics/feastol", float(param['integrality_tolerance']))

    if 'sollimit' in param:
        model.setParam("limits/maxsol", int(param['sollimit']))

    if 'poolsize' in param:
        model.setParam("limits/maxsol", int(param['poolsize']))

    # Display settings
    if display_progress:
        model.setParam("display/verblevel", 4)
    else:
        model.setParam("display/verblevel", 0)
        model.hideOutput()

    # Emphasis
    emphasis = param.get('emphasis', 'default')
    if emphasis != 'default':
        emphasis_map = {
            'feasibility': 1,
            'optimality': 2,
            'counter': 0,
        }
        if emphasis in emphasis_map:
            model.setEmphasis(emphasis_map[emphasis])

    return model


def add_mip_starts(mip, indices, pool, max_mip_starts=float('inf')):
    """
    Add MIP start solutions from a SolutionPool to a PySCIPOpt model.

    Parameters
    ----------
    mip : pyscipopt.Model
        The SCIP model.
    indices : dict
        Variable indices dict from create_risk_slim.
    pool : SolutionPool
        Pool of candidate solutions.
    max_mip_starts : int or float
        Maximum number of MIP starts to add.
    """
    pool = pool.distinct().sort()

    n_added = 0
    for objval, solution in zip(pool.objvals, pool.solutions):
        if n_added >= max_mip_starts:
            break

        sol = mip.createSol()
        for var, val in zip(indices['rho'], solution):
            mip.setSolVal(sol, var, float(val))

        # Set alpha values
        rho_array = np.array(solution)
        alpha_nonzero = np.flatnonzero(rho_array[indices['L0_reg_ind']])
        # Map from L0_reg positions back to alpha variable positions
        # alpha_vars correspond to the non-skipped indices; we set all to 0 first
        # then set nonzero ones to 1
        for var in indices['alpha']:
            mip.setSolVal(sol, var, 0.0)

        # The alpha variables correspond to the non-dropped positions.
        # We need to figure out which alpha vars correspond to nonzero rho values.
        # L0_reg_ind tells us which rho positions are regularized.
        # alpha vars are for the regularized (and non-dropped) positions.
        # Since alpha vars may have been dropped, we match by name.
        reg_indices = np.flatnonzero(indices['L0_reg_ind'])
        for var in indices['alpha']:
            var_name = var.name
            # Extract j from alpha_j
            j = int(var_name.split('_')[1])
            if rho_array[j] != 0:
                mip.setSolVal(sol, var, 1.0)

        # Set loss value if available
        if 'loss' in indices and objval is not None:
            L0_penalty = sum(
                c * (1.0 if rho_array[j] != 0 else 0.0)
                for j, c in _iter_alpha_costs(indices)
            )
            loss_val = objval - L0_penalty
            mip.setSolVal(sol, indices['loss'][0], float(loss_val))

        # Set objval auxiliary variable
        if 'objval' in indices:
            mip.setSolVal(sol, indices['objval'][0], float(objval))

        # Set L0_norm auxiliary variable
        if 'L0_norm' in indices:
            l0_val = sum(1.0 for var in indices['alpha']
                         if mip.getSolVal(sol, var) > 0.5)
            mip.setSolVal(sol, indices['L0_norm'][0], l0_val)

        mip.addSol(sol)
        n_added += 1

    return mip


def _iter_alpha_costs(indices):
    """Yield (rho_index, cost) for each alpha variable."""
    for var, cost in zip(indices['alpha'], indices['C_0_alpha']):
        j = int(var.name.split('_')[1])
        yield j, cost


def convert_to_risk_slim_solution(rho, indices, loss=None, objval=None):
    """
    Convert coefficient vector 'rho' into a list of (Variable, value) pairs
    for use with PySCIPOpt setSolVal.

    Parameters
    ----------
    rho : array-like
        Coefficient vector.
    indices : dict
        Variable indices from create_risk_slim.
    loss : float or None
        Loss value; computed from objval if not provided.
    objval : float or None
        Objective value; computed from loss if not provided.

    Returns
    -------
    vals : list of (Variable, float)
        Variable-value pairs for the solution.
    objval : float
        Computed objective value.
    """
    rho = np.asarray(rho, dtype=float)
    vals = []

    # rho
    for var, val in zip(indices['rho'], rho):
        vals.append((var, float(val)))

    # alpha
    alpha = np.zeros(len(indices['alpha']))
    # Match alpha variables to rho positions via L0_reg_ind
    for i, var in enumerate(indices['alpha']):
        j = int(var.name.split('_')[1])
        if rho[j] != 0:
            alpha[i] = 1.0

    for var, val in zip(indices['alpha'], alpha):
        vals.append((var, float(val)))

    C_0_alpha = np.array(indices['C_0_alpha'])
    L0_penalty = float(np.sum(C_0_alpha * alpha))

    # loss
    need_loss = 'loss' in indices
    need_objval = 'objval' in indices
    need_L0_norm = 'L0_norm' in indices

    if need_loss:
        if loss is None:
            if objval is not None:
                loss = objval - L0_penalty
            # else: caller must handle compute_loss externally
        if loss is not None:
            vals.append((indices['loss'][0], float(loss)))

    if need_objval:
        if objval is None:
            if loss is not None:
                objval = loss + L0_penalty
        if objval is not None:
            vals.append((indices['objval'][0], float(objval)))

    if need_L0_norm:
        vals.append((indices['L0_norm'][0], float(np.sum(alpha))))

    return vals, objval


def mc_convert_to_risk_slim_solution(rho, indices, loss=None, objval=None):
    """
    Convert coefficient vector 'rho' into a list of (Variable, value) pairs
    for multiclass RiskSLIM formulation.

    Parameters
    ----------
    rho : array-like
        Coefficient vector.
    indices : dict
        Variable indices from create_risk_slim (multiclass).
    loss : float or None
        Loss value.
    objval : float or None
        Objective value.

    Returns
    -------
    vals : list of (Variable, float)
        Variable-value pairs for the solution.
    objval : float
        Computed objective value.
    """
    rho = np.asarray(rho, dtype=float)
    vals = []

    # rho
    for var, val in zip(indices['rho'], rho):
        vals.append((var, float(val)))

    # alpha
    alpha = np.zeros(len(indices['alpha']))
    for i, var in enumerate(indices['alpha']):
        j = int(var.name.split('_')[1])
        if rho[j] != 0:
            alpha[i] = 1.0

    for var, val in zip(indices['alpha'], alpha):
        vals.append((var, float(val)))

    C_0_alpha = np.array(indices['C_0_alpha'])
    L0_penalty = float(np.sum(C_0_alpha * alpha))

    # beta
    mc_L0_reg_ind = indices['mc_L0_reg_ind']
    beta = np.zeros(len(indices['beta']))
    # Determine which features have nonzero rho values
    n_features = mc_L0_reg_ind.shape[0]
    n_classes = len(rho) // n_features
    rho_reshaped = rho.reshape(n_features, n_classes)
    nonzero_features = np.count_nonzero(rho_reshaped, axis=1) > 0
    # beta vars are for non-dropped features; match by name
    for i, var in enumerate(indices['beta']):
        j = int(var.name.split('_')[1])
        if j < n_features and nonzero_features[j]:
            beta[i] = 1.0

    for var, val in zip(indices['beta'], beta):
        vals.append((var, float(val)))

    mc_C_0_beta = np.array(indices['mc_C_0_beta'])
    mc_L0_penalty = float(np.sum(mc_C_0_beta * beta))

    # loss
    need_loss = 'loss' in indices
    need_objval = 'objval' in indices
    need_L0_norm = 'L0_norm' in indices
    need_mc_L0_norm = 'mc_L0_norm' in indices

    if need_loss:
        if loss is None:
            if objval is not None:
                loss = objval - L0_penalty - mc_L0_penalty
        if loss is not None:
            vals.append((indices['loss'][0], float(loss)))

    if need_objval:
        if objval is None:
            if loss is not None:
                objval = loss + L0_penalty + mc_L0_penalty
        if objval is not None:
            vals.append((indices['objval'][0], float(objval)))

    if need_L0_norm:
        vals.append((indices['L0_norm'][0], float(np.sum(alpha))))

    if need_mc_L0_norm:
        vals.append((indices['mc_L0_norm'][0], float(np.sum(beta))))

    return vals, objval
