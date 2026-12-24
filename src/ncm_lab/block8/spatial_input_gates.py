"""Prospectively registered development gates for the spatial-input crossover."""

from .goal_state_evaluation import wall_contrast
from .goal_state_statistics import paired_statistics
from .spatial_input_statistics import route_contrasts, switch_contrast


def protections(profiles, retention):
    result = {}
    for representation in ("raster", "table"):
        name = "P/" + representation + "/native"
        row, details = profiles[name], profiles[name]["diagnostics"]
        result[representation] = dict(
            graph=row["structured"]["graph"]["solve"]["root_counts"]["complete"] >= 4,
            exposed_sudoku=row["structured"]["sudoku"]["fit_solve"]["root_counts"]["complete"] >= 3,
            correct_prefix_sudoku=details["oracle"]["sudoku_solve"]["values_correct"] >= 232,
            free_sudoku=details["sudoku_free"]["solve"][0] >= 118,
            maze_admission=sum(value["admitted"] for value in details["maze_development"].values()) == 8,
            conceptarc_admission=row["structured"]["conceptarc"]["solve"]["root_counts"]["admitted"] >= 3,
            native_retention=retention["P/" + representation + "/native"],
            causal_retention=retention["P/" + representation + "/causal"])
    return result


def gates(profiles, routes, walls, switches, locals_by_cell, fits, retention, roots, budget):
    guards = protections(profiles, retention)
    outcomes = {}
    for representation in ("raster", "table"):
        cell = "P/" + representation + "/native"
        treatment, totals = routes[cell], routes[cell]["totals"]
        controls = ("E/raster/native", "E/table/native")
        changes = {name: route_contrasts(treatment, routes[name], budget) for name in controls}
        remote = {name: switch_contrast(switches[cell], switches[name], budget) for name in controls}
        wall_changes = {name: wall_contrast(walls[cell], walls[name], budget) for name in controls}
        admitted = totals["admitted_queries"] >= 122
        primary = admitted and totals["j8"] >= 8 and sum(
            value["j8"] and value["detour"] for value in treatment["pairs"].values()) >= 3
        primary &= all(value["all"]["j8"]["net"] >= 6 and value["opening"]["j8"]["net"] > 0
                       and value["late"]["j8"]["net"] > 0 for value in changes.values())
        partial = admitted and all(value["all"]["leading"]["difference"] >= 1
                   and value["all"]["through"]["net"] >= 6 and value["opening"]["through"]["net"] >= 2
                   and value["late"]["through"]["net"] >= 2 for value in changes.values())
        fit = fits[cell]
        fit_total = fit["totals"]
        fit_ok = (fit_total["admitted_queries"] >= 60 and fit_total["j8"] >= 8 and fit_total["through"] >= 12
                  and all(sum(row["j8"] and row["pivot"] == pivot for row in fit["pairs"].values()) >= 3 for pivot in (0, 4)))
        fit_failed = fit_total["admitted_queries"] >= 60 and fit_total["j8"] <= 2 and fit_total["through"] < 6
        remote_total = switches[cell]["totals"]
        remote_ok = (remote_total["admitted"] >= 74 and remote_total["opening"] >= 6 and remote_total["away_openings"] >= 2
                     and all(value["all"]["opening"]["net"] >= 4 and value["9"]["opening"]["net"] > 0
                             and value["13"]["opening"]["net"] > 0 for value in remote.values()))
        local = locals_by_cell[cell]
        local_ok = (admitted and local["legal_opening"] >= 110 and local["away_correct"] >= 16
                    and local["away"]["toward_distractor"]["correct"] >= 5 and local["correct_first"] >= 74
                    and local["correct_first"] - locals_by_cell["E/raster/native"]["correct_first"] >= 12)
        solved_away = False
        for pair in treatment["pairs"].values():
            for key in pair["members"]:
                value = treatment["individuals"][key]
                solved_away |= bool(value["pivot_away"] and value["solved"])
        solving = (totals["solved_queries"] >= 8 and totals["solved"] >= 2 and solved_away
                   and any(pair["distance"] >= 18 and pair["solved_queries"] for pair in treatment["pairs"].values())
                   and all(totals["solved_queries"] - routes[name]["totals"]["solved_queries"] >= 6 for name in controls))
        details = profiles[cell]["diagnostics"]
        previous = profiles["joint_concentrated-native"]["diagnostics"]["maze_development"]
        progress = paired_statistics({key: value["p8"] for key, value in details["maze_development"].items()},
                                     {key: value["p8"] for key, value in previous.items()},
                                     {key: roots[key]["difficulty"] for key in previous}, budget, maximum=8)
        old_transfer = details["maze_p8"] >= 30 and progress["gains"] >= 4
        wall_transfer = (walls[cell]["totals"]["through"] >= 6 and walls[cell]["strata"]["4"]["through"] >= 2
                         and all(value["all"]["through"]["net"] >= 3 for value in wall_changes.values()))
        protected = all(guards[representation].values())
        component = all((protected, fit_ok, primary, solving, remote_ok, old_transfer, wall_transfer))
        outcomes[representation] = dict(protections=guards[representation], protected=protected,
            primary_joint_execution=bool(primary), partial_progress=bool(partial), reliable_fit=fit_ok,
            fit_failed_at_dose=fit_failed, remote_sensitivity=remote_ok, local_binding=local_ok,
            complete_solving=bool(solving), legacy_maze_transfer=old_transfer, wall_transfer=wall_transfer,
            maze_input_component=component,
            four_suite_gain=profiles["P/raster/native"]["against_joint_concentrated"]["solve_gate"],
            route_comparisons=changes, switch_comparisons=remote, wall_comparisons=wall_changes,
            legacy_progress=progress)
    return dict(outcomes=outcomes, maze_input_component=outcomes["table"]["maze_input_component"],
                unchanged_raster_component=outcomes["raster"]["maze_input_component"],
                cross_suite_component=outcomes["table"]["maze_input_component"] and outcomes["table"]["four_suite_gain"],
                historical_exposure_protections_failed=True, scaling_authorized=False)
