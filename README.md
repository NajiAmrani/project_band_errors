# PROJECT BAND ERRORS

All the code can be run from the `project_band_errors_statement.jl` notebook.
The code for the responses to task 2, task 4 and task 5 are stored in seperate '.jl' scripts.
These scripts are included in the notebook at each section, their functions are called from the cells in the notebook.
Task 4 runs quite long and doesnt have any cached files, however the final plots from this task (and also from task 2) are also saved inside the `plots/` folder. Furthermor, cached files from the tasks are saved in `full_geom_grid_results/`, `geom_grid_results/`, `grad_corr_results/`, `results/`, `scf_grid_results/` and `struct_corr_results/`. The cached files are loaded automatically to avoid repeating heavy computations. To recompute everything, delete the files in the mentioned folders (or remove only the specific .jld2 or .jls files you want to rerun).

The script `heavy_func.jl` contains the function run_or_load, which is used in tasks 2 and 4 for the automatic loading and caching. The scripts `intro_funcs.jl` and `intro_vars.jl` contain functions from the introduction part of the notebook, which might be used inside functions from other tasks.
