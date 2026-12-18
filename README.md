# Global Lanczos with stochastic error correction

*This code accompanies the paper ["Global Lanczos with stochastic error correction for trace estimation of matrix functions"](https://arxiv.org/abs/2611.18864) by Michele Rinelli, Igor Simunec and Robbe Vermeiren.*

This Julia code estimates the trace of a matrix function, $\mathrm{Tr}(f(A))$, for a large, sparse, symmetric matrix $A$. Examples are the log-determinant, the trace of the inverse and the Estrada index of a graph.

Our methods first run a few steps of the global Lanczos method started from the identity matrix, which gives a deterministic approximation of the trace. The error of this approximation is itself the trace of a matrix function, which we estimate with a stochastic trace estimator and add as a correction.

The code contains:

- **our hybrid methods** ([gl_correction.jl](src/trace/gl_correction.jl)): GLHutch, GLXTrace and GLXNysTrace
- **the methods we compare with**:
  - [Hutchinson's estimator](src/trace/hutchinson.jl)
  - [XTrace](src/trace/xtrace.jl) and [XNysTrace](src/trace/xnystrace.jl)
  - [stochastic probing](src/trace/stoch_probing.jl)

## Quickstart

Install [Julia](https://julialang.org/downloads/) (we used version 1.13.4) and, from the main folder of this repository, install the required packages:

```
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Then run the [template](experiments/template.jl), which takes about 2 minutes once the packages are installed:

```
julia --project=. experiments/template.jl
```

It compares the estimators for the log-determinant of a shifted graph Laplacian of the Minnesota road network, and saves this plot and its data in `experiments/results/minnesota_template`:

<p align="center">
  <img src="images/template_output.png" width="600" alt="Relative error against CPU time for each estimator, as plotted by the template">
</p>

The lines show the mean relative error over 20 runs. The hybrid methods (solid lines) start from the last point of global Lanczos (GL, black), and already a cheap correction reduces its error considerably.

## Experiments of the paper

| Trace | `bcsstk29` (Figure 5.1) | `usroads-48` (Figure 5.2) |
|---|---|---|
| Square root | | [sqrt.jl](experiments/usroads48/sqrt.jl) |
| Inverse | [inverse.jl](experiments/bcsstk29/inverse.jl) | [inverse.jl](experiments/usroads48/inverse.jl) |
| Exponential | [exp.jl](experiments/bcsstk29/exp.jl) | [exp.jl](experiments/usroads48/exp.jl) |
| Log-determinant | [logdet.jl](experiments/bcsstk29/logdet.jl) | [logdet.jl](experiments/usroads48/logdet.jl) |

The `bcsstk29` scripts also compute the spectra shown in the first panel of Figure 5.1. Run a script with, for example:

```
julia --project=. experiments/bcsstk29/exp.jl
```

> [!IMPORTANT]
> **Lower the number of repetitions first.** The scripts repeat every estimator 20 times, as in the paper, which takes from about 45 minutes to 4 hours per script. Set `nreps=20` to, for example, `nreps=1` in the script to bring this down to roughly 3 to 15 minutes.

Some further remarks:

- The results are saved in `experiments/results`.
- We ran the experiments on a laptop with 16 GB of memory. If you have less, remove the largest values of `samples`.
- `usroads48/sqrt.jl` first computes a reference value, which takes another 20 to 30 minutes. It is saved and reused in later runs.

## Your own experiments

You can use the code with a matrix and function of your choice. Copy [experiments/template.jl](experiments/template.jl) and change its four parts:

1. **Matrix.** Any sparse symmetric matrix, see below.
2. **Function.** Choose one of the available functions (logarithm, inverse, powers, square root, entropy, exponential) or define your own. The template explains what is needed.
3. **Reference trace**, used to compute the errors. The template uses all eigenvalues of $A$. For larger matrices, [reference.jl](experiments/common/reference.jl) has alternatives.
4. **Estimators.** Choose the methods to compare and their parameters.

### Using your own matrix

The [matrices](matrices) folder contains the matrix `minnesota` for the template and the two matrices used in the paper, `bcsstk29` and `usroads-48`. The code does not download matrices. To use a different matrix: 

1. Download a symmetric matrix in *Matrix Market* format, for example from the [SuiteSparse Matrix Collection](https://sparse.tamu.edu), and extract the `.mtx` file.
2. Put it in the folder `matrices`, for example as `matrices/my_matrix.mtx`.
3. Load it in your script by its name, without the extension:

```julia
A = load_matrix("my_matrix")                            # the matrix itself
A = adjacency(load_matrix("my_matrix"))                 # adjacency matrix of a graph
A = shifted_laplacian(load_matrix("my_matrix"), 0.1)    # graph Laplacian + 0.1 I
```


## Structure

- [src](src): the trace estimators ([src/trace](src/trace)) and their building blocks ([src/util](src/util))
- [experiments](experiments): the template, the scripts of the paper, and their shared code ([experiments/common](experiments/common))
- [matrices](matrices): test matrices from the [SuiteSparse Matrix Collection](https://sparse.tamu.edu)

## License

The code is distributed under the MIT License. See the [LICENSE](LICENSE) file for copyright notices and details.

The [test matrices](matrices) come from the [SuiteSparse Matrix Collection](https://sparse.tamu.edu/about) and are distributed under the [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/).

T. A. Davis and Y. Hu, [*The University of Florida Sparse Matrix Collection*](https://doi.org/10.1145/2049662.2049663), ACM Transactions on Mathematical Software, 38(1), Article 1, 2011.
