# Point Cloud Alignment with ICP

By Abhinav Kumar

This project lines up two 3D point clouds of the same object with the iterative closest point (ICP) algorithm. It is written with NumPy; SciPy is only used to find nearest neighbors.

![The two point clouds before and after ICP](results/alignment.png)

## Results

Both clouds have 5,750 points.

| | Before | After 50 iterations |
|---|---|---|
| RMS distance from X to Y | 0.248 | 0.007 |
| Points of X with a match within 0.25 | 57% | 100% |

![Distance and matched points per iteration](results/convergence.png)

The distance stops changing after 37 iterations.

As a second check, I moved cloud X by a known rotation and translation and added a little noise. ICP found the rotation to within 0.004 degrees and the translation to within 0.00004.

## How it works

ICP looks for the rotation $\mathbf{R}$ and translation $\mathbf{t}$ that move cloud X onto cloud Y. It repeats two steps.

**1. Match the points.** Every point $\mathbf{x}_i$ is moved with the current estimate and matched with its nearest point in Y. Pairs that are further apart than `dmax` are left out. A k-d tree makes this search fast.

**2. Find the best motion for these pairs.** For $K$ pairs $(\mathbf{x}_k, \mathbf{y}_k)$ this means minimizing

```math
\min_{\mathbf{R}, \mathbf{t}} \; \sum_{k=1}^{K} \left\lVert \mathbf{y}_k - (\mathbf{R}\mathbf{x}_k + \mathbf{t}) \right\rVert^2
```

This has an exact solution. With the centers $\bar{\mathbf{x}}$ and $\bar{\mathbf{y}}$ of the matched points:

```math
\mathbf{W} = \sum_{k=1}^{K} (\mathbf{y}_k - \bar{\mathbf{y}})(\mathbf{x}_k - \bar{\mathbf{x}})^\top = \mathbf{U}\mathbf{S}\mathbf{V}^\top
```

```math
\mathbf{R} = \mathbf{U}\mathbf{V}^\top, \qquad \mathbf{t} = \bar{\mathbf{y}} - \mathbf{R}\bar{\mathbf{x}}
```

If $\det(\mathbf{U}\mathbf{V}^\top) = -1$, the result is a mirror image. The sign of the last row of $\mathbf{V}^\top$ is then flipped to get a real rotation.

The pairs always use the original points of X, so each result is the complete motion from X to Y and replaces the last one. Better motion gives better matches, and better matches give better motion, until nothing changes.

## Run it

```bash
pip install -r requirements.txt
python ICP.py
```

It prints the rotation, the translation and the error, and saves the plots in `results/`.

| Option | Meaning |
|---|---|
| `--x`, `--y` | Your own point clouds: text files with one `x y z` point per line |
| `--dmax` | Maximum matching distance, 0.25 by default |
| `--iterations` | Number of iterations, 50 by default |
| `--output-dir` | Folder for the plots |
| `--show` | Also open the plots in windows |

## Limitations

- **It needs a rough start.** ICP begins with no motion at all. If the clouds are far apart or strongly rotated, it can settle on a wrong alignment.
- **`dmax` depends on the data.** It must fit the size of the object and the first offset.
- **It always runs all iterations.** There is no early stop.

## Files

- `ICP.py`: the algorithm and the plots
- `data/`: the two point clouds
- `results/`: the plots
