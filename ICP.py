import argparse
import pathlib

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree  # For efficient nearest neighbor search

class ICP:
    def __init__(self, file_x, file_y, dmax=0.25, num_iters=50):
        """
        Initialize the ICP class with the file paths for the point clouds.

        Args:
            file_x (str): Path to the file containing point cloud X.
            file_y (str): Path to the file containing point cloud Y.
            dmax (float): Maximum distance for correspondences.
            num_iters (int): Number of ICP iterations to perform.
        """
        # Load point cloud data
        self.X = np.loadtxt(file_x, dtype=float)
        self.Y = np.loadtxt(file_y, dtype=float)

        # Parameters
        self.dmax = dmax
        self.num_iters = num_iters

        # Initial guess for translation (t) and rotation (R)
        self.initial_t = np.zeros((3, 1))  # Translation vector
        self.initial_R = np.eye(3)         # Rotation matrix

        # Build KD-Tree for point cloud Y once, since Y doesn't change
        self.Y_tree = cKDTree(self.Y)

        # Error and number of matched points, before the first iteration and after each one
        self.rmse_history = []
        self.match_history = []

    def estimate_correspondences(self, t, R):
        """
        Estimate correspondences between point cloud X and Y using KD-Tree for efficiency.

        Args:
            t (np.ndarray): Current translation vector.
            R (np.ndarray): Current rotation matrix.

        Returns:
            np.ndarray: Array of correspondences as pairs of indices (i, j).
        """
        # Apply the transformation to all points in X
        transformed_X = (R @ self.X.T).T + t.T  # Shape: (N, 3)

        # Query the KD-tree for nearest neighbors within dmax distance
        distances, indices = self.Y_tree.query(transformed_X, distance_upper_bound=self.dmax)

        # Filter out invalid indices (where distance is infinite)
        valid = np.isfinite(distances)
        correspondences = np.column_stack((np.where(valid)[0], indices[valid]))

        return correspondences.astype(int)

    def compute_optimal_rigid_registration(self, correspondences):
        """
        Compute the optimal rigid transformation (rotation and translation) based on correspondences.

        Args:
            correspondences (np.ndarray): Array of correspondences as pairs of indices (i, j).

        Returns:
            tuple: Optimal translation vector (t_opt) and rotation matrix (R_opt).
        """
        K = correspondences.shape[0]
        if K == 0:
            print("No correspondences found. Returning initial estimates.")
            return self.initial_t, self.initial_R  # No correspondences found

        # Extract corresponding points using array indexing for efficiency
        indices_X = correspondences[:, 0]
        indices_Y = correspondences[:, 1]

        x_corr = self.X[indices_X]
        y_corr = self.Y[indices_Y]

        # Calculate means of both point sets
        x_mean = np.mean(x_corr, axis=0)
        y_mean = np.mean(y_corr, axis=0)

        # Deviation from the mean
        x_dev = x_corr - x_mean
        y_dev = y_corr - y_mean

        # Compute cross-covariance matrix W
        W = y_dev.T @ x_dev

        # Compute SVD of the covariance matrix W
        U, _, Vt = np.linalg.svd(W)

        # Compute the optimal rotation matrix
        R_opt = U @ Vt
        # Ensure R_opt is a proper rotation matrix (determinant = 1)
        if np.linalg.det(R_opt) < 0:
            Vt[-1, :] *= -1
            R_opt = U @ Vt

        # Compute the optimal translation vector
        t_opt = y_mean.reshape(3, 1) - R_opt @ x_mean.reshape(3, 1)

        return t_opt, R_opt

    def run_icp(self, verbose=False):
        """
        Run the ICP algorithm for the configured number of iterations.

        Args:
            verbose (bool): If True, print iteration details.

        Returns:
            tuple: Final translation vector and rotation matrix after ICP iterations.
        """
        t, R = self.initial_t.copy(), self.initial_R.copy()
        self.rmse_history = [self.rmse(t, R)]
        self.match_history = [len(self.estimate_correspondences(t, R))]
        for iter_num in range(self.num_iters):
            correspondences = self.estimate_correspondences(t, R)
            if correspondences.shape[0] == 0:
                print("No correspondences found. ICP has stopped.")
                break

            # The registration uses the original points of X, so it already gives the
            # full transformation from X to Y. It replaces the last estimate.
            t, R = self.compute_optimal_rigid_registration(correspondences)
            self.rmse_history.append(self.rmse(t, R))
            self.match_history.append(len(self.estimate_correspondences(t, R)))

            if verbose:
                print(f"Iteration {iter_num + 1}:")
                print("Translation (t):\n", t)
                print("Rotation (R):\n", R)
                print("---------------------------")

        return t, R

    def rmse(self, t, R):
        """
        Root mean square distance from every transformed point of X to its nearest point in Y.

        Args:
            t (np.ndarray): Translation vector.
            R (np.ndarray): Rotation matrix.

        Returns:
            float: RMS distance, in the unit of the point clouds.
        """
        distances, _ = self.Y_tree.query(self.transform(self.X, t, R))
        return float(np.sqrt(np.mean(distances**2)))

    def transform(self, X, t, R):
        """
        Apply the transformation to a given point cloud.

        Args:
            X (np.ndarray): Point cloud to be transformed.
            t (np.ndarray): Translation vector.
            R (np.ndarray): Rotation matrix.

        Returns:
            np.ndarray: Transformed point cloud.
        """
        return (R @ X.T).T + t.T

    def visualize(self, transformed_X, output_dir):
        """
        Save the point clouds before and after the alignment, and the error per iteration.

        Args:
            transformed_X (np.ndarray): The transformed point cloud X.
            output_dir (pathlib.Path): Folder for the plots.
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        # Point clouds with the same limits and the same scale on all axes
        points = np.vstack((self.X, self.Y, transformed_X))
        low, high = points.min(axis=0), points.max(axis=0)
        fig = plt.figure(figsize=(14, 6.5))
        for i, (title, cloud) in enumerate((("Before ICP", self.X), ("After ICP", transformed_X))):
            ax = fig.add_subplot(1, 2, i + 1, projection="3d")
            ax.scatter(*self.Y.T, c="tab:blue", s=2, label="Point cloud Y")
            ax.scatter(*cloud.T, c="tab:red", s=2, label="Point cloud X")
            ax.set(title=title, xlabel="X", ylabel="Y", zlabel="Z")
            ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]))
            ax.set_box_aspect(high - low)
            ax.legend(markerscale=5)
        fig.tight_layout()
        fig.savefig(output_dir / "alignment.png", dpi=150)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        axes[0].plot(self.rmse_history, "-o", ms=4)
        axes[0].set(title="Distance from X to Y", xlabel="Iteration", ylabel="RMS distance", ylim=(0, None))
        axes[1].plot(np.array(self.match_history) / len(self.X) * 100, "-o", ms=4)
        axes[1].set(title="Matched points", xlabel="Iteration", ylabel="Share of X [%]", ylim=(0, 105))
        for ax in axes:
            ax.grid(alpha=0.4)
        fig.tight_layout()
        fig.savefig(output_dir / "convergence.png", dpi=150)


if __name__ == "__main__":
    base_dir = pathlib.Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Align two point clouds with ICP")
    parser.add_argument("--x", default=base_dir / "data" / "pclX.txt", help="point cloud to move")
    parser.add_argument("--y", default=base_dir / "data" / "pclY.txt", help="fixed point cloud")
    parser.add_argument("--dmax", type=float, default=0.25, help="maximum matching distance")
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--output-dir", type=pathlib.Path, default=base_dir / "results")
    parser.add_argument("--show", action="store_true", help="open the plots")
    args = parser.parse_args()

    icp = ICP(args.x, args.y, dmax=args.dmax, num_iters=args.iterations)
    final_t, final_R = icp.run_icp()

    print("Final Translation (t):\n", final_t)
    print("Final Rotation (R):\n", final_R)
    print(f"RMS distance: {icp.rmse_history[0]:.4f} -> {icp.rmse_history[-1]:.4f}")
    print(f"Matched points: {icp.match_history[0]} -> {icp.match_history[-1]} of {len(icp.X)}")

    icp.visualize(icp.transform(icp.X, final_t, final_R), args.output_dir)
    print(f"Plots saved in {args.output_dir}")
    if args.show:
        plt.show()
