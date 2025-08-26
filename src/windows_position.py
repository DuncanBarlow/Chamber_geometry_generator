import json
from enum import Enum
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import solve_ivp


class Method(Enum):
    charged_particles = "charged_particles"
    icosahedron = "icosahedron"


class WindowsPosition:
    def __init__(
        self,
        chamber_radius: float = 5,
        slot_number: int = 24,
        method: Method = Method.charged_particles,
        extra_return: bool = False,
    ):
        self._chamber_radius = chamber_radius
        self._slot_number = slot_number
        self._method = method
        self._save = False
        self._saving_path: str | Path = Path(__file__).parent
        self.extra_return = extra_return
        np.random.seed(42)

    @property
    def slot_number(self):
        return self._slot_number

    @slot_number.setter
    def slot_number(self, number: int):
        self._slot_number = number

    @property
    def chamber_radius(self):
        return self._chamber_radius

    @chamber_radius.setter
    def chamber_radius(self, cr: float):
        self._chamber_radius = cr

    @property
    def saving_path(self):
        return self._saving_path

    @saving_path.setter
    def saving_path(self, path: str | Path):
        self._save = True
        self._saving_path = path

    def compute_windows_position(self):
        # Sample uniformly on a sphere
        if self._method == Method.charged_particles:
            t_out, x_out, dx_out = self.charged_particle_position_simulation()

        if self._save:
            self._write_particle_position(
                x_out[:, :, -1] / self.chamber_radius,
            )
        if self.extra_return:
            return t_out, x_out, dx_out
        else:
            return x_out[:, :, -1]

    def _write_particle_position(self, x):
        def _rotation(points):
            zmax_idx = np.argmax(points[:, 2])
            zmax_point = points[zmax_idx]

            r = np.linalg.norm(zmax_point)

            v = zmax_point / r
            target = np.array([0, 0, 1])

            rotation_axis = np.cross(v, target)

            if np.allclose(rotation_axis, 0):
                if np.allclose(v, target):
                    return points
                else:
                    if not np.allclose(v[:, 2], 0):
                        rotation_axis = np.array([-v[1], v[0], 0])
                    else:
                        rotation_axis = np.array([1, 0, 0])

            rotation_axis /= np.linalg.norm(rotation_axis)

            cos_angle = np.dot(v, target)
            angle = np.arccos(np.clip(cos_angle, -1, 1))

            K = np.array(
                [
                    [0, -rotation_axis[2], rotation_axis[1]],
                    [rotation_axis[2], 0, -rotation_axis[0]],
                    [-rotation_axis[1], rotation_axis[0], 0],
                ]
            )
            rotation_matrix = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * np.dot(K, K)
            rotated_points = np.dot(points, rotation_matrix.T)
            return rotated_points

        x = _rotation(x)

        if self.saving_path:
            # path_data = Path(__file__).parent / "windows_position.json"
            if self.saving_path.exists():
                with open(self.saving_path) as file:
                    data = json.load(file)
            else:
                data = dict()
        else:
            self.saving_path = Path(__file__).parent / "windows_position.json"
            if self.saving_path.exists():
                with open(self.saving_path) as file:
                    data = json.load(file)
            else:
                data = dict()

        if self._method.value not in data.keys():
            # if f"M{self.slot_number}" not in data.keys():
            data[self._method.value] = {
                f"M{self.slot_number}": {
                    "x": list(x[:, 0]),
                    "y": list(x[:, 1]),
                    "z": list(x[:, 2]),
                }
            }
        else:
            if f"M{self.slot_number}" not in data[self._method.value].keys():
                data[self._method.value][f"M{self.slot_number}"] = {
                    "x": list(x[:, 0]),
                    "y": list(x[:, 1]),
                    "z": list(x[:, 2]),
                }

        # else:
        with open(self.saving_path, "w") as file:
            json.dump(data, file)

    def charged_particle_position_simulation(self):
        def _pairwise_interactions(X, alpha=-1.5, beta=1):
            """Compute tangential net forces from pairwise interactions on a sphere."""
            n, ndim = X.shape
            assert ndim == 3, "This function expects 3D positions."

            # Compute pairwise distance vectors and squared distances
            diff = X[:, None, :] - X[None, :, :]  # shape: (n, n, 3)
            d2 = np.sum(diff**2, axis=-1) + np.eye(n)  # shape: (n, n), avoid div by zero with eye()

            # Compute raw forces
            F = (diff**beta) * d2[..., None] ** alpha  # shape: (n, n, 3)
            F = np.nansum(F, axis=1)  # Net force on each particle, shape: (n, 3)

            # Project forces to tangent space of sphere
            X_norm = X / np.linalg.norm(X, axis=1, keepdims=True)
            F_tangent = F - np.sum(F * X_norm, axis=1, keepdims=True) * X_norm

            return F_tangent

        def _charged_particles(t, u, ndim):
            """Compute velocity and acceleration of repulsive particles on unit sphere."""
            n = len(u) // (2 * ndim)
            x = u[: n * ndim].reshape(n, ndim)
            dx = u[n * ndim :].reshape(n, ndim)

            # Ensure positions stay on sphere
            x = x / np.linalg.norm(x, axis=1, keepdims=True)

            # Compute acceleration
            ddx = _pairwise_interactions(x)

            # Project velocity update to tangent space (optional: for geodesic motion)
            x_norm = x / np.linalg.norm(x, axis=1, keepdims=True)
            ddx = ddx - np.sum(ddx * x_norm, axis=1, keepdims=True) * x_norm

            return np.concatenate((dx.ravel(), ddx.ravel() - dx.ravel()))

        phi = np.random.uniform(0, 2 * np.pi, self.slot_number)
        theta = np.arccos(2 * np.random.rand(self.slot_number) - 1)

        x = np.zeros((self.slot_number, 3))
        x[:, 0] = np.sin(theta) * np.cos(phi)
        x[:, 1] = np.sin(theta) * np.sin(phi)
        x[:, 2] = np.cos(theta)
        # x[:,2] = rs

        # Random tangential velocities
        v = np.random.randn(self.slot_number, 3)
        x_norm = x / np.linalg.norm(x, axis=1, keepdims=True)
        dx = v - np.sum(v * x_norm, axis=1, keepdims=True) * x_norm

        # TODO: set a stop on energy
        t = np.arange(0, 100, 1)

        assert x.shape == dx.shape
        n, ndim = x.shape
        u = np.r_[x.flatten(), dx.flatten()]
        output = solve_ivp(
            _charged_particles,
            [t.min(), t.max()],
            u,
            args=(ndim,),
            # t_eval=t,
            method="BDF",
            atol=1e-13,
            rtol=1e-13,
        )

        x = output["y"][: n * ndim].reshape((n, ndim, -1))
        dx = output["y"][n * ndim :].reshape((n, ndim, -1))

        # Project final positions onto the sphere
        x = self.chamber_radius * x / np.linalg.norm(x, axis=1, keepdims=True)
        return output["t"], x, dx

def cart2polar(x):

    angular_coords = x * 0.0
    angular_coords[:,2] = np.sqrt(np.sum(x**2, axis=1))
    angular_coords[:,0] = np.arccos(x[:,2] / angular_coords[:,2])
    angular_coords[:,1] = np.sign(x[:,1]) * np.arccos(x[:,0] / np.sqrt(x[:,0]**2 + x[:,1]**2)) + np.pi

    return angular_coords

def save2txt(method_name, angular_coords):
    nports = np.shape(angular_coords)[0]
    save_location = "../Data" + "/" + method_name + str(nports) + "_theta_phi_rad.txt"
    print("Saving to: ", save_location)
    f = open(save_location, "w")

    for iport in range(nports):
        f.write("{:4.9f} {:4.9f} \n".format(angular_coords[iport, 0], angular_coords[iport, 1]))
    f.close()


def main(argv):
    nports = int(argv[1])
    method_chamber_geometry = "cpm"
    print(Method.charged_particles.value, nports)
    windows_position = WindowsPosition(1.0, nports, Method.charged_particles)
    x = windows_position.compute_windows_position()
    angular_coords = cart2polar(x)
    save2txt(method_chamber_geometry, angular_coords)

if __name__ == "__main__":
    main(sys.argv)
