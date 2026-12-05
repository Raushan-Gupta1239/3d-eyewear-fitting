import json
import os
import numpy as np
import trimesh

from trimesh.creation import cylinder, icosphere


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MEASUREMENTS_FILE = os.path.join(BASE_DIR, "measurements.json")
OUTPUT_FILE = os.path.join(BASE_DIR, "custom_eyewear_frame.stl")


def rounded_rectangle_path(center_x, center_z, width, height, corner_radius,
                           y=0.0, samples_per_corner=12):
    """Return points around a rounded rectangle in the X-Z plane."""
    hw = width / 2.0
    hh = height / 2.0
    r = min(corner_radius, hw * 0.9, hh * 0.9)

    # Clockwise corner centers and angle ranges, viewed from +Y.
    corners = [
        (center_x + hw - r, center_z + hh - r, 0, 90),
        (center_x - hw + r, center_z + hh - r, 90, 180),
        (center_x - hw + r, center_z - hh + r, 180, 270),
        (center_x + hw - r, center_z - hh + r, 270, 360),
    ]

    points = []
    for cx, cz, start_deg, end_deg in corners:
        for angle in np.linspace(
            np.deg2rad(start_deg),
            np.deg2rad(end_deg),
            samples_per_corner,
            endpoint=False
        ):
            points.append([
                cx + r * np.cos(angle),
                y,
                cz + r * np.sin(angle)
            ])

    return np.asarray(points, dtype=float)


def sphere_at(position, radius, scale=None, subdivisions=2):
    part = icosphere(subdivisions=subdivisions, radius=radius)
    if scale is not None:
        part.apply_scale(scale)
    part.apply_translation(position)
    return part


def cylinder_between(start, end, radius, sections=12):
    """Create a cylinder between two 3D points."""
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    direction = end - start
    length = np.linalg.norm(direction)

    if length < 1e-8:
        return sphere_at(start, radius)

    part = cylinder(
        radius=radius,
        height=length,
        sections=sections
    )

    # Trimesh cylinders are initially aligned with the Z axis.
    transform = trimesh.geometry.align_vectors(
        [0, 0, 1],
        direction / length
    )
    if transform is not None:
        part.apply_transform(transform)

    part.apply_translation((start + end) / 2.0)
    return part


def make_swept_tube(points, radius, sections=10, cap_ends=True, closed=False):
    """Approximate a smooth tube using cylinders and rounded joints."""
    points = np.asarray(points, dtype=float)
    parts = []
    count = len(points)

    segment_count = count if closed else count - 1
    for i in range(segment_count):
        parts.append(
            cylinder_between(points[i], points[(i + 1) % count], radius, sections)
        )

    # Rounded joints hide seams between the cylinder segments.
    if closed or cap_ends:
        joint_indices = range(count)
    else:
        joint_indices = range(1, count - 1)
    for i in joint_indices:
        parts.append(sphere_at(points[i], radius, subdivisions=2))

    return trimesh.util.concatenate(parts)


class ParametricEyewearEngine:
    """
    Parametric conceptual eyewear model.

    Coordinate convention:
      X = left/right
      Y = front/back (temple arms extend toward -Y)
      Z = up/down

    Measurements are treated as millimetres, but their accuracy depends
    on the quality and calibration of the source measurements.
    """

    def __init__(self, measurements_file=MEASUREMENTS_FILE):
        if os.path.exists(measurements_file):
            with open(measurements_file, "r", encoding="utf-8") as f:
                self.metrics = json.load(f)
            print(f"Loaded measurements: {self.metrics}")
        else:
            print("measurements.json not found. Using demonstration defaults.")
            self.metrics = {
                "pd_mm": 62.0,
                "temple_width_mm": 125.0,
                "bridge_width_mm": 17.0
            }

        self.pd = float(self.metrics.get("pd_mm", 62.0))
        self.bridge_w = float(self.metrics.get("bridge_width_mm", 17.0))
        self.temple_w = float(self.metrics.get("temple_width_mm", 125.0))

        if min(self.pd, self.bridge_w, self.temple_w) <= 0:
            raise ValueError("PD, bridge width and temple width must be positive.")

        if self.bridge_w >= self.pd:
            raise ValueError(
                "Bridge width must be smaller than PD for this frame layout."
            )

    def _make_lens_rim(self, center_x, lens_width, lens_height,
                       y=0.0, tube_radius=2.3):
        # Lens opening dimensions are approximated by the path dimensions.
        path = rounded_rectangle_path(
            center_x=center_x,
            center_z=0.0,
            width=lens_width,
            height=lens_height,
            corner_radius=min(9.0, lens_height * 0.22),
            y=y,
            samples_per_corner=16
        )
        return make_swept_tube(path, tube_radius, sections=12, closed=True)

    def _make_lens_retaining_groove(self, center_x, lens_width,
                                    lens_height, y=-1.8):
        """
        A narrow continuous inner bead represents a conceptual lens-retaining
        channel. It is not a dimensionally validated optical lens groove.
        """
        groove_path = rounded_rectangle_path(
            center_x=center_x,
            center_z=0.0,
            width=max(10.0, lens_width - 4.0),
            height=max(10.0, lens_height - 4.0),
            corner_radius=min(8.0, lens_height * 0.18),
            y=y,
            samples_per_corner=16
        )
        return make_swept_tube(groove_path, 0.65, sections=8, closed=True)

    def _make_curved_bridge(self, inner_x, lens_height):
        half_span = inner_x
        x_values = np.linspace(-half_span, half_span, 25)

        # Anchor ends into the inner rim centerline (y=0) with a gentle arch and rearward sweep.
        points = []
        for x in x_values:
            normalized = x / half_span
            z = lens_height * 0.16 + 2.2 * (1.0 - normalized ** 2)
            y = -2.2 * (1.0 - normalized ** 2)
            points.append([x, y, z])

        return make_swept_tube(points, radius=2.4, sections=12)

    def _make_nose_pads(self, inner_x, lens_height):
        pads = []
        pad_x = max(3.0, inner_x - 0.5)
        pad_z = lens_height * 0.10

        for sign in (-1, 1):
            # Small support stem anchored cleanly to inner rim wall.
            stem_start = [sign * inner_x, 0.0, pad_z]
            stem_end = [sign * pad_x, -4.5, pad_z - 1.2]
            pads.append(
                cylinder_between(stem_start, stem_end, radius=1.05)
            )

            # Ellipsoid-shaped nose pad.
            pads.append(
                sphere_at(
                    [sign * pad_x, -5.2, pad_z - 1.2],
                    radius=1.0,
                    scale=[1.8, 0.8, 2.6],
                    subdivisions=3
                )
            )

        return pads

    def _make_hinge_and_temple(self, sign, rim_outer_x, outer_x, temple_length,
                               lens_height):
        parts = []

        hinge_z = lens_height * 0.18
        rim_anchor = [sign * rim_outer_x, 0.0, hinge_z]
        hinge_center = [sign * outer_x, -1.0, hinge_z]

        # Solid endpiece lug connecting the closed outer rim directly to the hinge.
        parts.append(
            cylinder_between(rim_anchor, hinge_center, radius=2.0, sections=12)
        )

        # Two short hinge barrels aligned cleanly at the hinge axis.
        for z_off in (-1.4, 1.4):
            parts.append(
                cylinder_between(
                    [sign * outer_x, -2.0, hinge_z + z_off],
                    [sign * outer_x, 0.0, hinge_z + z_off],
                    radius=1.35,
                    sections=12
                )
            )

        # Curved temple arm sweeps backward, slightly inward and downward.
        inward = -sign
        arm_points = [
            [sign * outer_x, -1.0, hinge_z],
            [sign * (outer_x + 1.0), -12.0, hinge_z - 0.5],
            [sign * (outer_x + 1.5) + inward * 1.0, -30.0, hinge_z - 1.5],
            [sign * (outer_x + 1.0) + inward * 2.5, -55.0, hinge_z - 3.0],
            [sign * (outer_x - 0.5) + inward * 4.0, -80.0, hinge_z - 5.0],
            [sign * (outer_x - 1.0) + inward * 5.0, -temple_length, hinge_z - 7.0],
        ]

        # Keep requested temple length positive and use it as the rear extent.
        arm_points[-1][1] = -abs(float(temple_length))

        parts.append(
            make_swept_tube(arm_points, radius=1.65, sections=12)
        )

        # Slightly thicker, softened ear tip.
        parts.append(
            sphere_at(
                arm_points[-1],
                radius=2.1,
                scale=[1.0, 1.7, 1.15],
                subdivisions=3
            )
        )

        # Small hinge cover.
        parts.append(
            sphere_at(hinge_center, radius=2.0, scale=[1.0, 0.8, 1.0])
        )

        return parts

    def generate_frame(self, temple_length_mm=135.0):
        print("\nGenerating rounded, anatomically-inspired eyewear geometry...")

        # PD is the distance between lens/eye centers in this simplified model.
        lens_width = max(38.0, self.pd - self.bridge_w)
        lens_height = lens_width * 0.68
        half_pd = self.pd / 2.0

        # Front rims and rear retaining beads.
        components = []

        for center_x in (-half_pd, half_pd):
            components.append(
                self._make_lens_rim(
                    center_x, lens_width, lens_height,
                    y=0.0, tube_radius=2.3
                )
            )
            components.append(
                self._make_lens_retaining_groove(
                    center_x, lens_width, lens_height,
                    y=-1.7
                )
            )

        # Curved nose bridge and adjustable-style pad assemblies anchored to inner rims.
        inner_x = max(2.0, half_pd - lens_width / 2.0)
        components.append(
            self._make_curved_bridge(inner_x, lens_height)
        )
        components.extend(
            self._make_nose_pads(inner_x, lens_height)
        )

        # Outer front width and hinges.
        rim_outer_x = half_pd + lens_width / 2.0
        outer_x = rim_outer_x + 2.6

        # The face-width measurement is used as a sanity check and sizing hint.
        estimated_front_width = 2.0 * outer_x
        if self.temple_w < estimated_front_width:
            print(
                "Warning: measured temple/face width is smaller than "
                "the generated front width. Review the source measurement."
            )

        for sign in (-1, 1):
            components.extend(
                self._make_hinge_and_temple(
                    sign,
                    rim_outer_x,
                    outer_x,
                    temple_length_mm,
                    lens_height
                )
            )

        # Concatenate into one scene mesh. Components remain separate shells;
        # this is suitable for preview/prototyping, not validated manufacturing.
        full_frame = trimesh.util.concatenate(components)

        # Store useful design metadata.
        full_frame.metadata["units"] = "mm"
        full_frame.metadata["pd_mm"] = self.pd
        full_frame.metadata["bridge_width_mm"] = self.bridge_w
        full_frame.metadata["lens_width_mm"] = lens_width
        full_frame.metadata["lens_height_mm"] = lens_height
        full_frame.metadata["temple_length_mm"] = float(temple_length_mm)

        return full_frame

    def export_stl(self, mesh, output_path=OUTPUT_FILE):
        mesh.export(output_path)

        print("\n========================================")
        print("EYEWEAR STL EXPORTED")
        print("========================================")
        print(f"File: {output_path}")
        print(f"Vertices: {len(mesh.vertices)}")
        print(f"Faces: {len(mesh.faces)}")
        print(f"Bounding dimensions (model units): {np.round(mesh.extents, 2)}")
        print("========================================")

        return output_path


def main():
    engine = ParametricEyewearEngine()
    mesh = engine.generate_frame(temple_length_mm=135.0)
    engine.export_stl(mesh)


if __name__ == "__main__":
    main()
