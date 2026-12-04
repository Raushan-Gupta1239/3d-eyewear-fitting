
import json
import os
import numpy as np
import trimesh

from trimesh.creation import box


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MEASUREMENTS_FILE = os.path.join(
    BASE_DIR, "measurements.json"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR, "custom_eyewear_frame.stl"
)


# ============================================================
# 2. PARAMETRIC EYEWEAR ENGINE
# ============================================================

class ParametricEyewearEngine:

    def __init__(self, measurements_file=MEASUREMENTS_FILE):

        # Load facial measurements
        if os.path.exists(measurements_file):

            with open(measurements_file, "r") as f:
                self.metrics = json.load(f)

            print("\nFacial measurements loaded successfully!")
            print(self.metrics)

        else:

            print("\nWARNING: measurements.json not found.")
            print("Using default facial measurements.")

            self.metrics = {
                "pd_mm": 62.29,
                "temple_width_mm": 123.57,
                "bridge_width_mm": 16.03
            }

        # Extract measurements
        self.pd = float(
            self.metrics.get("pd_mm", 62.29)
        )

        self.bridge_w = float(
            self.metrics.get("bridge_width_mm", 16.03)
        )

        self.temple_w = float(
            self.metrics.get("temple_width_mm", 123.57)
        )

        if min(self.pd, self.bridge_w, self.temple_w) <= 0:
            raise ValueError("All facial measurements must be positive.")

    # --------------------------------------------------------
    # Create hollow lens rim using structural components
    # --------------------------------------------------------

    def _create_hollow_rim(
        self,
        center_x,
        rim_w,
        rim_h,
        thickness=4.0,
        wall=3.2
    ):

        # Top bar
        top_bar = box(
            extents=[rim_w + 2 * wall, thickness, wall]
        )

        top_bar.apply_translation([
            center_x,
            0,
            (rim_h / 2) + (wall / 2)
        ])

        # Bottom bar
        bot_bar = box(
            extents=[rim_w + 2 * wall, thickness, wall]
        )

        bot_bar.apply_translation([
            center_x,
            0,
            -(rim_h / 2) - (wall / 2)
        ])

        # Left vertical bar
        left_strut = box(
            extents=[wall, thickness, rim_h]
        )

        left_strut.apply_translation([
            center_x - (rim_w / 2) - (wall / 2),
            0,
            0
        ])

        # Right vertical bar
        right_strut = box(
            extents=[wall, thickness, rim_h]
        )

        right_strut.apply_translation([
            center_x + (rim_w / 2) + (wall / 2),
            0,
            0
        ])

        return trimesh.util.concatenate([
            top_bar,
            bot_bar,
            left_strut,
            right_strut
        ])

    # --------------------------------------------------------
    # Generate complete eyewear frame
    # --------------------------------------------------------

    def generate_frame(self, temple_length_mm=130.0):

        print("\nGenerating Parametric Eyewear Geometry...")

        # Dynamic proportions
        lens_width = max(
            35.0,
            self.pd - self.bridge_w
        )

        lens_height = lens_width * 0.70

        rim_thickness = 4.0
        wall_w = 3.5

        half_pd = self.pd / 2.0

        # ----------------------------------------------------
        # LEFT AND RIGHT LENS RIMS
        # ----------------------------------------------------

        left_rim = self._create_hollow_rim(
            -half_pd,
            lens_width,
            lens_height,
            rim_thickness,
            wall_w
        )

        right_rim = self._create_hollow_rim(
            half_pd,
            lens_width,
            lens_height,
            rim_thickness,
            wall_w
        )

        # ----------------------------------------------------
        # NOSE BRIDGE
        # ----------------------------------------------------

        bridge_span = self.bridge_w + (wall_w * 2)

        bridge = box(
            extents=[
                bridge_span,
                rim_thickness,
                4.0
            ]
        )

        bridge.apply_translation([
            0,
            0,
            lens_height * 0.20
        ])

        # ----------------------------------------------------
        # FRAME LUGS
        # ----------------------------------------------------

        outer_edge_dist = (
            half_pd +
            (lens_width / 2) +
            wall_w
        )

        total_current_w = outer_edge_dist * 2

        lug_width = max(
            3.0,
            (self.temple_w - total_current_w) / 2
        )

        left_lug = box(
            extents=[lug_width, rim_thickness, 6.0]
        )

        left_lug.apply_translation([
            -(outer_edge_dist + lug_width / 2),
            0,
            lens_height * 0.25
        ])

        right_lug = box(
            extents=[lug_width, rim_thickness, 6.0]
        )

        right_lug.apply_translation([
            outer_edge_dist + lug_width / 2,
            0,
            lens_height * 0.25
        ])

        # ----------------------------------------------------
        # TEMPLE ARMS
        # ----------------------------------------------------

        arm_thickness = 3.0
        arm_height = 5.0

        arm_x_pos = outer_edge_dist + lug_width

        left_arm = box(
            extents=[
                arm_thickness,
                temple_length_mm,
                arm_height
            ]
        )

        left_arm.apply_translation([
            -arm_x_pos,
            -temple_length_mm / 2,
            lens_height * 0.25
        ])

        right_arm = box(
            extents=[
                arm_thickness,
                temple_length_mm,
                arm_height
            ]
        )

        right_arm.apply_translation([
            arm_x_pos,
            -temple_length_mm / 2,
            lens_height * 0.25
        ])

        # ----------------------------------------------------
        # MERGE GEOMETRY
        # ----------------------------------------------------

        full_frame = trimesh.util.concatenate([
            left_rim,
            right_rim,
            bridge,
            left_lug,
            right_lug,
            left_arm,
            right_arm
        ])

        return full_frame

    # --------------------------------------------------------
    # Export STL
    # --------------------------------------------------------

    def export_stl(
        self,
        mesh,
        output_path=OUTPUT_FILE
    ):

        mesh.export(output_path)

        print("\n========================================")
        print("3D EYEWEAR FRAME EXPORTED SUCCESSFULLY")
        print("========================================")

        print(f"File location: {output_path}")

        print(f"Vertices: {len(mesh.vertices)}")
        print(f"Faces: {len(mesh.faces)}")

        print(
            "Bounding Box (mm):",
            np.round(mesh.extents, 2)
        )

        print("========================================")

        return output_path


# ============================================================
# 3. MAIN EXECUTION
# ============================================================

def main():

    try:

        # Initialize engine
        engine = ParametricEyewearEngine()

        # Generate frame
        frame_mesh = engine.generate_frame(
            temple_length_mm=130.0
        )

        # Export STL
        engine.export_stl(frame_mesh)

        print("\nYour custom eyewear STL is ready!")

    except Exception as e:

        print(f"\nError: {e}")


if __name__ == "__main__":
    main()
