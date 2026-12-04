import json
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import trimesh
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

METRICS_PATH = BASE_DIR / "measurements.json"
STL_PATH = BASE_DIR / "custom_eyewear_frame.stl"
REPORT_PATH = BASE_DIR / "ergonomic_report.json"


# ============================================================
# 2. BIOMECHANICAL FIT SIMULATOR
# ============================================================

class BiomechanicalFitSimulator:

    def __init__(
        self,
        metrics_path=METRICS_PATH,
        stl_path=STL_PATH
    ):
        self.metrics_path = Path(metrics_path)
        self.stl_path = Path(stl_path)

        # Load facial measurements
        if self.metrics_path.exists():
            with open(self.metrics_path, "r", encoding="utf-8") as file:
                self.metrics = json.load(file)
            print(f"Loaded measurements: {self.metrics}")
        else:
            raise FileNotFoundError(
                f"Measurements file not found: {self.metrics_path}\n"
                "Run camera.py first to generate measurements.json."
            )

        # Load frame mesh
        if not self.stl_path.exists():
            raise FileNotFoundError(
                f"STL file not found: {self.stl_path}\n"
                "Run eyewear.py first to generate the frame."
            )

        loaded = trimesh.load(self.stl_path, force="mesh")

        if isinstance(loaded, trimesh.Scene):
            loaded = loaded.to_mesh()

        if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
            raise ValueError("The STL file does not contain a usable triangle mesh.")

        self.mesh = loaded

        # ----------------------------------------------------
        # DEMONSTRATION MODEL PARAMETERS
        # These are assumptions, not measured material properties.
        # ----------------------------------------------------

        self.frame_weight_grams = 22.0
        self.material_stiffness_k = 1.25
        self.nose_contact_area_cm2 = 1.8
        self.temple_contact_area_cm2 = 2.4

        self.friction_coefficient = 0.42
        self.temple_clamping_force_n = 0.95

    # --------------------------------------------------------
    # 3. CONTACT-PRESSURE ESTIMATION
    # --------------------------------------------------------

    def simulate_contact_mechanics(self):

        print("\nRunning illustrative contact-pressure simulation...")

        user_bridge = float(self.metrics.get("bridge_width_mm", 16.0))
        user_temple = float(self.metrics.get("temple_width_mm", 125.0))

        if min(user_bridge, user_temple) <= 0:
            raise ValueError("Bridge and temple measurements must be positive.")

        # The current CAD generator uses the measured bridge width directly.
        # Therefore this mismatch is zero unless a separate frame value is supplied.
        frame_bridge_w = float(
            self.metrics.get("frame_bridge_width_mm", user_bridge)
        )

        delta_bridge = abs(frame_bridge_w - user_bridge)

        # Approximate static load on the nose.
        nasal_static_force_g = self.frame_weight_grams * 0.70

        # Illustrative mismatch force.
        # 1 N is approximately 101.97 gram-force.
        nasal_elastic_force_g = (
            delta_bridge * self.material_stiffness_k * 101.97
        )

        total_nasal_force_g = (
            nasal_static_force_g + nasal_elastic_force_g
        )

        bridge_pressure = (
            total_nasal_force_g / self.nose_contact_area_cm2
        )

        # Approximate temple-arm pressure.
        temple_force_g = self.temple_clamping_force_n * 101.97
        temple_pressure = (
            (temple_force_g * 0.5) / self.temple_contact_area_cm2
        )

        # Heuristic slip score.
        resisting_friction_force_g = (
            total_nasal_force_g * self.friction_coefficient
        )

        if nasal_static_force_g > 0:
            slipping_hazard_score = (
                1.0 -
                resisting_friction_force_g / nasal_static_force_g
            ) * 100.0
        else:
            slipping_hazard_score = 100.0

        slipping_hazard_score = float(
            np.clip(slipping_hazard_score, 0.0, 100.0)
        )

        # Heuristic comfort score.
        pressure_penalty = (
            abs(bridge_pressure - 12.0) * 1.5
            + abs(temple_pressure - 15.0) * 1.2
        )

        comfort_index = float(
            np.clip(
                100.0 - pressure_penalty - slipping_hazard_score * 0.2,
                10.0,
                98.5
            )
        )

        results = {
            "nasal_bridge_pressure_g_cm2": round(bridge_pressure, 2),
            "temple_clamping_pressure_g_cm2": round(temple_pressure, 2),
            "slipping_risk_percentage": round(slipping_hazard_score, 1),
            "ergonomic_comfort_index_pct": round(comfort_index, 1),
            "bridge_width_mismatch_mm": round(delta_bridge, 2),
            "pressure_zones": {
                "nasal_bridge": (
                    "LOWER ESTIMATED PRESSURE"
                    if bridge_pressure < 25
                    else "HIGH ESTIMATED PRESSURE"
                ),
                "left_temple": (
                    "LOWER ESTIMATED PRESSURE"
                    if temple_pressure < 30
                    else "HIGH ESTIMATED PRESSURE"
                ),
                "right_temple": (
                    "LOWER ESTIMATED PRESSURE"
                    if temple_pressure < 30
                    else "HIGH ESTIMATED PRESSURE"
                )
            },
            "model_note": (
                "Exploratory heuristic only. Not a validated biomechanical "
                "simulation, medical assessment, or manufacturing approval."
            )
        }

        return results

    # --------------------------------------------------------
    # 4. 3D STRESS-ZONE VISUALIZATION
    # --------------------------------------------------------

    def _create_face_colors(self, triangles, max_faces=12000):

        # Select a subset of triangles to keep Matplotlib responsive.
        step = max(1, len(triangles) // max_faces)
        selected_triangles = triangles[::step]

        bridge_width = float(
            self.metrics.get("bridge_width_mm", 16.0)
        )

        temple_width = float(
            self.metrics.get("temple_width_mm", 125.0)
        )

        colors = []

        for triangle in selected_triangles:

            center_x = np.mean(triangle[:, 0])
            center_y = np.mean(triangle[:, 1])

            if (
                abs(center_x) < bridge_width / 2.0 + 5.0
                and center_y > -10.0
            ):
                # Illustrative nasal bridge region
                colors.append([0.0, 0.75, 0.35, 0.95])

            elif (
                abs(center_x) > temple_width / 2.0 - 15.0
                and center_y < -30.0
            ):
                # Illustrative temple-arm region
                colors.append([0.1, 0.65, 0.95, 0.95])

            else:
                # Remaining frame
                colors.append([0.12, 0.28, 0.43, 0.75])

        return selected_triangles, colors

    # --------------------------------------------------------
    # 5. DASHBOARD
    # --------------------------------------------------------

    def generate_heatmap_and_dashboard(self, results):

        print("\nGenerating fit-analysis dashboard...")

        fig = plt.figure(figsize=(18, 7))

        # ----------------------------------------------------
        # SUBPLOT 1: 3D FRAME WITH INDICATIVE CONTACT ZONES
        # ----------------------------------------------------

        ax1 = fig.add_subplot(1, 3, 1, projection="3d")

        triangles, colors = self._create_face_colors(
            self.mesh.triangles
        )

        collection = Poly3DCollection(
            triangles,
            facecolors=colors,
            edgecolors="none",
            linewidths=0
        )

        ax1.add_collection3d(collection)

        bounds = self.mesh.bounds
        center = self.mesh.bounding_box.centroid
        max_range = max(float(np.max(self.mesh.extents)), 1.0)

        ax1.set_xlim(
            center[0] - max_range / 2,
            center[0] + max_range / 2
        )
        ax1.set_ylim(
            center[1] - max_range / 2,
            center[1] + max_range / 2
        )
        ax1.set_zlim(
            center[2] - max_range / 2,
            center[2] + max_range / 2
        )

        ax1.set_box_aspect((1, 1, 1))
        ax1.view_init(elev=28, azim=-55)
        ax1.set_title(
            "3D Frame: Indicative Contact Zones",
            fontweight="bold",
            fontsize=11
        )
        ax1.set_axis_off()

        # ----------------------------------------------------
        # SUBPLOT 2: PRESSURE BAR CHART
        # ----------------------------------------------------

        ax2 = fig.add_subplot(1, 3, 2)

        categories = [
            "Nasal bridge",
            "Temple arms",
            "Reference line"
        ]

        pressures = [
            results["nasal_bridge_pressure_g_cm2"],
            results["temple_clamping_pressure_g_cm2"],
            35.0
        ]

        bar_colors = ["#10b981", "#06b6d4", "#ef4444"]

        bars = ax2.bar(
            categories,
            pressures,
            color=bar_colors,
            width=0.55,
            edgecolor="#1e293b"
        )

        ax2.axhline(
            35.0,
            color="#ef4444",
            linestyle="--",
            linewidth=1.5,
            label="Illustrative reference: 35 g/cm²"
        )

        ax2.set_ylabel("Estimated pressure (g/cm²)")
        ax2.set_title(
            "Illustrative Pressure Estimates",
            fontweight="bold"
        )
        ax2.grid(axis="y", linestyle=":", alpha=0.5)
        ax2.legend(fontsize=8)

        max_pressure = max(45.0, max(pressures) * 1.2)
        ax2.set_ylim(0, max_pressure)

        for bar in bars:
            height = bar.get_height()
            ax2.annotate(
                f"{height:.1f}",
                (bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=9
            )

        plt.setp(
            ax2.get_xticklabels(),
            rotation=15,
            ha="right"
        )

        # ----------------------------------------------------
        # SUBPLOT 3: SUMMARY
        # ----------------------------------------------------

        ax3 = fig.add_subplot(1, 3, 3)
        ax3.axis("off")

        score = results["ergonomic_comfort_index_pct"]

        summary_text = (
            "EXPLORATORY FIT SUMMARY\n"
            "-----------------------------------\n"
            f"Comfort heuristic : {score}%\n\n"
            f"Nasal pressure    : "
            f"{results['nasal_bridge_pressure_g_cm2']} g/cm²\n"
            f"Temple pressure   : "
            f"{results['temple_clamping_pressure_g_cm2']} g/cm²\n"
            f"Slip heuristic    : "
            f"{results['slipping_risk_percentage']}%\n"
            f"Bridge mismatch   : "
            f"{results['bridge_width_mismatch_mm']} mm\n\n"
            "CONTACT ZONES\n"
            "-----------------------------------\n"
            f"Nose: {results['pressure_zones']['nasal_bridge']}\n"
            f"Temple: {results['pressure_zones']['left_temple']}\n\n"
            "IMPORTANT\n"
            "-----------------------------------\n"
            "These are assumed-model outputs,\n"
            "not measured skin pressures or a\n"
            "validated comfort score.\n"
            "Physical testing is required."
        )

        ax3.text(
            0.03,
            0.97,
            summary_text,
            transform=ax3.transAxes,
            fontsize=10,
            verticalalignment="top",
            fontfamily="monospace",
            bbox={
                "boxstyle": "round,pad=0.8",
                "facecolor": "#0f172a",
                "edgecolor": "#06b6d4",
                "linewidth": 1.5
            },
            color="#f8fafc"
        )

        fig.suptitle(
            "Eyewear Fit Analysis Dashboard (Exploratory)",
            fontsize=15,
            fontweight="bold"
        )

        plt.tight_layout()
        headless = (
            os.environ.get("HEADLESS") == "1"
            or bool(os.environ.get("RENDER"))
            or (os.name != "nt" and not os.environ.get("DISPLAY"))
        )
        if not headless:
            plt.show()
        else:
            plt.close(fig)

    # --------------------------------------------------------
    # 6. EXPORT JSON REPORT
    # --------------------------------------------------------

    def export_report(self, results, output_file=REPORT_PATH):

        output_file = Path(output_file)

        with open(output_file, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=4)

        print(f"\nFit-analysis report saved to: {output_file}")


# ============================================================
# 7. MAIN EXECUTION
# ============================================================

def main():

    try:

        simulator = BiomechanicalFitSimulator()

        fit_results = simulator.simulate_contact_mechanics()

        print("\nSIMULATION RESULTS")
        print("==============================")

        for key, value in fit_results.items():
            print(f"{key}: {value}")

        headless = (
            os.environ.get("HEADLESS") == "1"
            or bool(os.environ.get("RENDER"))
            or (os.name != "nt" and not os.environ.get("DISPLAY"))
        )

        if not headless:
            simulator.generate_heatmap_and_dashboard(
                fit_results
            )

        simulator.export_report(
            fit_results
        )

        print("\nSimulation pipeline completed.")

    except Exception as error:

        print(f"\nERROR: {error}")


if __name__ == "__main__":
    main()
