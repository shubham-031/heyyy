# =============================================================================
# ASSIGNMENT 3: FUZZY MEMBERSHIP FUNCTION ANALYSIS
# Real-life Example: Smart Home Temperature Control System
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt        

# ----------------------------------- ------------------------------------------ 
# CLASS: MembershipFunctions                                                               
# -----------------------------------------------------------------------------
class MembershipFunctions:
    """Collection of different membership functions used in fuzzy systems."""     
    
    @staticmethod
    def triangular(x, a, b, c):
        """Triangular membership function"""
        return np.maximum(0, np.minimum((x - a) / (b - a), (c - x) / (c - b)))
    
    @staticmethod
    def trapezoidal(x, a, b, c, d):
        """Trapezoidal membership function"""
        return np.maximum(0, np.minimum(np.minimum((x - a) / (b - a), 1), (d - x) / (d - c)))
    
    @staticmethod
    def gaussian(x, mean, std):
        """Gaussian (bell-curve) membership function"""
        return np.exp(-0.5 * ((x - mean) / std) ** 2)
    
    @staticmethod
    def sigmoid(x, a, c):
        """Sigmoid membership function"""
        return 1 / (1 + np.exp(-a * (x - c)))
    
    @staticmethod
    def bell(x, a, b, c):
        """Generalized bell-shaped membership function"""
        return 1 / (1 + np.abs((x - c) / a) ** (2 * b))


# ----------------------------------------------------------------------------- 
# FUNCTION: plot_membership_function_analysis
# -----------------------------------------------------------------------------
def plot_membership_function_analysis():
    """Plot and analyze different membership functions"""
    
    x = np.linspace(0, 40, 400)

    # -------------------------------------------------------------------------
    # FIGURE 1: BASIC MEMBERSHIP FUNCTIONS
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(3, 2, figsize=(15, 14))
    fig.suptitle(
        "Membership Function Analysis: Smart Home Temperature Control",
        fontsize=16, fontweight="bold", y=0.98
    )
    plt.subplots_adjust(top=0.92, hspace=0.55, wspace=0.3)

    # -------------------------------------------------------------------------
    # 1️⃣ TRIANGULAR MEMBERSHIP FUNCTION
    # -------------------------------------------------------------------------
    ax1 = axes[0, 0]
    for b in [10, 15, 20, 25]:
        y = MembershipFunctions.triangular(x, 5, b, 35)
        ax1.plot(x, y, label=f'Peak at {b}°C', linewidth=2)
    ax1.set_title("Effect of Peak Position (b)", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("Temperature (°C)", fontsize=10, labelpad=8)
    ax1.set_ylabel("Membership Degree", fontsize=10, labelpad=8)
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2 = axes[0, 1]
    for a, b, c in [(5, 20, 35), (10, 20, 30), (0, 20, 40), (15, 20, 25)]:
        y = MembershipFunctions.triangular(x, a, b, c)
        ax2.plot(x, y, label=f'Width = {c - a}°C', linewidth=2)
    ax2.set_title("Effect of Base Width (c - a)", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel("Temperature (°C)", fontsize=10, labelpad=8)
    ax2.set_ylabel("Membership Degree", fontsize=10, labelpad=8)    
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # -------------------------------------------------------------------------
    # 2️⃣ TRAPEZOIDAL MEMBERSHIP FUNCTION
    # -------------------------------------------------------------------------
    ax3 = axes[1, 0]
    for b, c in [(15, 20), (12, 23), (10, 25), (8, 27)]:
        y = MembershipFunctions.trapezoidal(x, 5, b, c, 35)
        ax3.plot(x, y, label=f'Flat width: {c - b}°C', linewidth=2)
    ax3.set_title("Effect of Flat Top Width (c - b)", fontsize=12, fontweight="bold", pad=10)
    ax3.set_xlabel("Temperature (°C)", fontsize=10, labelpad=8)
    ax3.set_ylabel("Membership Degree", fontsize=10, labelpad=8)
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    ax4 = axes[1, 1]
    for a, b, c, d in [(5, 15, 25, 35), (10, 17, 23, 30), (0, 12, 28, 40), (8, 18, 22, 32)]:
        y = MembershipFunctions.trapezoidal(x, a, b, c, d)
        ax4.plot(x, y, label=f"Slope ({b-a:.0f}°)", linewidth=2)
    ax4.set_title("Effect of Slope Steepness", fontsize=12, fontweight="bold", pad=10)
    ax4.set_xlabel("Temperature (°C)", fontsize=10, labelpad=8)
    ax4.set_ylabel("Membership Degree", fontsize=10, labelpad=8)
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)

    # -------------------------------------------------------------------------
    # 3️⃣ GAUSSIAN MEMBERSHIP FUNCTION
    # -------------------------------------------------------------------------
    ax5 = axes[2, 0]
    for mean in [15, 20, 25, 30]:
        y = MembershipFunctions.gaussian(x, mean, 5)
        ax5.plot(x, y, label=f"Mean = {mean}°C", linewidth=2)
    ax5.set_title("Effect of Mean (Center)", fontsize=12, fontweight="bold", pad=10)
    ax5.set_xlabel("Temperature (°C)", fontsize=10, labelpad=8)
    ax5.set_ylabel("Membership Degree", fontsize=10, labelpad=8)
    ax5.legend(fontsize=8)
    ax5.grid(True, alpha=0.3)

    ax6 = axes[2, 1]
    for std in [2, 4, 6, 8]:
        y = MembershipFunctions.gaussian(x, 22, std)
        ax6.plot(x, y, label=f"Std = {std}°C", linewidth=2)
    ax6.set_title("Effect of Standard Deviation (Spread)", fontsize=12, fontweight="bold", pad=10)
    ax6.set_xlabel("Temperature (°C)", fontsize=10, labelpad=8)
    ax6.set_ylabel("Membership Degree", fontsize=10, labelpad=8)
    ax6.legend(fontsize=8)
    ax6.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

    # -------------------------------------------------------------------------
    # FIGURE 2: ADVANCED FUNCTIONS (SIGMOID & BELL)
    # -------------------------------------------------------------------------
    fig2, axes2 = plt.subplots(1, 2, figsize=(13, 5))
    fig2.suptitle(
        "Advanced Membership Functions: Sigmoid and Bell",
        fontsize=14, fontweight="bold", y=0.99
    )
    plt.subplots_adjust(top=0.88, wspace=0.3)

    # Sigmoid
    ax7 = axes2[0]
    for a in [0.3, 0.6, 1.0, 2.0]:
        y = MembershipFunctions.sigmoid(x, a, 22)
        ax7.plot(x, y, label=f"Slope a={a}", linewidth=2)
    ax7.set_title("Sigmoid Function (Effect of 'a')", fontsize=12, fontweight="bold", pad=8)
    ax7.set_xlabel("Temperature (°C)", fontsize=10, labelpad=8)
    ax7.set_ylabel("Membership Degree", fontsize=10, labelpad=8)
    ax7.legend(fontsize=8)
    ax7.grid(True, alpha=0.3)

    # Bell-shaped
    ax8 = axes2[1]
    for b in [1, 2, 4, 6]:
        y = MembershipFunctions.bell(x, 6, b, 22)
        ax8.plot(x, y, label=f"Slope b={b}", linewidth=2)
    ax8.set_title("Bell Function (Effect of 'b')", fontsize=12, fontweight="bold", pad=8)
    ax8.set_xlabel("Temperature (°C)", fontsize=10, labelpad=8)
    ax8.set_ylabel("Membership Degree", fontsize=10, labelpad=8)
    ax8.legend(fontsize=8)
    ax8.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()

    # -------------------------------------------------------------------------
    # FIGURE 3: FINAL COMPARISON
    # -------------------------------------------------------------------------
    plt.figure(figsize=(10, 6))
    plt.title(
        "Membership Function Comparison: Smart Temperature Control",
        fontsize=14, fontweight="bold", pad=10
    )
    plt.plot(x, MembershipFunctions.triangular(x, 10, 22, 34), label="Triangular", linewidth=2)
    plt.plot(x, MembershipFunctions.trapezoidal(x, 10, 18, 26, 34), label="Trapezoidal", linewidth=2)
    plt.plot(x, MembershipFunctions.gaussian(x, 22, 4), label="Gaussian", linewidth=2)
    plt.plot(x, MembershipFunctions.sigmoid(x, 0.3, 22), label="Sigmoid", linewidth=2)
    plt.plot(x, MembershipFunctions.bell(x, 6, 2, 22), label="Bell-shaped", linewidth=2)
    plt.xlabel("Temperature (°C)", fontsize=10, labelpad=8)
    plt.ylabel("Membership Degree", fontsize=10, labelpad=8)
    plt.legend(fontsize=9)
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------- 
# MAIN DRIVER CODE
# -----------------------------------------------------------------------------
def main():
    plot_membership_function_analysis()

if __name__ == "__main__":
    main()
   