"""Script to generate Figure 1: OaTTT Architecture for IEEE Conference Paper.
Outputs both high-res PDF (vector) and 300 DPI PNG in figures/
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, PathPatch, FancyArrowPatch
from matplotlib.path import Path
import matplotlib.patheffects as pe

def create_architecture_figure(out_dir="figures"):
    os.makedirs(out_dir, exist_ok=True)
    
    # Configure high-quality typography and rendering
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "mathtext.fontset": "cm",
        "figure.autolayout": False,
    })
    
    # Dimensions: 15.6 x 6.6 inches - ideal 2-column IEEE banner
    fig, ax = plt.subplots(figsize=(15.8, 6.7), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    
    # Color Palette - Professional Academic Scheme
    c_bg = "#FFFFFF"
    c_panel_bg = "#F8FAFC"
    c_panel_border = "#CBD5E1"
    
    # Stage accent colors
    c_stage1 = "#1E293B"       # Slate / Navy
    c_stage2 = "#0369A1"       # Deep Cyan / Blue
    c_stage3 = "#0F766E"       # Teal
    c_stage4 = "#6D28D9"       # Deep Purple / Violet
    
    # Feature specific colors
    c_success = "#16A34A"      # Emerald Green
    c_fail = "#DC2626"         # Crimson Red
    c_pruned = "#94A3B8"       # Slate Muted
    c_anchor = "#D97706"       # Amber Gold
    c_lora = "#7C3AED"         # Violet
    
    # Global Figure Header Banner
    header_box = FancyBboxPatch((1.2, 92.5), 97.6, 6.2, boxstyle="round,pad=0.2,rounding_size=0.8",
                                fc="#0F172A", ec="none")
    ax.add_patch(header_box)
    ax.text(2.5, 95.6, "OaTTT SYSTEM ARCHITECTURE", fontsize=13, fontweight="bold", color="#F8FAFC", va="center")
    ax.text(33.0, 95.6, "|   Single-Attempt Online Test-Time Training via Safe Step-Level Credit Assignment", 
            fontsize=10.5, color="#94A3B8", va="center")
    ax.text(97.0, 95.6, "IEEE Conference", fontsize=9.5, fontweight="bold", color="#38BDF8", ha="right", va="center")

    # -------------------------------------------------------------
    # Helper Functions for Drawing Beautiful Boxes and Badges
    # -------------------------------------------------------------
    def draw_panel(x, y, w, h, title, subtitle="", color=c_stage1, bg="#F8FAFC", corner=1.2):
        # Outer card shadow / outline
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.3,rounding_size={corner}",
                           fc=bg, ec=color, lw=1.6, zorder=1)
        ax.add_patch(p)
        # Header banner inside panel
        hb = FancyBboxPatch((x, y + h - 6.0), w, 6.0, boxstyle=f"round,pad=0.2,rounding_size={corner}",
                            fc=color, ec=color, lw=1, zorder=2)
        ax.add_patch(hb)
        # Square off bottom of header banner
        sq = Rectangle((x, y + h - 6.0), w, 3.0, fc=color, ec=color, zorder=2)
        ax.add_patch(sq)
        
        ax.text(x + 1.6, y + h - 3.2, title.upper(), fontsize=9.2, fontweight="bold", color="#FFFFFF", va="center", zorder=3)
        if subtitle:
            ax.text(x + w - 1.6, y + h - 3.2, subtitle, fontsize=7.5, color="#E2E8F0", ha="right", va="center", zorder=3)

    def draw_card(x, y, w, h, title, lines=None, fc="#FFFFFF", ec="#CBD5E1", title_color="#1E293B", z=3, corner=0.8):
        c = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.2,rounding_size={corner}",
                           fc=fc, ec=ec, lw=1.2, zorder=z)
        ax.add_patch(c)
        if title:
            ax.text(x + w/2, y + h - 2.2, title, fontsize=8.5, fontweight="bold", color=title_color, ha="center", va="center", zorder=z+1)
        if lines:
            start_y = y + h - (4.2 if title else 2.2)
            step = (h - 4.5) / max(len(lines), 1)
            for i, line in enumerate(lines):
                ax.text(x + w/2, start_y - i * step, line, fontsize=7.2, color="#334155", ha="center", va="center", zorder=z+1)

    def draw_arrow(x1, y1, x2, y2, color="#64748B", style="-|>", lw=1.5, ls="-", curve=0.0, z=5):
        connectionstyle = f"arc3,rad={curve}" if curve != 0.0 else "arc3,rad=0"
        arrow = FancyArrowPatch((x1, y1), (x2, y2),
                                arrowstyle=style, mutation_scale=11,
                                color=color, lw=lw, linestyle=ls,
                                connectionstyle=connectionstyle, zorder=z)
        ax.add_patch(arrow)

    # =============================================================
    # PANEL 1: Stream Ingestion & ReAct Policy Execution
    # =============================================================
    draw_panel(1.2, 3.0, 22.0, 87.5, "1. Stream Ingestion & Policy", "Single Attempt (G = 1)", color="#1E293B", bg="#F8FAFC")
    
    # 1.1 Task Stream Queue
    draw_card(2.6, 74.0, 19.2, 12.0, "Continuous Task Stream",
              [r"$\mathcal{D}_{\mathrm{task}} = \{T_1, T_2, \dots, T_i, \dots, T_N\}$",
               r"Strict Single Attempt: $G = 1$ (No Resets)",
               r"ALFWorld Household / InterCode Shell"],
              fc="#EFF6FF", ec="#93C5FD", title_color="#1E40AF")
    
    # Task pill representation
    p1 = FancyBboxPatch((3.8, 66.8), 5.0, 4.2, boxstyle="round,pad=0.1,rounding_size=0.4", fc="#DBEAFE", ec="#3B82F6", lw=1)
    p2 = FancyBboxPatch((9.7, 66.8), 5.0, 4.2, boxstyle="round,pad=0.1,rounding_size=0.4", fc="#2563EB", ec="#1D4ED8", lw=1)
    p3 = FancyBboxPatch((15.6, 66.8), 5.0, 4.2, boxstyle="round,pad=0.1,rounding_size=0.4", fc="#DBEAFE", ec="#3B82F6", lw=1)
    ax.add_patch(p1); ax.add_patch(p2); ax.add_patch(p3)
    ax.text(6.3, 68.9, r"$T_{i-1}$", fontsize=7.2, ha="center", va="center", color="#1E40AF")
    ax.text(12.2, 68.9, r"$\mathbf{T_i}$ (Active)", fontsize=7.2, fontweight="bold", ha="center", va="center", color="#FFFFFF")
    ax.text(18.1, 68.9, r"$T_{i+1}$", fontsize=7.2, ha="center", va="center", color="#1E40AF")
    
    draw_arrow(12.2, 66.8, 12.2, 60.5, color="#2563EB", lw=1.8)
    
    # 1.2 ReAct Policy Execution Engine
    draw_card(2.6, 36.5, 19.2, 23.5, r"ReAct Agent Policy $\pi_{\theta_i}$",
              None, fc="#FFFFFF", ec="#CBD5E1", title_color="#0F172A")
    
    # Inside ReAct Engine: LLM Backbone + LoRA Adapter
    bb = FancyBboxPatch((3.6, 47.0), 17.2, 8.5, boxstyle="round,pad=0.2,rounding_size=0.5",
                        fc="#F1F5F9", ec="#94A3B8", lw=1, zorder=4)
    ax.add_patch(bb)
    ax.text(12.2, 53.0, "Frozen Backbone " + r"$W_0$", fontsize=8, fontweight="bold", ha="center", va="center", color="#334155", zorder=5)
    
    # LoRA plug-in chip
    lora_chip = FancyBboxPatch((4.8, 48.0), 14.8, 3.6, boxstyle="round,pad=0.1,rounding_size=0.3",
                               fc="#EDE9FE", ec="#8B5CF6", lw=1.2, zorder=6)
    ax.add_patch(lora_chip)
    ax.text(12.2, 49.8, r"LoRA Adapter: $W = W_0 + B_i A_i$  ($r=16$)", fontsize=7.2, fontweight="bold", 
            ha="center", va="center", color="#6D28D9", zorder=7)
    
    # Step Rollout trace
    ax.text(12.2, 43.5, r"Multi-Step History: $h_t = (o_0, a_0, \dots, o_t)$", fontsize=7.2, ha="center", va="center", color="#475569", zorder=4)
    ax.text(12.2, 39.5, r"Action Output: $a_t \sim \pi_{\theta_i}(a_t \mid h_t)$", fontsize=7.4, fontweight="bold", ha="center", va="center", color="#1E293B", zorder=4)
    
    # 1.3 Interactive Sandbox Environment
    draw_card(2.6, 7.0, 19.2, 24.5, "Interactive Sandbox Environment",
              [r"Deterministic Physical / Shell Simulator",
               r"State Transition: $s_{t+1} \sim \mathcal{T}(s_t, a_t)$",
               r"Observation: $o_{t+1} \sim \Omega(s_{t+1})$",
               r"Delayed Binary Reward: $r_{H_i} \in \{0, 1\}$",
               r"Step Horizon: $t \in [0, H_i]$ ($H \leq 50$)"],
              fc="#F0FDF4", ec="#86EFAC", title_color="#166534")

    # Closed interaction loop between ReAct Agent and Sandbox
    draw_arrow(7.5, 36.5, 7.5, 31.8, color="#059669", lw=1.6)
    ax.text(6.0, 34.0, r"$a_t$", fontsize=7.5, fontweight="bold", color="#059669", ha="right")
    
    draw_arrow(16.5, 31.8, 16.5, 36.5, color="#059669", lw=1.6)
    ax.text(18.0, 34.0, r"$o_{t+1}$", fontsize=7.5, fontweight="bold", color="#059669", ha="left")

    # Exit Arrow from Panel 1 to Panel 2
    draw_arrow(23.2, 19.0, 25.8, 19.0, color="#0284C7", lw=2.0)
    ax.text(24.5, 20.8, r"$\tau_i, r_{H_i}$", fontsize=8.0, fontweight="bold", color="#0284C7", ha="center")

    # =============================================================
    # PANEL 2: Deterministic Trajectory Analysis & Dual Routing
    # =============================================================
    draw_panel(26.0, 3.0, 23.5, 87.5, "2. Execution Hindsight Analysis", "Deterministic Verifier", color="#0369A1", bg="#F8FAFC")
    
    # 2.1 Trajectory Dissector & Branch Router
    draw_card(27.4, 73.0, 20.7, 13.0, "Hindsight Trajectory Evaluator",
              [r"Rollout: $\tau_i = (o_0, a_0, o_1, a_1, \dots, a_{H-1}, o_H)$",
               r"Deterministic Execution Check: $\Omega_{\mathrm{exec}}(a_t)$",
               r"Branch Gating on Terminal Return $r_{H_i}$"],
              fc="#F0F9FF", ec="#BAE6FD", title_color="#075985")
    
    # Decision Diamond
    diamond = PathPatch(Path([(37.75, 68.5), (42.5, 64.5), (37.75, 60.5), (33.0, 64.5), (37.75, 68.5)]),
                        fc="#FEF3C7", ec="#F59E0B", lw=1.4, zorder=4)
    ax.add_patch(diamond)
    ax.text(37.75, 64.5, r"$\mathbf{r_{H_i} = ?}$", fontsize=8, fontweight="bold", ha="center", va="center", color="#92400E", zorder=5)
    
    draw_arrow(37.75, 73.0, 37.75, 68.5, color="#0284C7", lw=1.5)
    
    # ----------------- Branch A: Success ($r = 1$) -----------------
    draw_arrow(33.0, 64.5, 30.5, 53.0, color="#16A34A", lw=1.5, curve=-0.1)
    ax.text(30.0, 60.5, r"$\mathbf{r=1}$ (Success)", fontsize=7.5, fontweight="bold", color="#16A34A", ha="right")
    
    draw_card(27.4, 38.0, 10.0, 14.5, "Redundancy Filter",
              [r"State Invariance:",
               r"$\phi(o_t) = \phi(o_{t+1})$",
               r"$\mathbb{I}_{\mathrm{red}}(a_t) \in \{0, 1\}$",
               r"Mask Detours (-31%)"],
              fc="#DCFCE7", ec="#86EFAC", title_color="#166534")

    # ----------------- Branch B: Failure ($r = 0$) -----------------
    draw_arrow(42.5, 64.5, 45.0, 53.0, color="#DC2626", lw=1.5, curve=0.1)
    ax.text(45.5, 60.5, r"$\mathbf{r=0}$ (Failure)", fontsize=7.5, fontweight="bold", color="#DC2626", ha="left")
    
    draw_card(38.0, 38.0, 10.1, 14.5, "Pivot Detector",
              [r"Identify Failure Pivot:",
               r"$t^* = \min \{t \mid \mathrm{Err}_t\}$",
               r"Cutoff Boundary",
               r"Yield: 83.2% Valid"],
              fc="#FEE2E2", ec="#FCA5A5", title_color="#991B1B")

    # 2.2 Visual Segmented Trajectory Trace (Core Novelty Showcase)
    trace_box = FancyBboxPatch((27.4, 7.0), 20.7, 28.5, boxstyle="round,pad=0.2,rounding_size=0.6",
                               fc="#FFFFFF", ec="#94A3B8", lw=1.2, zorder=3)
    ax.add_patch(trace_box)
    ax.text(37.75, 32.8, "TRAJECTORY STEP ANNOTATION", fontsize=8.0, fontweight="bold", color="#0F172A", ha="center")
    
    # Steps visualization
    step_y = 27.5
    # Step 0: Valid sub-goal
    s0 = Rectangle((28.5, 25.5), 18.5, 4.2, fc="#DCFCE7", ec="#22C55E", lw=1, zorder=4)
    ax.add_patch(s0)
    ax.text(29.2, 27.6, r"$\mathbf{a}_0 \dots \mathbf{a}_{t^*-1}$", fontsize=7.0, fontweight="bold", color="#15803D", zorder=5)
    ax.text(35.5, 27.6, "Valid Sub-goal Prefix", fontsize=6.8, color="#166534", zorder=5)
    ax.text(46.0, 27.6, "[OK] " + r"$\widehat{A}=+\kappa$", fontsize=6.8, fontweight="bold", color="#15803D", ha="right", zorder=5)
    
    # Step 1: Redundant exploration step
    s1 = Rectangle((28.5, 20.5), 18.5, 4.2, fc="#FEF9C3", ec="#EAB308", lw=1, zorder=4)
    ax.add_patch(s1)
    ax.text(29.2, 22.6, r"$\mathbf{a_{\mathrm{red}}}$", fontsize=7.0, fontweight="bold", color="#A16207", zorder=5)
    ax.text(35.5, 22.6, "State Invariant Detour", fontsize=6.8, color="#854D0E", zorder=5)
    ax.text(46.0, 22.6, "[MASK] " + r"$w_t = 0$", fontsize=6.8, fontweight="bold", color="#A16207", ha="right", zorder=5)

    # Step 2: Critical Failure Pivot Step
    s2 = Rectangle((28.5, 15.5), 18.5, 4.2, fc="#FEE2E2", ec="#EF4444", lw=1.2, zorder=4)
    ax.add_patch(s2)
    ax.text(29.2, 17.6, r"$\mathbf{a}_{t^*}$", fontsize=7.0, fontweight="bold", color="#B91C1C", zorder=5)
    ax.text(35.5, 17.6, "Critical Pivot Failure", fontsize=6.8, fontweight="bold", color="#991B1B", zorder=5)
    ax.text(46.0, 17.6, r"[FAIL] $\widehat{A}=-1$", fontsize=6.8, fontweight="bold", color="#B91C1C", ha="right", zorder=5)

    # Step 3: Pruned Noise Trajectory
    s3 = Rectangle((28.5, 10.5), 18.5, 4.2, fc="#F1F5F9", ec="#CBD5E1", lw=1, ls="--", zorder=4)
    ax.add_patch(s3)
    ax.text(29.2, 12.6, r"$\mathbf{a}_{t > t^*}$", fontsize=7.0, color="#64748B", zorder=5)
    ax.text(35.5, 12.6, "Cascading Detours", fontsize=6.8, color="#64748B", zorder=5)
    ax.text(46.0, 12.6, "[ Pruned / Discarded ]", fontsize=6.5, color="#64748B", ha="right", zorder=5)

    # Arrow to Panel 3
    draw_arrow(49.5, 21.2, 51.8, 21.2, color="#0F766E", lw=2.0)
    ax.text(50.6, 23.0, r"$\tau_{\mathrm{valid}}, t^*$", fontsize=7.8, fontweight="bold", color="#0F766E", ha="center")

    # =============================================================
    # PANEL 3: Step-Level Credit Assignment & Anchor Cache
    # =============================================================
    draw_panel(52.0, 3.0, 23.5, 87.5, "3. Step-Level Credit Assignment", "Cross-Task Anchor Memory", color="#0F766E", bg="#F8FAFC")
    
    # 3.1 Cross-Task Anchor State Memory Cache
    draw_card(53.4, 60.0, 20.7, 26.0, r"Cross-Task Anchor Cache $\mathcal{M}_{\mathrm{anc}}$",
              None, fc="#F0FDFA", ec="#5EEAD4", title_color="#115E59")
    
    ax.text(63.75, 80.5, r"Pools Canonical Sub-states Across Tasks ($G=1$)", fontsize=7.2, color="#134E4A", ha="center", zorder=4)
    ax.text(63.75, 77.2, r"State Feature Projection: $e_t = \phi(o_t)$", fontsize=7.4, fontweight="bold", color="#0F766E", ha="center", zorder=4)
    
    # Anchor Clusters visualization
    c1 = FancyBboxPatch((54.5, 67.5), 5.7, 7.5, boxstyle="round,pad=0.1,rounding_size=0.4", fc="#CCFBF1", ec="#14B8A6", lw=1, zorder=5)
    c2 = FancyBboxPatch((60.9, 67.5), 5.7, 7.5, boxstyle="round,pad=0.1,rounding_size=0.4", fc="#CCFBF1", ec="#14B8A6", lw=1, zorder=5)
    c3 = FancyBboxPatch((67.3, 67.5), 5.7, 7.5, boxstyle="round,pad=0.1,rounding_size=0.4", fc="#CCFBF1", ec="#14B8A6", lw=1, zorder=5)
    ax.add_patch(c1); ax.add_patch(c2); ax.add_patch(c3)
    
    ax.text(57.35, 72.8, r"Cluster $\mathcal{C}_1$", fontsize=6.8, fontweight="bold", color="#0F766E", ha="center", zorder=6)
    ax.text(57.35, 69.5, r"$\bar{R}_1 = 0.82$", fontsize=6.5, color="#115E59", ha="center", zorder=6)
    
    ax.text(63.75, 72.8, r"Cluster $\mathcal{C}_j$", fontsize=6.8, fontweight="bold", color="#0F766E", ha="center", zorder=6)
    ax.text(63.75, 69.5, r"$\bar{R}_j = 0.45$", fontsize=6.5, color="#115E59", ha="center", zorder=6)

    ax.text(70.15, 72.8, r"Cluster $\mathcal{C}_K$", fontsize=6.8, fontweight="bold", color="#0F766E", ha="center", zorder=6)
    ax.text(70.15, 69.5, r"$\bar{R}_K = 0.15$", fontsize=6.5, color="#115E59", ha="center", zorder=6)

    ax.text(63.75, 62.8, r"Matches: $\mathrm{dist}(\phi(o_t), \mathcal{C}_j) < \epsilon \rightarrow$ Group Returns", 
            fontsize=6.8, color="#134E4A", ha="center", zorder=4)

    # 3.2 Advantage Computation Card
    draw_card(53.4, 38.0, 20.7, 19.5, "Single-Attempt Advantage Formulation",
              [r"Step-Level Advantage vs. Cross-Task Baselines:",
               r"$\widehat{A}(s_t, a_t) = R_t - \frac{1}{|\mathcal{C}_j|} \sum_{k \in \mathcal{C}_j} R_k$",
               r"Rescued Prefix Advantage: $\widehat{A}(s_t, a_t) = +\kappa$",
               r"Failure Pivot Penalty: $\widehat{A}(s_{t^*}, a_{t^*}) = -1.0$",
               r"Eliminates parallel rollout requirement ($G=1$)"],
              fc="#FFFFFF", ec="#CBD5E1", title_color="#0F766E")

    draw_arrow(63.75, 60.0, 63.75, 57.5, color="#0D9488", lw=1.5)

    # 3.3 Safe Step Credit Synthesis Engine
    draw_card(53.4, 7.0, 20.7, 28.5, "Safe Credit Synthesis Block",
              [r"Composite Turn Weight Equation:",
               r"$w_t = (1 - \mathbb{I}_{\mathrm{red}}(a_t)) \cdot \widehat{A}(s_t, a_t)$",
               r"--------------------------------------------",
               r"• Detours Masked: $w_t = 0$",
               r"• Valid Prefixes Upweighted: $w_t > 0$",
               r"• Failure Pivots Downweighted: $w_t < 0$",
               r"• Post-Pivot Noise Truncated: $t \geq t^*$"],
              fc="#F0FDF4", ec="#86EFAC", title_color="#166534")

    draw_arrow(63.75, 38.0, 63.75, 35.5, color="#059669", lw=1.5)

    # Arrow to Panel 4
    draw_arrow(75.5, 21.2, 77.8, 21.2, color="#6D28D9", lw=2.0)
    ax.text(76.65, 23.0, r"$w_t, \tau_{\mathrm{valid}}$", fontsize=7.8, fontweight="bold", color="#6D28D9", ha="center")

    # =============================================================
    # PANEL 4: Online LoRA Distiller & Policy Update
    # =============================================================
    draw_panel(78.0, 3.0, 20.8, 87.5, "4. Online PEFT Distillation", "LoRA Parameter Update", color="#6D28D9", bg="#F8FAFC")
    
    # 4.1 Objective Function Card
    draw_card(79.2, 60.0, 18.4, 26.0, "Self-Distillation Objective",
              [r"Composite Loss with Drift Regularization:",
               r"$\mathcal{L}(\theta) = \mathcal{L}_{\mathrm{imitation}} + \beta \mathcal{D}_{\mathrm{KL}}$",
               r"$\mathcal{L}_{\mathrm{imitation}} = -\sum_{t=0}^{t^*-1} w_t \log \pi_\theta(a_t \mid h_t)$",
               r"---------------------------------------",
               r"KL Penalty against Frozen Base $\pi_{\theta_0}$:",
               r"$\mathcal{D}_{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\theta_0}) \leq \delta_{\mathrm{bound}}$",
               r"Prevents Catastrophic Policy Drift"],
              fc="#FAF5FF", ec="#D8B4FE", title_color="#6B21A8")

    # 4.2 Online LoRA Gradient Engine
    draw_card(79.2, 34.0, 18.4, 23.5, "Online LoRA Gradient Engine",
              [r"Low-Rank Parameter Adaptation:",
               r"$\Delta \theta = B_i A_i, \quad B \in \mathbb{R}^{d \times r}, A \in \mathbb{R}^{r \times k}$",
               r"Rank $r = 16, \alpha = 32$",
               r"Online Gradient Descent Step:",
               r"$\theta_{i+1} = \theta_i - \eta \nabla_\theta \mathcal{L}(\theta)$",
               r"Memory Footprint: 4.7 GB (RTX 3070 Ti)"],
              fc="#FFFFFF", ec="#C084FC", title_color="#581C87")

    draw_arrow(88.4, 60.0, 88.4, 57.5, color="#7C3AED", lw=1.5)

    # 4.3 Policy Evolution Badge
    draw_card(79.2, 7.0, 18.4, 24.5, "Policy Parameter Update",
              [r"Persistent Parameter Adaptation:",
               r"$\theta_{i+1} \leftarrow \theta_i + \Delta\theta$",
               r"---------------------------------------",
               r"Task $T_i$ Finished $\rightarrow$ Weights Updated",
               r"No In-Context Bloat ($K=8$ History)",
               r"Ready for Streaming Task $T_{i+1}$"],
              fc="#EFF6FF", ec="#93C5FD", title_color="#1E40AF")

    draw_arrow(88.4, 34.0, 88.4, 31.5, color="#7C3AED", lw=1.5)

    # =============================================================
    # Closed-Loop Feedback Arrow (Carrying theta_{i+1} back to Stage 1)
    # =============================================================
    # Beautiful top arched return path
    return_path = Path([
        (88.4, 86.0),         # Start from LoRA Distiller top
        (88.4, 91.2),         # Go up
        (12.2, 91.2),         # Flow back horizontally across top
        (12.2, 60.5)          # Enter ReAct Policy Engine
    ], [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO])
    
    arrow_feedback = FancyArrowPatch(path=return_path, arrowstyle="-|>", mutation_scale=13,
                                     color="#7C3AED", lw=2.2, linestyle="-", zorder=10)
    ax.add_patch(arrow_feedback)
    
    # Feedback label badge
    fb_badge = FancyBboxPatch((40.0, 89.2), 25.0, 3.8, boxstyle="round,pad=0.2,rounding_size=0.5",
                              fc="#6D28D9", ec="#4C1D95", lw=1.2, zorder=11)
    ax.add_patch(fb_badge)
    ax.text(52.5, 91.1, r"Continuous Online Model Adaptation Loop:  $\theta_{i+1} \rightarrow \pi_{\theta_{i+1}} (T_{i+1})$", 
            fontsize=7.8, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=12)

    # Save vector PDF and high-res PNG
    pdf_path = os.path.join(out_dir, "fig1_architecture.pdf")
    png_path = os.path.join(out_dir, "fig1_architecture.png")
    
    plt.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.05)
    plt.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close()
    
    print(f"Successfully generated:\n- {pdf_path}\n- {png_path}")

if __name__ == "__main__":
    create_architecture_figure()
