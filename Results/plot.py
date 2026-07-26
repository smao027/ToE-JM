import os
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================
LT = 4.0
seed = 1
censor = 0.4
pred_steps = [1, 3, 5]

# Number of pre-landmark history positions
preK_A = 9
preK_C = 8


# ============================================================
# Locate Results/attn
# ============================================================
def find_attn_root():
    current_dir = os.getcwd()

    candidates = [
        current_dir,
        os.path.join(current_dir, "attn"),
        os.path.join(current_dir, "Results", "attn"),
        os.path.join(current_dir, "..", "Results", "attn"),
        os.path.join(current_dir, "..", "attn"),
    ]

    for candidate in candidates:
        candidate = os.path.abspath(candidate)

        if (
            os.path.isdir(os.path.join(candidate, "visit_all"))
            or os.path.isdir(os.path.join(candidate, "visit_continuous"))
            or os.path.isdir(os.path.join(candidate, "visit_contin"))
        ):
            return candidate

    raise FileNotFoundError(
        "Could not find Results/attn.\n"
        "Run this script from the project root, Results, or Results/attn."
    )


attn_root = find_attn_root()
print("Attention root:", attn_root)


# ============================================================
# Resolve visit directory
# ============================================================
def find_visit_directory(visit_types):
    for visit_type in visit_types:
        candidate = os.path.join(
            attn_root,
            f"visit_{visit_type}",
            f"seed{seed}",
            f"c{censor}",
        )

        if os.path.isdir(candidate):
            return candidate

    attempted = [
        os.path.join(
            attn_root,
            f"visit_{visit_type}",
            f"seed{seed}",
            f"c{censor}",
        )
        for visit_type in visit_types
    ]

    raise FileNotFoundError(
        "Could not find attention directory. Tried:\n"
        + "\n".join(attempted)
    )


# Scheme A
scheme_A_dir = find_visit_directory(["all"])

# Scheme C: accept either directory name
scheme_C_dir = find_visit_directory(["continuous", "contin"])

print("Scheme A directory:", scheme_A_dir)
print("Scheme C directory:", scheme_C_dir)


# ============================================================
# Load attention arrays
# ============================================================
def load_attention(directory, lt, branch, model):
    """
    branch: 'surv' or 'long'
    model: 'ToE' or 'JM'
    """

    candidates = [
        f"LT{lt:g}_{branch}_crossattn_{model}.npy",
        f"LT{lt:g}_{branch}_crossattn_{model.lower()}.npy",
    ]

    # Support the older JM filename format
    if model == "JM":
        candidates.extend([
            f"LT{lt:g}_jm_crossattn_all.npy",
            f"LT{lt:g}_jm_crossattn_contin.npy",
            f"LT{lt:g}_jm_crossattn_continuous.npy",
        ])

    for filename in candidates:
        path = os.path.join(directory, filename)

        if os.path.exists(path):
            array = np.load(path)

            if array.ndim != 2:
                raise ValueError(
                    f"Expected a two-dimensional attention array, "
                    f"but {path} has shape {array.shape}."
                )

            print(f"Loaded: {path}")
            print(f"Shape:  {array.shape}")
            return array

    raise FileNotFoundError(
        f"Could not find {model} {branch} attention in:\n"
        f"{directory}\n\nTried:\n"
        + "\n".join(candidates)
    )


# Scheme A
A_surv = load_attention(
    scheme_A_dir, LT, branch="surv", model="ToE"
)

A_long = load_attention(
    scheme_A_dir, LT, branch="long", model="ToE"
)

A_jm = load_attention(
    scheme_A_dir, LT, branch="surv", model="JM"
)


# Scheme C
C_surv = load_attention(
    scheme_C_dir, LT, branch="surv", model="ToE"
)

C_long = load_attention(
    scheme_C_dir, LT, branch="long", model="ToE"
)

C_jm = load_attention(
    scheme_C_dir, LT, branch="surv", model="JM"
)


# ============================================================
# Keep only pre-landmark attention
# ============================================================
def truncate_pre_landmark(attention, number_of_positions):
    attention = np.asarray(attention, dtype=float)

    number_of_positions = min(
        number_of_positions,
        attention.shape[1]
    )

    return attention[:, :number_of_positions]


A_surv_pre = truncate_pre_landmark(A_surv, preK_A)
A_long_pre = truncate_pre_landmark(A_long, preK_A)
A_jm_pre = truncate_pre_landmark(A_jm, preK_A)

C_surv_pre = truncate_pre_landmark(C_surv, preK_C)
C_long_pre = truncate_pre_landmark(C_long, preK_C)
C_jm_pre = truncate_pre_landmark(C_jm, preK_C)


# ============================================================
# Plot grouped attention bars
# ============================================================
def plot_attention_bars(
    ax,
    attention,
    selected_steps,
    bar_width=0.22
):
    """
    attention:
        Two-dimensional array with shape
        [prediction steps, history positions].

    selected_steps:
        One-based prediction-step indices such as [1, 3, 5].
    """

    attention = np.asarray(attention, dtype=float)
    number_of_steps, number_of_positions = attention.shape

    valid_steps = [
        step for step in selected_steps
        if 1 <= step <= number_of_steps
    ]

    invalid_steps = [
        step for step in selected_steps
        if step > number_of_steps
    ]

    if invalid_steps:
        print(
            f"Warning: prediction steps {invalid_steps} are unavailable. "
            f"The array contains only {number_of_steps} steps."
        )

    if not valid_steps:
        ax.text(
            0.5,
            0.5,
            "No requested prediction steps available",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        return

    positions = np.arange(1, number_of_positions + 1)
    number_of_bars = len(valid_steps)

    offsets = (
        np.arange(number_of_bars)
        - (number_of_bars - 1) / 2
    ) * bar_width

    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]

    for index, step in enumerate(valid_steps):
        weights = attention[step - 1, :]

        ax.bar(
            positions + offsets[index],
            weights,
            width=bar_width,
            alpha=0.82,
            color=colors[index % len(colors)],
            label=str(step),
        )

    ax.set_xlim(0.5, number_of_positions + 0.5)
    ax.set_xticks(positions)
    ax.grid(
        True,
        axis="y",
        linewidth=0.5,
        alpha=0.35
    )


# ============================================================
# Determine the common y-axis range
# ============================================================
all_attention = [
    A_surv_pre,
    A_long_pre,
    A_jm_pre,
    C_surv_pre,
    C_long_pre,
    C_jm_pre,
]

finite_maxima = [
    np.nanmax(array)
    for array in all_attention
    if np.any(np.isfinite(array))
]

if finite_maxima:
    global_ymax = max(finite_maxima)
else:
    global_ymax = 1.0

if not np.isfinite(global_ymax) or global_ymax <= 0:
    global_ymax = 1.0


# ============================================================
# Create figure
# ============================================================
fig, axes = plt.subplots(
    2,
    3,
    figsize=(16, 7),
    constrained_layout=False
)

fig.subplots_adjust(
    top=0.84,
    left=0.10,
    right=0.96,
    bottom=0.12,
    wspace=0.22,
    hspace=0.42,
)


column_titles = [
    "ToE-JM Survival Submodel",
    "ToE-JM Longitudinal Submodel",
    "TransformerJM",
]

for column, title in enumerate(column_titles):
    axes[0, column].set_title(title, fontsize=13)
    axes[1, column].set_title(title, fontsize=13)


# Scheme A
plot_attention_bars(
    axes[0, 0], A_surv_pre, pred_steps
)

plot_attention_bars(
    axes[0, 1], A_long_pre, pred_steps
)

plot_attention_bars(
    axes[0, 2], A_jm_pre, pred_steps
)


# Scheme C
plot_attention_bars(
    axes[1, 0], C_surv_pre, pred_steps
)

plot_attention_bars(
    axes[1, 1], C_long_pre, pred_steps
)

plot_attention_bars(
    axes[1, 2], C_jm_pre, pred_steps
)


# ============================================================
# Common axes
# ============================================================
for row in range(2):
    for column in range(3):
        axes[row, column].set_ylim(
            0,
            global_ymax * 1.05
        )

        axes[row, column].set_xlabel("")
        axes[row, column].set_ylabel("")


# ============================================================
# Shared legend
# ============================================================
handles, labels = axes[0, 0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=len(labels),
    frameon=False,
    bbox_to_anchor=(0.55, 0.925),
    columnspacing=1.4,
    handletextpad=0.6,
)

fig.text(
    0.47,
    0.90,
    r"Prediction step $\nu$",
    ha="right",
    va="center",
    fontsize=14,
)


# ============================================================
# Row titles
# ============================================================
top_row_center = (
    axes[0, 0].get_position().x0
    + axes[0, 2].get_position().x1
) / 2

bottom_row_center = (
    axes[1, 0].get_position().x0
    + axes[1, 2].get_position().x1
) / 2


fig.text(
    top_row_center,
    0.975,
    "Scheme A (Regular discrete-time visits)",
    ha="center",
    va="top",
    fontsize=16,
    fontweight="bold",
)

fig.text(
    bottom_row_center,
    axes[1, 0].get_position().y1 + 0.04,
    "Scheme C (Irregular continuous-time visits)",
    ha="center",
    va="bottom",
    fontsize=16,
    fontweight="bold",
)


# ============================================================
# Global axis labels
# ============================================================
fig.text(
    0.04,
    0.50,
    "Attention weight",
    rotation=90,
    ha="center",
    va="center",
    fontsize=14,
)

fig.text(
    0.53,
    0.06,
    r"Pre-landmark history index $k$",
    ha="center",
    va="center",
    fontsize=14,
)


# ============================================================
# Save figure
# ============================================================
output_path = os.path.join(
    attn_root,
    "crossattn_bar_seed1_censor40_schemeA_vs_schemeC.pdf"
)

fig.savefig(
    output_path,
    format="pdf",
    bbox_inches="tight"
)

plt.close(fig)

print("\nSaved PDF:")
print(output_path)