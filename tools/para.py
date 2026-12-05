import matplotlib.pyplot as plt

# =========================
# Data
# =========================
models = [
    "UNet",
    "Swin-Unet",
    "TransUnet",
    "Cwin-UNet"
]

dice = [0.878, 0.902, 0.895, 0.961]

params = [34.53, 27.17, 105.32, 5.15]

flops = [100.50, 5.86, 38.52, 9.82]

# =========================
# (a) Params vs Dice
# =========================
fig, ax = plt.subplots(1, 1, figsize=(7, 6))

params_min = min(params)
params_max = max(params)
params_pad = (params_max - params_min) * 0.06
params_right_edge = params_min + (params_max - params_min) * 0.9

for i, model in enumerate(models):

    if model == "Cwin-UNet":
        ax.scatter(
            params[i],
            dice[i],
            s=260,
            marker='*',
            edgecolors='black',
            linewidths=1.5,
            label="Cwin-UNet (Ours)"
        )
    else:
        ax.scatter(
            params[i],
            dice[i],
            s=140
        )

    if params[i] >= params_right_edge:
        text_x = params[i] - params_pad
        text_ha = "right"
    else:
        text_x = params[i] + params_pad
        text_ha = "left"

    ax.text(
        text_x,
        dice[i],
        model,
        fontsize=10,
        ha=text_ha,
        va="center"
    )

ax.set_xlabel("Parameters (M)", fontsize=13)
ax.set_ylabel("Dice Score", fontsize=13)
ax.set_title("Dice vs Parameters", fontsize=14)

ax.set_xlim(params_min - params_pad, params_max + params_pad)

ax.grid(True, linestyle='--', alpha=0.5)
ax.legend()

plt.tight_layout()
plt.savefig(
    "acdc_dice_vs_params.pdf",
    bbox_inches='tight'
)
plt.close(fig)


# =========================
# (b) FLOPs vs Dice
# =========================
fig, ax = plt.subplots(1, 1, figsize=(7, 6))

flops_min = min(flops)
flops_max = max(flops)
flops_pad = (flops_max - flops_min) * 0.06
flops_right_edge = flops_min + (flops_max - flops_min) * 0.9

for i, model in enumerate(models):

    if model == "Cwin-UNet":
        ax.scatter(
            flops[i],
            dice[i],
            s=260,
            marker='*',
            edgecolors='black',
            linewidths=1.5,
            label="Cwin-UNet (Ours)"
        )
    else:
        ax.scatter(
            flops[i],
            dice[i],
            s=140
        )

    if flops[i] >= flops_right_edge:
        text_x = flops[i] - flops_pad
        text_ha = "right"
    else:
        text_x = flops[i] + flops_pad
        text_ha = "left"

    ax.text(
        text_x,
        dice[i],
        model,
        fontsize=10,
        ha=text_ha,
        va="center"
    )

ax.set_xlabel("FLOPs (G)", fontsize=13)
ax.set_ylabel("Dice Score", fontsize=13)
ax.set_title("Dice vs FLOPs", fontsize=14)

ax.set_xlim(flops_min - flops_pad, flops_max + flops_pad)

ax.grid(True, linestyle='--', alpha=0.5)
ax.legend()

plt.tight_layout()
plt.savefig(
    "acdc_dice_vs_flops.pdf",
    bbox_inches='tight'
)
plt.close(fig)
