import os
import numpy as np
import matplotlib

# Use a non-GUI backend to avoid Tkinter/Tcl thread errors in training workers.
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def _to_numpy_image(tensor):
    arr = tensor.detach().cpu().float().numpy()
    if arr.ndim == 3 and arr.shape[0] in [1, 3]:
        if arr.shape[0] == 1:
            gray = arr[0]
            if gray.max() - gray.min() > 1e-6:
                p2, p98 = np.percentile(gray, [2, 98])
                if p98 > p2:
                    gray = np.clip((gray - p2) / (p98 - p2), 0.0, 1.0)
            return np.clip(gray, 0.0, 1.0), 'gray'
        arr = np.transpose(arr, (1, 2, 0))
        # Tensors from training pipeline are normalized with mean=std=0.5.
        if arr.min() < 0.0 or arr.max() > 1.0:
            arr = (arr * 0.5) + 0.5
        if arr.max() - arr.min() > 1e-6:
            p2, p98 = np.percentile(arr, [2, 98])
            if p98 > p2:
                arr = np.clip((arr - p2) / (p98 - p2), 0.0, 1.0)
        arr = np.clip(arr, 0.0, 1.0)
        return arr, None
    if arr.ndim == 2:
        gray = arr
        if gray.max() - gray.min() > 1e-6:
            p2, p98 = np.percentile(gray, [2, 98])
            if p98 > p2:
                gray = np.clip((gray - p2) / (p98 - p2), 0.0, 1.0)
        return np.clip(gray, 0.0, 1.0), 'gray'
    return np.squeeze(arr), 'gray'


def _to_binary_mask(logits_or_probs, threshold):
    arr = logits_or_probs.detach().cpu().float().numpy()
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim == 3:
        arr = arr[0]
    elif arr.ndim > 3:
        arr = np.squeeze(arr)

    # If values are outside [0, 1], treat as logits and apply sigmoid.
    if arr.max() > 1.0 or arr.min() < 0.0:
        arr = 1.0 / (1.0 + np.exp(-arr))

    return (arr >= threshold).astype(np.float32)


def save_pred_gt_visualization(
    images,
    targets,
    preds,
    save_path,
    max_samples=4,
    threshold=0.5,
    suptitle=None,
):
    if images is None or targets is None or preds is None:
        return None

    batch_size = min(max_samples, images.shape[0])
    if batch_size <= 0:
        return None

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, axes = plt.subplots(batch_size, 3, figsize=(12, 4 * batch_size))
    if batch_size == 1:
        axes = axes.reshape(1, -1)

    for idx in range(batch_size):
        img, img_cmap = _to_numpy_image(images[idx])
        gt_mask, _ = _to_numpy_image(targets[idx])
        pred_mask = _to_binary_mask(preds[idx], threshold)

        axes[idx, 0].imshow(img, cmap=img_cmap)
        axes[idx, 0].set_title(f"Input {idx}")
        axes[idx, 0].axis('off')

        axes[idx, 1].imshow(np.squeeze(gt_mask), cmap='gray')
        axes[idx, 1].set_title("Ground Truth")
        axes[idx, 1].axis('off')

        axes[idx, 2].imshow(np.squeeze(pred_mask), cmap='gray')
        axes[idx, 2].set_title("Prediction")
        axes[idx, 2].axis('off')

    if suptitle:
        fig.suptitle(suptitle, fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
    else:
        fig.tight_layout()

    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return save_path
