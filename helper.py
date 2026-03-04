"""
Plotting utilities for training visualisation.

Provides a live-updating matplotlib chart that works in both terminal and
Jupyter environments.  Also supports saving to disk.
"""

import matplotlib.pyplot as plt

plt.ion()  # interactive mode — non-blocking

_fig = None
_ax = None


def plot(scores, mean_scores, save_path=None):
    """
    Update (or create) a live training chart.

    Parameters
    ----------
    scores : list[int]       – per-game scores
    mean_scores : list[float] – running mean scores
    save_path : str|None     – if given, save chart image here
    """
    global _fig, _ax

    if _fig is None:
        _fig, _ax = plt.subplots(figsize=(10, 5))

    _ax.clear()
    _ax.set_title("Training Progress", fontsize=14, fontweight="bold")
    _ax.set_xlabel("Games")
    _ax.set_ylabel("Score")

    _ax.plot(scores, color="#4dabf7", alpha=0.5, label="Score")
    _ax.plot(mean_scores, color="#ffa94d", linewidth=2, label="Mean Score")

    _ax.legend(loc="upper left")
    _ax.set_ylim(ymin=0)
    _ax.grid(True, alpha=0.3)

    if scores:
        _ax.text(
            len(scores) - 1, scores[-1], f"  {scores[-1]}",
            fontsize=9, color="#4dabf7",
        )
        _ax.text(
            len(mean_scores) - 1, mean_scores[-1], f"  {mean_scores[-1]:.1f}",
            fontsize=9, color="#ffa94d",
        )

    _fig.tight_layout()

    if save_path:
        _fig.savefig(save_path, dpi=150)

    plt.draw()
    plt.pause(0.001)
