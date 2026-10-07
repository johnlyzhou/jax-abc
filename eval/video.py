"""Streaming video recording at control-action boundaries."""

from contextlib import ExitStack
from pathlib import Path

import numpy as np

from eval.environments import as_numpy


def video_frame(images, cameras):
    """Join CHW camera images horizontally for a rollout video."""
    return np.concatenate([np.asarray(images[c]).transpose(1, 2, 0) for c in cameras], axis=1)


class VideoRecorder:
    """Write each episode independently and stop frames when its record freezes."""

    def __init__(self, writers, cameras, *, every_n_actions=15, include_terminal=True):
        """Attach existing writers, allowing tests to supply in-memory sinks."""
        self.writers, self.cameras = writers, cameras
        self.every_n_actions, self.include_terminal = every_n_actions, include_terminal

    def initial(self, observation):
        """Record the reset frame from existing policy images."""
        self._append(observation["images"], [i for i, writer in enumerate(self.writers) if writer is not None])

    def __call__(self, env, active):
        """Record scheduled frames, plus terminal frames for parallel evaluation."""
        indices = [
            i
            for i in np.flatnonzero(active)
            if self.writers[i] is not None
            and not env.diverged[i]
            and (env.steps[i] % self.every_n_actions == 0 or (self.include_terminal and not env.active[i]))
        ]
        if indices:
            self._append(env.render(), indices)

    def _append(self, images, indices):
        if not indices:
            return
        images = {k: as_numpy(images[k]) for k in self.cameras}
        for i in indices:
            self.writers[i].append_data(video_frame({k: images[k][i] for k in self.cameras}, self.cameras))


class EpisodeVideos(ExitStack):
    """Close all writers on success, simulator failure, or policy failure."""

    def __init__(self, directory, episode_indices, cameras, *, every_n_actions=15, include_terminal=True):
        """Open writers only when an output directory is requested."""
        super().__init__()
        self.paths = [None] * len(episode_indices)
        writers = [None] * len(episode_indices)
        try:
            if directory is not None:
                import imageio.v2 as imageio

                Path(directory).mkdir(parents=True, exist_ok=True)
                for i, episode in enumerate(episode_indices):
                    self.paths[i] = str(Path(directory) / f"world_{episode:03d}.mp4")
                    writers[i] = imageio.get_writer(self.paths[i], fps=30 / every_n_actions, macro_block_size=1)
                    self.callback(writers[i].close)
        except BaseException:
            self.close()
            raise
        self.recorder = VideoRecorder(
            writers, cameras, every_n_actions=every_n_actions, include_terminal=include_terminal
        )
