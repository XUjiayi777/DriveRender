# Adapted for DriveRender inference from DiffSynth-Studio (Apache-2.0).
import torch


class FlowMatchScheduler:
    def __init__(self, steps, sampler, seed):
        if sampler not in ("euler", "dmd"):
            raise ValueError(f"Unsupported DriveRender sampler: {sampler}")
        self.sampler = sampler
        self.generator = torch.Generator().manual_seed(seed)
        sigmas = torch.linspace(1.0, 0.0, steps + 1)
        self.sigmas = 5 * sigmas / (1 + 4 * sigmas)
        self.timesteps = self.sigmas[:-1] * 1000

    def step(self, velocity, index, sample):
        sigma, next_sigma = self.sigmas[index], self.sigmas[index + 1]
        if self.sampler == "euler":
            return sample + velocity * (next_sigma - sigma)
        clean = sample - sigma * velocity
        if index + 1 == len(self.timesteps):
            return clean
        # DMD re-noises each intermediate clean estimate with an independent draw.
        noise = torch.randn(
            sample.shape, generator=self.generator, dtype=torch.float32
        ).to(sample)
        return (1 - next_sigma) * clean + next_sigma * noise
