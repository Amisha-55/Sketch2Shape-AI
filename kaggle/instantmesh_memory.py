"""Exact chunking of upstream OSGDecoder geometry MLPs; no learned replacement."""
import torch


def geometry_in_chunks(synthesizer, planes, coordinates, indices, *, vertex_chunk=32768,
                       cube_chunk=4096, sample_fn=None):
    if vertex_chunk < 1 or cube_chunk < 1 or planes.shape[0] != 1:
        raise ValueError("Positive chunks and batch size one required.")
    if sample_fn is None:
        from src.models.renderer.utils.renderer import sample_from_planes
        sample_fn = sample_from_planes
    axes = synthesizer.plane_axes.to(planes.device)
    count = coordinates.shape[1]
    features = None; sdf = []; deformation = []
    for start in range(0, count, vertex_chunk):
        sampled = sample_fn(axes, planes, coordinates[:, start:start+vertex_chunk],
                           padding_mode="zeros", box_warp=synthesizer.rendering_kwargs["box_warp"])
        sampled = sampled.permute(0, 2, 1, 3).reshape(1, sampled.shape[2], -1)
        if features is None:
            features = torch.empty((1, count, sampled.shape[-1]), device=sampled.device, dtype=sampled.dtype)
        features[:, start:start+sampled.shape[1]] = sampled
        sdf.append(synthesizer.decoder.net_sdf(sampled))
        deformation.append(synthesizer.decoder.net_deformation(sampled))
    weights = []
    for start in range(0, indices.shape[0], cube_chunk):
        part = indices[start:start+cube_chunk]
        grid = torch.index_select(features, 1, part.reshape(-1)).reshape(1, part.shape[0], -1)
        weights.append(synthesizer.decoder.net_weight(grid) * 0.1)
    return torch.cat(sdf, 1), torch.cat(deformation, 1), torch.cat(weights, 1)
