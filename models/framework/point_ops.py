"""Keep PTv2 CUDA kernels for experiments. CPU paths are for small smoke tests."""
import torch


def knn_query(k, coord, offset):
    if coord.is_cuda:
        import pointops
        return pointops.knn_query(k, coord, offset)[0]

    start = 0
    rows = []
    for end in offset.tolist():
        cloud = coord[start:end]
        count = min(k, len(cloud))
        idx = torch.cdist(cloud, cloud).topk(count, largest=False).indices + start
        rows.append(torch.nn.functional.pad(idx, (0, k - count), value=-1))
        start = end
    return torch.cat(rows)


def grouping(index, feat, coord, with_xyz):
    if feat.is_cuda:
        import pointops
        return pointops.grouping(index, feat, coord, with_xyz=with_xyz)

    neighbors = feat[index]
    if with_xyz:
        neighbors = torch.cat((coord[index] - coord[:, None], neighbors), dim=-1)
    return neighbors.masked_fill(index[..., None] < 0, 0)


def cpu_grid_pool(coord, feat, offset, size, start):
    # Per-cloud voxel ids keep identical points in separate samples independent.
    coords, features, clusters, offsets = [], [], [], []
    first, total = 0, 0
    for b, end in enumerate(offset.tolist()):
        xyz, values = coord[first:end], feat[first:end]
        origin = xyz.amin(0) if start is None else start[b]
        cells = ((xyz - origin) / size).floor().long()
        keys, ids = torch.unique(cells, dim=0, return_inverse=True)
        counts = ids.bincount()[:, None]
        means = xyz.new_zeros(len(keys), 3).index_add_(0, ids, xyz) / counts
        maxima = values.new_full((len(keys), values.size(1)), -torch.inf)
        maxima.scatter_reduce_(0, ids[:, None].expand_as(values), values, reduce="amax")
        coords.append(means)
        features.append(maxima)
        clusters.append(ids + total)
        total += len(keys)
        offsets.append(total)
        first = end
    return [torch.cat(coords), torch.cat(features), offset.new_tensor(offsets)], torch.cat(clusters)
