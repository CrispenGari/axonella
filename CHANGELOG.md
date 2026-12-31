# Axonella changelog

## 0.1.0

- Added `PairScaleNetSmall`, `PairScaleNetLarge` and `PairScaleBlock` under `axonella.vision`.
- Registered both 233-class Medical Atlas v1 broad checkpoints from seed 42 with their class order, preprocessing statistics and SHA-256 checksums.
- Added random initialisation, loading from local files, cached downloads, pooled features, classifier replacement and backbone freezing.
- Included a [paired OrganSMNIST experiment](examples/PairScaleNet_Transfer_Learning.ipynb) and the [medical training record](weights/README.md) in the repository.

The wheel contains code and metadata. Model files are retrieved on demand.
