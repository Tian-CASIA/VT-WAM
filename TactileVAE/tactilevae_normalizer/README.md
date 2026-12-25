# TactileVAE Normalizer

This package provides the class definitions required by `torch.load` when reading `checkpoints/tactile_vae/tactilevae_normalizer.pth`.

The tactile normalizer checkpoint is expected to contain the `tactile` field used by VT-WAM to normalize dual-sensor deformation volumes before TactileVAE encoding.

Expected deformation layout:

```text
[B, 6, T, 36, 20]
```

The six channels correspond to two tactile sensors with three deformation channels each.
