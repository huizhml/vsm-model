# vsm-model

Inference code for VSM, a vertical vegetation structure model of the Earth. VSM predicts the
GEDI relative-height metrics RH0 to RH100 of every 10 m pixel from Sentinel-2 L2A images, each
with three predictive quantiles, plus a land-cover class.

- Weights and model card: [HuiZ/vsm](https://huggingface.co/HuiZ/vsm) on the Hugging Face Hub
- Paper: [A vertical vegetation structure model of the Earth](https://doi.org/10.31223/X5M22F)
- Training code and global maps: [huizhml/global-vegetation-structure](https://github.com/huizhml/global-vegetation-structure)

## Install

```bash
pip install "git+https://github.com/huizhml/vsm-model@v1.1.0"
```

## Use

```python
import vsm_model

model = vsm_model.load("HuiZ/vsm", device="cuda")   # downloads the weights and their config
out = model.predict(s2, x, y, crs="EPSG:32632", variables=["RH25_Q1", "RH98_Q1"])
out["rh"]          # float32 (n_images, 2, h, w), metres
out["land_cover"]  # int8 (n_images, h, w)

# one map from several images of the same area: mask clouds, snow, water and built-up, then
# take the per-pixel median (scl: (n_images, h, w) Sentinel-2 scene classification)
rh = model.composite(out["rh"], out["land_cover"], scl)   # float32 (2, h, w), NaN where masked
```

- `s2`: `(n_images, 12, h, w)` or `(12, h, w)` Sentinel-2 L2A digital numbers at 10 m. The model
  card gives the band order and the scale.
- `x`, `y`: projected coordinates of the pixel centres (`x` per column, `y` per row) in `crs`.
- `variables`: names `RH<n>_Q<q>` (n = 0 to 100; Q0, Q1, Q2 are the 0.95, 0.5 and 0.05
  quantiles). Leave it out to get all 303.

`predict()` normalises the images, adds the latitude / longitude channels and runs the image in
tiles. The band mean / std, the location encoding and the tile size are read from `config.json`
next to the weights. Images of different dates are predicted one by one, and every pixel gets
a prediction, also under clouds and on water.

`composite()` applies the masking and merging used for the global VSM maps: per image it drops
pixels that the SCL band marks as nodata, saturated, cloud shadow, cloud, cirrus or snow and
pixels predicted as snow; the map is the per-pixel median of the remaining images; pixels that
are water (SCL or predicted) or built-up (predicted) in most images are masked.

[Tutorial notebook](notebooks/tutorial.ipynb) is a worked example from Sentinel-2 download to a canopy height map.
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/huizhml/vsm-model/blob/main/notebooks/tutorial.ipynb)

## Versions

| vsm-model | Weights |
|---|---|
| 1.1.0 | [HuiZ/vsm](https://huggingface.co/HuiZ/vsm), training run `cg11fpjr` |

`vsm_model.load` refuses weights whose config format this version cannot read.

## Citation

```bibtex
@misc{zhang2026vertical,
  title     = {A vertical vegetation structure model of the {Earth}},
  author    = {Zhang, Hui and Lang, Nico and Mazurczyk, Mikolaj and Oehmcke, Stefan and Huang, Ke and Brandt, Martin and Fensholt, Rasmus and Kariryaa, Ankit and Igel, Christian}},
  year      = {2026},
  publisher = {EarthArXiv},
  note      = {Preprint},
  doi       = {10.31223/X5M22F},
  url       = {https://doi.org/10.31223/X5M22F}
}
```
