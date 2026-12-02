# vsm-model

Inference code for VSM, a vertical vegetation structure model of the Earth. VSM predicts the
GEDI relative-height metrics RH0 to RH100 of every 10 m pixel from Sentinel-2 L2A images, each
with three predictive quantiles, plus a land-cover class.

- Weights and model card: [HuiZ/vsm](https://huggingface.co/HuiZ/vsm) on the Hugging Face Hub
- Paper: [A vertical vegetation structure model of the Earth](https://doi.org/10.31223/X5M22F)
- Training code and global maps: [huizhml/global-vegetation-structure](https://github.com/huizhml/global-vegetation-structure)

## Install

```bash
pip install "git+https://github.com/huizhml/vsm-model@v1.0.0"
```

## Use

```python
import vsm_model

model = vsm_model.load("HuiZ/vsm", device="cuda")   # downloads the weights and their config
out = model.predict(s2, x, y, crs="EPSG:32632", variables=["RH25_Q1", "RH98_Q1"])
out["rh"]          # float32 (n_images, 2, h, w), metres
out["land_cover"]  # int8 (n_images, h, w)
```

- `s2`: `(n_images, 12, h, w)` or `(12, h, w)` Sentinel-2 L2A digital numbers at 10 m. The model
  card gives the band order and the scale.
- `x`, `y`: projected coordinates of the pixel centres (`x` per column, `y` per row) in `crs`.
- `variables`: names `RH<n>_Q<q>` (n = 0 to 100; Q0, Q1, Q2 are the 0.95, 0.5 and 0.05
  quantiles). Leave it out to get all 303.

`predict()` normalises the images, adds the latitude / longitude channels and runs the image in
tiles. The band mean / std, the location encoding and the tile size are read from `config.json`
next to the weights. Clouds, water and nodata pixels get a prediction like any other pixel, so
mask them yourself; images of different dates are predicted one by one.

## Versions

| vsm-model | Weights |
|---|---|
| 1.0.0 | [HuiZ/vsm](https://huggingface.co/HuiZ/vsm), training run `cg11fpjr` |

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
