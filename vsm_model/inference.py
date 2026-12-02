"""Load the published VSM weights and predict RH metrics from Sentinel-2 images.

Everything the model needs besides the images comes from the config.json stored next to the
weights: band order, Sentinel-2 mean / std, latitude / longitude encoding, tile size, output
layout. predict() applies it, so the caller only passes raw images and their coordinates.
"""
import json
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np
import torch

from .architecture import VSMNet

# Layout of config.json this code reads. A weights repo written for another layout is refused
# rather than read with the wrong preprocessing.
FORMAT_VERSION = 1


def _window(arr, y0, y1, x0, x1):
    """arr[..., y0:y1, x0:x1], mirrored where the window reaches beyond the array."""
    h, w = arr.shape[-2:]
    ys, ye, xs, xe = max(y0, 0), min(y1, h), max(x0, 0), min(x1, w)
    pad = ((0, 0),) * (arr.ndim - 2) + ((ys - y0, y1 - ye), (xs - x0, x1 - xe))
    return np.pad(arr[..., ys:ye, xs:xe], pad, mode='symmetric')


class VSM:
    """The network plus the config it was published with. Create it with load()."""

    def __init__(self, net: VSMNet, config: dict, device: Union[str, torch.device] = 'cpu'):
        self.config = config
        self.device = torch.device(device)
        self.net = net.to(self.device).eval()
        inp = config['input']
        self._s2_mean = torch.tensor(inp['s2_mean'], dtype=torch.float32, device=self.device).view(1, -1, 1, 1)
        self._s2_std = torch.tensor(inp['s2_std'], dtype=torch.float32, device=self.device).view(1, -1, 1, 1)
        self.n_rh_channels = config['output']['n_rh_channels']
        self.n_quantiles = len(config['output']['quantiles'])

    @property
    def variables(self) -> List[str]:
        """Names of all RH output channels in channel order: RH0_Q0, RH0_Q1, RH0_Q2, RH1_Q0, ..."""
        return [f'RH{c // self.n_quantiles}_Q{c % self.n_quantiles}' for c in range(self.n_rh_channels)]

    def _channel(self, variable: str) -> int:
        rh, q = variable.split('_')
        channel = int(rh[2:]) * self.n_quantiles + int(q[1:])
        if not (rh.startswith('RH') and q.startswith('Q') and 0 <= channel < self.n_rh_channels
                and int(q[1:]) < self.n_quantiles):
            raise ValueError(f'unknown variable {variable!r}; expected RH<0-100>_Q<0-{self.n_quantiles - 1}>')
        return channel

    def _location_channels(self, x, y, crs) -> np.ndarray:
        """(3, h, w) float32: normalised latitude, sin(longitude), cos(longitude).

        As in training and in the global prediction, longitude is one value per column and
        latitude one value per row, both taken along the diagonal of the image.
        """
        from pyproj import Transformer
        inp = self.config['input']
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        h, w = len(y), len(x)
        row_of_col = (2 * np.arange(w) * (h - 1) + (w - 1)) // max(2 * (w - 1), 1)
        col_of_row = (2 * np.arange(h) * (w - 1) + (h - 1)) // max(2 * (h - 1), 1)
        to_lonlat = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
        lon, _ = to_lonlat.transform(x, y[row_of_col], radians=True)
        _, lat = to_lonlat.transform(x[col_of_row], y, radians=True)
        lat = np.rad2deg(lat)   # latitude in degrees, longitude as sin / cos
        lon, lat = np.meshgrid(lon, lat)
        return np.stack([
            (lat - inp['lat_mean']) / inp['lat_std'],
            (np.sin(lon) - inp['lon_sin_mean']) / inp['lon_sin_std'],
            (np.cos(lon) - inp['lon_cos_mean']) / inp['lon_cos_std'],
        ]).astype(np.float32)

    @torch.no_grad()
    def predict(self, s2, x, y, crs, variables: Optional[Sequence[str]] = None, images_per_forward: int = 10) -> dict:
        """Predict RH metrics for each image.

        s2: (n_images, 12, h, w) or (12, h, w) Sentinel-2 L2A digital numbers at 10 m, bands in
            the order of config['input']['s2_bands'], on the scale described in
            config['input']['s2_scale'].
        x, y: projected coordinates of the pixel centres, x per column (length w) and y per row
            (length h), in `crs` (e.g. 'EPSG:32632').
        variables: RH channels to return, e.g. ['RH25_Q1', 'RH98_Q1']; None returns all
            (self.variables). The result takes n_images * len(variables) * h * w * 4 bytes.
        images_per_forward: images per model forward; lower it if memory runs out.

        Returns a dict:
            'rh': float32 (n_images, len(variables), h, w), metres
            'variables': the channel names of 'rh'
            'land_cover': int8 (n_images, h, w), index into config['output']['land_cover_classes']
        Every pixel of every image gets a prediction, also clouds, water and nodata; composite()
        masks them and merges the images.
        """
        s2 = np.asarray(s2)
        if s2.ndim == 3:
            s2 = s2[None]
        n_bands = len(self.config['input']['s2_bands'])
        if s2.ndim != 4 or s2.shape[1] != n_bands:
            raise ValueError(f'expected s2 of shape (n_images, {n_bands}, h, w), got {s2.shape}')
        n, _, h, w = s2.shape
        if len(x) != w or len(y) != h:
            raise ValueError(f'x and y must have lengths w={w} and h={h}, got {len(x)} and {len(y)}')
        variables = list(variables) if variables is not None else self.variables
        channels = [self._channel(v) for v in variables]
        location = self._location_channels(x, y, crs)

        border = self.config['tiling']['border']
        inner = self.config['tiling']['tile_size'] - 2 * border
        rh = np.empty((n, len(channels), h, w), dtype=np.float32)
        land_cover = np.empty((n, h, w), dtype=np.int8)
        for y0 in range(0, h, inner):
            y1 = min(y0 + inner, h)
            for x0 in range(0, w, inner):
                x1 = min(x0 + inner, w)
                images = _window(s2, y0 - border, y1 + border, x0 - border, x1 + border)
                loc = torch.from_numpy(_window(location, y0 - border, y1 + border, x0 - border, x1 + border))
                loc = loc.to(self.device)
                for i in range(0, n, images_per_forward):
                    batch = torch.from_numpy(images[i:i + images_per_forward].astype(np.float32)).to(self.device)
                    batch = (batch - self._s2_mean) / self._s2_std
                    batch = torch.cat([batch, loc.expand(len(batch), -1, -1, -1)], dim=1)
                    out = self.net(batch)[:, :, border:-border, border:-border]
                    rh[i:i + images_per_forward, :, y0:y1, x0:x1] = out[:, channels].cpu().numpy()
                    land_cover[i:i + images_per_forward, y0:y1, x0:x1] = (
                        out[:, self.n_rh_channels:].argmax(dim=1).cpu().numpy())
        return {'rh': rh, 'variables': variables, 'land_cover': land_cover}

    def composite(self, rh, land_cover, scl) -> np.ndarray:
        """Mask the per-image predictions and merge them into one map, as for the global VSM maps.

        rh, land_cover: 'rh' (n_images, n_variables, h, w) and 'land_cover' (n_images, h, w)
            as returned by predict().
        scl: (n_images, h, w) Sentinel-2 scene classification (SCL) of the same images at 10 m.

        Per image, pixels are dropped where SCL is nodata, saturated, cloud shadow, cloud
        (medium / high probability), cirrus or snow, or where the predicted land cover is snow.
        The result is the per-pixel median of the remaining images (the lower of the two
        middle values for an even count). Pixels whose most frequent SCL class is water, or
        whose most frequent predicted land cover is water or built-up, are masked.

        Returns float32 (n_variables, h, w) in metres, NaN where masked. The global maps store
        round(10 * value) as int16.
        """
        m = self.config['masking']
        rh = torch.from_numpy(np.array(rh, dtype=np.float32))
        land_cover = torch.from_numpy(np.asarray(land_cover).astype(np.float32))[:, None]
        scl = torch.from_numpy(np.asarray(scl).astype(np.int64))[:, None]
        if rh.ndim != 4 or land_cover.shape != scl.shape or scl.shape[0] != rh.shape[0] \
                or scl.shape[2:] != rh.shape[2:]:
            raise ValueError(f'expected rh (n, v, h, w), land_cover (n, h, w), scl (n, h, w); got '
                             f'{tuple(rh.shape)}, {tuple(land_cover.shape[::2])}, {tuple(scl.shape[::2])}')
        nodata = scl == m['scl_nodata']
        dropped = torch.isin(scl, torch.tensor(m['scl_exclude'])) | nodata | (land_cover == m['snow_class'])
        scl = scl.to(torch.float32)
        scl[nodata] = float('nan')
        land_cover[nodata] = float('nan')
        most_frequent_scl = torch.mode(scl, dim=0).values
        most_frequent_class = torch.mode(land_cover, dim=0).values
        masked = ((most_frequent_scl == m['scl_water']) | (most_frequent_class == m['water_class'])
                  | (most_frequent_class == m['built_up_class']))
        rh = torch.where(dropped, torch.nan, rh)
        median = torch.nanmedian(rh, dim=0).values
        return torch.where(masked, torch.nan, median).numpy()


def load(source: str, device: Union[str, torch.device] = 'cpu', revision: Optional[str] = None) -> VSM:
    """Load the model from a local folder or a Hugging Face Hub repo id.

    The folder / repo holds model.safetensors and config.json. `revision` (a tag, branch or
    commit of the Hub repo) pins the version of the weights.
    """
    from safetensors.torch import load_file
    folder = Path(source).expanduser()
    if not folder.is_dir():
        from huggingface_hub import snapshot_download
        folder = Path(snapshot_download(source, revision=revision,
                                        allow_patterns=['config.json', 'model.safetensors']))
    config = json.loads((folder / 'config.json').read_text())
    if config.get('format_version') != FORMAT_VERSION:
        raise RuntimeError(
            f"these weights were published for config format {config.get('format_version')}, this "
            f"vsm_model reads format {FORMAT_VERSION}; install the vsm_model version named in the "
            f"model card ({config.get('provenance', {}).get('code_version', 'unknown')})")
    net = VSMNet(**config['architecture'])
    net.load_state_dict(load_file(str(folder / 'model.safetensors')), strict=True)
    return VSM(net, config, device)
