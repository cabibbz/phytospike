# Bundled sample recordings

Three short recordings, used by the examples and tests, taken from the public plant
electrophysiology library of:

> Madariaga, D., Arro, D., Irarrázaval, C., Soto, A., Guerra, F., Romero, A., Ovalle, F.,
> Fedrigolli, E., DesRosiers, T., Serbe-Kamp, É., & Marzullo, T. (2024). A library of
> electrophysiological responses in plants: a model of transversal education and open
> science. *Plant Signaling & Behavior*, 19(1), 2310977.
> https://doi.org/10.1080/15592324.2024.2310977

They were obtained through the derived package https://doi.org/10.5281/zenodo.20577639
(Martínez Sánchez, 2026). Both the original data and the derived package are licensed
CC BY 4.0, and these three files are redistributed under the same licence.

Changes made here: 0.5 s trimmed from each end, resampled to 100 Hz, stored as float32
(`dionaea_touch` keeps the first 150 s only). Amplitudes are raw ADC counts from a Backyard
Brains Plant SpikerBox and are not calibrated in volts. The meaning of the numeric marker
labels is not documented in the source; they are kept as recorded.

| file | species | stimulus | channels |
|---|---|---|---|
| `mimosa_tap.npz` | *Mimosa pudica* | tap | 2 |
| `drosera_fire.npz` | *Drosera* (sundew) | flame | 2 |
| `dionaea_touch.npz` | *Dionaea muscipula* (Venus flytrap) | trigger-hair touch | 1 |
