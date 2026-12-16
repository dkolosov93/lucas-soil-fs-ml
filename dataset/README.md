# Dataset

The data files are not included in this repository. Download them and put them in this folder.

## Source

Open Soil Spectral Library (OSSL), LUCAS 2009 topsoil, version 1.3:
<https://docs.soilspectroscopy.org/datasets/LUCAS.html>

| File | Content |
|---|---|
| `ossl_mir_v1.3.csv` | MIR spectra (600–4000 cm⁻¹), measured at the Woodwell Climate Research Center for a subset of LUCAS 2009 |
| `ossl_visnir_v1.3.csv` | vis–NIR spectra (400–2500 nm) |
| `ossl_soillab_v1.3.csv` | laboratory soil parameters |
| `ossl_soilsite_v1.3.csv` | site data (country, coordinates) |

The original LUCAS 2009 topsoil data are also available from the European Soil Data Centre (ESDAC):
<https://esdac.jrc.ec.europa.eu/content/lucas-2009-topsoil-data>

## What was used

- The four tables are joined on `id.layer_local_c`. Only samples present in all four files are kept:
  589 samples with both MIR and vis–NIR spectra, from 16 countries.
- Eight parameters: N, P (Olsen), K, OC, pH (H₂O), CEC, clay and CaCO₃, converted to LUCAS units
  (N, OC, CaCO₃ in g/kg; P and K in mg/kg; CEC in cmol(+)/kg; clay in %).
- Olsen P values of 0 (below the detection limit of 10 mg/kg) are set to 5 mg/kg.
- Samples whose clay, silt and sand are all 0 (texture not measured) have clay set to missing.
- The merged table is written to `results/data/merged_common_ids.csv` by `training_code/run_all.py merge`.

All settings are in `training_code/fsml/config.py`.
