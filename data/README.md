# Data

The raw files are not redistributed. Download them with `code/download_data.py` (see the main README).
Expected layout after download and preparation:

```
data/cms_partd/partd_by_provider_<year>.csv   CMS Medicare Part D Prescribers - by Provider, 2018-2022
data/partb/partb_by_provider_<year>.csv       CMS Medicare Physician & Other Practitioners - by Provider, 2018-2022
data/leie/UPDATED.csv                         HHS-OIG LEIE, snapshot of 2026-11-17 (84,224 rows; 9,023 with an NPI)
data/processed/                               feature and label tables written by the preparation scripts
```

## Files used in the paper (SHA-256)

CMS re-issues these files from time to time, and the LEIE file changes every month, so a new download may differ.

| File | Bytes | SHA-256 |
|---|---:|---|
| cms_partd/partd_by_provider_2018.csv | 652962830 | 45df94324257e77b3b6e3f68a6b3d5dfe3110af09b21bd1e1dbb59716dfb974a |
| cms_partd/partd_by_provider_2019.csv | 671751347 | 93ab118f8c486471eef978b9ff72a23c4ac89eafcf66a57383142833eee35405 |
| cms_partd/partd_by_provider_2020.csv | 675822659 | 46cee933e33cd5b2503f2c8a47bd28b5ca11318f6de1d1d59134bbbd39dc9198 |
| cms_partd/partd_by_provider_2021.csv | 694392872 | 9ccbfd11051d8223a3b8273295a4f7f9df7371313c45f79b3ec024d32236ca2c |
| cms_partd/partd_by_provider_2022.csv | 737566989 | e2d46a8edcd402216aa7542d1e2ef949381a1a453d8afe52e23589185209c336 |
| partb/partb_by_provider_2018.csv | 446044426 | 04a10009a91cc0e26f75d6dfcdac77b0119f26566e3002ade3f48b67370a518f |
| partb/partb_by_provider_2019.csv | 459418436 | bd789342af70524356be846953a5c1943a041e423760c4c481f6dd64178f79b4 |
| partb/partb_by_provider_2020.csv | 458027890 | 6de6d53eaa8fd681a3513bbf691b410bcfcd040354dcd814f98317b87d71593a |
| partb/partb_by_provider_2021.csv | 473462899 | 6b0a6281038371cc8bbf1a310c12d403dba4e24db6da17a5750be5af4eaa8bc5 |
| partb/partb_by_provider_2022.csv | 484670744 | 5c34a49258ea9c09933592667c802c24669e22b077b761a20b65dfa47bc62914 |
| leie/UPDATED.csv | 10820754 | e3c50a291e7ff5e333959fb44173552caaf1c3e8f3d5e1c95b4a79f05346f1eb |
