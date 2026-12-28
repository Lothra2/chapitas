# Credits: UCV stage (Escuela de Petróleo)

All third-party source assets are from **Poly Haven** (https://polyhaven.com) and are licensed **CC0 1.0** (public domain dedication).
They were downloaded by `tools/stage/ucv/fetch.py` and then cropped, made tileable, re-graded, rendered or re-packed by the stage pipeline.
No other third-party artwork is used.

| Asset | Type | Page | Downloaded file | License | Used for | Shipped in |
|---|---|---|---|---|---|---|
| kloofendal_48d_partly_cloudy_puresky | HDRI | https://polyhaven.com/a/kloofendal_48d_partly_cloudy_puresky | https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/16k%2B/kloofendal_48d_partly_cloudy_puresky_16k.hdr | CC0 1.0 | sky dome, image based light and the sky behind the mountain in the backdrop (sun removed, re-oriented, regraded) | sky.hdr, sky_1k.hdr, lm_*.webp, backdrop textures in stage.glb |
| asphalt_02 | texture | https://polyhaven.com/a/asphalt_02 | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/asphalt_02/asphalt_02_diff_2k.jpg | CC0 1.0 | road surface | stage.glb (maps derived from asphalt_02_diff_2k.jpg, asphalt_02_nor_gl_2k.jpg, asphalt_02_arm_2k.jpg, asphalt_02_disp_2k.jpg) |
| dirty_concrete | texture | https://polyhaven.com/a/dirty_concrete | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/dirty_concrete/dirty_concrete_diff_2k.jpg | CC0 1.0 | sidewalks | stage.glb (maps derived from dirty_concrete_diff_2k.jpg, dirty_concrete_nor_gl_2k.jpg, dirty_concrete_arm_2k.jpg, dirty_concrete_disp_2k.jpg) |
| concrete_pavement | texture | https://polyhaven.com/a/concrete_pavement | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/concrete_pavement/concrete_pavement_diff_2k.jpg | CC0 1.0 | paving of the plaza and of the covered walkway | stage.glb (maps derived from concrete_pavement_diff_2k.jpg, concrete_pavement_nor_gl_2k.jpg, concrete_pavement_arm_2k.jpg, concrete_pavement_disp_2k.jpg) |
| concrete_layers_02 | texture | https://polyhaven.com/a/concrete_layers_02 | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/concrete_layers_02/concrete_layers_02_diff_2k.jpg | CC0 1.0 | board formed concrete (frames, canopy, slabs, end building, pads) | stage.glb (maps derived from concrete_layers_02_diff_2k.jpg, concrete_layers_02_nor_gl_2k.jpg, concrete_layers_02_arm_2k.jpg, concrete_layers_02_disp_2k.jpg) |
| painted_plaster_wall | texture | https://polyhaven.com/a/painted_plaster_wall | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/painted_plaster_wall/painted_plaster_wall_diff_2k.jpg | CC0 1.0 | tintable painted plaster | stage.glb (maps derived from painted_plaster_wall_diff_2k.jpg, painted_plaster_wall_nor_gl_2k.jpg, painted_plaster_wall_arm_2k.jpg, painted_plaster_wall_disp_2k.jpg) |
| green_metal_rust | texture | https://polyhaven.com/a/green_metal_rust | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/green_metal_rust/green_metal_rust_diff_2k.jpg | CC0 1.0 | painted steel: doors, furniture, the pump jacks (re-tinted) | stage.glb (maps derived from green_metal_rust_diff_2k.jpg, green_metal_rust_nor_gl_2k.jpg, green_metal_rust_arm_2k.jpg, green_metal_rust_disp_2k.jpg) |
| leafy_grass | texture | https://polyhaven.com/a/leafy_grass | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/leafy_grass/leafy_grass_diff_2k.jpg | CC0 1.0 | lawns | stage.glb (maps derived from leafy_grass_diff_2k.jpg, leafy_grass_nor_gl_2k.jpg, leafy_grass_arm_2k.jpg, leafy_grass_disp_2k.jpg) |
| dirt | texture | https://polyhaven.com/a/dirt | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/dirt/dirt_diff_2k.jpg | CC0 1.0 | soil in the planters | stage.glb (maps derived from dirt_diff_2k.jpg, dirt_nor_gl_2k.jpg, dirt_arm_2k.jpg, dirt_disp_2k.jpg) |
| bark_brown_02 | texture | https://polyhaven.com/a/bark_brown_02 | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/bark_brown_02/bark_brown_02_diff_2k.jpg | CC0 1.0 | tree trunks and branches | stage.glb (maps derived from bark_brown_02_diff_2k.jpg, bark_brown_02_nor_gl_2k.jpg, bark_brown_02_arm_2k.jpg, bark_brown_02_disp_2k.jpg) |

## Made by the pipeline (no third-party source)

- Architecture, street, plaza, covered walkways, the two pump jacks, the oil drums, the radio, the kiosk, furniture, trees and palms: procedural geometry (`tools/stage/ucv/*.py`).
- The mountain, its clouds and the city in the backdrop: painted by code (`backdrop.py`); only the sky behind them comes from the HDRI above.
- The glass mosaic (an original abstract composition), perforated blocks, louvre windows, sprays of leaves and flowers of the trees, hedge, shrubs, weeds, palm fronds, signs, flyers, banner, stains and street decals: painted by code (`textures.py`, `rotulos.py`, `foliage.py`, `detail.py`, `tools/stage/signs.py`).
- The stage evokes a modern university campus in Caracas with original designs. No artwork, mural, sculpture, seal or logo of any real institution is reproduced, and all names on signs are generic or invented (Cafetín El Barril).

## Fonts

Lettering is rasterised by the pipeline with fonts installed on the build machine and then distorted and weathered: Inter and Inter Display (SIL Open Font License 1.1), Caladea (Apache License 2.0 / SIL OFL 1.1 depending on the packaged version), Carlito (SIL OFL 1.1), JetBrains Mono (SIL OFL 1.1), Liberation Mono (SIL OFL 1.1) and DejaVu Sans (Bitstream Vera / public domain). No font file is shipped.
